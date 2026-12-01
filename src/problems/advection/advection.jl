# --------------------------------------------------------------------------
# Linear advection solver (single-file template)
# --------------------------------------------------------------------------

"""
    AdvectionParams(::Type{T}=Float64; velocity=(1.0, 0.0), bc=(x,y,t)->0, bc_dt=nothing)

Parameters for `advection_rhs!`.

- `bc(x, y, t)`: inflow Dirichlet data on the physical boundary.
- `bc_dt(x, y, t)`: its time derivative `∂bc/∂t`, used only for stage-consistent
  boundary data (the `rk4_step!` default). If `nothing`, it is
  approximated by a centered time difference of `bc` (see `stage_boundary_value`).
"""
struct AdvectionParams{T<:AbstractFloat, F, FT} <: AbstractPDEParams{T}
    velocity::NTuple{2, T}
    bc::F
    bc_dt::FT
end

function AdvectionParams(::Type{T}=Float64;
                         velocity::Tuple{Real, Real}=(1.0, 0.0),
                         bc=(x, y, t) -> zero(T),
                         bc_dt=nothing) where T<:AbstractFloat
    return AdvectionParams{T, typeof(bc), typeof(bc_dt)}(
        (T(velocity[1]), T(velocity[2])), bc, bc_dt)
end

# Inflow boundary data on one annular grid: `bc` at a plain time `t`, or
# stage-consistent data `bc(t_base) + weight * bc_dt(t_rate)` for a
# `StageBoundaryTime` (see `stage_boundary_value`).
function _fill_advection_bc!(out::AbstractVector, ap::AdvectionParams,
                             ag::AnnularGrid, t::Union{Real, StageBoundaryTime})
    @inbounds for i in eachindex(out)
        out[i] = stage_boundary_value(ap.bc, ap.bc_dt, ag.x_curve[i], ag.y_curve[i], t)
    end
    return out
end

"""
    advection_rhs!(dstate, state, cache, ws, ap::AdvectionParams, t)

Right-hand side of `u_t + a·∇u = 0` on the composite grid.

`t` is a plain time or the `StageBoundaryTime` that `rk4_step!` passes by
default; in the latter case the inflow data is evaluated stage-consistently.
Use e.g.

    rhs!(ds, s, t) = advection_rhs!(ds, s, cache, ws, ap, t)
    rk4_step!(state, rhs!, rk4, t, dt)
"""
function advection_rhs!(dstate::PDEState{T}, state::PDEState{T},
                        cache::ProblemCache{T}, ws::RHSWorkspace{T},
                        ap::AdvectionParams{T},
                        t::Union{Real, StageBoundaryTime}) where T
    ax, ay = ap.velocity
    ops = cache.fourier_ops
    fws = ws.fourier
    masks = cache.masks
    n_ann = n_annular_grids(cache)

    # State fields
    u_F  = fourier_field(state, 1)
    du_F = fourier_field(dstate, 1)

    # =====================================================================
    #  FOURIER SELF-COUPLING  (L11: a·∇(H₁·u_F))
    # =====================================================================
    @. ws.fourier_phys[1] = masks.H_cartesian * u_F
    forward!(ws.fourier_hat[1], ops, ws.fourier_phys[1])
    skew_advect!(ws.fourier_hat[1], ops, ax, ay, ws.fourier_hat[1])  # in place; kept for F2L
    inverse!(du_F, ops, ws.fourier_hat[1], fws.tmp_hat)
    @. du_F = -du_F

    # =====================================================================
    #  PHASE A: pre-compute masked annular fields for L2F
    # =====================================================================
    for k in 1:n_ann
        u_A = annular_field(state, 1, k)
        @. ws.annular_scratch[k][1] = masks.H_annular[k] * masks.G_annular[k] * u_A
    end

    # =====================================================================
    #  PHASE B: ANNULAR → FOURIER COUPLING  (L12: a·∇(L2F(H₂·G₁·u_A))·mask)
    #  One batched type-1 NUFFT over all annuli
    # =====================================================================
    all_annular_to_fourier!(ws.fft_scratch, cache.interp, ws.annular_scratch,
                            ws.finufft_buf_L2F, (1,))
    fft_to_rfft!(fws.tmp_hat, ops, ws.fft_scratch)
    skew_advect!(fws.tmp_hat, ops, ax, ay, fws.tmp_hat)
    inverse!(ws.fourier_phys[1], ops, fws.tmp_hat, fws.tmp_hat)   # spectrum not reused
    @. du_F -= ws.fourier_phys[1] * masks.active_cartesian

    # =====================================================================
    #  PHASE C: FOURIER → ANNULAR COUPLING  (L21: F2L(a·∇(H₁·u_F)))
    #  One batched type-2 NUFFT over all annuli
    #  Note: F2L does NOT include H2 mask — only L2F uses it.
    # =====================================================================
    rfft_to_fft!(ws.fft_scratch, ops, ws.fourier_hat[1])
    fourier_to_all_annular!(ws.coupling_ann, cache.interp, ws.fft_scratch, ws.finufft_buf_F2L)

    # =====================================================================
    #  PHASE D: PER-ANNULAR-GRID SELF-COUPLING + PENALTY (no NUFFTs)
    # =====================================================================
    for k in 1:n_ann
        ag  = cache.grid.annular_grids[k]
        u_A  = annular_field(state, 1, k)
        du_A = annular_field(dstate, 1, k)
        Nθ = ag.domain.Ntheta

        # -----------------------------------------------------------------
        #  (c) ANNULAR SELF-COUPLING  (L22: skew_advect(a, G₁·u_A) + penalty)
        # -----------------------------------------------------------------
        scratch_A = ws.annular_scratch[k][1]
        @. scratch_A = masks.G_annular[k] * u_A

        # Zero-allocation skew advection with scalar velocity: du_A = -S(a, G₁u_A)
        annular_skew_advect!(du_A, ag, ax, ay, scratch_A,
                             ws.ann_diff_cache[k], ws.ann_skew_scratch[k],
                             ws.ann_Vxi[k], ws.ann_Veta[k])
        @. du_A = -du_A

        # Boundary condition at physical curve
        u_bc_bdy = ws.bdy_vals[k][1]
        _fill_advection_bc!(u_bc_bdy, ap, ag, t)

        # Zero-allocation penalty (reuses Vξ from skew_advect)
        # ann_zero_bc is a dedicated permanently-zeroed vector (not aliased with pen_vecs)
        apply_advection_penalty_inplace!(du_A, ag, scratch_A, ws.ann_Vxi[k],
                                          u_bc_bdy, ws.ann_zero_bc[k],
                                          ws.ann_pen_vecs[k],
                                          ws.ann_skew_scratch[k][1])

        # -----------------------------------------------------------------
        #  (d) COMBINE ANNULAR RHS: du_A = (-S + P) - coupling
        # -----------------------------------------------------------------
        @. du_A -= ws.coupling_ann[k]
    end

    return dstate
end
