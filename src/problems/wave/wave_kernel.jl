# --------------------------------------------------------------------------
# Shared apodized first-order wave operator for the wave and Gordon solvers.
#
# Both `wave_rhs!` (fields φ, Vₓ, V_y) and `gordon_rhs!` (fields u, φ, Vₓ, V_y)
# call `_wave_family_rhs!`. The (φ, Vₓ, V_y) block starts at state field
# `o + 1`, with `o = _wave_offset(params)`; workspace slots are always 1–3
# (and 4–5 for the PML), independent of `o`.
#
# Per-solver behaviour is supplied by methods dispatching on the params type
# (defined in wave.jl and gordon.jl):
#   _wave_offset(p)                              → 0 (wave) / 1 (Gordon)
#   _wave_bc_triplet(p, vals)                    → (φ, Vₓ, V_y) boundary data
#   _reaction_ann!(dφ_A, p, state, k)            → subtract N(u) on annulus k
#   _reaction_f!(dφ_F, p, state, active)         → subtract N(u) on the Cartesian grid
#   _source_point(p, x, y, t, state, loc, i)     → source at one node
#                                                  (loc = k or nothing, i = linear index)
#   _displacement_rhs!(dstate, state, cache, p)  → u_t = φ (Gordon only)
# PML hooks (`_pml_*`, wave_pml.jl) take the same offset.
#
# The kernel allocates nothing: annular operators use the workspace's
# AnnularDiffCache and scratch, the SAT penalties are the in-place kernels of
# wave_penalty.jl, boundary data and sources are evaluated pointwise into
# workspace buffers (as in `advection_rhs!`), and (φ, Vₓ, V_y) move between the
# grids with one vectorized NUFFT per direction (FINUFFT ntrans = 3).
# --------------------------------------------------------------------------

# ==========================================================================
# NUFFT transfers of (ϕ, Vₓ, V_y): one vectorized call per direction
# ==========================================================================

# L2F of ws.annular_scratch[·][1:3] into the three full spectra ws.fft_scratch_vec[:, :, 1:3]
_wave_l2f!(cache, ws) =
    all_annular_to_fourier!(ws.fft_scratch_vec, cache.interp, ws.annular_scratch,
                            ws.finufft_buf_vec, (1, 2, 3))

# F2L of ws.fourier_hat[1:3] into ws.annular_scratch[·][1:3]
function _wave_f2l!(ops, cache, ws)
    for f in 1:3
        rfft_to_fft!(view(ws.fft_scratch_vec, :, :, f), ops, ws.fourier_hat[f])
    end
    fourier_to_all_annular!(ws.annular_scratch, cache.interp, ws.fft_scratch_vec,
                            ws.finufft_buf_vec, (1, 2, 3))
    return nothing
end

# ==========================================================================
# Pointwise helpers (no allocation)
# ==========================================================================

# Is annulus k one side of an interface pair (its boundary face is then
# coupled by `_wave_interface_pass!` instead of a boundary condition)?
_on_interface(::Nothing, ::Int) = false
_on_interface(pairs, k::Int) = any(pr -> pr[1] == k || pr[2] == k, pairs)

# Boundary data (φ, Vₓ, V_y) at the curve nodes of annulus k into out[1:3],
# stage-consistent for a `StageBoundaryTime` (see `stage_boundary_value`)
function _fill_wave_bc!(out, p, ag::AnnularGrid, t)
    o1, o2, o3 = out[1], out[2], out[3]
    @inbounds for i in eachindex(o1)
        v = _wave_bc_triplet(p, stage_boundary_value(p.bc_func, p.bc_dt_func,
                                                     ag.x_curve[i], ag.y_curve[i], t))
        o1[i] = v[1]; o2[i] = v[2]; o3[i] = v[3]
    end
    return nothing
end

# dφ_A += S at every node of annulus k
function _add_source_ann!(dphi_A, p, ag::AnnularGrid, state, k::Int, τ)
    X, Y = ag.metric.X, ag.metric.Y
    @inbounds for i in eachindex(dphi_A)
        dphi_A[i] += _source_point(p, X[i], Y[i], τ, state, k, i)
    end
    return nothing
end

# dφ_F += S on active Cartesian nodes
function _add_source_f!(dphi_F, p, cache, state, τ)
    cart, active = cache.grid.cartesian, cache.masks.active_cartesian
    li = LinearIndices(dphi_F)
    @inbounds for jy in 1:cart.Ny, ix in 1:cart.Nx
        active[ix, jy] || continue
        dphi_F[ix, jy] += _source_point(p, cart.x[ix], cart.y[jy], τ, state, nothing, li[ix, jy])
    end
    return nothing
end

# ==========================================================================
# Layout check
# ==========================================================================

function _check_wave_layout(dstate::PDEState, state::PDEState, ws::RHSWorkspace,
                            cache::ProblemCache, o::Int, pml, rhs_name::AbstractString)
    has_pml = pml isa PMLParams
    n_req   = o + 3 + (has_pml ? 2 : 0)
    ws_req  = has_pml ? 5 : 3
    state.layout.n_fields >= n_req  || _wave_layout_error(:state,  rhs_name, n_req, o, has_pml)
    dstate.layout.n_fields >= n_req || _wave_layout_error(:dstate, rhs_name, n_req, o, has_pml)
    length(ws.fourier_hat) >= ws_req || _wave_layout_error(:ws,    rhs_name, ws_req, o, has_pml)
    n_annular_grids(cache) == 0 || size(ws.fft_scratch_vec, 3) == WAVE_NTRANS ||
        throw(ArgumentError("$rhs_name requires an RHSWorkspace built from a cache with " *
                            "vectorized NUFFT plans (ntrans = $WAVE_NTRANS)"))
    return nothing
end

@noinline function _wave_layout_error(which::Symbol, rhs_name, n, o, has_pml)
    names = (o == 0 ? "(:phi, :Vx, :Vy" : "(:u, :phi, :Vx, :Vy") *
            (has_pml ? ", :qx, :qy)" : ")")
    pml_note = has_pml ? " when a PML is given" : ""
    which === :state &&
        throw(ArgumentError("$rhs_name requires a state with at least $n fields $names$pml_note"))
    which === :dstate &&
        throw(ArgumentError("$rhs_name requires a derivative state with at least $n fields"))
    throw(ArgumentError("$rhs_name requires RHSWorkspace(cache, $n) or larger$pml_note"))
end

# ==========================================================================
# Stages
# ==========================================================================

# Stage 1: Fourier self-coupling. Leaves FFT(H₁φ)-derived spectra in
# ws.fourier_hat[1:3] for the F2L transfer (Stage 5).
function _wave_fourier_self!(dstate, state, cache, ws, o::Int, pml)
    ops   = cache.fourier_ops
    fws   = ws.fourier
    masks = cache.masks

    phi_F = fourier_field(state, o + 1); dphi_F = fourier_field(dstate, o + 1)
    Vx_F  = fourier_field(state, o + 2); dVx_F  = fourier_field(dstate, o + 2)
    Vy_F  = fourier_field(state, o + 3); dVy_F  = fourier_field(dstate, o + 3)

    @. ws.fourier_phys[2] = masks.H_cartesian * Vx_F
    forward!(ws.fourier_hat[2], ops, ws.fourier_phys[2])
    @. ws.fourier_phys[3] = masks.H_cartesian * Vy_F
    forward!(ws.fourier_hat[3], ops, ws.fourier_phys[3])

    # PML P1: capture ∂(H₁·Vₐ)/∂α into ws.fourier_phys[4] / [5]
    _pml_save_dVx!(pml, ops, ws)
    _pml_save_dVy!(pml, ops, ws)

    div!(ws.fourier_hat[1], ops, ws.fourier_hat[2], ws.fourier_hat[3])
    inverse!(dphi_F, ops, ws.fourier_hat[1], fws.tmp_hat)
    @. dphi_F = -dphi_F

    @. ws.fourier_phys[1] = masks.H_cartesian * phi_F
    forward!(fws.u_hat, ops, ws.fourier_phys[1])
    ∂x!(ws.fourier_hat[2], ops, fws.u_hat)
    inverse!(dVx_F, ops, ws.fourier_hat[2], fws.tmp_hat)
    @. dVx_F = -dVx_F
    ∂y!(ws.fourier_hat[3], ops, fws.u_hat)
    inverse!(dVy_F, ops, ws.fourier_hat[3], fws.tmp_hat)
    @. dVy_F = -dVy_F
    return nothing
end

# Stage 2: masked annular fields H₂·G₁·(φ, Vₓ, V_y) for the L2F transfer
function _wave_mask_for_l2f!(state, cache, ws, o::Int)
    masks = cache.masks
    for k in 1:n_annular_grids(cache)
        phi_A = annular_field(state, o + 1, k)
        Vx_A  = annular_field(state, o + 2, k)
        Vy_A  = annular_field(state, o + 3, k)
        H2 = masks.H_annular[k]
        G1 = masks.G_annular[k]
        s1, s2, s3 = ws.annular_scratch[k][1], ws.annular_scratch[k][2], ws.annular_scratch[k][3]
        @. s1 = H2 * G1 * phi_A
        @. s2 = H2 * G1 * Vx_A
        @. s3 = H2 * G1 * Vy_A
    end
    return nothing
end

# Stage 3: annular → Fourier coupling (one vectorized type-1 NUFFT)
function _wave_l2f_coupling!(dstate, cache, ws, o::Int, pml)
    n_annular_grids(cache) > 0 || return nothing
    ops    = cache.fourier_ops
    fws    = ws.fourier
    active = cache.masks.active_cartesian
    dphi_F = fourier_field(dstate, o + 1)
    dVx_F  = fourier_field(dstate, o + 2)
    dVy_F  = fourier_field(dstate, o + 3)
    spec(f) = view(ws.fft_scratch_vec, :, :, f)

    _wave_l2f!(cache, ws)

    # phi contribution → ∂ₓ and ∂ᵧ into dVx_F and dVy_F
    fft_to_rfft!(fws.u_hat, ops, spec(1))
    ∂x!(fws.tmp_hat, ops, fws.u_hat); inverse!(ws.fourier_phys[1], ops, fws.tmp_hat, fws.tmp_hat)
    @. dVx_F -= ws.fourier_phys[1] * active
    ∂y!(fws.tmp_hat, ops, fws.u_hat); inverse!(ws.fourier_phys[2], ops, fws.tmp_hat, fws.tmp_hat)
    @. dVy_F -= ws.fourier_phys[2] * active

    # Vx contribution → ∂ₓ into dphi_F (and accumulate into fourier_phys[4] for PML)
    fft_to_rfft!(fws.u_hat, ops, spec(2))
    ∂x!(fws.tmp_hat, ops, fws.u_hat); inverse!(ws.fourier_phys[1], ops, fws.tmp_hat, fws.tmp_hat)
    @. dphi_F -= ws.fourier_phys[1] * active
    _pml_accumulate!(pml, ws, 4, 1, active)

    # Vy contribution → ∂ᵧ into dphi_F (and accumulate into fourier_phys[5] for PML)
    fft_to_rfft!(fws.u_hat, ops, spec(3))
    ∂y!(fws.tmp_hat, ops, fws.u_hat); inverse!(ws.fourier_phys[2], ops, fws.tmp_hat, fws.tmp_hat)
    @. dphi_F -= ws.fourier_phys[2] * active
    _pml_accumulate!(pml, ws, 5, 2, active)
    return nothing
end

# Stage 4: annular self-coupling + boundary/interface-face penalties (no NUFFTs)
function _wave_annular_self!(dstate::PDEState{T}, state, cache, ws, p, o::Int, t, pml) where T
    masks = cache.masks
    grids = cache.grid.annular_grids
    for k in 1:n_annular_grids(cache)
        ag    = grids[k]
        phi_A = annular_field(state, o + 1, k); dphi_A = annular_field(dstate, o + 1, k)
        Vx_A  = annular_field(state, o + 2, k); dVx_A  = annular_field(dstate, o + 2, k)
        Vy_A  = annular_field(state, o + 3, k); dVy_A  = annular_field(dstate, o + 3, k)
        G1 = masks.G_annular[k]
        s1, s2, s3 = ws.annular_scratch[k][1], ws.annular_scratch[k][2], ws.annular_scratch[k][3]
        dc, scr = ws.ann_diff_cache[k], ws.ann_skew_scratch[k]

        @. s1 = G1 * phi_A
        @. s2 = G1 * Vx_A
        @. s3 = G1 * Vy_A
        annular_divergence!(dphi_A, ag, s2, s3, dc, scr); @. dphi_A = -dphi_A
        annular_gradient!(dVx_A, dVy_A, ag, s1, dc, scr); @. dVx_A = -dVx_A; @. dVy_A = -dVy_A

        div_pen   = ws.coupling_ann[k]
        gradx_pen = ws.ann_Vxi[k]
        grady_pen = ws.ann_Veta[k]
        fill!(div_pen, zero(T)); fill!(gradx_pen, zero(T)); fill!(grady_pen, zero(T))
        pv = ws.ann_pen_vecs[k]

        # Boundary face: SAT with the boundary condition, unless the face is an interface
        if !_on_interface(p.interface_pairs, k)
            c_bdy = _face_c(p.speed, k, BoundaryFace())
            if isnothing(p.bc_func)
                _wave_face_penalty!(div_pen, gradx_pen, grady_pen, ag, s1, s2, s3,
                                    BoundaryFace(), p.bc_type, c_bdy, nothing, pv)
            else
                bv = ws.bdy_vals[k]
                _fill_wave_bc!(bv, p, ag, t)
                _wave_face_penalty!(div_pen, gradx_pen, grady_pen, ag, s1, s2, s3,
                                    BoundaryFace(), p.bc_type, c_bdy, (bv[1], bv[2], bv[3]), pv)
            end
        end
        # Interface face: zero incoming data (the Fourier coupling supplies the rest)
        _wave_face_penalty!(div_pen, gradx_pen, grady_pen, ag, s1, s2, s3,
                            InterfaceFace(), ZERO_BC, _face_c(p.speed, k, InterfaceFace()),
                            nothing, pv)
        @. dphi_A -= div_pen
        @. dVx_A  -= gradx_pen
        @. dVy_A  -= grady_pen

        _pml_zero_aux_annular!(pml, dstate, o, k)
    end
    return nothing
end

# Stage 6: apply the F2L coupling, then c², reaction and source per annulus
function _wave_annular_post!(dstate, state, cache, ws, p, o::Int, t)
    grids = cache.grid.annular_grids
    for k in 1:n_annular_grids(cache)
        ag     = grids[k]
        dphi_A = annular_field(dstate, o + 1, k)
        dVx_A  = annular_field(dstate, o + 2, k)
        dVy_A  = annular_field(dstate, o + 3, k)
        s1, s2, s3 = ws.annular_scratch[k][1], ws.annular_scratch[k][2], ws.annular_scratch[k][3]

        @. dphi_A -= s1
        @. dVx_A  -= s2
        @. dVy_A  -= s3

        _mul_c_sq_ann!(dphi_A, p.speed, k)
        _reaction_ann!(dphi_A, p, state, k)
        isnothing(p.source_func) || _add_source_ann!(dphi_A, p, ag, state, k, stage_time(t))
    end
    return nothing
end

# Stage 7: interface penalties between paired annuli
function _wave_interface_pass!(dstate::PDEState{T}, state, cache, ws, p, o::Int) where T
    isnothing(p.interface_pairs) && return nothing
    masks = cache.masks
    grids = cache.grid.annular_grids
    for (k_ex, k_in) in p.interface_pairs
        ag_ex = grids[k_ex]
        ag_in = grids[k_in]

        phi_A_ex = annular_field(state, o + 1, k_ex)
        Vx_A_ex  = annular_field(state, o + 2, k_ex)
        Vy_A_ex  = annular_field(state, o + 3, k_ex)
        phi_A_in = annular_field(state, o + 1, k_in)
        Vx_A_in  = annular_field(state, o + 2, k_in)
        Vy_A_in  = annular_field(state, o + 3, k_in)

        dphi_A_ex = annular_field(dstate, o + 1, k_ex)
        dVx_A_ex  = annular_field(dstate, o + 2, k_ex)
        dVy_A_ex  = annular_field(dstate, o + 3, k_ex)
        dphi_A_in = annular_field(dstate, o + 1, k_in)
        dVx_A_in  = annular_field(dstate, o + 2, k_in)
        dVy_A_in  = annular_field(dstate, o + 3, k_in)

        G1_ex = masks.G_annular[k_ex]
        G1_in = masks.G_annular[k_in]
        sx_ex = ws.annular_scratch[k_ex][1]; @. sx_ex = G1_ex * phi_A_ex
        sy_ex = ws.annular_scratch[k_ex][2]; @. sy_ex = G1_ex * Vx_A_ex
        sz_ex = ws.annular_scratch[k_ex][3]; @. sz_ex = G1_ex * Vy_A_ex
        sx_in = ws.annular_scratch[k_in][1]; @. sx_in = G1_in * phi_A_in
        sy_in = ws.annular_scratch[k_in][2]; @. sy_in = G1_in * Vx_A_in
        sz_in = ws.annular_scratch[k_in][3]; @. sz_in = G1_in * Vy_A_in

        div_pen_ex   = ws.coupling_ann[k_ex]; fill!(div_pen_ex,   zero(T))
        gradx_pen_ex = ws.ann_Vxi[k_ex];      fill!(gradx_pen_ex, zero(T))
        grady_pen_ex = ws.ann_Veta[k_ex];     fill!(grady_pen_ex, zero(T))
        div_pen_in   = ws.coupling_ann[k_in]; fill!(div_pen_in,   zero(T))
        gradx_pen_in = ws.ann_Vxi[k_in];      fill!(gradx_pen_in, zero(T))
        grady_pen_in = ws.ann_Veta[k_in];     fill!(grady_pen_in, zero(T))

        _wave_interface_kernel!(div_pen_ex, gradx_pen_ex, grady_pen_ex,
                                div_pen_in, gradx_pen_in, grady_pen_in, ag_ex, ag_in,
                                sx_ex, sy_ex, sz_ex, sx_in, sy_in, sz_in,
                                _face_c(p.speed, k_ex, BoundaryFace()),
                                _face_c(p.speed, k_in, BoundaryFace()),
                                ws.ann_pen_vecs[k_ex], ws.ann_pen_vecs[k_in])

        _scale_ifc_pen!(dphi_A_ex, dphi_A_in, p.speed,
                        div_pen_ex, div_pen_in, k_ex, k_in)
        @. dVx_A_ex -= gradx_pen_ex
        @. dVy_A_ex -= grady_pen_ex
        @. dVx_A_in -= gradx_pen_in
        @. dVy_A_in -= grady_pen_in
    end
    return nothing
end

# Fourier-domain finalization: PML q-terms → c² → reaction → source → PML damping
function _wave_fourier_finalize!(dstate::PDEState{T}, state, cache, ws, p, o::Int, t, pml) where T
    masks  = cache.masks
    dphi_F = fourier_field(dstate, o + 1)

    _pml_q_into_dphi!(pml, state, dstate, o)       # -(qₓ + q_y), before the c² scaling
    _mul_c_sq_f!(dphi_F, p.speed)
    _reaction_f!(dphi_F, p, state, masks.active_cartesian)
    isnothing(p.source_func) || _add_source_f!(dphi_F, p, cache, state, stage_time(t))
    _pml_finalize!(pml, state, dstate, ws, o)      # velocity damping + q RHS
    return nothing
end

# ==========================================================================
# Kernel
# ==========================================================================

"""
    _wave_family_rhs!(dstate, state, cache, ws, p, t, pml, rhs_name) -> dstate

Shared body of `wave_rhs!` and `gordon_rhs!`: the apodized first-order wave
operator on `(φ, Vₓ, V_y)` (state fields `o+1:o+3`, `o = _wave_offset(p)`),
plus the per-solver hooks listed at the top of this file.
"""
function _wave_family_rhs!(dstate::PDEState{T}, state::PDEState{T},
                           cache::ProblemCache{T}, ws::RHSWorkspace{T},
                           p, t, pml, rhs_name::AbstractString) where T
    o = _wave_offset(p)
    _check_wave_layout(dstate, state, ws, cache, o, pml, rhs_name)

    _wave_fourier_self!(dstate, state, cache, ws, o, pml)                      # Stage 1
    _wave_mask_for_l2f!(state, cache, ws, o)                                   # Stage 2
    _wave_l2f_coupling!(dstate, cache, ws, o, pml)                             # Stage 3
    _wave_annular_self!(dstate, state, cache, ws, p, o, t, pml)                # Stage 4
    n_annular_grids(cache) > 0 && _wave_f2l!(cache.fourier_ops, cache, ws)     # Stage 5
    _wave_annular_post!(dstate, state, cache, ws, p, o, t)                     # Stage 6
    _wave_interface_pass!(dstate, state, cache, ws, p, o)                      # Stage 7
    _wave_fourier_finalize!(dstate, state, cache, ws, p, o, t, pml)
    _displacement_rhs!(dstate, state, cache, p)                                # u_t = φ
    return dstate
end
