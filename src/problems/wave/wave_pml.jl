# --------------------------------------------------------------------------
# PML (Perfectly Matched Layer) parameters for the free-space wave equation.
#
# The 5-field ADE formulation (ϕ, Vₓ, V_y, qₓ, q_y) is evaluated by
# `wave_rhs!(...; pml=<PMLParams>)` defined in `wave.jl`. This file only
# builds the damping-profile struct.
#
#   ∂ϕ/∂t  = -c²(∂Vₓ/∂x + ∂V_y/∂y + qₓ + q_y)
#   ∂Vₓ/∂t = -∂ϕ/∂x  - σₓ·Vₓ
#   ∂V_y/∂t = -∂ϕ/∂y - σ_y·V_y
#   ∂qₓ/∂t = -σₓ·(∂Vₓ/∂x + qₓ)
#   ∂q_y/∂t = -σ_y·(∂V_y/∂y + q_y)
#
# σ_x(x,y) and σ_y(x,y) are smooth C∞ profiles built from `SmoothHeaviside`.
# Annular grids are assumed away from the outer PML region (σ = 0 there), so
# the auxiliary fields qₓ / q_y vanish on all annular grids.
# --------------------------------------------------------------------------

"""
    PMLParams{T<:AbstractFloat}

Precomputed PML damping profiles for the background Fourier grid.

The smooth profiles are constructed using `SmoothHeaviside` (DPSS Chebyshev
step):

    σ_x(x,y) = σ_max · h( (2(|x| - x_pml) / L_pml_x) - 1 )
    σ_y(x,y) = σ_max · h( (2(|y| - y_pml) / L_pml_y) - 1 )

where `h : [-1,1] → [0,1]` is C∞ with `h(-1) ≈ 0` (interior) and
`h(1) ≈ 1` (domain edge).

Build with `build_pml_params`; pass to `wave_rhs!(...; pml=...)` or
`gordon_rhs!(...; pml=...)`.
"""
struct PMLParams{T<:AbstractFloat}
    sigma_x::Matrix{T}     # σ_x(x,y) on Cartesian grid  (Nx × Ny)
    sigma_y::Matrix{T}     # σ_y(x,y) on Cartesian grid  (Nx × Ny)
    sigma_max::T           # peak damping coefficient
    pml_fraction::T        # fraction of each half-domain covered by PML
end

"""
    optimal_pml_params(cache; pml_fraction, c, target_reflection) -> (sigma_max, nw)

Compute quasi-optimal PML parameters from reflection theory and DPSS
aliasing bounds.

**σ_max** (continuous reflection theory):

    R ≈ exp(-σ_max · L_pml / 2)   →   σ_max = -2·ln(R)·c / min(L_pml_x, L_pml_y)

The factor 1/2 comes from `∫₋₁¹ h(t) dt = 1` for the normalized smooth step.

**nw** (DPSS aliasing decay `O(exp(-π·nw))`, matching `optimal_heaviside_params`):

    nw = clamp(min(N_pml_x, N_pml_y) / 1.7, 2.0, 11.0)

This ensures the transition occupies ~1 grid cell in the PML region.
"""
function optimal_pml_params(cache::ProblemCache{T};
                             pml_fraction::Real = 0.2,
                             c::Real = 1.0,
                             target_reflection::Real = 1e-14) where T
    cart    = cache.grid.cartesian
    L_pml_x = T(pml_fraction) * cart.Lx / 2
    L_pml_y = T(pml_fraction) * cart.Ly / 2
    N_pml_x = round(Int, pml_fraction * cart.Nx / 2)
    N_pml_y = round(Int, pml_fraction * cart.Ny / 2)

    sigma_max = T(- log(target_reflection) * c / min(L_pml_x, L_pml_y))
    nw        = clamp(min(N_pml_x, N_pml_y) / 1.7, 2.0, 11.0)
    return sigma_max, nw
end

"""
    build_pml_params(cache; pml_fraction, sigma_max, nw, c, N, M) -> PMLParams

Construct `PMLParams` with smooth C∞ `σ_x(x,y)`, `σ_y(x,y)` profiles.

Parameters are auto-selected via `optimal_pml_params` if not provided.
The PML begins at distance `(1 - pml_fraction) · Lx/2` from the domain centre
and ramps smoothly from 0 to `sigma_max` over the PML width.

When used with `wave_rhs!`, the state layout must be
`PDEStateLayout(5, n_ann, [:phi, :Vx, :Vy, :qx, :qy])`; with `gordon_rhs!` it
must be `PDEStateLayout(6, n_ann, [:u, :phi, :Vx, :Vy, :qx, :qy])`. Either way
the workspace must be `RHSWorkspace(cache, 5)` or larger.
"""
function build_pml_params(cache::ProblemCache{T};
                           pml_fraction::Real  = 0.2,
                           sigma_max::Union{Nothing,Real} = nothing,
                           nw::Union{Nothing,Real}        = nothing,
                           c::Real  = 1.0,
                           N::Int   = 384,
                           M::Int   = 56) where T
    cart    = cache.grid.cartesian
    L_pml_x = T(pml_fraction) * cart.Lx / 2
    L_pml_y = T(pml_fraction) * cart.Ly / 2
    x_pml   = cart.Lx / 2 - L_pml_x     # |x - xc| where PML begins
    y_pml   = cart.Ly / 2 - L_pml_y
    # Centre of the periodic cell [x₁, x₁ + Lx) × [y₁, y₁ + Ly)
    xc      = cart.x[1] + cart.Lx / 2
    yc      = cart.y[1] + cart.Ly / 2

    if isnothing(sigma_max) || isnothing(nw)
        σ_opt, nw_opt = optimal_pml_params(cache; pml_fraction=pml_fraction, c=c)
        sigma_max = isnothing(sigma_max) ? σ_opt      : T(sigma_max)
        nw        = isnothing(nw)        ? nw_opt     : Float64(nw)
    else
        sigma_max = T(sigma_max)
        nw        = Float64(nw)
    end

    h = SmoothHeaviside(; nw=nw, N=N, M=M, T=T)

    sigma_x = Matrix{T}(undef, cart.Nx, cart.Ny)
    sigma_y = Matrix{T}(undef, cart.Nx, cart.Ny)

    @inbounds for jy in 1:cart.Ny, ix in 1:cart.Nx
        ax = 2 * (abs(cart.x[ix] - xc) - x_pml) / L_pml_x - 1
        sigma_x[ix, jy] = sigma_max * h(ax)
        ay = 2 * (abs(cart.y[jy] - yc) - y_pml) / L_pml_y - 1
        sigma_y[ix, jy] = sigma_max * h(ay)
    end

    return PMLParams{T}(sigma_x, sigma_y, sigma_max, T(pml_fraction))
end

# ==========================================================================
# PML dispatch for the shared wave kernel (wave_kernel.jl): NoPML sentinel +
# @inline hooks. `o` is the state-field offset of the (φ, Vₓ, V_y) block
# (0 for the wave solver, 1 for Gordon); qₓ, q_y are fields o+4, o+5.
# Workspace slots 4/5 hold ∂Vₓ/∂x, ∂V_y/∂y regardless of `o`.
# ==========================================================================

"""
    NoPML{T}()

Internal sentinel selecting the system without PML. Passed as the default
`pml` keyword of `wave_rhs!` / `gordon_rhs!`. All PML hook methods
dispatching on `::NoPML` are no-ops and elide after JIT compilation.
"""
struct NoPML{T<:AbstractFloat} end
NoPML(::Type{T}=Float64) where T<:AbstractFloat = NoPML{T}()

# Hook P1a/P1b — Stage 1: capture ∂(H₁·V_{x,y})/∂{x,y} into ws.fourier_phys[4|5].
# Indexing into slots 4/5 happens *inside* the PMLParams method only, so a
# 3-slot RHSWorkspace passed with `NoPML` never touches them.
@inline _pml_save_dVx!(::NoPML, ops, ws) = nothing
@inline function _pml_save_dVx!(::PMLParams, ops, ws)
    fws = ws.fourier
    ∂x!(fws.tmp_hat, ops, ws.fourier_hat[2])   # FFT(H₁·Vₓ)
    inverse!(ws.fourier_phys[4], ops, fws.tmp_hat, fws.tmp_hat)
    return nothing
end

@inline _pml_save_dVy!(::NoPML, ops, ws) = nothing
@inline function _pml_save_dVy!(::PMLParams, ops, ws)
    fws = ws.fourier
    ∂y!(fws.tmp_hat, ops, ws.fourier_hat[3])   # FFT(H₁·V_y)
    inverse!(ws.fourier_phys[5], ops, fws.tmp_hat, fws.tmp_hat)
    return nothing
end

# Hook P2 — Stage 3 (L2F): accumulate fourier_phys[src_idx] · active into fourier_phys[dst_idx].
# `dst_idx` is 4 (for Vₓ L2F) or 5 (for V_y L2F).
@inline _pml_accumulate!(::NoPML, ws, dst_idx, src_idx, active) = nothing
@inline function _pml_accumulate!(::PMLParams, ws, dst_idx::Int, src_idx::Int, active)
    dst = ws.fourier_phys[dst_idx]
    src = ws.fourier_phys[src_idx]
    @. dst += src * active
    return nothing
end

# Hook P3 — Stage 4 per-annulus: zero the q fields (PML aux fields vanish on annuli)
@inline _pml_zero_aux_annular!(::NoPML, dstate, o, k) = nothing
@inline function _pml_zero_aux_annular!(::PMLParams{T}, dstate, o::Int, k) where T
    fill!(annular_field(dstate, o + 4, k), zero(T))
    fill!(annular_field(dstate, o + 5, k), zero(T))
    return nothing
end

# Hook P4a — before `_mul_c_sq_f!`: subtract q_x + q_y from dφ_F
@inline _pml_q_into_dphi!(::NoPML, state, dstate, o) = nothing
@inline function _pml_q_into_dphi!(::PMLParams, state, dstate, o::Int)
    dphi = fourier_field(dstate, o + 1)
    qx   = fourier_field(state,  o + 4)
    qy   = fourier_field(state,  o + 5)
    @. dphi -= qx + qy
    return nothing
end

# Hook P4b — after sources: velocity damping + auxiliary RHS.
# Reads `ws.fourier_phys[4]` / `[5]` which hold the total ∂Vₓ/∂x and ∂V_y/∂y
# accumulated from Stage 1 self-coupling + Stage 3 L2F coupling.
@inline _pml_finalize!(::NoPML, state, dstate, ws, o) = nothing
function _pml_finalize!(pml::PMLParams, state, dstate, ws, o::Int)
    Vx  = fourier_field(state,  o + 2); Vy  = fourier_field(state,  o + 3)
    dVx = fourier_field(dstate, o + 2); dVy = fourier_field(dstate, o + 3)
    qx  = fourier_field(state,  o + 4); qy  = fourier_field(state,  o + 5)
    dqx = fourier_field(dstate, o + 4); dqy = fourier_field(dstate, o + 5)

    @. dVx -= pml.sigma_x * Vx
    @. dVy -= pml.sigma_y * Vy
    @. dqx = -pml.sigma_x * (ws.fourier_phys[4] + qx)
    @. dqy = -pml.sigma_y * (ws.fourier_phys[5] + qy)
    return nothing
end
