# --------------------------------------------------------------------------
# Differentiation operators on annular grids
# --------------------------------------------------------------------------

# ======================================================================
#  Reference-space derivatives
# ======================================================================

"""
    diff_xi!(result, grid, u) → result
    diff_xi(grid, u) → Matrix{T}

∂u/∂ξ (radial derivative) on the annular grid; `u` is Nθ × M. Applies the
nodal differentiation matrix along the radial dimension, `result = u * D'`,
using the basis's cached `D_nodal_t`. The in-place form allocates nothing.
"""
function diff_xi!(result::AbstractMatrix{T}, grid::AnnularGrid{T}, u::AbstractMatrix{T}) where T
    mul!(result, u, grid.domain.basis.D_nodal_t)
    return result
end

diff_xi(grid::AnnularGrid{T}, u::AbstractMatrix{T}) where T = diff_xi!(similar(u), grid, u)

# --------------------------------------------------------------------------
#  AnnularDiffCache: pre-allocated workspace for in-place annular ops
# --------------------------------------------------------------------------

"""
    AnnularDiffCache{T, PF, PB}

Pre-allocated workspace for zero-allocation azimuthal differentiation on one
annular grid (`diff_eta!`). Built once per annular grid via
`build_annular_diff_cache`.

Uses a real-to-complex FFT along the azimuthal dimension (half the work of a
complex FFT on real data). The `1/Nθ` normalization is folded into `ik`, so the
backward transform is the unnormalized c2r (`brfft`).

`PF` and `PB` are the types of the forward and backward plans, whatever
AbstractFFTs backend `plan_rfft`/`plan_brfft` picks for the scratch arrays
(FFTW for CPU `Matrix`), so the struct stays concrete without naming a backend.
"""
struct AnnularDiffCache{T<:AbstractFloat, PF, PB}
    plan_rfft1::PF               # rfft  along dim 1: (Nθ, M) → (Nθ÷2+1, M)
    plan_brfft1::PB              # brfft along dim 1: (Nθ÷2+1, M) → (Nθ, M)
    ik::Vector{Complex{T}}       # i·k/Nθ for k = 0, …, Nθ/2 (Nyquist zeroed), length Nθ÷2+1
    hat::Matrix{Complex{T}}      # (Nθ÷2+1, M) half-spectrum scratch
    phys::Matrix{T}              # (Nθ, M) real scratch, also the plans' array type
end

"""
    build_annular_diff_cache(grid::AnnularGrid{T}; flags=FFTW.MEASURE) where T

Build the FFT plans and scratch arrays used by `diff_eta!`.
"""
function build_annular_diff_cache(grid::AnnularGrid{T}; flags=FFTW.MEASURE) where T
    Ntheta = grid.domain.Ntheta
    M = grid.domain.basis.M
    Nk = Ntheta ÷ 2 + 1

    phys = zeros(T, Ntheta, M)
    hat  = zeros(Complex{T}, Nk, M)
    plan_rfft1  = plan_rfft(phys, 1; flags=flags)
    plan_brfft1 = plan_brfft(hat, Ntheta, 1; flags=flags)
    fill!(phys, zero(T)); fill!(hat, zero(Complex{T}))   # MEASURE may overwrite

    ik = Complex{T}[im * T(k) / T(Ntheta) for k in 0:Ntheta÷2]
    ik[end] = zero(Complex{T})                            # Nyquist: no real derivative

    return AnnularDiffCache{T, typeof(plan_rfft1), typeof(plan_brfft1)}(
        plan_rfft1, plan_brfft1, ik, hat, phys)
end

"""
    diff_eta!(result, grid, u, cache::AnnularDiffCache) → result
    diff_eta(grid, u) → Matrix{T}

∂u/∂η (azimuthal derivative) on the annular grid by FFT spectral
differentiation along dimension 1 (`u` is Nθ × M): rfft along η, multiply by
`i·k/Nθ` (Nyquist zeroed), brfft. The in-place form allocates nothing; the
allocating form builds a temporary cache. Arguments of the plans' array type
(that of `cache.phys`, e.g. `Matrix` for FFTW) are transformed directly; others,
such as views, go through `cache.phys`, since a plan only accepts arrays laid out
like the one it was made for.
"""
function diff_eta!(result::AbstractMatrix{T}, grid::AnnularGrid{T},
                   u::AbstractMatrix{T}, cache::AnnularDiffCache{T}) where T
    A = typeof(cache.phys)
    src = u isa A ? u : copyto!(cache.phys, u)
    mul!(cache.hat, cache.plan_rfft1, src)
    @. cache.hat *= cache.ik
    if result isa A
        mul!(result, cache.plan_brfft1, cache.hat)       # brfft destroys hat (scratch)
    else
        mul!(cache.phys, cache.plan_brfft1, cache.hat)
        copyto!(result, cache.phys)
    end
    return result
end

diff_eta(grid::AnnularGrid{T}, u::AbstractMatrix{T}) where T =
    diff_eta!(similar(u), grid, u, build_annular_diff_cache(grid; flags=FFTW.ESTIMATE))

# ======================================================================
#  Physical-space gradient  (volume term only, no penalties)
# ======================================================================

"""
    annular_gradient!(dux, duy, grid, u, diff_cache, scratch) → (dux, duy)
    annular_gradient!(dux, duy, grid, u)                       → (dux, duy)

Compute the physical-space gradient `(∂u/∂x, ∂u/∂y)` on the annular grid.
Uses the contravariant metric:

    ∂u/∂x = (Jξ_x ∂u/∂ξ + Jη_x ∂u/∂η) / J
    ∂u/∂y = (Jξ_y ∂u/∂ξ + Jη_y ∂u/∂η) / J

This is the **volume term only**; penalty/SAT contributions from boundaries
are computed separately in `penalty.jl`.

The zero-allocation form takes an `AnnularDiffCache` and a tuple of at least
two `Nθ × M` work matrices (e.g. `ws.ann_skew_scratch[k]`), which must not
alias `dux`, `duy` or `u`. The 4-argument form allocates that workspace.
"""
function annular_gradient!(dux::AbstractMatrix{T}, duy::AbstractMatrix{T},
                           grid::AnnularGrid{T}, u::AbstractMatrix{T},
                           diff_cache::AnnularDiffCache{T},
                           scratch::Tuple{Vararg{Matrix{T}}}) where T
    m = grid.metric
    duξ, duη = scratch[1], scratch[2]
    diff_xi!(duξ, grid, u)
    diff_eta!(duη, grid, u, diff_cache)
    @. dux = (duξ * m.Jxi_x + duη * m.Jeta_x) / m.J
    @. duy = (duξ * m.Jxi_y + duη * m.Jeta_y) / m.J
    return dux, duy
end

annular_gradient!(dux::AbstractMatrix{T}, duy::AbstractMatrix{T},
                  grid::AnnularGrid{T}, u::AbstractMatrix{T}) where T =
    annular_gradient!(dux, duy, grid, u, build_annular_diff_cache(grid; flags=FFTW.ESTIMATE),
                      (similar(u, T, size(u)), similar(u, T, size(u))))

"""
    annular_gradient(grid, u) → (dux, duy)

Allocating version of `annular_gradient!`.
"""
function annular_gradient(grid::AnnularGrid{T}, u::AbstractMatrix{T}) where T
    dux = similar(u)
    duy = similar(u)
    return annular_gradient!(dux, duy, grid, u)
end

# ======================================================================
#  Physical-space divergence  (volume term only, no penalties)
# ======================================================================

"""
    annular_divergence!(result, grid, Vx, Vy, diff_cache, scratch) → result
    annular_divergence!(result, grid, Vx, Vy)                       → result

Compute the physical-space divergence `∇·V` on the annular grid using
contravariant fluxes:

    Fξ = Jξ_x Vx + Jξ_y Vy
    Fη = Jη_x Vx + Jη_y Vy
    ∇·V = (∂Fξ/∂ξ + ∂Fη/∂η) / J

This is the **volume term only**; penalty/SAT contributions from boundaries
are computed separately.

The zero-allocation form takes an `AnnularDiffCache` and a tuple of at least
four `Nθ × M` work matrices (e.g. `ws.ann_skew_scratch[k]`), which must not
alias `result`, `Vx` or `Vy`. The 4-argument form allocates that workspace.
"""
function annular_divergence!(result::AbstractMatrix{T}, grid::AnnularGrid{T},
                             Vx::AbstractMatrix{T}, Vy::AbstractMatrix{T},
                             diff_cache::AnnularDiffCache{T},
                             scratch::Tuple{Vararg{Matrix{T}}}) where T
    m = grid.metric
    Fξ, Fη, dFξ, dFη = scratch[1], scratch[2], scratch[3], scratch[4]
    # Contravariant flux components
    @. Fξ = m.Jxi_x * Vx + m.Jxi_y * Vy
    @. Fη = m.Jeta_x * Vx + m.Jeta_y * Vy
    # Divergence in reference coordinates, then divide by J
    diff_xi!(dFξ, grid, Fξ)
    diff_eta!(dFη, grid, Fη, diff_cache)
    @. result = (dFξ + dFη) / m.J
    return result
end

annular_divergence!(result::AbstractMatrix{T}, grid::AnnularGrid{T},
                    Vx::AbstractMatrix{T}, Vy::AbstractMatrix{T}) where T =
    annular_divergence!(result, grid, Vx, Vy, build_annular_diff_cache(grid; flags=FFTW.ESTIMATE),
                        ntuple(_ -> similar(Vx, T, size(Vx)), 4))

"""
    annular_divergence(grid, Vx, Vy) → result

Allocating version of `annular_divergence!`.
"""
function annular_divergence(grid::AnnularGrid{T},
                            Vx::AbstractMatrix{T}, Vy::AbstractMatrix{T}) where T
    result = similar(Vx)
    return annular_divergence!(result, grid, Vx, Vy)
end

# ======================================================================
#  Skew-symmetric advection  (volume term only, no penalties)
# ======================================================================

"""
    annular_skew_advect!(result, grid, ax, ay, u, diff_cache, scratch, Vξ, Vη) → result
    annular_skew_advect!(result, grid, ax, ay, u)                               → result

Skew-symmetric advection on the annular grid:

    S(a, u) = ½ (a·∇u + ∇·(au))

Computed in reference coordinates via contravariant velocities:

    Vξ = Jξ_x ax + Jξ_y ay
    Vη = Jη_x ax + Jη_y ay
    S = ½ (∂(Vξu)/∂ξ + ∂(Vηu)/∂η + Vξ ∂u/∂ξ + Vη ∂u/∂η) / J

Returns **+S** (same convention as the Fourier `skew_advect!`); the advection
RHS is `-S + penalty`. Preserves L² norm: `⟨u, S(a,u)⟩_W = 0` up to boundary
terms. This is the **volume term only**; boundary penalties are applied
separately.

The velocity `(ax, ay)` may be scalars (constant velocity) or `Nθ × M` arrays.

Workspace arguments of the zero-allocation form:
- `diff_cache::AnnularDiffCache` — FFT plans for `∂/∂η`;
- `scratch::NTuple{4, Matrix{T}}` — `Nθ × M` work matrices;
- `Vξ`, `Vη` — `Nθ × M` outputs: the contravariant velocities are written here
  so the penalty operator can reuse `Vξ`.

The 5-argument form allocates this workspace on every call.
"""
function annular_skew_advect!(result::AbstractMatrix{T}, grid::AnnularGrid{T},
                              ax::Union{Real, AbstractMatrix{T}},
                              ay::Union{Real, AbstractMatrix{T}},
                              u::AbstractMatrix{T},
                              diff_cache::AnnularDiffCache{T},
                              scratch::NTuple{4, Matrix{T}},
                              Vξ::AbstractMatrix{T}, Vη::AbstractMatrix{T}) where T
    m = grid.metric
    s1, s2, s3, s4 = scratch

    # Contravariant velocity (broadcast handles scalar or array velocity)
    _ax = ax isa Real ? T(ax) : ax
    _ay = ay isa Real ? T(ay) : ay
    @. Vξ = m.Jxi_x  * _ax + m.Jxi_y  * _ay
    @. Vη = m.Jeta_x * _ax + m.Jeta_y * _ay

    # Divergence form: ∂(Vξ·u)/∂ξ + ∂(Vη·u)/∂η
    @. s1 = Vξ * u
    @. s2 = Vη * u
    diff_xi!(s3, grid, s1)                 # s3 = ∂(Vξ·u)/∂ξ
    diff_eta!(s4, grid, s2, diff_cache)    # s4 = ∂(Vη·u)/∂η

    # Advective form: Vξ·∂u/∂ξ + Vη·∂u/∂η
    diff_xi!(s1, grid, u)                  # s1 = ∂u/∂ξ
    diff_eta!(s2, grid, u, diff_cache)     # s2 = ∂u/∂η

    # result = ½ (div + adv) / J
    half = T(0.5)
    @. result = half * ((s3 + s4) + (Vξ * s1 + Vη * s2)) / m.J
    return result
end

function annular_skew_advect!(result::AbstractMatrix{T}, grid::AnnularGrid{T},
                              ax::Union{Real, AbstractMatrix{T}},
                              ay::Union{Real, AbstractMatrix{T}},
                              u::AbstractMatrix{T}) where T
    scratch = ntuple(_ -> similar(u), 4)
    return annular_skew_advect!(result, grid, ax, ay, u,
                                build_annular_diff_cache(grid; flags=FFTW.ESTIMATE), scratch,
                                similar(u), similar(u))
end

"""
    annular_skew_advect(grid, ax, ay, u) → result

Allocating version of `annular_skew_advect!` (returns **+S**).
"""
function annular_skew_advect(grid::AnnularGrid{T},
                             ax::Union{Real, AbstractMatrix{T}},
                             ay::Union{Real, AbstractMatrix{T}},
                             u::AbstractMatrix{T}) where T
    return annular_skew_advect!(similar(u), grid, ax, ay, u)
end
