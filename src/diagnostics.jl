# --------------------------------------------------------------------------
# General PDE diagnostics: per-field partition-of-unity energy and mismatch
# --------------------------------------------------------------------------

"""
    PDEDiagnostics{T<:AbstractFloat}

Accumulator for monitoring per-field conservation diagnostics over time.
Works with any PDE that uses the Fourier+annular composite grid framework.

For each field `uᵢ`, two quantities are tracked:

- **Weighted energy**
  `Eᵢ = ⟨H₁ wF uᵢ_F, uᵢ_F⟩_dx + Σ_k ⟨G₁ᵏ wAᵏ uᵢ_A, uᵢ_A⟩_Wk`
  where the weights `wF`, `wAᵏ` are per-field and per-annulus; a weight of
  `1` gives the unit inner product `⟨u, u⟩ = ∫u²`.
- **Mismatch norm**
  `‖H₁(1−H₁) uᵢ_F − Proj(G₁(1−G₁) uᵢ_A)‖_{L²}`,
  where `Proj` is the L2-adjoint projection from annular to Fourier physical space.

# Weights
Each per-field `wF` / `wAᵏ` is stored as a `Union{T, Matrix{T}}`:
- a scalar               — constant weight (`1` for the unit inner product)
- an `AbstractMatrix`    — pointwise weight (same shape as the field)

# Usage
```julia
# Unit weights
diags = PDEDiagnostics(cache, n_fields)

# Custom weights (e.g. wave φ-energy weighted by 1/c²)
diags = PDEDiagnostics(cache, weight_F, weight_A)

# In the time loop:
record_diagnostics!(diags, state, cache, t)
```
"""
struct PDEDiagnostics{T<:AbstractFloat}
    times::Vector{T}
    field_energies::Vector{Vector{T}}    # [i][step] = Eᵢ
    field_mismatches::Vector{Vector{T}}  # [i][step] = mismatch norm for field i

    # Per-field inner-product weights: scalar or pointwise
    weight_F::Vector{Union{T, Matrix{T}}}           # [i]    Fourier weight of field i
    weight_A::Vector{Vector{Union{T, Matrix{T}}}}   # [i][k] weight of field i on annulus k

    # Pre-allocated scratch (shared across fields, reused per record! call)
    _ann_scratch::Vector{Matrix{T}}      # [k] -> (Ntheta_k, M_k)
    _nufft_buf::Vector{ComplexF64}       # flat L2F NUFFT buffer
    _fft_scratch::Matrix{Complex{T}}     # (Nx, Ny) full spectrum
    _rfft_scratch::Matrix{Complex{T}}    # (Nx÷2+1, Ny) half spectrum
    _phys_scratch::Matrix{T}             # (Nx, Ny) physical
end

"""
    PDEDiagnostics(cache::ProblemCache{T}, n_fields::Int) -> PDEDiagnostics{T}

Allocate with unit inner-product weights for all fields.
"""
PDEDiagnostics(cache::ProblemCache{T}, n_fields::Int) where T =
    PDEDiagnostics(cache, fill(one(T), n_fields), fill(one(T), n_fields))

"""
    PDEDiagnostics(cache, weight_F::AbstractVector, weight_A::AbstractVector)
        -> PDEDiagnostics{T}

Allocate with explicit per-field weights. `weight_F[i]` is a scalar or an
`AbstractMatrix` sized to the Cartesian field. `weight_A[i]` is either one such
weight applied on every annulus or a vector with one weight per annulus
(scalar or `AbstractMatrix` sized to that annulus). The length of both vectors
must equal `n_fields`.
"""
function PDEDiagnostics(cache::ProblemCache{T},
                        weight_F::AbstractVector,
                        weight_A::AbstractVector) where T
    length(weight_F) == length(weight_A) ||
        throw(ArgumentError("weight_F and weight_A must have the same length (= n_fields)"))
    n_fields = length(weight_F)

    cart  = cache.grid.cartesian
    plans = cache.interp
    n_ann = length(cache.grid.annular_grids)

    ann_scratch  = [zeros(T, plans.Nthetas[k], plans.Ms[k]) for k in 1:n_ann]
    total_pts    = sum(plans.Nthetas .* plans.Ms; init=0)
    nufft_buf    = zeros(ComplexF64, total_pts)
    fft_scratch  = zeros(Complex{T}, cart.Nx, cart.Ny)
    rfft_scratch = zeros(Complex{T}, cart.Nx ÷ 2 + 1, cart.Ny)
    phys_scratch = zeros(T, cart.Nx, cart.Ny)

    return PDEDiagnostics{T}(
        T[],
        [T[] for _ in 1:n_fields],
        [T[] for _ in 1:n_fields],
        Union{T, Matrix{T}}[_diag_weight(T, weight_F[i]) for i in 1:n_fields],
        [_diag_weights_annular(T, weight_A[i], n_ann) for i in 1:n_fields],
        ann_scratch, nufft_buf, fft_scratch, rfft_scratch, phys_scratch,
    )
end

# --------------------------------------------------------------------------
# Weighted sums (dispatched on weight type)
# --------------------------------------------------------------------------

# ∫ H₁ · w · u²  on the Fourier grid
@inline function _field_sum(H1::AbstractMatrix{T}, w::Number, u::AbstractMatrix{T}) where T
    s = zero(T)
    wT = T(w)
    @inbounds @simd for i in eachindex(H1)
        s += H1[i] * u[i]^2
    end
    return wT * s
end
@inline function _field_sum(H1::AbstractMatrix{T}, w::AbstractMatrix{T},
                            u::AbstractMatrix{T}) where T
    s = zero(T)
    @inbounds @simd for i in eachindex(H1)
        s += H1[i] * w[i] * u[i]^2
    end
    return s
end

# ∫ G₁ · w · u² · W  on a single annulus
@inline function _ann_sum(G1::AbstractMatrix{T}, W::AbstractMatrix{T},
                          w::Number, u::AbstractMatrix{T}) where T
    s = zero(T)
    wT = T(w)
    @inbounds @simd for i in eachindex(G1)
        s += G1[i] * u[i]^2 * W[i]
    end
    return wT * s
end
@inline function _ann_sum(G1::AbstractMatrix{T}, W::AbstractMatrix{T},
                          w::AbstractMatrix{T}, u::AbstractMatrix{T}) where T
    s = zero(T)
    @inbounds @simd for i in eachindex(G1)
        s += G1[i] * w[i] * u[i]^2 * W[i]
    end
    return s
end

# Weight normalization (constructor only)
_diag_weight(::Type{T}, w::Number) where T = T(w)
_diag_weight(::Type{T}, w::AbstractMatrix) where T = Matrix{T}(w)
_diag_weights_annular(::Type{T}, w::Union{Number, AbstractMatrix}, n_ann::Int) where T =
    Union{T, Matrix{T}}[_diag_weight(T, w) for _ in 1:n_ann]
function _diag_weights_annular(::Type{T}, w::AbstractVector, n_ann::Int) where T
    length(w) == n_ann ||
        throw(ArgumentError("expected $n_ann annular weights, got $(length(w))"))
    return Union{T, Matrix{T}}[_diag_weight(T, wk) for wk in w]
end

# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------

function _field_energy(u_F::AbstractMatrix{T}, u_A_list,
                       wF, wA,
                       H1::AbstractMatrix{T}, G1_list, W_list,
                       dx::T, dy::T) where T
    E = _field_sum(H1, wF, u_F) * dx * dy
    @inbounds for k in eachindex(u_A_list)
        E += _ann_sum(G1_list[k], W_list[k], wA[k], u_A_list[k])
    end
    return E
end

function _mismatch_norm(u_F::AbstractMatrix{T}, u_A_list,
                        H1::AbstractMatrix{T}, G1_list,
                        cache::ProblemCache{T},
                        diags::PDEDiagnostics{T}) where T
    ops  = cache.fourier_ops
    cart = cache.grid.cartesian

    for k in eachindex(u_A_list)
        G1 = G1_list[k]
        @. diags._ann_scratch[k] = G1 * (1 - G1) * u_A_list[k]
    end

    all_annular_to_fourier!(diags._fft_scratch, cache.interp,
                             diags._ann_scratch, diags._nufft_buf)
    fft_to_rfft!(diags._rfft_scratch, ops, diags._fft_scratch)
    inverse!(diags._phys_scratch, ops, diags._rfft_scratch, diags._rfft_scratch)

    norm_sq = zero(T)
    @inbounds for idx in eachindex(u_F)
        v = H1[idx] * (1 - H1[idx]) * u_F[idx] - diags._phys_scratch[idx]
        norm_sq += v * v
    end
    return sqrt(norm_sq * cart.dx * cart.dy)
end

# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

"""
    record_diagnostics!(diags, state, cache, t)

Compute and append per-field weighted energies and mismatch norms at time `t`.
Call once per timestep after each `rk4_step!`.
"""
function record_diagnostics!(diags::PDEDiagnostics{T}, state::PDEState{T},
                              cache::ProblemCache{T}, t::Real) where T
    masks    = cache.masks
    n_ann    = length(cache.grid.annular_grids)
    n_fields = length(diags.field_energies)
    cart     = cache.grid.cartesian
    G1_list  = masks.G_annular
    W_list   = cache.quad_weights

    push!(diags.times, T(t))

    for i in 1:n_fields
        u_F      = fourier_field(state, i)
        u_A_list = [annular_field(state, i, k) for k in 1:n_ann]
        wF       = diags.weight_F[i]
        wA       = diags.weight_A[i]

        push!(diags.field_energies[i],
              _field_energy(u_F, u_A_list, wF, wA, masks.H_cartesian,
                            G1_list, W_list, cart.dx, cart.dy))
        push!(diags.field_mismatches[i],
              _mismatch_norm(u_F, u_A_list, masks.H_cartesian, G1_list,
                             cache, diags))
    end
    return diags
end

# --------------------------------------------------------------------------
# Partition-of-unity weighted error norms (standard error measure)
# --------------------------------------------------------------------------

"""
    weighted_error_norms(e_F, e_A, cache::ProblemCache) -> NamedTuple

Standard error measures for a composite Fourier + annular field, given the
pointwise error `e_F` on the Cartesian grid and `e_A[k]` on each annular grid.

With the partition of unity `H₁ + Σₖ G₁ᵏ = 1` (all weights in `[0, 1]`):

| field          | meaning                                                      |
|----------------|--------------------------------------------------------------|
| `L2_F`         | `(∫ H₁ e_F² dx)^{1/2}` — periodic trapezoid on active nodes  |
| `L2_A`         | `(Σₖ ∫ G₁ᵏ (e_Aᵏ)² dx)^{1/2}` — annular quadrature weights    |
| `L2_total`     | `√(L2_F² + L2_A²)`; bounds the composite `L²` error (convexity) |
| `Linf_F`       | `max H₁ |e_F|` over active Cartesian nodes                   |
| `Linf_A`       | `maxₖ max G₁ᵏ |e_Aᵏ|`                                        |
| `Linf_total`   | `Linf_F + Σₖ max G₁ᵏ |e_Aᵏ|`; bounds the composite `L∞` error |
| `L2_A_grids`   | per-annulus `(∫ G₁ᵏ (e_Aᵏ)² dx)^{1/2}`                        |
| `Linf_A_grids` | per-annulus `max G₁ᵏ |e_Aᵏ|`                                  |

The composite error is `e = H₁ e_F + Σₖ G₁ᵏ e_Aᵏ`, so these bounds hold without
assembling the composite solution. `L∞` uses the weight itself (not `H₁^{1/p}`):
the `p → ∞` limit of `(∫ H |e|^p)^{1/p}` is `sup_{H>0} |e|`, which would be
dominated by annular nodes near the interface where `G₁ ≈ 0` and `u_A` carries
no weight. For a single annulus `Linf_total = Linf_F + Linf_A`.

Entries of `e_F` at inactive Cartesian nodes are ignored.
"""
function weighted_error_norms(e_F::AbstractMatrix, e_A::AbstractVector{<:AbstractMatrix},
                              cache::ProblemCache{T}) where T
    masks = cache.masks
    cart  = cache.grid.cartesian
    H1    = masks.H_cartesian
    act   = masks.active_cartesian
    n_ann = length(cache.grid.annular_grids)
    size(e_F) == size(H1) ||
        throw(DimensionMismatch("e_F has size $(size(e_F)), Cartesian grid is $(size(H1))"))
    length(e_A) == n_ann ||
        throw(ArgumentError("expected $n_ann annular error arrays, got $(length(e_A))"))

    s2_F = zero(T)
    inf_F = zero(T)
    @inbounds for i in eachindex(H1)
        act[i] || continue
        e = abs(T(e_F[i]))
        s2_F += H1[i] * e^2
        inf_F = max(inf_F, H1[i] * e)
    end
    s2_F *= cart.dx * cart.dy

    s2_A  = zeros(T, n_ann)
    inf_A = zeros(T, n_ann)
    for k in 1:n_ann
        G1 = masks.G_annular[k]
        W  = cache.quad_weights[k]
        ek = e_A[k]
        size(ek) == size(G1) ||
            throw(DimensionMismatch("e_A[$k] has size $(size(ek)), annular grid $k is $(size(G1))"))
        s = zero(T)
        m = zero(T)
        @inbounds for i in eachindex(G1)
            e = abs(T(ek[i]))
            s += W[i] * G1[i] * e^2
            m = max(m, G1[i] * e)
        end
        s2_A[k]  = s
        inf_A[k] = m
    end

    s2_A_tot = sum(s2_A; init=zero(T))
    Linf_A = maximum(inf_A; init=zero(T))
    return (L2_F = sqrt(s2_F),
            L2_A = sqrt(s2_A_tot),
            L2_total = sqrt(s2_F + s2_A_tot),
            Linf_F = inf_F,
            Linf_A = Linf_A,
            Linf_total = inf_F + sum(inf_A; init=zero(T)),
            L2_A_grids = sqrt.(s2_A),
            Linf_A_grids = inf_A)
end

"""
    weighted_errors(state, cache, field, exact, t) -> NamedTuple
    weighted_errors(state, cache, field, exact_F::AbstractMatrix, exact_A::AbstractVector)

Weighted error norms (see [`weighted_error_norms`](@ref)) of state field
`field` (index or name) against a reference solution, given either

- a function `exact(x, y, t)` evaluated pointwise on every Cartesian and
  annular node (functions written with `@.` work as is), or
- reference values `exact_F` on the Cartesian grid and `exact_A[k]` on each
  annular grid (e.g. a pure-Fourier reference interpolated to the annuli).

```julia
errs = weighted_errors(state, cache, 1, u_exact, t)
errs.L2_total, errs.Linf_total
```
"""
function weighted_errors(state::PDEState, cache::ProblemCache{T}, field,
                         exact, t::Real) where T
    cart = cache.grid.cartesian
    act  = cache.masks.active_cartesian
    u_F  = fourier_field(state, field)
    e_F  = zeros(T, size(u_F))
    @inbounds for jy in 1:cart.Ny, ix in 1:cart.Nx
        act[ix, jy] || continue
        e_F[ix, jy] = u_F[ix, jy] - exact(cart.x[ix], cart.y[jy], t)
    end
    e_A = Matrix{T}[]
    for (k, ag) in enumerate(cache.grid.annular_grids)
        u_A = annular_field(state, field, k)
        X, Y = ag.metric.X, ag.metric.Y
        ek = similar(u_A, T)
        @inbounds for i in eachindex(ek)
            ek[i] = u_A[i] - exact(X[i], Y[i], t)
        end
        push!(e_A, ek)
    end
    return weighted_error_norms(e_F, e_A, cache)
end

function weighted_errors(state::PDEState, cache::ProblemCache, field,
                         exact_F::AbstractMatrix, exact_A::AbstractVector{<:AbstractMatrix})
    e_F = fourier_field(state, field) .- exact_F
    e_A = [annular_field(state, field, k) .- exact_A[k]
           for k in 1:length(cache.grid.annular_grids)]
    return weighted_error_norms(e_F, e_A, cache)
end
