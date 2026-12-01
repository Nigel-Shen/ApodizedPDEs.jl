# --------------------------------------------------------------------------
# CompositeGrid: top-level grid structure for PDE solvers
# --------------------------------------------------------------------------

"""
    next_fft_size(n::Int) -> Int

Return the smallest even integer `m ≥ n` whose prime factorization contains only
2, 3, and 5 (a 5-smooth number). FFTW is fastest for these sizes.
"""
function next_fft_size(n::Int)
    m = iseven(n) ? n : n + 1
    while true
        is_smooth(m) && return m
        m += 2  # keep even
    end
end

function is_smooth(n::Int)
    for p in (2, 3, 5)
        while n % p == 0
            n ÷= p
        end
    end
    return n == 1
end

"""
    CompositeGrid{T<:AbstractFloat, RB<:AbstractRadialBasis{T}}

Top-level grid structure containing the Cartesian background grid, all annular
grids, and the multi-domain point classification. This is the primary struct
that a PDE solver receives and operates on.
"""
struct CompositeGrid{T<:AbstractFloat, RB<:AbstractRadialBasis{T}}
    cartesian::CartesianSpec{T}
    annular_grids::Vector{AnnularGrid{T, RB}}
    classification::MultiDomainClassification{T}
end

"""
    build_composite_grid(cartesian, annular_grids; kwargs...)

Build a `CompositeGrid` by classifying the Cartesian grid against all
annular grids.

# Arguments
- `cartesian::CartesianSpec{T}`: background Cartesian grid
- `annular_grids::Vector{AnnularGrid{T, RB}}`: annular grids (one per boundary/side)
- `safety_factor`, `newton_maxiter`, `newton_tol`: passed to `classify_multi_grid`
"""
function build_composite_grid(cartesian::CartesianSpec{T},
                              annular_grids::Vector{AnnularGrid{T, RB}};
                              safety_factor::Real=2.0,
                              newton_maxiter::Int=10,
                              newton_tol::Real=1e-13) where {T, RB<:AbstractRadialBasis{T}}
    classification = classify_multi_grid(annular_grids, cartesian.x, cartesian.y;
                                         safety_factor=safety_factor,
                                         newton_maxiter=newton_maxiter,
                                         newton_tol=newton_tol)
    return CompositeGrid{T, RB}(cartesian, annular_grids, classification)
end

"""
    build_composite_grid(Lx, Ly, Nx, Ny, curves, sides; kwargs...)

High-level convenience constructor that auto-generates a `CompositeGrid` from
domain size, Cartesian resolution, boundary curves, and side indicators.

Azimuthal resolution `Nθ` and radial order `M` are automatically computed from
the Nyquist sampling requirement to ensure spectral accuracy of the L2F
interpolation. Specifically:

- **Azimuthal**: `Nθ ≥ ntheta_ratio × P / dξ_min` where `P` is the curve
  perimeter and `dξ_min = min(Lx/Nx, Ly/Ny)`.
- **Radial**: `M ≥ ntheta_ratio × πR / (2·dξ_min)` where `R` is the annular
  width. Enforced to be at least `M_min`.

# Arguments
- `Lx, Ly`: domain size
- `Nx, Ny`: Cartesian resolution (must be even)
- `curves`: boundary curves
- `sides`: `INTERIOR_SIDE` or `EXTERIOR_SIDE` for each curve

# Keyword arguments
- `ntheta_ratio=1.8`: oversampling ratio for Nyquist bound (applied to both Nθ and M)
- `R_factor=2/3`: fraction of Rmax to use as annular width
- `Rmax=nothing`: manual annular width upper bound (defaults to curvature-based)
- `center=(0,0)`: center of Cartesian domain
- `M_min=8`: minimum radial order
- `setup_precision=DEFAULT_SETUP_PRECISION` (`Double64`): scalar type for the
  one-time Legendre basis/metric/Jacobian/quadrature assembly before rounding
  to `T`. Use `Float64` for the legacy assembly.
- `safety_factor`, `newton_maxiter`, `newton_tol`: passed to classification
"""
function build_composite_grid(Lx::Real, Ly::Real, Nx::Int, Ny::Int,
                              curves::Vector{FourierBoundaryCurve{T}},
                              sides::Vector{AnnularSide};
                              ntheta_ratio::Real=1.8,
                              R_factor::Real=2/3,
                              Rmax::Union{Nothing,Real}=nothing,
                              center::Tuple{Real,Real}=(0.0, 0.0),
                              M_min::Int=8,
                              safety_factor::Real=2.0,
                              newton_maxiter::Int=10,
                              newton_tol::Real=1e-13, 
                              basis_type::Type{<:AbstractRadialBasis}=LegendreGaussBasis,
                              setup_precision::Type{<:AbstractFloat}=DEFAULT_SETUP_PRECISION) where T
    length(curves) == length(sides) ||
        error("curves and sides must have the same length")
    iseven(Nx) || error("Nx must be even (got $Nx)")
    iseven(Ny) || error("Ny must be even (got $Ny)")

    cart = CartesianSpec(Nx, Ny, T(Lx), T(Ly); center=(T(center[1]), T(center[2])))
    dx_min = min(T(Lx) / Nx, T(Ly) / Ny)

    annular_grids = Vector{AnnularGrid{T, basis_type{T}}}(undef, length(curves))

    for (idx, (curve, side)) in enumerate(zip(curves, sides))
        # --- Ntheta from azimuthal Nyquist ---
        perimeter = sum(curve.phi) / length(curve.phi) * T(2π)
        Ntheta_nyq = ceil(Int, perimeter / dx_min)
        Ntheta = next_fft_size(ceil(Int, ntheta_ratio * Ntheta_nyq))

        # --- Annular width R (depends on curvature, not on the basis) ---
        R = annular_width(curve; R_factor, Rmax, side).R

        # --- M from radial Nyquist ---
        M_nyq = ceil(Int, ntheta_ratio * R / dx_min)
        M = max(M_min, M_nyq)

        # --- Build final grid ---
        basis = basis_type(M; T=T, setup_precision=setup_precision)
        domain = AnnularDomain(curve, basis;
                                R_factor=R_factor, Rmax=Rmax,
                                Ntheta=Ntheta, side=side)
        annular_grids[idx] = AnnularGrid(domain; setup_precision=setup_precision)
    end

    return build_composite_grid(cart, annular_grids;
                                 safety_factor=safety_factor,
                                 newton_maxiter=newton_maxiter,
                                 newton_tol=newton_tol)
end
