# --------------------------------------------------------------------------
# AnnularDomain: wraps boundary curve + radial basis + annular parameters
# --------------------------------------------------------------------------

"""
    AnnularSide

Specifies which side of the boundary curve the annular domain occupies.

- `INTERIOR_SIDE`: annulus inside the curve, r ∈ [-R, 0].
  Boundary (curve) at ξ=+1, interface at ξ=-1.
- `EXTERIOR_SIDE`: annulus outside the curve, r ∈ [0, R].
  Boundary (curve) at ξ=-1, interface at ξ=+1.
"""
@enum AnnularSide::Int8 begin
    INTERIOR_SIDE = -1
    EXTERIOR_SIDE =  1
end

"""
    AnnularDomain{T, RB<:AbstractRadialBasis{T}}

An annular domain around a boundary curve, parameterized by the radial basis type.
Stores geometry (curve, annular width), spectral discretization (radial basis,
azimuthal resolution), and side convention.
"""
struct AnnularDomain{T<:AbstractFloat, RB<:AbstractRadialBasis{T}}
    curve::FourierBoundaryCurve{T}
    R::T           # annular width
    Rmax::T        # maximum safe annular width = 1/max(κ⁺)
    basis::RB      # radial spectral basis (Legendre, Chebyshev, etc.)
    Ntheta::Int    # azimuthal Fourier resolution (may differ from curve.N)
    side::AnnularSide  # which side of the curve the annulus occupies
end

"""
    annular_width(curve; R_factor=2/3, Rmax=nothing, side=INTERIOR_SIDE) -> (; R, Rmax)

Annular width for `curve` on the given `side`. It depends only on the curve's
curvature, not on the radial basis.

- `Rmax`: upper bound on the annular width. If `nothing` (default), computed
  automatically as `1/max(κ⁺)` from the curve's curvature. If provided, the
  effective Rmax is `min(Rmax, 1/max(κ⁺))` — i.e., the curvature-based geometric
  limit is always enforced when positive curvature exists.
- `R_factor`: fraction of the effective Rmax to use as annular width (default 2/3)

Returns the width `R = R_factor · Rmax_eff` and the effective `Rmax`.
"""
function annular_width(curve::FourierBoundaryCurve{T};
                       R_factor::Real=2/3, Rmax::Union{Nothing,Real}=nothing,
                       side::AnnularSide=INTERIOR_SIDE) where T
    # Curvature-based geometric limit (may be Inf if no positive curvature)
    kappa_pos_max = side == INTERIOR_SIDE ? maximum(curve.kappa) : maximum(-curve.kappa)
    Rmax_geom = kappa_pos_max > 0 ? one(T) / kappa_pos_max : T(Inf)

    if Rmax === nothing
        if isinf(Rmax_geom)
            error("No positive curvature found — provide Rmax explicitly")
        end
        Rmax_T = Rmax_geom
    else
        # User-supplied Rmax acts as upper bound; geometric limit still enforced
        Rmax_T = min(T(Rmax), Rmax_geom)
    end
    return (R = T(R_factor) * Rmax_T, Rmax = Rmax_T)
end

"""
    AnnularDomain(curve, basis; R_factor=2/3, Rmax=nothing, Ntheta=curve.N,
                  side=INTERIOR_SIDE)

Construct an `AnnularDomain` from a boundary curve and radial basis.

- `R_factor`, `Rmax`: annular width, as in [`annular_width`](@ref)
- `Ntheta`: azimuthal resolution (defaults to the curve's node count)
- `side`: which side of the curve the annulus occupies (default `INTERIOR_SIDE`)
"""
function AnnularDomain(curve::FourierBoundaryCurve{T}, basis::RB;
                       R_factor::Real=2/3, Rmax::Union{Nothing,Real}=nothing,
                       Ntheta::Int=curve.N,
                       side::AnnularSide=INTERIOR_SIDE) where {T, RB<:AbstractRadialBasis{T}}
    w = annular_width(curve; R_factor, Rmax, side)
    return AnnularDomain{T, RB}(curve, w.R, w.Rmax, basis, Ntheta, side)
end

"""
    radial_mapping(R::T, side::AnnularSide, xi::T) where T

Map reference coordinate ξ ∈ [-1,1] to physical radial distance r.

- `INTERIOR_SIDE`: r = R*(ξ-1)/2,  so ξ=-1 → r=-R (interface), ξ=+1 → r=0 (curve)
- `EXTERIOR_SIDE`: r = R*(ξ+1)/2,  so ξ=-1 → r=0 (curve), ξ=+1 → r=R (interface)
"""
function radial_mapping(R::T, side::AnnularSide, xi::T) where T
    if side == INTERIOR_SIDE
        return R * (xi - one(T)) / 2
    else
        return R * (xi + one(T)) / 2
    end
end

"""
    radial_nodes(domain::AnnularDomain{T}) where T

Map the basis reference nodes from [-1, 1] to physical radial positions
according to the domain's side convention.
"""
function radial_nodes(domain::AnnularDomain{T}) where T
    return [radial_mapping(domain.R, domain.side, xi) for xi in domain.basis.nodes]
end
