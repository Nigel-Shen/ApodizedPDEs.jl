# --------------------------------------------------------------------------
# AnnularGrid: fully realized annular grid with domain + metric
# --------------------------------------------------------------------------

"""
    AnnularGrid{T<:AbstractFloat, RB<:AbstractRadialBasis{T}}

A fully realized annular grid containing the domain specification, precomputed
metric, and resampled curve geometry. This is the struct that PDE solvers
operate on.

The tensor-product grid has layout Nθ × M (azimuthal × radial).
"""
struct AnnularGrid{T<:AbstractFloat, RB<:AbstractRadialBasis{T}}
    domain::AnnularDomain{T, RB}
    metric::AnnularMetric{T}

    # Reference coordinates
    eta::Vector{T}          # azimuthal nodes, length Nθ, equispaced in [0, 2π)
    r_nodes::Vector{T}      # physical radial positions, length M

    # Curve geometry resampled at Nθ azimuthal nodes
    x_curve::Vector{T}
    y_curve::Vector{T}
    nx_curve::Vector{T}
    ny_curve::Vector{T}
    phi_curve::Vector{T}

    # Combined metric + quadrature weights W = J · w_ξ · 2π/Nθ (Nθ × M)
    quad_weights::Matrix{T}

    # SAT lift operators: face column of the inverse mass, s·ℓⱼ / (J[i,j]·wⱼ)
    # with face sign s = ±1 at ξ = ±1 and ℓ the face lift vector (Nθ × M).
    # A face flux f (length Nθ) lifts to the volume as f .* lift_*.
    lift_boundary::Matrix{T}
    lift_interface::Matrix{T}
end

"""
    AnnularGrid(domain::AnnularDomain{T, RB};
                setup_precision=DEFAULT_SETUP_PRECISION) where {T, RB<:LegendreRadialBasis{T}}

Construct a fully realized annular grid by computing the metric, quadrature
weights, and resampling the curve geometry to the azimuthal resolution.

Geometry is assembled in `setup_precision` (default `Double64`) and rounded
to `T`; see `compute_metric`.
"""
function AnnularGrid(domain::AnnularDomain{T, RB};
                     setup_precision::Type{<:AbstractFloat}=DEFAULT_SETUP_PRECISION) where {T, RB<:LegendreRadialBasis{T}}
    Ntheta = domain.Ntheta
    eta = T.(range(T(0), T(2π); length=Ntheta+1)[1:Ntheta])   # azimuthal nodes

    g = _annular_setup(domain, _setup_type(T, setup_precision))
    metric = _round_fields(AnnularMetric, T, g.metric)
    return AnnularGrid{T, RB}(
        domain, metric,
        eta, T.(g.r),
        T.(g.x), T.(g.y), T.(g.nx), T.(g.ny), T.(g.phi),
        T.(g.W),
        _face_inverse_mass(domain, metric, BoundaryFace()),
        _face_inverse_mass(domain, metric, InterfaceFace()))
end

# s·ℓⱼ / (J[i,j]·wⱼ): columns where the lift vanishes (all but one for LGL) are zero
function _face_inverse_mass(domain::AnnularDomain{T}, metric::AnnularMetric{T},
                            face::AnnularFace) where T
    basis = domain.basis
    lift  = _face_lift(basis, domain.side, face)
    s     = _face_sign(T, domain.side, face)
    return @. s * lift' / (metric.J * basis.weights')
end
