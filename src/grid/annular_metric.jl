# --------------------------------------------------------------------------
# AnnularMetric: precomputed coordinate transformation metric (curl formulation)
# --------------------------------------------------------------------------

"""
    AnnularMetric{T<:AbstractFloat}

Precomputed contravariant metric from the curl formulation on the annular
tensor-product grid (Nθ × M).

The metric is computed using the same discrete operators (FFT for η, Legendre
for ξ) that the PDE solver uses, ensuring self-consistency and preventing
artificial energy growth.

The coordinate transformation is `(ξ, η) → (x, y)` where:
- ξ ∈ [-1, 1]: radial (Legendre) coordinate
- η ∈ [0, 2π): azimuthal (Fourier) coordinate

Contravariant metric vectors relate reference gradients to physical gradients.
"""
struct AnnularMetric{T<:AbstractFloat}
    # Physical positions on the Nθ × M tensor-product grid
    X::Matrix{T}
    Y::Matrix{T}

    # Contravariant metric vectors (Nθ × M)
    Jxi_x::Matrix{T}     # = ∂Y/∂η
    Jxi_y::Matrix{T}     # = -∂X/∂η
    Jeta_x::Matrix{T}    # = -∂Y/∂ξ
    Jeta_y::Matrix{T}    # = ∂X/∂ξ

    # Jacobian determinant (Nθ × M)
    J::Matrix{T}

    # Boundary-interpolated metric at the curve face (length Nθ)
    Jxi_x_boundary::Vector{T}
    Jxi_y_boundary::Vector{T}
    J_boundary::Vector{T}

    # Boundary-interpolated metric at the interface face (length Nθ)
    Jxi_x_interface::Vector{T}
    Jxi_y_interface::Vector{T}
    J_interface::Vector{T}
end


"""
    compute_metric(domain::AnnularDomain{T, RB};
                   setup_precision=DEFAULT_SETUP_PRECISION) where {T, RB<:LegendreGaussBasis{T}}

Compute the annular metric for a Legendre-Gauss (or Gauss-Lobatto) radial basis.

Steps:
1. Build the Nθ × M tensor-product grid in physical (x, y) coordinates.
2. Compute ∂(x,y)/∂η via FFT and ∂(x,y)/∂ξ via Legendre modal differentiation.
3. Assemble contravariant metric vectors and Jacobian.
4. Interpolate metric to boundary and interface faces.

All steps run in `setup_precision` (default `Double64`) from the curve's stored
Fourier coefficients, using the same discrete operators as the runtime solver,
and the result is rounded to `T`. `setup_precision=Float64` runs the same
assembly in Float64 (with FFTW transforms).
"""
function compute_metric(domain::AnnularDomain{T, RB};
                        setup_precision::Type{<:AbstractFloat}=DEFAULT_SETUP_PRECISION) where {T, RB<:LegendreRadialBasis{T}}
    S = _setup_type(T, setup_precision)
    return _round_fields(AnnularMetric, T, _annular_setup(domain, S).metric)
end

# --------------------------------------------------------------------------
# Face selection: the single place that maps (side, face) → ξ = ±1
# --------------------------------------------------------------------------
# An annulus has two radial faces: the *boundary* face on the curve and the
# *interface* face away from it.
#   INTERIOR_SIDE: boundary at ξ = +1 (lift_right), interface at ξ = -1 (lift_left)
#   EXTERIOR_SIDE: boundary at ξ = -1 (lift_left),  interface at ξ = +1 (lift_right)
struct BoundaryFace end
struct InterfaceFace end
const AnnularFace = Union{BoundaryFace, InterfaceFace}

_at_plus_one(side::AnnularSide, ::BoundaryFace)  = side == INTERIOR_SIDE
_at_plus_one(side::AnnularSide, ::InterfaceFace) = side == EXTERIOR_SIDE

# Lift vector (Lagrange basis evaluated at the face) and outward face sign
_face_lift(basis, side::AnnularSide, face::AnnularFace) =
    _at_plus_one(side, face) ? basis.lift_right : basis.lift_left
_face_sign(::Type{T}, side::AnnularSide, face::AnnularFace) where T =
    _at_plus_one(side, face) ? one(T) : -one(T)

_face_lifts(basis, side::AnnularSide) =
    (_face_lift(basis, side, BoundaryFace()), _face_lift(basis, side, InterfaceFace()))

_setup_basis(::Type{S}, b::LegendreRadialBasis) where S = _legendre_basis(S, b.M, b.rule)
# Setup precision equals the basis precision: reuse the basis as is
_setup_basis(::Type{S}, b::LegendreRadialBasis{S}) where S = b

"""
    _annular_setup(domain, S)

Assemble all annular geometry in scalar type `S`: resampled curve data, radial
positions, metric, and quadrature weights `W = J · w_ξ · 2π/Nθ`. This is the
single geometry path for every setup precision. It uses the runtime
discretization (spectral η-derivative of each radial column, nodal
ξ-derivative), exploiting `X = x + r·n` so only four length-Nθ transforms are
needed instead of one per radial column.
"""
function _annular_setup(domain::AnnularDomain, ::Type{S}) where S
    curve, n = domain.curve, domain.Ntheta
    @assert iseven(n) "Ntheta must be even"
    basis = _setup_basis(S, domain.basis)

    # Curve geometry at Nθ nodes: Fourier resampling of the stored coefficients
    ik = im .* S.(fourier_wavenumbers(n))
    xhat = resample_fourier(Complex{S}.(curve.xhat), curve.N, n)
    yhat = resample_fourier(Complex{S}.(curve.yhat), curve.N, n)
    x  = real.(_setup_dft(xhat; inverse=true))
    y  = real.(_setup_dft(yhat; inverse=true))
    xs = real.(_setup_dft(ik .* xhat; inverse=true))
    ys = real.(_setup_dft(ik .* yhat; inverse=true))
    phi = @. sqrt(xs^2 + ys^2)
    nx = ys ./ phi
    ny = -(xs ./ phi)

    r = [radial_mapping(S(domain.R), domain.side, xi) for xi in basis.nodes]
    X = x .+ r' .* nx
    Y = y .+ r' .* ny

    # ∂/∂η of each column of X + iY, by linearity: ∂η(x+iy) + r·∂η(nx+iny)
    deta(z) = _setup_dft(ik .* _setup_dft(z); inverse=true)
    dz_curve = deta(complex.(x, y))
    dz_normal = deta(complex.(nx, ny))
    Xeta = real.(dz_curve) .+ real.(dz_normal) .* r'
    Yeta = imag.(dz_curve) .+ imag.(dz_normal) .* r'

    D_nodal = nodal_derivative(basis)
    Xxi = X * D_nodal'
    Yxi = Y * D_nodal'

    Jxi_x, Jxi_y, Jeta_x, Jeta_y = Yeta, -Xeta, -Yxi, Xxi
    J = Jeta_y .* Jxi_x .- Jxi_y .* Jeta_x

    lift_bdy, lift_ifc = _face_lifts(basis, domain.side)
    metric = AnnularMetric{S}(
        X, Y, Jxi_x, Jxi_y, Jeta_x, Jeta_y, J,
        Jxi_x * lift_bdy, Jxi_y * lift_bdy, J * lift_bdy,
        Jxi_x * lift_ifc, Jxi_y * lift_ifc, J * lift_ifc)
    W = J .* basis.weights' .* (2 * S(π) / n)
    return (; metric, r, x, y, nx, ny, phi, W)
end
