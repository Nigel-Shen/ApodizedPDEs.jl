# --------------------------------------------------------------------------
# Radial basis abstractions for the annular domain
# --------------------------------------------------------------------------

"""
    AbstractRadialBasis{T}

Abstract type for 1D spectral methods used in the radial direction of the annulus.
Concrete subtypes must provide: nodes, weights, differentiation capabilities,
and boundary interpolation vectors.
"""
abstract type AbstractRadialBasis{T<:AbstractFloat} end

# --------------------------------------------------------------------------
# Legendre bases: one type and one builder, parameterized by the node rule
# --------------------------------------------------------------------------

"""
    LegendreNodeRule

Node rule of a `LegendreRadialBasis`: `GaussNodes()` (M interior Gauss
points) or `LobattoNodes()` (M Gauss-Lobatto points including ξ = ±1). The
rule selects the quadrature, the nodal derivative and the face lift vectors;
everything else is shared.
"""
abstract type LegendreNodeRule end
struct GaussNodes   <: LegendreNodeRule end
struct LobattoNodes <: LegendreNodeRule end

"""
    LegendreRadialBasis{T, Q<:LegendreNodeRule}

Legendre spectral basis on M nodes of rule `Q`. Use the aliases
`LegendreGaussBasis{T}` (`Q = GaussNodes`) and `LegendreGaussLobattoBasis{T}`
(`Q = LobattoNodes`) and their constructors.

Fields: `M`, `rule`, `nodes`, `weights` (quadrature), the normalized Legendre
transforms `forward` (collocation → modes, `Legpoly' * diag(w)`) and `backward`
(modes → collocation, `Legpoly`), the exact modal derivative `DL`, the nodal
derivative `D_nodal` (and its transpose `D_nodal_t` for right-multiplying
`u * D_nodal_t`), and the face lift vectors `lift_left` / `lift_right`
(the Lagrange basis evaluated at ξ = -1 / +1).
"""
struct LegendreRadialBasis{T<:AbstractFloat, Q<:LegendreNodeRule} <: AbstractRadialBasis{T}
    M::Int
    rule::Q
    nodes::Vector{T}
    weights::Vector{T}
    DL::Matrix{T}            # exact modal differentiation matrix (M × M)
    forward::Matrix{T}       # collocation → modes: Legpoly' * diag(w)
    backward::Matrix{T}      # modes → collocation: Legpoly
    D_nodal::Matrix{T}       # nodal differentiation matrix
    D_nodal_t::Matrix{T}     # transposed D_nodal for right-multiply: u * D_nodal_t
    lift_left::Vector{T}     # Lagrange basis values at ξ = -1
    lift_right::Vector{T}    # Lagrange basis values at ξ = +1
end

"""
    LegendreGaussBasis{T}

Legendre-Gauss basis on M interior nodes (`LegendreRadialBasis{T, GaussNodes}`).
`D_nodal = backward * DL * forward` (exact: Gauss quadrature integrates degree
2M-1); the lift vectors come from the barycentric formula.
"""
const LegendreGaussBasis{T<:AbstractFloat} = LegendreRadialBasis{T, GaussNodes}

"""
    LegendreGaussLobattoBasis{T}

Legendre-Gauss-Lobatto basis on M nodes including both endpoints ξ = ±1
(`LegendreRadialBasis{T, LobattoNodes}`).

Since boundary nodes are grid points, boundary interpolation is exact (the lift
vectors are unit vectors). This gives structural energy stability for SBP-SAT
penalty methods without requiring a de-aliasing correction at outflow faces.
Quadrature accuracy is 2M-3 (vs 2M-1 for interior Gauss nodes), so `D_nodal`
is the barycentric collocation matrix rather than `backward * DL * forward`.
"""
const LegendreGaussLobattoBasis{T<:AbstractFloat} = LegendreRadialBasis{T, LobattoNodes}

"""
    LegendreGaussBasis(M; T=Float64, setup_precision=DEFAULT_SETUP_PRECISION)
    LegendreGaussLobattoBasis(M; T=Float64, setup_precision=DEFAULT_SETUP_PRECISION)

Construct a Legendre-Gauss (M interior nodes) or Legendre-Gauss-Lobatto (M ≥ 2
nodes including ξ = ±1) basis. Nodes and weights come from GaussQuadrature.jl
in BigFloat.

All matrices (Legendre polynomial values, transforms, `D_nodal`, lifts) are
assembled in `setup_precision` (default `Double64`) and rounded to `T`, which
removes the O(M²·eps) roundoff of the Float64 product `backward * DL * forward`.
Pass `setup_precision=Float64` to assemble directly in Float64.
"""
LegendreGaussBasis(M::Int; kwargs...) = LegendreRadialBasis(GaussNodes(), M; kwargs...)
LegendreGaussLobattoBasis(M::Int; kwargs...) = LegendreRadialBasis(LobattoNodes(), M; kwargs...)

function LegendreRadialBasis(rule::LegendreNodeRule, M::Int; T::Type{<:AbstractFloat}=Float64,
                             setup_precision::Type{<:AbstractFloat}=DEFAULT_SETUP_PRECISION)
    S = _setup_type(T, setup_precision)
    basis = _legendre_basis(S, M, rule)
    S === T && return basis
    return LegendreRadialBasis((_rounded(T, getfield(basis, f)) for f in fieldnames(typeof(basis)))...)
end

# Node-rule specifics: quadrature, nodal derivative, face lifts
_legendre_quadrature(M, ::GaussNodes) = legendre(BigFloat, M)
function _legendre_quadrature(M, ::LobattoNodes)
    M >= 2 || throw(ArgumentError("Need at least 2 nodes for LGL"))
    return legendre(BigFloat, M, GaussQuadrature.both)
end

_nodal_diff(::GaussNodes, nodes, DL, forward, backward) = backward * DL * forward
_nodal_diff(::LobattoNodes, nodes, DL, forward, backward) = _lagrange_diff_matrix(nodes)

# Gauss: second barycentric formula at ξ = ∓1, with the Gauss barycentric
# weights (-1)^(M-j) √(wⱼ (1 - xⱼ²))
function _face_lift_vectors(::GaussNodes, nodes::Vector{T}, weights::Vector{T}) where T
    M = length(nodes)
    bary = [(-1)^(M-j) * √(weights[j] * (1 - nodes[j]^2)) for j in 1:M]
    denom_l = sum(bary ./ (-T(1.0) .- nodes))
    denom_r = sum(bary ./ ( T(1.0) .- nodes))
    lift_left  = [(bary[j] / (-one(T) - nodes[j])) / denom_l for j in 1:M]
    lift_right = [(bary[j] / ( one(T) - nodes[j])) / denom_r for j in 1:M]
    return lift_left, lift_right
end
# Lobatto: the end nodes are ξ = ∓1, so the lifts are unit vectors
function _face_lift_vectors(::LobattoNodes, nodes::Vector{T}, weights::Vector{T}) where T
    M = length(nodes)
    lift_left  = zeros(T, M); lift_left[1]  = one(T)
    lift_right = zeros(T, M); lift_right[M] = one(T)
    return lift_left, lift_right
end

"""
    _legendre_basis(T, M, rule) -> LegendreRadialBasis{T}

Assemble every basis matrix in scalar type `T` (the single builder for both
node rules).
"""
function _legendre_basis(::Type{T}, M::Int, rule::LegendreNodeRule) where T
    nodes_big, weights_big = _legendre_quadrature(M, rule)
    nodes   = T.(nodes_big)
    weights = T.(weights_big)

    # Normalized Legendre polynomial matrix: Legpoly[i, p+1] = P_p(x_i) * √((2p+1)/2)
    Legpoly = Matrix{T}(undef, M, M)
    for p in 0:(M-1)
        Legpoly[:, p+1] = Pl.(nodes, p) .* sqrt(T(2p + 1) / 2)
    end
    forward  = Legpoly' * Diagonal(weights)   # collocation → modes
    backward = copy(Legpoly)                  # modes → collocation

    # Exact modal differentiation: DL[p+1, q+1] = √((2p+1)(2q+1)) for q > p, q - p odd
    DL = zeros(T, M, M)
    for j in 1:M, i in 1:M
        p, q = i - 1, j - 1
        if q > p && isodd(q - p)
            DL[i, j] = sqrt(T((2p + 1) * (2q + 1)))
        end
    end

    D_nodal = _nodal_diff(rule, nodes, DL, forward, backward)
    lift_left, lift_right = _face_lift_vectors(rule, nodes, weights)
    return LegendreRadialBasis{T, typeof(rule)}(M, rule, nodes, weights, DL, forward, backward,
                                               D_nodal, collect(D_nodal'), lift_left, lift_right)
end

"""
    nodal_derivative(basis::LegendreRadialBasis)

Nodal differentiation matrix D (`D * u` is the derivative at the collocation
points): `backward * DL * forward` for Gauss nodes, the barycentric collocation
matrix (exact for degree ≤ M-1) for Lobatto nodes.
"""
nodal_derivative(basis::LegendreRadialBasis) = basis.D_nodal

# --------------------------------------------------------------------------
# Shared utilities
# --------------------------------------------------------------------------

"""
    _lagrange_diff_matrix(nodes::Vector{T}) where T

Compute the Lagrange collocation differentiation matrix for arbitrary nodes.
Uses the barycentric weight formula: D[i,j] = (λ_j / λ_i) / (x_i - x_j) for i ≠ j,
with diagonal entries set to enforce row-sum-to-zero.

Exact for all polynomials of degree ≤ M-1.
"""
function _lagrange_diff_matrix(nodes::Vector{T}) where T
    M = length(nodes)

    # Barycentric weights λ_j = 1 / ∏_{k≠j} (x_j - x_k)
    lambda = Vector{T}(undef, M)
    for j in 1:M
        w = one(T)
        for k in 1:M
            k == j && continue
            w *= (nodes[j] - nodes[k])
        end
        lambda[j] = one(T) / w
    end

    D = zeros(T, M, M)
    for i in 1:M
        for j in 1:M
            if i != j
                D[i, j] = (lambda[j] / lambda[i]) / (nodes[i] - nodes[j])
            end
        end
        D[i, i] = -sum(D[i, k] for k in 1:M if k != i)
    end
    return D
end
