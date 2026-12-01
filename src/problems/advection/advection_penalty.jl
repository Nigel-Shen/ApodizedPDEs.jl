# --------------------------------------------------------------------------
# Advection-specific SAT penalties
# --------------------------------------------------------------------------

# Upwind SAT for the skew-symmetric advection operator on one face, added to
# `result`. With contravariant velocity Vξ, flux Fξ = Vξ·u and outward sign s,
# the face penalty is
#     inflow  (s·Vξ ≤ 0):  ½ (u·Vξ + Fξ - 2·u_bc·Vξ)
#     outflow (s·Vξ > 0):  ½ (Fξ - Vξ·u)
# lifted to the volume. `fu`, `fF`, `fV` are length-Nθ scratch vectors.
function _advection_face_penalty!(result::AbstractMatrix{T}, grid::AnnularGrid{T},
                                  u::AbstractMatrix{T}, Fξ::AbstractMatrix{T},
                                  Vξ::AbstractMatrix{T}, u_bc::AbstractVector{T},
                                  face::AnnularFace, fu, fF, fV) where T
    s = face_data(grid, face).sign
    extract_face!(fu, grid, u, face)
    extract_face!(fF, grid, Fξ, face)
    extract_face!(fV, grid, Vξ, face)
    half = T(0.5)
    @. fV = half * ifelse(s * fV <= zero(T),
                          fu * fV + fF - 2 * u_bc * fV,
                          fF - fV * fu)
    apply_face_penalty!(result, grid, fV, face)
    return result
end

"""
    apply_advection_penalty_inplace!(result, grid, u, Vξ, u_bc_bdy, u_bc_ifc,
                                     scratch_vecs, scratch_mat) → result

Zero-allocation upwind SAT penalty for `a·∇u` on both faces of `grid`, **added**
to `result`. `Vξ = Jξ_x·aₓ + Jξ_y·a_y` is the contravariant velocity (Nθ × M),
`u_bc_bdy` / `u_bc_ifc` the inflow data on the boundary / interface face,
`scratch_vecs` six length-Nθ vectors and `scratch_mat` an Nθ × M matrix.
"""
function apply_advection_penalty_inplace!(result::AbstractMatrix{T}, grid::AnnularGrid{T},
                                           u::AbstractMatrix{T}, Vξ::AbstractMatrix{T},
                                           u_bc_bdy::AbstractVector{T}, u_bc_ifc::AbstractVector{T},
                                           scratch_vecs::NTuple{6, <:AbstractVector{T}},
                                           scratch_mat::AbstractMatrix{T}) where T
    Fξ = scratch_mat
    @. Fξ = Vξ * u
    sv = scratch_vecs
    _advection_face_penalty!(result, grid, u, Fξ, Vξ, u_bc_bdy, BoundaryFace(),  sv[1], sv[3], sv[5])
    _advection_face_penalty!(result, grid, u, Fξ, Vξ, u_bc_ifc, InterfaceFace(), sv[2], sv[4], sv[6])
    return result
end

"""
    apply_advection_penalty!(result, grid, ax, ay, u; u_bc_bdy=0, u_bc_ifc=0) → result
    apply_advection_penalty(grid, ax, ay, u; kwargs...) → Matrix{T}

Upwind SAT penalty for `a·∇u` with velocity `(ax, ay)` (Nθ × M matrices or
scalars), **added** to `result` (the allocating form starts from zero).
Allocating convenience wrappers around `apply_advection_penalty_inplace!`.
"""
function apply_advection_penalty!(result::AbstractMatrix{T}, grid::AnnularGrid{T},
                                  ax::Union{Real, AbstractMatrix{T}}, ay::Union{Real, AbstractMatrix{T}},
                                  u::AbstractMatrix{T};
                                  u_bc_bdy::AbstractVector{T}=zeros(T, grid.domain.Ntheta),
                                  u_bc_ifc::AbstractVector{T}=zeros(T, grid.domain.Ntheta)) where T
    m = grid.metric
    Vξ = @. m.Jxi_x * ax + m.Jxi_y * ay
    sv = ntuple(_ -> Vector{T}(undef, grid.domain.Ntheta), 6)
    return apply_advection_penalty_inplace!(result, grid, u, Vξ, u_bc_bdy, u_bc_ifc, sv, similar(u))
end

apply_advection_penalty(grid::AnnularGrid{T}, ax, ay, u::AbstractMatrix{T}; kwargs...) where T =
    apply_advection_penalty!(zeros(T, size(u)), grid, ax, ay, u; kwargs...)
