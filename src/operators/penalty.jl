# --------------------------------------------------------------------------
# Penalty operators for boundary condition enforcement
# --------------------------------------------------------------------------

@enum BoundaryConditionType::UInt8 begin
    DIRICHLET_BC = 0
    NEUMANN_BC   = 1
    ZERO_BC      = 2
end

# ======================================================================
#  Face extraction and penalty lifting
#
#  Every operator takes the face as `BoundaryFace()` (on the curve) or
#  `InterfaceFace()` (away from it). `face_data` gathers everything a SAT
#  kernel needs on that face; it is built from `_face_lift` / `_face_sign`
#  (annular_metric.jl), the only places that map a face to ξ = ±1.
# ======================================================================

"""
    AnnularFaceData{T}

Geometry of one radial face of an `AnnularGrid`, as used by the SAT kernels.
Built by `face_data(grid, face)`; it only references arrays stored in the grid
(no copies, no allocation).

- `lift`: face lift vector ℓ (the radial Lagrange basis evaluated at the face), length M
- `cols`: the columns `j` where `ℓⱼ ≠ 0`, as a range from the first to the last
  (one column for LGL, all `M` for Gauss); the face kernels touch only these
- `sign`: outward face sign `s = ±1` (`ξ = ±1`)
- `inv_mass`: face column of the inverse mass `s·ℓⱼ / (J[i,j]·wⱼ)`, Nθ × M
- `Jxi_x`, `Jxi_y`: contravariant ξ-row of the metric on the face, length Nθ
"""
struct AnnularFaceData{T<:AbstractFloat, V<:AbstractVector{T}, Mat<:AbstractMatrix{T}}
    lift::V
    cols::UnitRange{Int}
    sign::T
    inv_mass::Mat
    Jxi_x::V
    Jxi_y::V
end

"""
    face_data(grid, face) → AnnularFaceData

Lift vector, outward sign, inverse-mass column and metric row of `face`
(`BoundaryFace()` or `InterfaceFace()`) of `grid`.
"""
@inline function face_data(grid::AnnularGrid{T}, face::BoundaryFace) where T
    d, m = grid.domain, grid.metric
    lift = _face_lift(d.basis, d.side, face)
    return AnnularFaceData(lift, _lift_support(lift), _face_sign(T, d.side, face),
                           grid.lift_boundary, m.Jxi_x_boundary, m.Jxi_y_boundary)
end
@inline function face_data(grid::AnnularGrid{T}, face::InterfaceFace) where T
    d, m = grid.domain, grid.metric
    lift = _face_lift(d.basis, d.side, face)
    return AnnularFaceData(lift, _lift_support(lift), _face_sign(T, d.side, face),
                           grid.lift_interface, m.Jxi_x_interface, m.Jxi_y_interface)
end

# First to last column with a nonzero lift entry (a scan of M host values)
@inline function _lift_support(lift::AbstractVector)
    j1 = something(findfirst(!iszero, lift), 1)
    j2 = something(findlast(!iszero, lift), 0)
    return j1:j2
end

"""
    extract_face!(out, grid, u, face) → out
    extract_face(grid, u, face) → Vector{T}

Value of `u` (Nθ × M) on `face` (`BoundaryFace()` or `InterfaceFace()`),
obtained by applying the face lift vector along the radial direction.
Returns a vector of length Nθ.
"""
function extract_face!(out::AbstractVector{T}, grid::AnnularGrid{T},
                       u::AbstractMatrix{T}, face::AnnularFace) where T
    mul!(out, u, face_data(grid, face).lift)
    return out
end

extract_face(grid::AnnularGrid{T}, u::AbstractMatrix{T}, face::AnnularFace) where T =
    extract_face!(Vector{T}(undef, size(u, 1)), grid, u, face)

"""
    apply_face_penalty!(pen_vol, grid, flux, face) → pen_vol
    apply_face_penalty(grid, flux, face) → Matrix{T}

Lift a face penalty flux (length Nθ) to the volume (Nθ × M) and **add** it to
`pen_vol`: `pen_vol[i, j] += flux[i] · s·ℓⱼ / (J[i,j]·wⱼ)`, with face sign
`s = ±1` at `ξ = ±1`. The lift matrix is precomputed in the `AnnularGrid`;
only the columns `face_data(grid, face).cols` where the lift vector is nonzero
(one for LGL) are updated. The allocating form starts from zero.
"""
function apply_face_penalty!(pen_vol::AbstractMatrix{T}, grid::AnnularGrid{T},
                             flux::AbstractVector{T}, face::AnnularFace) where T
    fd = face_data(grid, face)
    cols = fd.cols
    @views pen_vol[:, cols] .+= flux .* fd.inv_mass[:, cols]
    return pen_vol
end

apply_face_penalty(grid::AnnularGrid{T}, flux::AbstractVector{T}, face::AnnularFace) where T =
    apply_face_penalty!(zeros(T, size(grid.lift_boundary)), grid, flux, face)

# ----------------------------------------------------------------------
#  Named shorthands (boundary = curve face, interface = far face)
# ----------------------------------------------------------------------

"""
    extract_boundary(grid, u)   /   extract_boundary!(out, grid, u)

Value of `u` on the boundary (curve) face: ξ = +1 for `INTERIOR_SIDE`,
ξ = -1 for `EXTERIOR_SIDE`. See `extract_face`.
"""
extract_boundary(grid::AnnularGrid{T}, u::AbstractMatrix{T}) where T =
    extract_face(grid, u, BoundaryFace())
extract_boundary!(out::AbstractVector{T}, grid::AnnularGrid{T}, u::AbstractMatrix{T}) where T =
    extract_face!(out, grid, u, BoundaryFace())

"""
    extract_interface(grid, u)   /   extract_interface!(out, grid, u)

Value of `u` on the interface face (away from the curve): ξ = -1 for
`INTERIOR_SIDE`, ξ = +1 for `EXTERIOR_SIDE`. See `extract_face`.
"""
extract_interface(grid::AnnularGrid{T}, u::AbstractMatrix{T}) where T =
    extract_face(grid, u, InterfaceFace())
extract_interface!(out::AbstractVector{T}, grid::AnnularGrid{T}, u::AbstractMatrix{T}) where T =
    extract_face!(out, grid, u, InterfaceFace())

"""
    apply_penalty_boundary(grid, flux)   /   apply_penalty_boundary!(pen_vol, grid, flux)

Lift a boundary-face penalty flux to the volume (the `!` form adds into
`pen_vol`). Includes the face sign and `1/(J · w)`; the total penalty from
both faces is

    apply_penalty_boundary(grid, pen_bdy) + apply_penalty_interface(grid, pen_ifc)

See `apply_face_penalty`.
"""
apply_penalty_boundary(grid::AnnularGrid{T}, flux::AbstractVector{T}) where T =
    apply_face_penalty(grid, flux, BoundaryFace())
apply_penalty_boundary!(pen_vol::AbstractMatrix{T}, grid::AnnularGrid{T},
                        flux::AbstractVector{T}) where T =
    apply_face_penalty!(pen_vol, grid, flux, BoundaryFace())

"""
    apply_penalty_interface(grid, flux)   /   apply_penalty_interface!(pen_vol, grid, flux)

Interface-face counterpart of `apply_penalty_boundary`.
"""
apply_penalty_interface(grid::AnnularGrid{T}, flux::AbstractVector{T}) where T =
    apply_face_penalty(grid, flux, InterfaceFace())
apply_penalty_interface!(pen_vol::AbstractMatrix{T}, grid::AnnularGrid{T},
                         flux::AbstractVector{T}) where T =
    apply_face_penalty!(pen_vol, grid, flux, InterfaceFace())
