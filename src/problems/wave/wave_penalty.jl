# --------------------------------------------------------------------------
# Wave-equation-specific SAT penalties
# --------------------------------------------------------------------------

abstract type AbstractWaveFaceBC{T<:AbstractFloat} end

struct MMSWaveFaceBC{T<:AbstractFloat} <: AbstractWaveFaceBC{T}
    bc_type::BoundaryConditionType
    c::Vector{T}
    phi_ex::Vector{T}
    Vx_ex::Vector{T}
    Vy_ex::Vector{T}
end

MMSWaveFaceBC(bc_type::BoundaryConditionType, c::AbstractVector{T},
              phi_ex::AbstractVector{T}, Vx_ex::AbstractVector{T}, Vy_ex::AbstractVector{T}) where T =
    MMSWaveFaceBC{T}(bc_type, collect(c), collect(phi_ex), collect(Vx_ex), collect(Vy_ex))

struct WaveFaceBC{T<:AbstractFloat} <: AbstractWaveFaceBC{T}
    bc_type::BoundaryConditionType
    c::Vector{T}
end

WaveFaceBC(bc_type::BoundaryConditionType, c::AbstractVector{T}) where T =
    WaveFaceBC{T}(bc_type, collect(c))

struct WavePenaltyInput{T<:AbstractFloat, A<:AbstractMatrix{T},
                        BB<:AbstractWaveFaceBC{T}, BI<:AbstractWaveFaceBC{T}}
    phi::A
    Vx::A
    Vy::A
    boundary::BB
    interface::BI
    skip_boundary::Bool
end

struct WaveInterfaceInput{T<:AbstractFloat, A<:AbstractMatrix{T}}
    phi_ex::A
    Vx_ex::A
    Vy_ex::A
    phi_in::A
    Vx_in::A
    Vy_in::A
    c_ex::Vector{T}
    c_in::Vector{T}
end

function WavePenaltyInput(grid::AnnularGrid{T},
                          phi::AbstractMatrix{T}, Vx::AbstractMatrix{T}, Vy::AbstractMatrix{T};
                          bc_type_bdy::BoundaryConditionType=DIRICHLET_BC,
                          bc_type_ifc::BoundaryConditionType=ZERO_BC,
                          c_bdy::Union{Nothing, AbstractVector{T}}=nothing,
                          c_ifc::Union{Nothing, AbstractVector{T}}=nothing,
                          phi_bc_bdy::Union{Nothing, AbstractVector{T}}=nothing,
                          Vx_bc_bdy::Union{Nothing, AbstractVector{T}}=nothing,
                          Vy_bc_bdy::Union{Nothing, AbstractVector{T}}=nothing,
                          skip_boundary::Bool=false) where T
    cb = isnothing(c_bdy) ? ones(T, grid.domain.Ntheta) : collect(c_bdy)
    ci = isnothing(c_ifc) ? ones(T, grid.domain.Ntheta) : collect(c_ifc)
    bdy = isnothing(phi_bc_bdy) ?
        WaveFaceBC(bc_type_bdy, cb) :
        MMSWaveFaceBC(bc_type_bdy, cb, phi_bc_bdy, Vx_bc_bdy, Vy_bc_bdy)
    ifc = WaveFaceBC(bc_type_ifc, ci)
    return WavePenaltyInput(phi, Vx, Vy, bdy, ifc, skip_boundary)
end

# ==========================================================================
# Zero-allocation SAT kernels
#
# Face speeds `c` are a scalar (uniform) or a length-Nθ vector. Boundary data
# `bcdata` is `nothing` (homogeneous data of type `bc_type`) or a tuple
# `(ϕ_ex, Vₓ_ex, V_y_ex)` of length-Nθ vectors (manufactured data).
# `pen_vecs` holds at least four length-Nθ scratch vectors per grid (six for
# the interface kernel).
#
# The kernels are written as broadcasts over the face nodes, so they run on any
# array type. Per-node formulas are scalar functions; a kernel applies them in
# passes, each overwriting only face values that later passes no longer read.
# ==========================================================================

# Value at linear index i of a scalar (uniform) or an array
@inline _at(c::Number, ::Int) = c
@inline _at(c::AbstractArray, i::Int) = @inbounds c[i]

# Incoming characteristic W⁻ on a face, given the outgoing one W⁺ = ϕ + c·Vₙ.
# Homogeneous data: ZERO_BC → 0, DIRICHLET_BC (ϕ = 0) → -W⁺, NEUMANN_BC (Vₙ = 0) → W⁺.
@inline function _incoming_characteristic(bc_type::BoundaryConditionType,
                                          ::Nothing, ::Nothing, ::Nothing,
                                          W_plus::T, nx, ny, c) where T
    bc_type == ZERO_BC      && return zero(T)
    bc_type == DIRICHLET_BC && return -W_plus
    return W_plus
end
# Manufactured data at the node: W⁻ = ϕ_ex - c·(V_ex · n̂)
@inline _incoming_characteristic(::BoundaryConditionType, phi_ex::Real, Vx_ex::Real, Vy_ex::Real,
                                 W_plus, nx, ny, c) =
    phi_ex - c * (Vx_ex * nx + Vy_ex * ny)

# Boundary data as three broadcast arguments (`nothing` broadcasts as a scalar)
@inline _bc_parts(::Nothing) = (nothing, nothing, nothing)
@inline _bc_parts(d::NTuple{3, AbstractVector}) = d

# Face values of ϕ, Vₓ, V_y and Vξ = Jξ_x Vₓ + Jξ_y V_y into f[1:4]. ϕ, Vₓ, V_y
# are matrix-vector products with the lift vector over its support `fd.cols`;
# Vξ is formed in the volume first (as in the divergence), one column at a time.
function _wave_face_values!(f, grid::AnnularGrid{T}, phi, Vx, Vy, fd::AnnularFaceData) where T
    m = grid.metric
    cols, lift = fd.cols, fd.lift
    fphi, fVx, fVy, fVξ = f[1], f[2], f[3], f[4]
    l = view(lift, cols)
    mul!(fphi, view(phi, :, cols), l)
    mul!(fVx,  view(Vx,  :, cols), l)
    mul!(fVy,  view(Vy,  :, cols), l)
    fill!(fVξ, zero(T))
    for j in cols
        lj = lift[j]
        @views @. fVξ += lj * (m.Jxi_x[:, j] * Vx[:, j] + m.Jxi_y[:, j] * Vy[:, j])
    end
    return nothing
end

# --------------------------------------------------------------------------
# Characteristic decomposition at one face node (shared by the boundary and
# interface SATs). With outward unit normal n̂ = s·(Jξ_x, Jξ_y)/|Jξ|, the
# outgoing characteristic is W⁺ = ϕ + c·Vₙ. A SAT supplies target values
# (ϕ*, Vₙ*), keeps the tangential velocity Vₜ, and penalizes the differences.
# --------------------------------------------------------------------------

# Outward unit normal from the face metric row and face sign
@inline function _face_normal(jx, jy, s)
    nlen = sqrt(jx^2 + jy^2)
    return s * jx / nlen, s * jy / nlen
end

# Normal and tangential velocity in the frame (n̂, t̂ = (-n_y, n_x))
@inline _normal_tangential(vx, vy, nx, ny) = (vx * nx + vy * ny, -vx * ny + vy * nx)

# Penalties (V, ∂ϕ/∂x, ∂ϕ/∂y) at one node for target (ϕ*, Vₙ*): the velocity
# V* = Vₙ* n̂ + Vₜ t̂ enters through its contravariant ξ-component.
@inline function _wave_sat_point(phi_f, vξ, Vt, phi_bc, Vn_bc, nx, ny, jx, jy)
    Vx_bc = Vn_bc * nx - Vt * ny
    Vy_bc = Vn_bc * ny + Vt * nx
    phi_pen = phi_bc - phi_f
    return (Vx_bc * jx + Vy_bc * jy) - vξ, phi_pen * jx, phi_pen * jy
end

# Divergence penalty at one node for given targets (ϕ*, Vₙ*)
@inline function _sat_div_pen(phi_f, vx, vy, vξ, phi_bc, Vn_bc, jx, jy, s)
    nx, ny = _face_normal(jx, jy, s)
    Vt = _normal_tangential(vx, vy, nx, ny)[2]
    return _wave_sat_point(phi_f, vξ, Vt, phi_bc, Vn_bc, nx, ny, jx, jy)[1]
end

# Boundary SAT targets (ϕ*, Vₙ*) at one node: keep W⁺, take W⁻ from the data
@inline function _face_sat_targets(phi_f, vx, vy, jx, jy, s, c, bc_type, d1, d2, d3)
    nx, ny = _face_normal(jx, jy, s)
    Vn = _normal_tangential(vx, vy, nx, ny)[1]
    Wp = phi_f + c * Vn
    Wm = _incoming_characteristic(bc_type, d1, d2, d3, Wp, nx, ny, c)
    half = oftype(phi_f, 0.5)
    return half * (Wp + Wm), half * (Wp - Wm) / c
end

@inline function _face_div_pen(phi_f, vx, vy, vξ, jx, jy, s, c, bc_type, d1, d2, d3)
    phi_bc, Vn_bc = _face_sat_targets(phi_f, vx, vy, jx, jy, s, c, bc_type, d1, d2, d3)
    return _sat_div_pen(phi_f, vx, vy, vξ, phi_bc, Vn_bc, jx, jy, s)
end

# ϕ* - ϕ at one node; the gradient penalties are this times Jξ_x and Jξ_y
@inline _face_phi_pen(phi_f, vx, vy, jx, jy, s, c, bc_type, d1, d2, d3) =
    _face_sat_targets(phi_f, vx, vy, jx, jy, s, c, bc_type, d1, d2, d3)[1] - phi_f

# Interface Riemann solution at one node from the outgoing characteristics of
# both sides: the common ϕ* and the exterior side's Vₙ* (the interior gets -Vₙ*)
@inline function _ifc_riemann(phi_e, vx_e, vy_e, jx_e, jy_e, s_e, ce,
                              phi_i, vx_i, vy_i, jx_i, jy_i, s_i, ci)
    nx_e, ny_e = _face_normal(jx_e, jy_e, s_e)
    nx_i, ny_i = _face_normal(jx_i, jy_i, s_i)
    Wp_e = phi_e + ce * _normal_tangential(vx_e, vy_e, nx_e, ny_e)[1]
    Wp_i = phi_i + ci * _normal_tangential(vx_i, vy_i, nx_i, ny_i)[1]
    return (ci * Wp_e + ce * Wp_i) / (ce + ci), (Wp_e - Wp_i) / (ce + ci)
end
@inline _ifc_phi_bc(args...) = _ifc_riemann(args...)[1]
@inline _ifc_Vn_bc(args...)  = _ifc_riemann(args...)[2]

# Lift the three face penalties into the volume penalties
function _lift_wave_penalties!(div_pen, gradx_pen, grady_pen, grid,
                               p_div, p_gx, p_gy, face::AnnularFace)
    apply_face_penalty!(div_pen,   grid, p_div, face)
    apply_face_penalty!(gradx_pen, grid, p_gx,  face)
    apply_face_penalty!(grady_pen, grid, p_gy,  face)
    return nothing
end

# Characteristic SAT on one face: replace the incoming characteristic by the
# boundary data, keep the outgoing one and the tangential velocity, and add the
# lifted differences to the divergence / gradient penalties.
function _wave_face_penalty!(div_pen::AbstractMatrix{T}, gradx_pen::AbstractMatrix{T},
                             grady_pen::AbstractMatrix{T}, grid::AnnularGrid{T},
                             phi::AbstractMatrix{T}, Vx::AbstractMatrix{T}, Vy::AbstractMatrix{T},
                             face::AnnularFace, bc_type::BoundaryConditionType,
                             c_face, bcdata, pen_vecs) where T
    fd = face_data(grid, face)
    _wave_face_values!(pen_vecs, grid, phi, Vx, Vy, fd)
    fphi, fVx, fVy, fVξ = pen_vecs[1], pen_vecs[2], pen_vecs[3], pen_vecs[4]
    jx, jy, s = fd.Jxi_x, fd.Jxi_y, fd.sign
    d1, d2, d3 = _bc_parts(bcdata)
    @. fVξ  = _face_div_pen(fphi, fVx, fVy, fVξ, jx, jy, s, c_face, bc_type, d1, d2, d3)
    @. fphi = _face_phi_pen(fphi, fVx, fVy, jx, jy, s, c_face, bc_type, d1, d2, d3)
    @. fVx  = fphi * jx
    @. fVy  = fphi * jy
    _lift_wave_penalties!(div_pen, gradx_pen, grady_pen, grid, fVξ, fVx, fVy, face)
    return nothing
end

# Characteristic interface SAT between the boundary faces of an exterior
# (`grid_ex`) and an interior (`grid_in`) annulus on the same curve: both sides
# get the common ϕ* and opposite Vₙ* of the impedance-weighted Riemann solution
# of their outgoing characteristics. Penalties are added to the six output
# matrices; `pv_ex`, `pv_in` are sets of six scratch vectors.
function _wave_interface_kernel!(div_pen_ex::AbstractMatrix{T}, gradx_pen_ex, grady_pen_ex,
                                 div_pen_in, gradx_pen_in, grady_pen_in,
                                 grid_ex::AnnularGrid{T}, grid_in::AnnularGrid{T},
                                 phi_ex, Vx_ex, Vy_ex, phi_in, Vx_in, Vy_in,
                                 c_ex, c_in, pv_ex, pv_in) where T
    fd_e = face_data(grid_ex, BoundaryFace())
    fd_i = face_data(grid_in, BoundaryFace())
    _wave_face_values!(pv_ex, grid_ex, phi_ex, Vx_ex, Vy_ex, fd_e)
    _wave_face_values!(pv_in, grid_in, phi_in, Vx_in, Vy_in, fd_i)
    fphi_e, fVx_e, fVy_e, fVξ_e, phi_bc = pv_ex[1], pv_ex[2], pv_ex[3], pv_ex[4], pv_ex[5]
    fphi_i, fVx_i, fVy_i, fVξ_i, Vn_bc  = pv_in[1], pv_in[2], pv_in[3], pv_in[4], pv_in[5]
    jx_e, jy_e, s_e = fd_e.Jxi_x, fd_e.Jxi_y, fd_e.sign
    jx_i, jy_i, s_i = fd_i.Jxi_x, fd_i.Jxi_y, fd_i.sign

    @. phi_bc = _ifc_phi_bc(fphi_e, fVx_e, fVy_e, jx_e, jy_e, s_e, c_ex,
                            fphi_i, fVx_i, fVy_i, jx_i, jy_i, s_i, c_in)
    @. Vn_bc  = _ifc_Vn_bc(fphi_e, fVx_e, fVy_e, jx_e, jy_e, s_e, c_ex,
                           fphi_i, fVx_i, fVy_i, jx_i, jy_i, s_i, c_in)
    @. fVξ_e = _sat_div_pen(fphi_e, fVx_e, fVy_e, fVξ_e, phi_bc,  Vn_bc, jx_e, jy_e, s_e)
    @. fVξ_i = _sat_div_pen(fphi_i, fVx_i, fVy_i, fVξ_i, phi_bc, -Vn_bc, jx_i, jy_i, s_i)
    @. fVx_e = (phi_bc - fphi_e) * jx_e
    @. fVy_e = (phi_bc - fphi_e) * jy_e
    @. fVx_i = (phi_bc - fphi_i) * jx_i
    @. fVy_i = (phi_bc - fphi_i) * jy_i

    _lift_wave_penalties!(div_pen_ex, gradx_pen_ex, grady_pen_ex, grid_ex,
                          fVξ_e, fVx_e, fVy_e, BoundaryFace())
    _lift_wave_penalties!(div_pen_in, gradx_pen_in, grady_pen_in, grid_in,
                          fVξ_i, fVx_i, fVy_i, BoundaryFace())
    return nothing
end

_penalty_scratch(::Type{T}, grid::AnnularGrid) where T =
    ntuple(_ -> zeros(T, grid.domain.Ntheta), 6)

# ==========================================================================
# Public (allocating-workspace) entry points
# ==========================================================================

_face_bc_args(bc::WaveFaceBC)    = (bc.bc_type, bc.c, nothing)
_face_bc_args(bc::MMSWaveFaceBC) = (bc.bc_type, bc.c, (bc.phi_ex, bc.Vx_ex, bc.Vy_ex))

function apply_wave_penalty!(div_pen::AbstractMatrix{T}, gradx_pen::AbstractMatrix{T},
                             grady_pen::AbstractMatrix{T}, grid::AnnularGrid{T},
                             pin::WavePenaltyInput{T}) where T
    pv = _penalty_scratch(T, grid)
    if !pin.skip_boundary
        _wave_face_penalty!(div_pen, gradx_pen, grady_pen, grid, pin.phi, pin.Vx, pin.Vy,
                            BoundaryFace(), _face_bc_args(pin.boundary)..., pv)
    end
    _wave_face_penalty!(div_pen, gradx_pen, grady_pen, grid, pin.phi, pin.Vx, pin.Vy,
                        InterfaceFace(), _face_bc_args(pin.interface)..., pv)
    return div_pen, gradx_pen, grady_pen
end

function apply_wave_penalty(grid::AnnularGrid{T}, pin::WavePenaltyInput{T}) where T
    Ntheta = grid.domain.Ntheta
    M = grid.domain.basis.M
    div_pen   = zeros(T, Ntheta, M)
    gradx_pen = zeros(T, Ntheta, M)
    grady_pen = zeros(T, Ntheta, M)
    return apply_wave_penalty!(div_pen, gradx_pen, grady_pen, grid, pin)
end

function apply_wave_penalty!(div_pen::AbstractMatrix{T}, gradx_pen::AbstractMatrix{T},
                             grady_pen::AbstractMatrix{T}, grid::AnnularGrid{T},
                             phi::AbstractMatrix{T}, Vx::AbstractMatrix{T},
                             Vy::AbstractMatrix{T}; kwargs...) where T
    pin = WavePenaltyInput(grid, phi, Vx, Vy; kwargs...)
    return apply_wave_penalty!(div_pen, gradx_pen, grady_pen, grid, pin)
end

function apply_wave_penalty(grid::AnnularGrid{T},
                            phi::AbstractMatrix{T}, Vx::AbstractMatrix{T},
                            Vy::AbstractMatrix{T}; kwargs...) where T
    pin = WavePenaltyInput(grid, phi, Vx, Vy; kwargs...)
    return apply_wave_penalty(grid, pin)
end

function apply_wave_interface_penalty!(
        div_pen_ex::AbstractMatrix{T}, gradx_pen_ex::AbstractMatrix{T}, grady_pen_ex::AbstractMatrix{T},
        div_pen_in::AbstractMatrix{T}, gradx_pen_in::AbstractMatrix{T}, grady_pen_in::AbstractMatrix{T},
        grid_ex::AnnularGrid{T}, grid_in::AnnularGrid{T},
        pin::WaveInterfaceInput{T}) where T
    _wave_interface_kernel!(div_pen_ex, gradx_pen_ex, grady_pen_ex,
                            div_pen_in, gradx_pen_in, grady_pen_in, grid_ex, grid_in,
                            pin.phi_ex, pin.Vx_ex, pin.Vy_ex, pin.phi_in, pin.Vx_in, pin.Vy_in,
                            pin.c_ex, pin.c_in,
                            _penalty_scratch(T, grid_ex), _penalty_scratch(T, grid_in))
    return nothing
end
