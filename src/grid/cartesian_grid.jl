# --------------------------------------------------------------------------
# CartesianSpec: background Cartesian grid specification
# --------------------------------------------------------------------------

"""
    CartesianSpec{T<:AbstractFloat}

Specification of a uniform Cartesian grid for the computational domain.
"""
struct CartesianSpec{T<:AbstractFloat}
    Lx::T
    Ly::T
    Nx::Int
    Ny::Int
    x::Vector{T}    # 1D grid in x, length Nx
    y::Vector{T}    # 1D grid in y, length Ny
    dx::T
    dy::T
end

"""
    CartesianSpec(x::AbstractVector{T}, y::AbstractVector{T}) where T

Construct a `CartesianSpec` from 1D grid vectors. Computes grid spacing
from the first two elements.
"""
function CartesianSpec(x::AbstractVector{T}, y::AbstractVector{T}) where T
    Nx = length(x)
    Ny = length(y)
    dx = Nx > 1 ? x[2] - x[1] : zero(T)
    dy = Ny > 1 ? y[2] - y[1] : zero(T)
    Lx = dx * Nx
    Ly = dy * Ny
    return CartesianSpec{T}(Lx, Ly, Nx, Ny, collect(x), collect(y), dx, dy)
end

"""
    CartesianSpec(Nx::Int, Ny::Int, Lx::T, Ly::T; center=(zero(T), zero(T))) where T

Construct a uniform Cartesian grid centered at `center` with extents `Lx × Ly`.
"""
function CartesianSpec(Nx::Int, Ny::Int, Lx::T, Ly::T;
                       center::Tuple{T,T}=(zero(T), zero(T))) where T
    dx = Lx / Nx
    dy = Ly / Ny
    x = collect(range(center[1] - Lx/2, step=dx, length=Nx))
    y = collect(range(center[2] - Ly/2, step=dy, length=Ny))
    dx = Nx > 1 ? x[2] - x[1] : zero(T)
    dy = Ny > 1 ? y[2] - y[1] : zero(T)
    return CartesianSpec{T}(Lx, Ly, Nx, Ny, x, y, dx, dy)
end
