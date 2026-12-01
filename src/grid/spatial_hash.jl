# --------------------------------------------------------------------------
# BoundaryHash: fixed-radius spatial hash for fast proximity queries
# --------------------------------------------------------------------------

"""
    BoundaryHash{T}

Spatial hash table for fast nearest-boundary-node queries.
Uses a uniform grid of cells with CSR-like (Compressed Sparse Row) storage
for cache-friendly iteration.

For each query point, check its cell plus the 8 neighbors to find
all boundary nodes within distance `cell_size`.
"""
struct BoundaryHash{T<:AbstractFloat}
    cell_size::T
    x_min::T
    y_min::T
    ncells_x::Int
    ncells_y::Int
    node_indices::Vector{Int}   # boundary node indices, sorted by cell
    cell_start::Vector{Int}     # CSR offsets: length = ncells_x * ncells_y + 1
end

"""
    build_hash(curve::FourierBoundaryCurve{T}, cell_size) where T

Build a spatial hash from boundary curve node positions.
Cell size should be approximately equal to the annular width R.
"""
function build_hash(curve::FourierBoundaryCurve{T}, cell_size::Real) where T
    cs = T(cell_size)
    N = curve.N

    # Bounding box with one cell of padding
    x_min = minimum(curve.x) - cs
    y_min = minimum(curve.y) - cs
    x_max = maximum(curve.x) + cs
    y_max = maximum(curve.y) + cs

    ncells_x = ceil(Int, (x_max - x_min) / cs)
    ncells_y = ceil(Int, (y_max - y_min) / cs)
    ncells = ncells_x * ncells_y

    # Count nodes per cell
    cell_count = zeros(Int, ncells)
    cell_ids = Vector{Int}(undef, N)
    for j in 1:N
        cx = clamp(floor(Int, (curve.x[j] - x_min) / cs) + 1, 1, ncells_x)
        cy = clamp(floor(Int, (curve.y[j] - y_min) / cs) + 1, 1, ncells_y)
        cid = (cy - 1) * ncells_x + cx
        cell_ids[j] = cid
        cell_count[cid] += 1
    end

    # Build CSR offsets
    cell_start = Vector{Int}(undef, ncells + 1)
    cell_start[1] = 1
    for i in 1:ncells
        cell_start[i+1] = cell_start[i] + cell_count[i]
    end

    # Fill node indices sorted by cell
    node_indices = Vector{Int}(undef, N)
    # Use cell_count as a running insertion index
    fill!(cell_count, 0)
    for j in 1:N
        cid = cell_ids[j]
        pos = cell_start[cid] + cell_count[cid]
        node_indices[pos] = j
        cell_count[cid] += 1
    end

    return BoundaryHash{T}(cs, x_min, y_min, ncells_x, ncells_y,
                           node_indices, cell_start)
end

"""
    query_nearest(hash::BoundaryHash{T}, curve::FourierBoundaryCurve{T},
                  qx, qy) where T

Find the index of the nearest boundary node to query point `(qx, qy)`,
and return `(nearest_index, distance²)`.

Searches the cell containing the query point plus its 8 neighbors.
Returns `(0, Inf)` if the query point is outside the hash grid entirely.
"""
function query_nearest(hash::BoundaryHash{T}, curve::FourierBoundaryCurve{T},
                       qx::Real, qy::Real) where T
    cs = hash.cell_size
    cx0 = floor(Int, (qx - hash.x_min) / cs) + 1
    cy0 = floor(Int, (qy - hash.y_min) / cs) + 1

    best_idx = 0
    best_dist2 = T(Inf)

    # Search 3×3 neighborhood
    @inbounds for dy in -1:1
        cy = cy0 + dy
        (cy < 1 || cy > hash.ncells_y) && continue
        for dx in -1:1
            cx = cx0 + dx
            (cx < 1 || cx > hash.ncells_x) && continue
            cid = (cy - 1) * hash.ncells_x + cx
            for k in hash.cell_start[cid]:(hash.cell_start[cid+1] - 1)
                j = hash.node_indices[k]
                d2 = (curve.x[j] - qx)^2 + (curve.y[j] - qy)^2
                if d2 < best_dist2
                    best_dist2 = d2
                    best_idx = j
                end
            end
        end
    end

    return (best_idx, best_dist2)
end
