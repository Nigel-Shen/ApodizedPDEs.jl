# --------------------------------------------------------------------------
# Point classification: winding number + spatial hash + batched Newton
# --------------------------------------------------------------------------

"""
    PointCategory

Classification of a Cartesian grid point relative to the boundary curve.
"""
@enum PointCategory::UInt8 begin
    EXTERIOR           = 0
    FAITHFUL           = 1
    ANNULAR_BOUNDARY   = 2   # annular half closer to the physical boundary (|r|/R < 0.5)
    ANNULAR_INTERFACE  = 3   # annular half closer to the interface (|r|/R >= 0.5)
end

"""
    is_annular(cat::PointCategory) -> Bool

Return `true` if `cat` is either `ANNULAR_BOUNDARY` or `ANNULAR_INTERFACE`.
"""
is_annular(cat::PointCategory) = cat == ANNULAR_BOUNDARY || cat == ANNULAR_INTERFACE

"""
    AnnularPointData{T}

Sparse storage for body-fitted coordinates of annular grid points.
Only points classified as `ANNULAR_BOUNDARY` or `ANNULAR_INTERFACE` have entries here.
"""
struct AnnularPointData{T<:AbstractFloat}
    indices::Vector{CartesianIndex{2}}   # grid positions of annular points
    s::Vector{T}                         # arc-length parameter
    r::Vector{T}                         # signed normal distance from boundary
end


# --------------------------------------------------------------------------
# Shifted polygon construction (Stein Algorithm 1)
# --------------------------------------------------------------------------

"""
    shifted_polygon(curve::FourierBoundaryCurve{T}, offset) where T

Shift boundary nodes along the outward normal by `offset`.
- `offset > 0`: expand outward (for Γ')
- `offset < 0`: contract inward (for I')

Returns `(px, py)` vectors of shifted polygon vertices.
"""
function shifted_polygon(curve::FourierBoundaryCurve{T}, offset::Real) where T
    off = T(offset)
    px = curve.x .+ off .* curve.nx
    py = curve.y .+ off .* curve.ny
    return px, py
end

# --------------------------------------------------------------------------
# Winding number (inside/outside for a polygon)
# --------------------------------------------------------------------------

"""
    winding_number(poly_x, poly_y, qx, qy)

Compute the winding number of point `(qx, qy)` with respect to the closed
polygon defined by vertices `(poly_x[j], poly_y[j])`.

Uses the crossing-number variant of Sunday's algorithm (edge-crossing test).
Returns an integer: 0 = outside, nonzero = inside.
"""
function winding_number(poly_x::AbstractVector, poly_y::AbstractVector,
                        qx::Real, qy::Real)
    N = length(poly_x)
    wn = 0
    @inbounds for i in 1:N
        j = i == N ? 1 : i + 1   # next vertex (wraps around)
        yi = poly_y[i]
        yj = poly_y[j]

        if yi <= qy
            if yj > qy  # upward crossing
                # Is query point to the left of edge i→j?
                cross = (poly_x[j] - poly_x[i]) * (qy - yi) -
                        (qx - poly_x[i]) * (yj - yi)
                if cross > 0
                    wn += 1
                end
            end
        else
            if yj <= qy  # downward crossing
                cross = (poly_x[j] - poly_x[i]) * (qy - yi) -
                        (qx - poly_x[i]) * (yj - yi)
                if cross < 0
                    wn -= 1
                end
            end
        end
    end
    return wn
end

# --------------------------------------------------------------------------
# Stage 3: Batched Newton iteration
# --------------------------------------------------------------------------

"""
    newton_find_closest!(s_out, r_out, converged,
                          qx, qy, s_init, curve;
                          maxiter=10, tol=1e-13)

Batched Newton iteration to find the closest boundary point for each query point.

For each query point `(qx[p], qy[p])`, finds `s*` such that
`(q - X(s*)) · X_s(s*) = 0`, then computes `r = (q - X(s*)) · n(s*)`.

All vectors have length `n_candidates`. Operates in-place on `s_out`, `r_out`,
`converged`. Each iteration evaluates the curve and its first two derivatives
at all unconverged candidates with one `fourier_series_eval` call (NUFFT).
"""
function newton_find_closest!(s_out::AbstractVector{T}, r_out::AbstractVector{T},
                               converged::AbstractVector{Bool},
                               qx::AbstractVector{T}, qy::AbstractVector{T},
                               s_init::AbstractVector{T},
                               curve::FourierBoundaryCurve{T};
                               maxiter::Int=10, tol::Real=1e-13) where T
    copyto!(s_out, s_init)
    fill!(converged, false)
    zhat = curve.xhat .+ im .* curve.yhat
    active = collect(eachindex(qx))

    for iter in 1:maxiter
        isempty(active) && break
        # X, X_s, X_ss at the unconverged points: one NUFFT (fourier_series_eval)
        Z = fourier_series_eval(zhat, view(s_out, active), (0, 1, 2))
        n_left = 0
        @inbounds for (a, p) in enumerate(active)
            x_val,   y_val   = reim(Z[a, 1])
            xs_val,  ys_val  = reim(Z[a, 2])
            xss_val, yss_val = reim(Z[a, 3])
            s = s_out[p]

            dx = qx[p] - x_val
            dy = qy[p] - y_val

            # r = (q - X(s)) · n(s)
            phi_val = sqrt(xs_val^2 + ys_val^2)
            r_out[p] = dx * (ys_val / phi_val) + dy * (-xs_val / phi_val)

            # F(s) = (q - X(s)) · X_s(s)
            F = dx * xs_val + dy * ys_val
            # F'(s) = -|X_s|² + (q - X(s)) · X_ss(s)
            Fp = -(phi_val^2) + dx * xss_val + dy * yss_val

            if abs(Fp) < eps(T)
                converged[p] = true
                continue
            end

            ds = F / Fp
            s_out[p] = mod(s - ds, T(2π))

            if abs(ds) < tol
                converged[p] = true
            else
                n_left += 1
                active[n_left] = p
            end
        end
        resize!(active, n_left)
    end

    return nothing
end

# --------------------------------------------------------------------------
# Full pipeline: classify_grid
# --------------------------------------------------------------------------

"""
    classify_grid(annular_grid::AnnularGrid{T},
                  x_grid::AbstractVector{T}, y_grid::AbstractVector{T}; kwargs...) where T

Classify all points on a Cartesian grid `x_grid × y_grid` relative to the
boundary curve with annular width `R`.

Returns a `PointClassification{T}`.

Implements Stein 2022 Algorithm 1 using shifted polygons:
1. Construct Γ' (boundary shifted outward by δ) and I' (interface shifted inward by δ)
2. Exterior to Γ' → EXTERIOR; interior to I' → FAITHFUL
3. Uncertain zone → spatial hash for Newton initial guess → batched Newton → classify by r
"""
function classify_grid(annular_grid::AnnularGrid{T},
                       x_grid::AbstractVector{T}, y_grid::AbstractVector{T}; kwargs...) where T
    return classify_multi_grid([annular_grid], x_grid, y_grid; kwargs...)
end

# --------------------------------------------------------------------------
# Multi-boundary classification
# --------------------------------------------------------------------------

"""
    MultiDomainClassification{T}

Classification of a Cartesian grid relative to multiple embedded boundaries.

- `category`: 4-valued enum (EXTERIOR / FAITHFUL / ANNULAR_BOUNDARY / ANNULAR_INTERFACE)
- `boundary_index`: which annular grid each annular point belongs to (0 = not annular)
- `normalized_dist`: `|r|/R` for annular points (0 at boundary, 1 at interface); -1 otherwise
- `annular_data`: one `AnnularPointData` per annular grid
- `curve_interior`: `curve_interior[k][ix,jy]` is `true` if Cartesian point `(ix,jy)` is
  inside the boundary curve of annular grid `k` (winding number ≠ 0). Useful for assigning
  spatially-varying material properties (e.g. wave speed) across interfaces.
"""
struct MultiDomainClassification{T<:AbstractFloat}
    Nx::Int
    Ny::Int
    category::Matrix{PointCategory}
    boundary_index::Matrix{Int16}
    normalized_dist::Matrix{T}
    annular_data::Vector{AnnularPointData{T}}
    curve_interior::Vector{BitMatrix}
end

"""
    classify_multi_grid(annular_grids, x_grid, y_grid;
                        safety_factor=2.0, newton_maxiter=10, newton_tol=1e-13)

Classify all points on a Cartesian grid relative to multiple embedded boundaries.

Each element of `annular_grids` provides a boundary curve, annular width R, and
side convention. Points are classified as:
- `EXTERIOR`: outside all boundaries
- `FAITHFUL`: inside the domain but far from all boundaries
- `ANNULAR_BOUNDARY`: annular half closer to the physical boundary (`|r|/R < 0.5`)
- `ANNULAR_INTERFACE`: annular half closer to the interface (`|r|/R >= 0.5`)

The `normalized_dist` matrix stores `|r|/R ∈ [0,1]` for annular points (0 at boundary,
1 at interface) and `-1` for non-annular points.

For overlapping annular zones, the boundary with smaller |r| wins.
"""
function classify_multi_grid(annular_grids::AbstractVector{<:AnnularGrid{T}},
                             x_grid::AbstractVector{T}, y_grid::AbstractVector{T};
                             safety_factor::Real=2.0,
                             newton_maxiter::Int=10,
                             newton_tol::Real=1e-13) where T
    Nx = length(x_grid)
    Ny = length(y_grid)
    n_grids = length(annular_grids)

    category = fill(EXTERIOR, Nx, Ny)
    boundary_index = zeros(Int16, Nx, Ny)
    normalized_dist = fill(-one(T), Nx, Ny)
    # Track |r| for overlap resolution
    abs_r = fill(T(Inf), Nx, Ny)
    # Track exclusion: a point is excluded if ANY boundary says it's outside its domain
    is_excluded = falses(Nx, Ny)

    # Winning (s, r) per grid point; annular_data is assembled once at the end, so
    # overlap resolution is O(1) per point (no search/removal in the point lists)
    s_point = zeros(T, Nx, Ny)
    r_point = zeros(T, Nx, Ny)

    # Always compute per-curve interior flags: curve_interior[k][ix,jy] = true if
    # (ix,jy) is inside the boundary curve of annular grid k (winding number ≠ 0).
    curve_interior = [falses(Nx, Ny) for _ in 1:n_grids]
    for k in 1:n_grids
        c = annular_grids[k].domain.curve
        Threads.@threads for jy in 1:Ny
            for ix in 1:Nx
                curve_interior[k][ix, jy] = (winding_number(c.x, c.y, x_grid[ix], y_grid[jy]) != 0)
            end
        end
    end

    # Precompute: which points are inside any INTERIOR_SIDE boundary's curve?
    # Used to protect against EXTERIOR_SIDE exclusion in the interface case.
    # Derived from curve_interior to avoid a second winding-number pass.
    has_exterior = any(g.domain.side == EXTERIOR_SIDE for g in annular_grids)
    has_interior = any(g.domain.side == INTERIOR_SIDE for g in annular_grids)
    inside_any_interior = falses(Nx, Ny)
    outside_any_exterior = falses(Nx, Ny)
    if has_exterior && has_interior
        for k in 1:n_grids
            if annular_grids[k].domain.side == INTERIOR_SIDE
                inside_any_interior .|= curve_interior[k]
            else  # EXTERIOR_SIDE
                outside_any_exterior .|= .!curve_interior[k]
            end
        end
    end

    # Status codes for threaded two-pass screening
    _SKIP      = UInt8(0)
    _EXCLUDED  = UInt8(1)
    _UNCERTAIN = UInt8(2)

    for k in 1:n_grids
        domain = annular_grids[k].domain
        curve = domain.curve
        R_T = domain.R
        side = domain.side

        # Safety distance δ
        ds = T(2π) / curve.N
        delta = maximum(abs.(curve.kappa .^ (-1)) .-
                        sqrt.(curve.kappa .^ (-2) .- (ds * curve.phi / 2) .^ 2)) * T(safety_factor)

        # Shifted polygons depend on side
        if side == INTERIOR_SIDE
            gamma_x, gamma_y = shifted_polygon(curve, delta)
            iface_x, iface_y = shifted_polygon(curve, -(R_T + delta))
        else
            # Exterior side: Γ' contracts inward, I' expands outward
            gamma_x, gamma_y = shifted_polygon(curve, -(delta))
            iface_x, iface_y = shifted_polygon(curve, R_T + delta)
        end

        # Spatial hash for Newton initial guesses
        # Use (R_T + delta) as cell size so the bounding box padding covers all
        # points in the uncertain zone (up to R_T + delta from the curve).
        hash = build_hash(curve, R_T + delta)

        # Pass 1 (threaded): classify each grid point as SKIP/EXCLUDED/UNCERTAIN
        point_status = fill(_SKIP, Nx, Ny)
        s_init_grid  = zeros(T, Nx, Ny)

        Threads.@threads for jy in 1:Ny
            qy_val = y_grid[jy]
            for ix in 1:Nx
                qx_val = x_grid[ix]

                if side == INTERIOR_SIDE
                    if winding_number(gamma_x, gamma_y, qx_val, qy_val) == 0
                        if !outside_any_exterior[ix, jy]
                            point_status[ix, jy] = _EXCLUDED
                        end
                        continue
                    end
                    if winding_number(iface_x, iface_y, qx_val, qy_val) != 0
                        continue
                    end
                else
                    if winding_number(gamma_x, gamma_y, qx_val, qy_val) != 0
                        if !inside_any_interior[ix, jy]
                            point_status[ix, jy] = _EXCLUDED
                        end
                        continue
                    end
                    if winding_number(iface_x, iface_y, qx_val, qy_val) == 0
                        continue
                    end
                end

                # Uncertain zone → Newton candidate
                nearest_j, _ = query_nearest(hash, curve, qx_val, qy_val)
                if nearest_j == 0
                    # Fallback: brute-force nearest node (rare edge case)
                    best_d2 = T(Inf)
                    @inbounds for jj in 1:curve.N
                        d2 = (curve.x[jj] - qx_val)^2 + (curve.y[jj] - qy_val)^2
                        if d2 < best_d2
                            best_d2 = d2
                            nearest_j = jj
                        end
                    end
                end
                s_init_grid[ix, jy] = nearest_j > 0 ? T(2π) * (nearest_j - 1) / curve.N : zero(T)
                point_status[ix, jy] = _UNCERTAIN
            end
        end

        # Pass 2 (serial): collect candidates from status arrays
        candidate_idx = CartesianIndex{2}[]
        candidate_qx = T[]
        candidate_qy = T[]
        candidate_s_init = T[]

        for jy in 1:Ny, ix in 1:Nx
            st = point_status[ix, jy]
            if st == _EXCLUDED
                is_excluded[ix, jy] = true
            elseif st == _UNCERTAIN
                push!(candidate_idx, CartesianIndex(ix, jy))
                push!(candidate_qx, x_grid[ix])
                push!(candidate_qy, y_grid[jy])
                push!(candidate_s_init, s_init_grid[ix, jy])
            end
        end

        # Batched Newton iteration
        n_cand = length(candidate_idx)
        if n_cand == 0
            continue
        end

        s_result = Vector{T}(undef, n_cand)
        r_result = Vector{T}(undef, n_cand)
        conv = Vector{Bool}(undef, n_cand)
        newton_find_closest!(s_result, r_result, conv,
                             candidate_qx, candidate_qy,
                             candidate_s_init, curve;
                             maxiter=newton_maxiter, tol=newton_tol)

        # Classify based on r and side
        for p in 1:n_cand
            idx = candidate_idx[p]
            r_val = r_result[p]
            ix, jy = idx[1], idx[2]

            in_annulus = if side == INTERIOR_SIDE
                -R_T <= r_val <= zero(T)
            else
                zero(T) <= r_val <= R_T
            end

            if in_annulus
                # Overlap resolution: keep the boundary with smaller |r|
                # (overwrites any earlier grid's claim on this point)
                ar = abs(r_val)
                if ar < abs_r[ix, jy]
                    nd = ar / R_T
                    category[idx] = nd < T(0.5) ? ANNULAR_BOUNDARY : ANNULAR_INTERFACE
                    boundary_index[ix, jy] = Int16(k)
                    normalized_dist[ix, jy] = nd
                    abs_r[ix, jy] = ar
                    s_point[ix, jy] = s_result[p]
                    r_point[ix, jy] = r_val
                end
            else
                # Not annular: determine exclusion from Newton result
                if side == INTERIOR_SIDE
                    if r_val > zero(T) && !outside_any_exterior[ix, jy]
                        is_excluded[ix, jy] = true
                    end
                else
                    if r_val < zero(T) && !inside_any_interior[ix, jy]
                        is_excluded[ix, jy] = true
                    end
                end
            end
        end
    end

    # Per-grid annular point lists, in column-major grid order
    annular_data = [AnnularPointData{T}(CartesianIndex{2}[], T[], T[]) for _ in 1:n_grids]
    for jy in 1:Ny, ix in 1:Nx
        is_annular(category[ix, jy]) || continue
        d = annular_data[boundary_index[ix, jy]]
        push!(d.indices, CartesianIndex(ix, jy))
        push!(d.s, s_point[ix, jy])
        push!(d.r, r_point[ix, jy])
    end

    # Final classification: FAITHFUL only if not excluded by any boundary
    for jy in 1:Ny, ix in 1:Nx
        is_annular(category[ix, jy]) && continue
        category[ix, jy] = is_excluded[ix, jy] ? EXTERIOR : FAITHFUL
    end

    return MultiDomainClassification{T}(Nx, Ny, category, boundary_index, normalized_dist, annular_data, curve_interior)
end
