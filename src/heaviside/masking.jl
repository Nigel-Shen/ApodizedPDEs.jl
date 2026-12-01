# --------------------------------------------------------------------------
# Domain mask assembly from smooth Heaviside functions
# --------------------------------------------------------------------------

"""
    DomainMasks{T<:AbstractFloat}

Precomputed smooth masks for the Fourier-annular domain decomposition.

- `H_cartesian` (Nx × Ny): smooth Heaviside `H₁` on the Cartesian grid.
  FAITHFUL → 1, ANNULAR_INTERFACE → smooth transition, ANNULAR_BOUNDARY/EXTERIOR → 0.
- `H_annular[k]` (Nθ × M): smooth Heaviside `H₂` on annular grid `k`.
  Transitions from 0 (at physical boundary) to 1 (at annular midpoint and beyond).
- `G_annular[k]` (Nθ × M): complement mask `G₁ = 1 - H₁` on annular grid `k`.
  Equals 1 near the curve, 0 near the interface.
- `active_cartesian` (Nx × Ny): boolean mask, true for FAITHFUL and ANNULAR_INTERFACE.

The masks satisfy the partition-of-unity property `H₁ + G₁ ≈ 1` in the overlap region.
"""
struct DomainMasks{T<:AbstractFloat}
    H_cartesian::Matrix{T}
    H_annular::Vector{Matrix{T}}
    G_annular::Vector{Matrix{T}}
    active_cartesian::Matrix{Bool}
end

# Mask profiles as functions of the normalized distance nd = |r|/R ∈ [0, 1]
# (0 on the curve, 1 at the interface). The single definition of both maps:
#   H₁(nd) = h(4·nd - 3) for nd ≥ 1/2, else 0  — Fourier mask, 0 → 1 over nd ∈ [1/2, 1]
#   H₂(nd) = h(clamp(4·nd - 1, -1, 1))          — annular mask, 0 → 1 over nd ∈ [0, 1/2]
@inline _fourier_mask_profile(h, nd::T) where T = nd >= T(0.5) ? h(T(4) * nd - T(3)) : zero(T)
@inline _annular_mask_profile(h, nd::T) where T = h(clamp(T(4) * nd - one(T), -one(T), one(T)))

"""
    build_masks(grid::CompositeGrid{T}, h::SmoothHeaviside{T}) where T

Build all domain masks from a composite grid and smooth step function.

Uses the classification's `normalized_dist` (|r|/R ∈ [0,1]) for Cartesian points
and the annular grid's `r_nodes` for annular points. The smooth Heaviside `h`
(domain [-1,1]) is applied after affine remapping of the normalized distance.

The Cartesian loop is threaded over columns for parallelism. Annular masks
exploit radial symmetry: only M evaluations per grid, broadcast across Nθ rows.
"""
function build_masks(grid::CompositeGrid{T}, h::SmoothHeaviside{T}) where T
    cls = grid.classification
    Nx, Ny = cls.Nx, cls.Ny

    # --- H_cartesian (Nx × Ny) ---
    H_cart = zeros(T, Nx, Ny)
    active = falses(Nx, Ny)
    Threads.@threads for jy in 1:Ny
        @inbounds for ix in 1:Nx
            cat = cls.category[ix, jy]
            if cat == FAITHFUL
                H_cart[ix, jy] = one(T)
                active[ix, jy] = true
            elseif cat == ANNULAR_INTERFACE
                nd = cls.normalized_dist[ix, jy]
                H_cart[ix, jy] = _fourier_mask_profile(h, nd)   # nd ≥ 1/2 here
                active[ix, jy] = true
            end
        end
    end

    # --- Annular masks (only M evaluations per grid) ---
    n_grids = length(grid.annular_grids)
    H_ann = Vector{Matrix{T}}(undef, n_grids)
    G_ann = Vector{Matrix{T}}(undef, n_grids)

    for k in 1:n_grids
        ag = grid.annular_grids[k]
        Ntheta = ag.domain.Ntheta
        M = ag.domain.basis.M
        R = ag.domain.R

        H_k = Matrix{T}(undef, Ntheta, M)
        G_k = Matrix{T}(undef, Ntheta, M)

        @inbounds for j in 1:M
            nd = abs(ag.r_nodes[j]) / R

            # G_annular = 1 - H_cartesian at this radial position
            g_val = one(T) - _fourier_mask_profile(h, nd)
            # H_annular: transition in boundary half, saturates to 1 beyond midpoint
            h_ann_val = _annular_mask_profile(h, nd)

            # Column fill (contiguous in column-major layout)
            for i in 1:Ntheta
                G_k[i, j] = g_val
                H_k[i, j] = h_ann_val
            end
        end

        H_ann[k] = H_k
        G_ann[k] = G_k
    end

    return DomainMasks{T}(H_cart, H_ann, G_ann, active)
end
