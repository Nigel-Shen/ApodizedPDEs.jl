# --------------------------------------------------------------------------
# Quadrature weight assembly for annular grids
# --------------------------------------------------------------------------

"""
    build_quadrature_weights(grid::AnnularGrid{T}) where T

Assemble the combined metric + quadrature weight matrix `W` (Nθ × M):

    W[j, i] = J[j, i] * wLeg[i] * (2π / Nθ)

where `J` is the Jacobian determinant, `wLeg` are Legendre-Gauss quadrature
weights, and `2π/Nθ` is the uniform azimuthal quadrature weight.

The weights are assembled once in the grid's setup precision when the
`AnnularGrid` is built and stored only there, as `grid.quad_weights`
(`ProblemCache.quad_weights` and the NUFFT plans reference that array). This
returns a copy that is safe to modify.

`W` is used for L² inner products on the annular domain:
`⟨u, v⟩ = sum(u .* v .* W)`.
"""
function build_quadrature_weights(grid::AnnularGrid{T}) where T
    return copy(grid.quad_weights)
end
