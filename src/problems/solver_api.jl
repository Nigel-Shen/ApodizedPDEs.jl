# --------------------------------------------------------------------------
# Shared PDE solver API (solver-agnostic)
# --------------------------------------------------------------------------

"""
    AbstractPDEParams{T}

Marker type for solver parameters passed to a PDE RHS implementation.
Each solver should define a concrete `...Params` subtype.
"""
abstract type AbstractPDEParams{T<:AbstractFloat} end

"""
    n_annular_grids(cache::ProblemCache)

Return number of annular grids in a problem cache.
"""
@inline n_annular_grids(cache::ProblemCache) = length(cache.grid.annular_grids)
