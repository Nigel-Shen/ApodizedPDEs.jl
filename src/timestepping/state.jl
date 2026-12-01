# --------------------------------------------------------------------------
# Multi-domain PDE state representation
# --------------------------------------------------------------------------

"""
    PDEStateLayout

Metadata describing how field arrays are organized in a `PDEState`.
Maps (field index, domain) to an index in the flat `fields` vector.

Index convention:
- Fourier field `i` → `fields[i]`
- Annular field `i` on grid `k` → `fields[n_fields + (i-1)*n_annular_grids + k]`

Total number of arrays = `n_fields * (1 + n_annular_grids)`.
"""
struct PDEStateLayout
    n_fields::Int
    n_annular_grids::Int
    field_names::Vector{Symbol}
end

"""
    PDEState{T<:AbstractFloat}

Multi-domain solution state for time integration. `fields` is a vector of
separate matrices, one per (field, domain) pair: the `Nx × Ny` Fourier arrays
first, then the `Nθ_k × M_k` annular arrays, indexed as in `PDEStateLayout`.
State arithmetic therefore loops over these matrices; there is no single flat
buffer.

Supports `+`, `*`, `copy!`, `zero!`, and `similar` for use with time integrators.
"""
struct PDEState{T<:AbstractFloat}
    fields::Vector{Matrix{T}}
    layout::PDEStateLayout
end

"""
    PDEState(layout::PDEStateLayout, grid::CompositeGrid{T}) where T

Allocate a zero-initialized `PDEState` with the correct array sizes
for each domain in the composite grid.
"""
function PDEState(layout::PDEStateLayout, grid::CompositeGrid{T}) where T
    n_f = layout.n_fields
    n_a = layout.n_annular_grids
    length(grid.annular_grids) == n_a ||
        error("Layout expects $n_a annular grids, grid has $(length(grid.annular_grids))")

    total = n_f * (1 + n_a)
    fields = Vector{Matrix{T}}(undef, total)

    Nx, Ny = grid.cartesian.Nx, grid.cartesian.Ny
    for i in 1:n_f
        fields[i] = zeros(T, Nx, Ny)
    end
    for i in 1:n_f, k in 1:n_a
        idx = n_f + (i - 1) * n_a + k
        ag = grid.annular_grids[k]
        fields[idx] = zeros(T, ag.domain.Ntheta, ag.domain.basis.M)
    end

    return PDEState{T}(fields, layout)
end

"""
    fourier_field(state::PDEState, i::Int)

Access Fourier-domain array for field `i` (returns a view, no copy).
"""
function fourier_field(state::PDEState, i::Int)
    return state.fields[i]
end

"""
    fourier_field(state::PDEState, name::Symbol)

Access Fourier-domain array by field name.
"""
function fourier_field(state::PDEState, name::Symbol)
    i = findfirst(==(name), state.layout.field_names)
    i === nothing && error("Unknown field name: $name")
    return fourier_field(state, i)
end

"""
    annular_field(state::PDEState, i::Int, k::Int)

Access annular-domain array for field `i` on annular grid `k`.
"""
function annular_field(state::PDEState, i::Int, k::Int)
    idx = state.layout.n_fields + (i - 1) * state.layout.n_annular_grids + k
    return state.fields[idx]
end

"""
    annular_field(state::PDEState, name::Symbol, k::Int)

Access annular-domain array by field name on annular grid `k`.
"""
function annular_field(state::PDEState, name::Symbol, k::Int)
    i = findfirst(==(name), state.layout.field_names)
    i === nothing && error("Unknown field name: $name")
    return annular_field(state, i, k)
end

# --- Arithmetic for time integrators ---

import Base: +, *, similar, copy

function Base.similar(s::PDEState{T}) where T
    return PDEState{T}([similar(f) for f in s.fields], s.layout)
end

function Base.copy(s::PDEState{T}) where T
    return PDEState{T}([copy(f) for f in s.fields], s.layout)
end

function Base.zero(s::PDEState{T}) where T
    return PDEState{T}([zero(f) for f in s.fields], s.layout)
end

function Base.:+(a::PDEState{T}, b::PDEState{T}) where T
    return PDEState{T}([a.fields[i] .+ b.fields[i] for i in eachindex(a.fields)], a.layout)
end

function Base.:*(alpha::Real, s::PDEState{T}) where T
    return PDEState{T}([T(alpha) .* f for f in s.fields], s.layout)
end

function Base.:*(s::PDEState{T}, alpha::Real) where T
    return alpha * s
end
