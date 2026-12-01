# --------------------------------------------------------------------------
# Wave solver: first-order (ϕ, Vₓ, Vᵧ) system with optional ADE-PML.
#
# This file holds the wave parameters, wave-speed types and diagnostics. The
# RHS body is the shared kernel in wave_kernel.jl (also used by gordon_rhs!);
# `wave_rhs!` dispatches on its `pml` keyword:
#   - `pml::NoPML{T}`    — 3-field base system (default)
#   - `pml::PMLParams{T}` — 5-field ADE-PML system (qₓ, q_y added)
# PML work lives in `@inline` hooks (wave_pml.jl) that are no-ops for `NoPML`.
# --------------------------------------------------------------------------

# ==========================================================================
# 1) Solver-specific params / types
# ==========================================================================

abstract type AbstractWaveSpeed{T<:AbstractFloat} end

struct UnitSpeed{T<:AbstractFloat} <: AbstractWaveSpeed{T} end
UnitSpeed(::Type{T}=Float64) where T<:AbstractFloat = UnitSpeed{T}()

struct ConstantSpeed{T<:AbstractFloat} <: AbstractWaveSpeed{T}
    c_sq_fourier::T
    c_sq_annular::Vector{T}
end

function ConstantSpeed(c::Real, n_ann::Int)
    T = typeof(float(c))
    c_sq = T(c)^2
    return ConstantSpeed{T}(c_sq, fill(c_sq, n_ann))
end

struct SpatialSpeed{T<:AbstractFloat} <: AbstractWaveSpeed{T}
    c_sq_fourier::Matrix{T}
    c_sq_annular::Vector{Matrix{T}}
    c_bdy::Vector{Vector{T}}
    c_ifc::Vector{Vector{T}}
end

"""
    SpatialSpeed(grid::CompositeGrid, c_sq_fourier, c_sq_annular)

Spatially varying wave speed from `c²` on the Cartesian grid (Nx × Ny) and on
each annulus (Nθ × M). The face speeds `c_bdy[k]` / `c_ifc[k]` used by the
SAT penalties are `√c²` interpolated to the boundary / interface face.
"""
function SpatialSpeed(grid::CompositeGrid{T}, c_sq_fourier::AbstractMatrix,
                      c_sq_annular::AbstractVector{<:AbstractMatrix}) where T
    grids = grid.annular_grids
    c_sq_A = [Matrix{T}(c) for c in c_sq_annular]
    c_bdy = [sqrt.(extract_boundary(grids[k], c_sq_A[k])) for k in eachindex(grids)]
    c_ifc = [sqrt.(extract_interface(grids[k], c_sq_A[k])) for k in eachindex(grids)]
    return SpatialSpeed{T}(Matrix{T}(c_sq_fourier), c_sq_A, c_bdy, c_ifc)
end

# Speeds that store c² (a scalar per grid for ConstantSpeed, arrays for
# SpatialSpeed): the c² products below broadcast either way
const StoredWaveSpeed{T} = Union{ConstantSpeed{T}, SpatialSpeed{T}}

"""
    WaveParams(cache; speed, bc_type, bc_func, bc_dt_func, source_func,
               c_sq_fourier, c_sq_annular, interface_pairs)

Parameters for `wave_rhs!`.

- `bc_func(x, y, t)`: boundary data `(ϕ, Vₓ, V_y)` (a tuple of scalars) at one
  physical-boundary node `(x, y)`; `nothing` for homogeneous data of type
  `bc_type`.
- `bc_dt_func(x, y, t)`: its time derivative `(∂ϕ/∂t, ∂Vₓ/∂t, ∂V_y/∂t)`,
  used only for stage-consistent boundary data
  (the `rk4_step!` default). If `nothing`, it is approximated by a
  centered time difference of `bc_func` (see `stage_boundary_value`).
- `source_func(x, y, t)`: source added to `∂ϕ/∂t` at one node (Cartesian
  nodes where `active_cartesian` holds, and every annular node).

All three are evaluated **pointwise** (scalar arguments), as in
`AdvectionParams`, so `wave_rhs!` allocates nothing. Functions written with
`@.` work both pointwise and on arrays.
"""
struct WaveParams{T<:AbstractFloat, WS<:AbstractWaveSpeed{T}, G, GT, F} <: AbstractPDEParams{T}
    speed::WS
    bc_type::BoundaryConditionType
    bc_func::G
    bc_dt_func::GT
    source_func::F
    interface_pairs::Union{Nothing, Vector{Tuple{Int,Int}}}
end

function WaveParams(cache::ProblemCache{T};
                    speed::Union{Nothing, AbstractWaveSpeed}=nothing,
                    bc_type::BoundaryConditionType=DIRICHLET_BC,
                    bc_func::Union{Nothing, Function}=nothing,
                    bc_dt_func::Union{Nothing, Function}=nothing,
                    source_func::Union{Nothing, Function}=nothing,
                    c_sq_fourier=nothing,
                    c_sq_annular=nothing,
                    interface_pairs=nothing) where T
    ws = isnothing(speed) ? _build_speed_from_matrices(T, cache, c_sq_fourier, c_sq_annular) : speed
    return WaveParams{T, typeof(ws), typeof(bc_func), typeof(bc_dt_func), typeof(source_func)}(ws, bc_type, bc_func, bc_dt_func, source_func, interface_pairs)
end

function _build_speed_from_matrices(::Type{T}, cache, c_sq_f, c_sq_a) where T
    if isnothing(c_sq_f) && isnothing(c_sq_a)
        return UnitSpeed{T}()
    end

    grids = cache.grid.annular_grids
    cart = cache.grid.cartesian
    c_sq_fourier = isnothing(c_sq_f) ? ones(T, cart.Nx, cart.Ny) : c_sq_f
    c_sq_annular = isnothing(c_sq_a) ?
        [ones(T, ag.domain.Ntheta, ag.domain.basis.M) for ag in grids] :
        [c_sq_a[k] for k in eachindex(grids)]
    return SpatialSpeed(cache.grid, c_sq_fourier, c_sq_annular)
end

function build_wave_speed_field(grid::CompositeGrid{T},
                                c_in::Real, c_ex::Real,
                                curve_idx::Int=1) where T
    cl = grid.classification
    interior = cl.curve_interior[curve_idx]
    cart = grid.cartesian
    n_ann = length(grid.annular_grids)

    c_sq_F = Matrix{T}(undef, cart.Nx, cart.Ny)
    @inbounds for jy in 1:cart.Ny, ix in 1:cart.Nx
        c_sq_F[ix, jy] = interior[ix, jy] ? T(c_in)^2 : T(c_ex)^2
    end

    c_sq_A = Vector{Matrix{T}}(undef, n_ann)
    for k in 1:n_ann
        ag = grid.annular_grids[k]
        c = ag.domain.side == INTERIOR_SIDE ? T(c_in) : T(c_ex)
        c_sq_A[k] = fill(c^2, ag.domain.Ntheta, ag.domain.basis.M)
    end

    return SpatialSpeed(grid, c_sq_F, c_sq_A)
end

# ==========================================================================
# 2) Internal typed helpers — c² multipliers and 1/c² weights
# ==========================================================================

# c² multiplication applied to ∂φ/∂t (hot path)
_mul_c_sq_ann!(::Any, ::UnitSpeed, ::Any) = nothing
_mul_c_sq_ann!(dphi, sp::StoredWaveSpeed, k) = @. dphi *= sp.c_sq_annular[k]

_mul_c_sq_f!(::Any, ::UnitSpeed) = nothing
_mul_c_sq_f!(dphi, sp::StoredWaveSpeed) = @. dphi *= sp.c_sq_fourier

# Face wave speed on annulus k (hot path, penalties): a scalar for unit/constant
# speed, the stored face vector for SpatialSpeed — never a fresh allocation
_face_c(::UnitSpeed{T}, ::Int, ::AnnularFace) where T = one(T)
_face_c(sp::ConstantSpeed, k::Int, ::AnnularFace)     = sqrt(sp.c_sq_annular[k])
_face_c(sp::SpatialSpeed, k::Int, ::BoundaryFace)     = sp.c_bdy[k]
_face_c(sp::SpatialSpeed, k::Int, ::InterfaceFace)    = sp.c_ifc[k]

function _scale_ifc_pen!(dex, din, ::UnitSpeed, pex, pin, ::Any, ::Any)
    @. dex -= pex
    @. din -= pin
end
function _scale_ifc_pen!(dex, din, sp::StoredWaveSpeed, pex, pin, kex, kin)
    @. dex -= sp.c_sq_annular[kex] * pex
    @. din -= sp.c_sq_annular[kin] * pin
end

# 1/c² weights for conserved-energy diagnostics (scalar 1 for UnitSpeed).
_c_inv_sq_fourier(::UnitSpeed{T}, _) where T = one(T)
_c_inv_sq_fourier(sp::StoredWaveSpeed, _) = inv.(sp.c_sq_fourier)

_c_inv_sq_annular_list(::UnitSpeed{T}, n_ann::Int) where T = fill(one(T), n_ann)
_c_inv_sq_annular_list(sp::StoredWaveSpeed, n_ann::Int) =
    [inv.(sp.c_sq_annular[k]) for k in 1:n_ann]

# ==========================================================================
# 3) Wave-solver hooks for the shared kernel (wave_kernel.jl)
# ==========================================================================

_wave_offset(::WaveParams) = 0
_wave_bc_triplet(::WaveParams, vals) = vals
@inline _reaction_ann!(::Any, ::WaveParams, ::Any, ::Any) = nothing
@inline _reaction_f!(::Any, ::WaveParams, ::Any, ::Any) = nothing
@inline _source_point(wp::WaveParams, x, y, t, ::Any, ::Any, ::Int) = wp.source_func(x, y, t)
@inline _displacement_rhs!(::Any, ::Any, ::Any, ::WaveParams) = nothing

# ==========================================================================
# 4) RHS
# ==========================================================================

"""
    wave_rhs!(dstate, state, cache, ws, wp, t; pml=NoPML{T}())

Evaluate the wave-equation RHS for the 3-field `(ϕ, Vₓ, V_y)` system,
optionally extended with an ADE-PML `(ϕ, Vₓ, V_y, qₓ, q_y)` 5-field system
by passing `pml::PMLParams`. With the default `NoPML{T}()`, all PML helpers
elide.

The operator is shared with `gordon_rhs!` (see `_wave_family_rhs!` in
`wave_kernel.jl`).

`t` is a plain time or the `StageBoundaryTime` that `rk4_step!` passes by
default; in the latter case `wp.bc_func` is evaluated stage-consistently and
sources use `stage_time(t)`. Use e.g.

    rhs!(ds, s, t) = wave_rhs!(ds, s, cache, ws, wp, t)
    rk4_step!(state, rhs!, rk4, t, dt)

# PML formulation

```
∂ϕ/∂t  = -c²(∂Vₓ/∂x + ∂V_y/∂y + qₓ + q_y)
∂Vₓ/∂t = -∂ϕ/∂x - σₓ·Vₓ
∂V_y/∂t = -∂ϕ/∂y - σ_y·V_y
∂qₓ/∂t = -σₓ·(∂Vₓ/∂x + qₓ)
∂q_y/∂t = -σ_y·(∂V_y/∂y + q_y)
```

When `pml::PMLParams`, the state must use `PDEStateLayout(5, n_ann, ...)`
and the workspace must be `RHSWorkspace(cache, 5)`; otherwise 3 fields and
`RHSWorkspace(cache, 3)` suffice. Too-small layouts throw an `ArgumentError`.
"""
function wave_rhs!(dstate::PDEState{T}, state::PDEState{T},
                   cache::ProblemCache{T}, ws::RHSWorkspace{T},
                   wp::WaveParams{T}, t::Union{Real, StageBoundaryTime};
                   pml::Union{NoPML{T}, PMLParams{T}} = NoPML{T}()) where T
    return _wave_family_rhs!(dstate, state, cache, ws, wp, t, pml, "wave_rhs!")
end

# ==========================================================================
# 5) Diagnostics factory + derived-quantity accessors
# ==========================================================================

"""
    wave_diagnostics(cache::ProblemCache{T}, wp::WaveParams{T}) -> PDEDiagnostics{T}

Build a `PDEDiagnostics` preloaded with the right inner-product weights for
the 3-field wave system:
- field 1 (ϕ) is weighted by `1/c²` (scalar/matrix/`nothing` depending on
  `wp.speed`),
- fields 2, 3 (Vₓ, V_y) are unweighted.

For PML runs with a 5-field layout, pass `n_fields=5` — fields 4 and 5
(qₓ, q_y) are tracked unweighted.
"""
function wave_diagnostics(cache::ProblemCache{T}, wp::WaveParams{T};
                          n_fields::Int = 3) where T
    n_ann  = length(cache.grid.annular_grids)
    wF_phi = _c_inv_sq_fourier(wp.speed, cache)
    wA_phi = _c_inv_sq_annular_list(wp.speed, n_ann)

    weight_F = Any[one(T) for _ in 1:n_fields]; weight_F[1] = wF_phi
    weight_A = Any[one(T) for _ in 1:n_fields]; weight_A[1] = wA_phi
    return PDEDiagnostics(cache, weight_F, weight_A)
end

"""
    energy_phi_c(diags) -> Vector{T}

1/c²-weighted ϕ energy over time, `E(ϕ/c)`. Equal to
`diags.field_energies[1]` when `diags` was built by `wave_diagnostics`.
"""
energy_phi_c(d::PDEDiagnostics) = d.field_energies[1]

"""
    energy_V(diags) -> Vector{T}

Kinetic energy `E(V) = E(Vₓ) + E(V_y)` over time.
"""
energy_V(d::PDEDiagnostics) = d.field_energies[2] .+ d.field_energies[3]

"""
    energy_total(diags) -> Vector{T}

Conserved total wave energy `E(ϕ/c) + E(V)` for the non-divergence-form
system `∂ϕ/∂t = -c²∇·V`, `∂V/∂t = -∇ϕ`.
"""
energy_total(d::PDEDiagnostics) = d.field_energies[1] .+
                                  d.field_energies[2] .+
                                  d.field_energies[3]
