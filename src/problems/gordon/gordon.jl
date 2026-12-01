# --------------------------------------------------------------------------
# Gordon solvers: Klein-Gordon and sine-Gordon via wave-equation apodization
# --------------------------------------------------------------------------

"""
    AbstractGordonNonlinearity{T}

Marker type for local reaction terms in Gordon-type equations. A Gordon state
uses the four fields `(u, phi, Vx, Vy)`, where `phi = u_t` and
`V = -grad(u)`. Concrete nonlinearities define the pointwise term `N(u)` in

```
u_t    = phi
phi_t  = -c^2 div(V) - N(u) + S
V_t    = -grad(phi)
```
"""
abstract type AbstractGordonNonlinearity{T<:AbstractFloat} end

"""
    ZeroGordonNonlinearity{T}()

Reaction-free Gordon nonlinearity, `N(u) = 0`. This is mainly useful for
checking that the `(phi, Vx, Vy)` part of `gordon_rhs!` agrees with the wave
solver.
"""
struct ZeroGordonNonlinearity{T<:AbstractFloat} <: AbstractGordonNonlinearity{T} end
ZeroGordonNonlinearity(::Type{T}=Float64) where T<:AbstractFloat = ZeroGordonNonlinearity{T}()

"""
    KleinGordonMass(mass)

Klein-Gordon reaction `N(u) = mass^2 * u`.
"""
struct KleinGordonMass{T<:AbstractFloat} <: AbstractGordonNonlinearity{T}
    mass_sq::T
end
KleinGordonMass(mass::Real) = KleinGordonMass{typeof(float(mass))}(float(mass)^2)

"""
    SineGordonNonlinearity([coefficient])

Sine-Gordon reaction `N(u) = coefficient * sin(u)`. The default coefficient is
one, corresponding to the standard sine-Gordon equation.
"""
struct SineGordonNonlinearity{T<:AbstractFloat} <: AbstractGordonNonlinearity{T}
    coefficient::T
end
SineGordonNonlinearity(coefficient::Real=1.0) =
    SineGordonNonlinearity{typeof(float(coefficient))}(float(coefficient))

"""
    GordonParams(cache; nonlinearity, speed, bc_type, bc_func, bc_dt_func,
                 source_func, c_sq_fourier, c_sq_annular, interface_pairs)

Parameters for `gordon_rhs!`. The state layout is expected to be
`PDEStateLayout(4, n_ann, [:u, :phi, :Vx, :Vy])`.

`bc_func(x, y, t)`, when provided, returns either `(u, phi, Vx, Vy)` or the
wave-compatible `(phi, Vx, Vy)` (scalars) at one boundary node. SAT penalties use only
`(phi, Vx, Vy)`. `bc_dt_func`, when provided, returns the time derivative of
`bc_func` in the same shape; it is used only for stage-consistent boundary
data (the `rk4_step!` default), and if `nothing` it is approximated
by a centered time difference of `bc_func`. `source_func`, when provided, is called as
`source_func(x, y, t, u, c_sq)` with the node position, `u` and `c²` at that node
and must return the source contribution to `phi_t` there.

All are evaluated **pointwise** (scalar arguments), so `gordon_rhs!` allocates
nothing. Functions written with `@.` work both pointwise and on arrays.
"""
struct GordonParams{T<:AbstractFloat,
                    WS<:AbstractWaveSpeed{T},
                    NL<:AbstractGordonNonlinearity{T}, G, GT, F} <: AbstractPDEParams{T}
    speed::WS
    nonlinearity::NL
    bc_type::BoundaryConditionType
    bc_func::G
    bc_dt_func::GT
    source_func::F
    interface_pairs::Union{Nothing, Vector{Tuple{Int,Int}}}
end

_convert_gordon_nl(::Type{T}, ::ZeroGordonNonlinearity) where T =
    ZeroGordonNonlinearity{T}()
_convert_gordon_nl(::Type{T}, nl::KleinGordonMass) where T =
    KleinGordonMass{T}(T(nl.mass_sq))
_convert_gordon_nl(::Type{T}, nl::SineGordonNonlinearity) where T =
    SineGordonNonlinearity{T}(T(nl.coefficient))

function GordonParams(cache::ProblemCache{T};
                      speed::Union{Nothing, AbstractWaveSpeed}=nothing,
                      nonlinearity::AbstractGordonNonlinearity=ZeroGordonNonlinearity(T),
                      bc_type::BoundaryConditionType=DIRICHLET_BC,
                      bc_func::Union{Nothing, Function}=nothing,
                      bc_dt_func::Union{Nothing, Function}=nothing,
                      source_func::Union{Nothing, Function}=nothing,
                      c_sq_fourier=nothing,
                      c_sq_annular=nothing,
                      interface_pairs=nothing) where T
    sp = isnothing(speed) ? _build_speed_from_matrices(T, cache, c_sq_fourier, c_sq_annular) : speed
    nl = _convert_gordon_nl(T, nonlinearity)
    return GordonParams{T, typeof(sp), typeof(nl), typeof(bc_func), typeof(bc_dt_func), typeof(source_func)}(
        sp, nl, bc_type, bc_func, bc_dt_func, source_func, interface_pairs)
end

"""
    KleinGordonParams(cache; mass=1.0, kwargs...)

Construct `GordonParams` for the Klein-Gordon equation with reaction
`N(u) = mass^2 * u`. All keyword arguments accepted by `GordonParams` are
forwarded.
"""
function KleinGordonParams(cache::ProblemCache{T}; mass::Real=1.0, kwargs...) where T
    return GordonParams(cache; nonlinearity=KleinGordonMass{T}(T(mass)^2), kwargs...)
end

"""
    SineGordonParams(cache; coefficient=1.0, kwargs...)

Construct `GordonParams` for the sine-Gordon equation with reaction
`N(u) = coefficient * sin(u)`. All keyword arguments accepted by
`GordonParams` are forwarded.
"""
function SineGordonParams(cache::ProblemCache{T}; coefficient::Real=1.0, kwargs...) where T
    return GordonParams(cache; nonlinearity=SineGordonNonlinearity{T}(T(coefficient)), kwargs...)
end

# --------------------------------------------------------------------------
# Small typed helpers
# --------------------------------------------------------------------------

# c² at one node: `loc` is the annulus index k, or `nothing` for the Cartesian grid
@inline _c_sq_point(::UnitSpeed{T}, ::Any, ::Int) where T = one(T)
@inline _c_sq_point(sp::StoredWaveSpeed, ::Nothing, i::Int) = _at(sp.c_sq_fourier, i)
@inline _c_sq_point(sp::StoredWaveSpeed, k::Int, i::Int) = _at(sp.c_sq_annular[k], i)

_subtract_reaction_f!(::Any, ::ZeroGordonNonlinearity, ::Any, ::Any) = nothing
function _subtract_reaction_f!(dphi, nl::KleinGordonMass, u, active)
    @. dphi -= nl.mass_sq * u * active
    return nothing
end
function _subtract_reaction_f!(dphi, nl::SineGordonNonlinearity, u, active)
    @. dphi -= nl.coefficient * sin(u) * active
    return nothing
end

_subtract_reaction_ann!(::Any, ::ZeroGordonNonlinearity, ::Any) = nothing
function _subtract_reaction_ann!(dphi, nl::KleinGordonMass, u)
    @. dphi -= nl.mass_sq * u
    return nothing
end
function _subtract_reaction_ann!(dphi, nl::SineGordonNonlinearity, u)
    @. dphi -= nl.coefficient * sin(u)
    return nothing
end

function _gordon_wave_bc_values(vals)
    n = length(vals)
    n == 4 && return vals[2], vals[3], vals[4]
    n == 3 && return vals[1], vals[2], vals[3]
    throw(ArgumentError("Gordon bc_func must return (u, phi, Vx, Vy) or (phi, Vx, Vy)"))
end

# --------------------------------------------------------------------------
# Gordon hooks for the shared wave kernel (wave_kernel.jl)
# --------------------------------------------------------------------------

_wave_offset(::GordonParams) = 1
_wave_bc_triplet(::GordonParams, vals) = _gordon_wave_bc_values(vals)

@inline _reaction_ann!(dphi, gp::GordonParams, state, k) =
    _subtract_reaction_ann!(dphi, gp.nonlinearity, annular_field(state, 1, k))
@inline _reaction_f!(dphi, gp::GordonParams, state, active) =
    _subtract_reaction_f!(dphi, gp.nonlinearity, fourier_field(state, 1), active)

@inline _source_point(gp::GordonParams, x, y, t, state, k::Int, i::Int) =
    gp.source_func(x, y, t, @inbounds(annular_field(state, 1, k)[i]), _c_sq_point(gp.speed, k, i))
@inline _source_point(gp::GordonParams, x, y, t, state, ::Nothing, i::Int) =
    gp.source_func(x, y, t, @inbounds(fourier_field(state, 1)[i]), _c_sq_point(gp.speed, nothing, i))

# u_t = φ  (active Cartesian nodes; every annular node)
function _displacement_rhs!(dstate, state, cache, ::GordonParams)
    du_F = fourier_field(dstate, 1); phi_F = fourier_field(state, 2)
    @. du_F = cache.masks.active_cartesian * phi_F
    for k in 1:n_annular_grids(cache)
        annular_field(dstate, 1, k) .= annular_field(state, 2, k)
    end
    return nothing
end

# --------------------------------------------------------------------------
# RHS
# --------------------------------------------------------------------------

"""
    gordon_rhs!(dstate, state, cache, ws, gp::GordonParams, t; pml=NoPML{T}()) -> dstate

Evaluate the apodized RHS for Klein-Gordon and sine-Gordon systems with state
fields `(u, phi, Vx, Vy)`. The `(phi, Vx, Vy)` part is the same operator as
`wave_rhs!` (shared kernel `_wave_family_rhs!`, `wave_kernel.jl`); the Gordon
additions are the local equation `u_t = phi` and the reaction/source terms in
`phi_t`.

`t` is a plain time or the `StageBoundaryTime` that `rk4_step!` passes by
default; in the latter case `gp.bc_func` is evaluated stage-consistently and
sources use `stage_time(t)`.

# PML

Passing `pml::PMLParams` (from `build_pml_params`) adds the ADE-PML of
`wave_rhs!` to the `(phi, V)` block, with state
`PDEStateLayout(6, n_ann, [:u, :phi, :Vx, :Vy, :qx, :qy])` and
`RHSWorkspace(cache, 5)` or larger:

```
∂u/∂t  = phi
∂phi/∂t = -c²(∂Vₓ/∂x + ∂V_y/∂y + qₓ + q_y) - N(u) + S
∂Vₓ/∂t = -∂phi/∂x - σₓ·Vₓ
∂V_y/∂t = -∂phi/∂y - σ_y·V_y
∂qₓ/∂t = -σₓ·(∂Vₓ/∂x + qₓ)
∂q_y/∂t = -σ_y·(∂V_y/∂y + q_y)
```

The PML stretches only the spatial derivatives of the linear `(phi, V)`
operator. For Klein-Gordon that is the usual complex-coordinate stretching,
but waves near the mass gap (small group velocity) are absorbed slowly. For
sine-Gordon the layer is only approximate (the nonlinearity is not
stretched); it still damps outgoing energy.

Without a PML, 4 fields and `RHSWorkspace(cache, 3)` suffice. Too-small
layouts throw an `ArgumentError`.
"""
function gordon_rhs!(dstate::PDEState{T}, state::PDEState{T},
                     cache::ProblemCache{T}, ws::RHSWorkspace{T},
                     gp::GordonParams{T}, t::Union{Real, StageBoundaryTime};
                     pml::Union{NoPML{T}, PMLParams{T}} = NoPML{T}()) where T
    return _wave_family_rhs!(dstate, state, cache, ws, gp, t, pml, "gordon_rhs!")
end
