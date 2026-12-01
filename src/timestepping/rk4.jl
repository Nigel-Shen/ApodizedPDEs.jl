# --------------------------------------------------------------------------
# Classical RK4 time integrator
# --------------------------------------------------------------------------

"""
    RK4Cache{T<:AbstractFloat}

Preallocated scratch space for one RK4 step. Avoids allocations in the
time loop by reusing `k1, k2, k3, k4` and `tmp` state buffers.
"""
struct RK4Cache{T<:AbstractFloat}
    k1::PDEState{T}
    k2::PDEState{T}
    k3::PDEState{T}
    k4::PDEState{T}
    tmp::PDEState{T}
end

"""
    RK4Cache(state::PDEState{T}) where T

Allocate an `RK4Cache` with the same layout and sizes as `state`.
"""
function RK4Cache(state::PDEState{T}) where T
    return RK4Cache{T}(
        similar(state), similar(state), similar(state), similar(state),
        similar(state)
    )
end

"""
    StageBoundaryTime{S<:AbstractFloat}

Where to evaluate time-dependent boundary data for one Runge-Kutta stage so
that it is consistent with the stage values of the interior solution:

    g_stage = g(t_base) + weight * ∂g/∂t(t_rate)

Evaluating `g(tₙ + cᵢ Δt)` directly at each stage time is only first-order
consistent with the stage solution (classical RK4 has stage order 1). With
stiff boundary penalties (SAT lifts ∝ M², Legendre derivatives ∝ M²) this
produces a temporal error concentrated at the physical boundary whose constant
grows like (Δt ρ)², i.e. like M⁴ at fixed Δt. Using the stage values that the
RK scheme itself would produce for the ODE `d/dt(Bu) = ∂g/∂t` removes it
(Carpenter, Gottlieb, Abarbanel & Don 1995; Pathria 1997). For classical RK4:

| stage | stage time | `t_base` | `weight` | `t_rate` |
|-------|------------|----------|----------|----------|
| 1     | tₙ         | tₙ       | 0        | tₙ       |
| 2     | tₙ + Δt/2  | tₙ       | Δt/2     | tₙ       |
| 3     | tₙ + Δt/2  | tₙ       | Δt/2     | tₙ + Δt/2 |
| 4     | tₙ + Δt    | tₙ       | Δt       | tₙ + Δt/2 |

Only the first time derivative of the boundary data is needed. For data that
is linear in time this reproduces `g(tₙ + cᵢ Δt)` exactly.

A `StageBoundaryTime` also identifies the stage: its stage time is
`t_base + weight` (= `tₙ + cᵢ Δt`, see [`stage_time`](@ref)). `rk4_step!` passes
it as the time argument of `rhs!`. `StageBoundaryTime(t)` (weight 0) is plain
evaluation at time `t`.
"""
struct StageBoundaryTime{S<:AbstractFloat}
    t_base::S
    weight::S
    t_rate::S
end

StageBoundaryTime(t_base::Real, weight::Real, t_rate::Real) =
    StageBoundaryTime(promote(float(t_base), float(weight), float(t_rate))...)
StageBoundaryTime(t::Real) = StageBoundaryTime(t, zero(t), t)

"""
    stage_time(t) -> Real

Stage time of an RHS time argument: `t` itself for a plain number, and
`t_base + weight` (= `tₙ + cᵢ Δt`) for a `StageBoundaryTime`. Use it in an RHS
closure that needs the numeric time (sources, forcing), since `rk4_step!`
passes a `StageBoundaryTime` by default.
"""
stage_time(t::Real) = t
stage_time(s::StageBoundaryTime) = s.t_base + s.weight

"""
    stage_boundary_value(g, g_t, x, y, s::StageBoundaryTime)
    stage_boundary_value(g, g_t, x, y, t::Real)

Stage-consistent boundary value `g(x, y, s.t_base) + s.weight * g_t(x, y, s.t_rate)`.
For a plain time `t::Real` (`rk4_step!(...; stage_bc=false)`, or a direct RHS
call) this is just `g(x, y, t)`.

`g_t` is the time derivative `∂g/∂t(x, y, t)`. Pass `g_t = nothing` to
approximate it by a centered difference of `g` in time; its O(eps^(2/3))
error is multiplied by `weight ≤ Δt`, so this is accurate to roughly machine
precision for any smooth `g`.

`g` may return a scalar (pointwise data, as in advection), an array, or a
tuple of scalars/arrays (vectorized data such as the wave `(ϕ, Vₓ, V_y)`
boundary values); `g_t` must then return the same shape.
"""
@inline function stage_boundary_value(g, g_t, x, y, s::StageBoundaryTime)
    iszero(s.weight) && return g(x, y, s.t_base)
    return _bc_lincomb(one(s.weight), g(x, y, s.t_base),
                       s.weight, _boundary_time_derivative(g, g_t, x, y, s.t_rate))
end

@inline stage_boundary_value(g, g_t, x, y, t::Real) = g(x, y, t)

@inline _boundary_time_derivative(g, g_t, x, y, τ) = g_t(x, y, τ)

@inline function _boundary_time_derivative(g, ::Nothing, x, y, τ)
    δ = cbrt(eps(typeof(τ))) * max(one(τ), abs(τ))
    tp = τ + δ
    tm = τ - δ
    inv_h = inv(tp - tm)
    return _bc_lincomb(inv_h, g(x, y, tp), -inv_h, g(x, y, tm))
end

# α·a + β·b for scalar, array, or tuple-valued boundary data
@inline _bc_lincomb(α, a::Number, β, b::Number) = α * a + β * b
@inline _bc_lincomb(α, a::AbstractArray, β, b::AbstractArray) = @. α * a + β * b
@inline _bc_lincomb(α, a::Tuple, β, b::Tuple) =
    map((ai, bi) -> _bc_lincomb(α, ai, β, bi), a, b)

"""
    rk4_step!(state::PDEState{T}, rhs!, cache::RK4Cache{T}, t::Real, dt::Real;
              stage_bc::Bool=true) where T

Advance `state` by one classical RK4 step of size `dt`.

`rhs!(dstate, state, τ)` must compute the right-hand side in-place into
`dstate`. The function modifies `state` in-place.

The RK4 formula:
```
k1 = rhs(state, t)
k2 = rhs(state + 0.5*dt*k1, t + 0.5*dt)
k3 = rhs(state + 0.5*dt*k2, t + 0.5*dt)
k4 = rhs(state + dt*k3, t + dt)
state += (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
```

By default (`stage_bc=true`) the time argument `τ` is a
[`StageBoundaryTime`](@ref). The built-in RHS functions (`advection_rhs!`,
`wave_rhs!`, `gordon_rhs!`) accept it directly: they evaluate time-dependent
boundary data stage-consistently with [`stage_boundary_value`](@ref), and
sources at [`stage_time(τ)`](@ref stage_time). This removes the
boundary-localized RK4 error that otherwise grows like M⁴ at fixed `dt`. So a
closure that just forwards the time works as is:

    rhs!(ds, s, τ) = wave_rhs!(ds, s, cache, ws, wp, τ)
    rk4_step!(state, rhs!, rk4, t, dt)

A custom RHS that needs the numeric time should call `stage_time(τ)`.

`stage_bc=false` passes the plain stage time `tₙ + cᵢ Δt` instead, so boundary
data are evaluated directly at the stage times. This is kept for comparison.
"""
function rk4_step!(state::PDEState{T}, rhs!, cache::RK4Cache{T},
                   t::Real, dt::Real; stage_bc::Bool=true) where T
    t_half = t + dt / 2
    t_full = t + dt

    # k1 = rhs(state, t)
    _rk4_stage_rhs!(rhs!, cache.k1, state, t, stage_bc, t, zero(dt), t)

    # tmp = state + 0.5*dt*k1;  k2 = rhs(tmp, t + 0.5*dt)
    @inbounds for i in eachindex(state.fields)
        cache.tmp.fields[i] .= state.fields[i] .+ (T(dt) / 2) .* cache.k1.fields[i]
    end
    _rk4_stage_rhs!(rhs!, cache.k2, cache.tmp, t_half, stage_bc, t, dt / 2, t)

    # tmp = state + 0.5*dt*k2;  k3 = rhs(tmp, t + 0.5*dt)
    @inbounds for i in eachindex(state.fields)
        cache.tmp.fields[i] .= state.fields[i] .+ (T(dt) / 2) .* cache.k2.fields[i]
    end
    _rk4_stage_rhs!(rhs!, cache.k3, cache.tmp, t_half, stage_bc, t, dt / 2, t_half)

    # tmp = state + dt*k3;  k4 = rhs(tmp, t + dt)
    @inbounds for i in eachindex(state.fields)
        cache.tmp.fields[i] .= state.fields[i] .+ T(dt) .* cache.k3.fields[i]
    end
    _rk4_stage_rhs!(rhs!, cache.k4, cache.tmp, t_full, stage_bc, t, dt, t_half)

    # state += (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
    dt6 = T(dt) / 6
    @inbounds for i in eachindex(state.fields)
        state.fields[i] .+= dt6 .* (cache.k1.fields[i] .+ 2 .* cache.k2.fields[i]
                                     .+ 2 .* cache.k3.fields[i] .+ cache.k4.fields[i])
    end
    return state
end

# One RK4 stage evaluation: the time argument is the stage's StageBoundaryTime
# (`stage_bc=true`) or its plain stage time `t_stage` (`stage_bc=false`).
@inline function _rk4_stage_rhs!(rhs!, dstate, s, t_stage, stage_bc::Bool,
                                 t_base, weight, t_rate)
    if stage_bc
        rhs!(dstate, s, StageBoundaryTime(t_base, weight, t_rate))
    else
        rhs!(dstate, s, t_stage)
    end
    return nothing
end
