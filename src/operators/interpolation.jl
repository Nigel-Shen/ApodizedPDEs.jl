# --------------------------------------------------------------------------
# FINUFFT-based interpolation between Fourier and annular domains
# --------------------------------------------------------------------------

# Backend tag for dispatch between CPU (finufft) and GPU (cufinufft) plans
abstract type NUFFTBackend end
struct CPU_NUFFT <: NUFFTBackend end
struct GPU_NUFFT <: NUFFTBackend end

"""
    auto_upsampfac(tol, Nx, Ny) -> Union{Nothing, Float64}

NUFFT oversampling factor σ tuned for the requested tolerance and Cartesian
resolution (calibrated on the elliptic branch against `1e-15`/σ=2 references):

- `tol ≥ 1e-9`: `1.25` — the cheap low-accuracy regime.
- `tol < 1e-9` and `max(Nx, Ny) ≥ 256`: `1.6` — smaller fine FFT than σ=2
  while still meeting the tolerance (σ=1.25 clips the kernel width here).
- otherwise: `nothing`, i.e. FINUFFT's own automatic choice.
"""
function auto_upsampfac(tol::Real, Nx::Integer, Ny::Integer)
    tol >= 1e-9 && return 1.25
    max(Nx, Ny) >= 256 && return 1.6
    return nothing
end

function _resolve_upsampfac(upsampfac, tol, Nx, Ny)
    upsampfac === :auto && return auto_upsampfac(tol, Nx, Ny)
    upsampfac === nothing && return nothing
    upsampfac isa Real && isfinite(upsampfac) && upsampfac > 1 ||
        throw(ArgumentError("upsampfac must be :auto, nothing, or a finite value > 1"))
    return Float64(upsampfac)
end

# Build a CPU type-2 (F2L) / type-1 (L2F) FINUFFT plan pair on the given points.
# `upsampfac=nothing` leaves FINUFFT's default; `nthreads=0` its OpenMP default.
function _cpu_nufft_plans(modes, xi, eta, tol; upsampfac=nothing, nthreads::Integer=0,
                          fftw_flags::Integer=FFTW.MEASURE, ntrans::Integer=1)
    opts = upsampfac === nothing ?
        (; modeord=1, nthreads=Int(nthreads), fftw=Int(fftw_flags)) :
        (; modeord=1, nthreads=Int(nthreads), fftw=Int(fftw_flags), upsampfac=Float64(upsampfac))
    return _preserving_fftw_threads() do
        plan_F2L = finufft_makeplan(2, modes, +1, Int(ntrans), Float64(tol); opts...)
        finufft_setpts!(plan_F2L, xi, eta)
        plan_L2F = finufft_makeplan(1, modes, -1, Int(ntrans), Float64(tol); opts...)
        finufft_setpts!(plan_L2F, xi, eta)
        return plan_F2L, plan_L2F
    end
end

"""
    BatchedInterpolationPlans{T<:AbstractFloat, B<:NUFFTBackend}

Precomputed NUFFT plans for transferring data between the Fourier (Cartesian)
domain and the collocation points of **all** annular grids in a
`CompositeGrid`. Every annulus's non-uniform points are concatenated into a
single FINUFFT plan pair, so each transfer across all annuli is **one NUFFT
call** per direction (for one field, or for `ntrans_vec` fields at once). A single annulus is simply a batch of one.

The `B` type parameter selects the compute backend:
- `CPU_NUFFT`: FINUFFT (default, always available)
- `GPU_NUFFT`: cuFINUFFT (requires `using CUDA`; see `build_batched_interpolation_gpu`)

The F2L direction evaluates a Fourier field at annular collocation points.
The L2F direction is the mass-weighted adjoint of F2L, projecting annular
fields back to Fourier coefficients (an adjoint, not an inverse).

`u_hat_full` arguments are **full** `(Nx, Ny)` FFT coefficients in standard
FFT layout (use `rfft_to_fft!` to expand from rfft format).

# Fields
- `plan_F2L`: Type-2 NUFFT (`ntrans = 1`) — uniform Fourier coefficients → all non-uniform points
- `plan_L2F`: Type-1 NUFFT (`ntrans = 1`) — all non-uniform points → uniform Fourier coefficients
- `plan_F2L_vec`, `plan_L2F_vec`: the same transfers for `ntrans_vec` fields in
  one call (FINUFFT `ntrans`), or `nothing` when not built (`ntrans_vec == 0`)
- `ntrans_vec`: number of fields transferred by the vectorized plans
- `Nx`, `Ny`: Cartesian (Fourier) grid size
- `n_ann`: number of annular grids
- `offsets`: 1-based start index in the flat concatenated buffer for annulus `k`
- `Nthetas`, `Ms`: azimuthal/radial sizes per annulus
- `W`: quadrature weights of each annulus for L2F (the grids' own `quad_weights`, not copies)
- `scale_F2L`, `scale_L2F`: normalization constants

Use `fourier_to_all_annular!` / `all_annular_to_fourier!` for in-place
(hot-path) execution and `fourier_to_all_annular` / `all_annular_to_fourier`
for allocating convenience calls. The in-place functions pick the plan pair from
the number of fields passed: one field uses `plan_F2L`/`plan_L2F`, and
`ntrans_vec` fields (a 3-D `(Nx, Ny, ntrans_vec)` spectrum) the vectorized pair.

`P` is the backend's plan type (`finufft_plan{Float64}` on the CPU) and `PV`
that of the vectorized plans (`P` or `Nothing`).
"""
struct BatchedInterpolationPlans{T<:AbstractFloat, B<:NUFFTBackend, P, PV}
    backend::B
    plan_F2L::P         # type-2 plan, one field (all annuli concatenated)
    plan_L2F::P         # type-1 plan, one field (all annuli concatenated)
    plan_F2L_vec::PV    # type-2 plan, ntrans_vec fields, or nothing
    plan_L2F_vec::PV    # type-1 plan, ntrans_vec fields, or nothing
    ntrans_vec::Int
    Nx::Int
    Ny::Int
    n_ann::Int
    offsets::Vector{Int}    # offsets[k]: 1-based start index in flat buffer for annulus k
    Nthetas::Vector{Int}
    Ms::Vector{Int}
    W::Vector{Matrix{T}}    # W[k] === grid.annular_grids[k].quad_weights
    scale_F2L::T
    scale_L2F::T
end

# All annular collocation points of `grid`, concatenated (column-major within each
# annulus) and scaled to the NUFFT period [0, 2π), with quadrature weights and
# per-annulus offsets/sizes. Shared by the CPU and GPU plan builders.
function _nufft_points(grid::CompositeGrid{T}) where T
    cart = grid.cartesian
    Nx, Ny = cart.Nx, cart.Ny
    Lx = T(Nx) * cart.dx
    Ly = T(Ny) * cart.dy
    x0 = cart.x[1]
    y0 = cart.y[1]

    n_ann = length(grid.annular_grids)
    xi_all  = Float64[]
    eta_all = Float64[]
    W       = Matrix{T}[]
    offsets = Vector{Int}(undef, n_ann)
    Nthetas = Vector{Int}(undef, n_ann)
    Ms      = Vector{Int}(undef, n_ann)

    for k in 1:n_ann
        ann = grid.annular_grids[k]
        X = ann.metric.X   # Ntheta × M
        Y = ann.metric.Y
        Ntheta, M = size(X)

        offsets[k] = length(xi_all) + 1
        Nthetas[k] = Ntheta
        Ms[k]      = M

        append!(xi_all,  vec(Float64(2π) .* (X .- x0) ./ Lx))
        append!(eta_all, vec(Float64(2π) .* (Y .- y0) ./ Ly))
        push!(W, ann.quad_weights)
    end
    scale_F2L = T(1) / T(Nx * Ny)
    scale_L2F = T(Nx * Ny) / (Lx * Ly)
    return (; Nx, Ny, n_ann, xi_all, eta_all, W, offsets, Nthetas, Ms,
              scale_F2L, scale_L2F)
end

# Assemble `BatchedInterpolationPlans` from the `_nufft_points` result and the
# backend's (type-2, type-1) plan pairs; `vec_plans` is `(nothing, nothing)`
# when no vectorized pair is built. Shared by the CPU and GPU builders.
_batched_plans(backend::NUFFTBackend, pts, ::Type{T}, plans, vec_plans, ntrans_vec::Integer) where T =
    BatchedInterpolationPlans(
        backend, plans[1], plans[2], vec_plans[1], vec_plans[2], Int(max(ntrans_vec, 0)),
        pts.Nx, pts.Ny, pts.n_ann, pts.offsets, pts.Nthetas, pts.Ms, pts.W,
        pts.scale_F2L, pts.scale_L2F)

"""
    build_batched_interpolation(grid::CompositeGrid{T}; tol=1e-14, upsampfac=:auto,
                                nthreads=0, fftw_flags=FFTW.MEASURE,
                                ntrans_vec=0) where T

Build a single pair of FINUFFT plans covering all annular grids in `grid`.
All non-uniform points (physical annular coordinates scaled to `[0, 2π)`) are
concatenated and registered with `finufft_setpts!` once.

- `upsampfac=:auto` picks the oversampling via `auto_upsampfac(tol, Nx, Ny)`;
  pass `nothing` for FINUFFT's default or an explicit value `> 1`.
- `nthreads=0` keeps FINUFFT's OpenMP default; a positive value fixes the
  native thread count of these plans only.
- `fftw_flags=FFTW.MEASURE` measures FINUFFT's internal FFT once at setup,
  which pays off over the many repeated transfers of a time loop.
- `ntrans_vec > 0` also builds a vectorized plan pair that transfers
  `ntrans_vec` fields per call (e.g. 3 for the wave system's ϕ, Vₓ, V_y).

Returns a `BatchedInterpolationPlans{T, CPU_NUFFT}`.
"""
function build_batched_interpolation(grid::CompositeGrid{T}; tol::Real=1e-14,
                                     upsampfac=:auto, nthreads::Integer=0,
                                     fftw_flags::Integer=FFTW.MEASURE,
                                     ntrans_vec::Integer=0) where T
    pts = _nufft_points(grid)
    modes = [pts.Nx, pts.Ny]
    over = _resolve_upsampfac(upsampfac, tol, pts.Nx, pts.Ny)
    plans = _cpu_nufft_plans(modes, pts.xi_all, pts.eta_all, tol;
                             upsampfac=over, nthreads, fftw_flags)
    vec_plans = ntrans_vec > 0 ?
        _cpu_nufft_plans(modes, pts.xi_all, pts.eta_all, tol;
                         upsampfac=over, nthreads, fftw_flags, ntrans=ntrans_vec) :
        (nothing, nothing)
    return _batched_plans(CPU_NUFFT(), pts, T, plans, vec_plans, ntrans_vec)
end

# Fields moved per vectorized NUFFT call by the wave-family solvers: (ϕ, Vₓ, V_y)
const WAVE_NTRANS = 3

# Add vectorized (`ntrans`) plans on the same points to existing CPU plans.
function _with_vec_plans(plans::BatchedInterpolationPlans{T, CPU_NUFFT}, grid::CompositeGrid{T},
                         ntrans::Integer; tol::Real, upsampfac=nothing, nthreads::Integer=0,
                         fftw_flags::Integer=FFTW.MEASURE) where T
    ntrans > 0 || return plans
    pts = _nufft_points(grid)
    vec_plans = _cpu_nufft_plans([pts.Nx, pts.Ny], pts.xi_all, pts.eta_all, tol;
                                 upsampfac, nthreads, fftw_flags, ntrans)
    return _batched_plans(plans.backend, pts, T, (plans.plan_F2L, plans.plan_L2F), vec_plans, ntrans)
end

# ======================================================================
#  In-place transfers: one or several fields per NUFFT call
# ======================================================================
#
# One field uses the `ntrans = 1` plans; `ntrans_vec` fields use the vectorized
# plans (FINUFFT `ntrans`). Both run through the same pack/unpack code, so the
# number of fields is only a choice of plan.

# Total number of annular points (all annuli), without allocating
_n_total(plans::BatchedInterpolationPlans) =
    plans.n_ann == 0 ? 0 : plans.offsets[end] - 1 + plans.Nthetas[end] * plans.Ms[end]

# Annular field `f` of annulus `k`: a list of one matrix per annulus holds a
# single field; a nested `[k][slot]` list (the `ws.annular_scratch` layout) holds
# the fields named by `fields`.
@inline _ann_slot(u::AbstractVector{<:AbstractMatrix}, k::Int, fields, f::Int) = u[k]
@inline _ann_slot(u::AbstractVector{<:AbstractVector{<:AbstractMatrix}}, k::Int, fields, f::Int) =
    u[k][fields[f]]

# Plans for `nf` fields per call: the scalar pair for one field, else the
# vectorized pair, which must have been built for exactly `nf` fields.
function _check_ntrans(plans::BatchedInterpolationPlans, nf::Int)
    nf == 1 && return nothing
    plans.plan_F2L_vec === nothing &&
        throw(ArgumentError("vectorized NUFFT plans were not built (ntrans_vec = 0)"))
    plans.ntrans_vec == nf ||
        throw(ArgumentError("plans transfer 1 or $(plans.ntrans_vec) fields per call, got $nf"))
    return nothing
end
@inline _plan_F2L(plans::BatchedInterpolationPlans, nf::Int) = nf == 1 ? plans.plan_F2L : plans.plan_F2L_vec
@inline _plan_L2F(plans::BatchedInterpolationPlans, nf::Int) = nf == 1 ? plans.plan_L2F : plans.plan_L2F_vec

# Argument checks shared by every backend; the messages are built only on error.
function _check_transfer(plans::BatchedInterpolationPlans, u_ann, u_hat_full, buf, nf::Int)
    _check_ntrans(plans, nf)
    (u_ann isa AbstractVector{<:AbstractMatrix} && nf != 1) &&
        _transfer_error("a list of one matrix per annulus holds 1 field, got fields of length $nf")
    length(u_ann) == plans.n_ann ||
        _transfer_error("expected $(plans.n_ann) annular entries, got $(length(u_ann))")
    length(u_hat_full) == plans.Nx * plans.Ny * nf ||
        _transfer_error("spectrum has size $(size(u_hat_full)), expected " *
                        "($(plans.Nx), $(plans.Ny))$(nf == 1 ? "" : " × $nf")")
    length(buf) == _n_total(plans) * nf ||
        _transfer_error("NUFFT buffer has length $(length(buf)), expected $(_n_total(plans) * nf)")
    return nothing
end
@noinline _transfer_error(msg) = throw(ArgumentError(msg))

# F2L unpack: annular field f ← real part of column f of `src` (N_total × nf), scaled
function _unpack_F2L!(u_ann, plans::BatchedInterpolationPlans{T}, src,
                      fields::NTuple{N, Int}) where {T, N}
    scale = plans.scale_F2L
    nt = _n_total(plans)
    for f in 1:N, k in 1:plans.n_ann
        u = _ann_slot(u_ann, k, fields, f)
        idx = (f - 1) * nt + plans.offsets[k] - 1
        @inbounds for j in 1:plans.Ms[k], i in 1:plans.Nthetas[k]
            idx += 1
            u[i, j] = T(real(src[idx])) * scale
        end
    end
    return u_ann
end

# L2F pack: column f of `buf` (N_total × nf) ← quadrature-weighted annular field f
function _pack_L2F!(buf, plans::BatchedInterpolationPlans, u_ann, fields::NTuple{N, Int}) where N
    nt = _n_total(plans)
    for f in 1:N, k in 1:plans.n_ann
        u = _ann_slot(u_ann, k, fields, f)
        W = plans.W[k]
        idx = (f - 1) * nt + plans.offsets[k] - 1
        @inbounds for j in 1:plans.Ms[k], i in 1:plans.Nthetas[k]
            idx += 1
            buf[idx] = ComplexF64(u[i, j] * W[i, j])
        end
    end
    return buf
end

"""
    fourier_to_all_annular!(u_ann, plans, u_hat_full, buf_out, fields=(1,))

In-place batched F2L: evaluate Fourier fields at the points of **all** annuli
with one type-2 NUFFT call.

- One field (`fields = (1,)`, the default): `u_hat_full` is a full `(Nx, Ny)`
  spectrum, `u_ann[k]` the `Nθ_k × M_k` result for annulus `k` (or `u_ann[k][1]`
  for a nested list), and `buf_out` a `ComplexF64` vector of length
  `N_total = ∑ Nθ_k·M_k`. Uses the `ntrans = 1` plans.
- `nf = length(fields) == plans.ntrans_vec` fields: `u_hat_full` is
  `(Nx, Ny, nf)`, field `f` lands in `u_ann[k][fields[f]]` (the
  `ws.annular_scratch` layout), and `buf_out` is `(N_total, nf)`. Uses the
  vectorized plans.
"""
function fourier_to_all_annular!(u_ann::AbstractVector,
                                  plans::BatchedInterpolationPlans{T, CPU_NUFFT},
                                  u_hat_full::AbstractArray{Complex{T}},
                                  buf_out::AbstractVecOrMat{ComplexF64},
                                  fields::NTuple{N, Int}=(1,)) where {T, N}
    _check_transfer(plans, u_ann, u_hat_full, buf_out, N)
    finufft_exec!(_plan_F2L(plans, N), u_hat_full, buf_out)
    return _unpack_F2L!(u_ann, plans, buf_out, fields)
end

"""
    all_annular_to_fourier!(u_hat_full, plans, u_ann, buf_in, fields=(1,))

In-place batched L2F: project annular fields of **all** annuli to full Fourier
spectra with one type-1 NUFFT call (contributions of all annuli accumulate).
The array layouts and the choice of plans are those of
[`fourier_to_all_annular!`](@ref): one field by default, or
`nf = plans.ntrans_vec` fields `u_ann[k][fields[f]]` into `u_hat_full[:, :, f]`.
"""
function all_annular_to_fourier!(u_hat_full::AbstractArray{Complex{T}},
                                  plans::BatchedInterpolationPlans{T, CPU_NUFFT},
                                  u_ann::AbstractVector,
                                  buf_in::AbstractVecOrMat{ComplexF64},
                                  fields::NTuple{N, Int}=(1,)) where {T, N}
    _check_transfer(plans, u_ann, u_hat_full, buf_in, N)
    _pack_L2F!(buf_in, plans, u_ann, fields)
    finufft_exec!(_plan_L2F(plans, N), buf_in, u_hat_full)
    u_hat_full .*= plans.scale_L2F
    return u_hat_full
end

# ======================================================================
#  Allocating convenience versions (any backend)
# ======================================================================

"""
    fourier_to_all_annular(plans, u_hat_full) -> Vector{Matrix{T}}

Allocating batched F2L: evaluate the Fourier field `u_hat_full` (full
`(Nx, Ny)` FFT coefficients) at the points of every annulus and return one
`Nθ_k × M_k` matrix per annulus. Use `fourier_to_all_annular!` in hot loops.
"""
function fourier_to_all_annular(plans::BatchedInterpolationPlans{T},
                                u_hat_full::AbstractMatrix{<:Number}) where T
    u_ann = [Matrix{T}(undef, plans.Nthetas[k], plans.Ms[k]) for k in 1:plans.n_ann]
    buf = Vector{ComplexF64}(undef, _n_total(plans))
    return fourier_to_all_annular!(u_ann, plans, Matrix{Complex{T}}(u_hat_full), buf)
end

"""
    all_annular_to_fourier(plans, u_ann_list) -> Matrix{Complex{T}}

Allocating batched L2F: project the annular fields `u_ann_list[k]` of every
annulus to full `(Nx, Ny)` Fourier coefficients. Use `all_annular_to_fourier!`
in hot loops.
"""
function all_annular_to_fourier(plans::BatchedInterpolationPlans{T},
                                u_ann_list::AbstractVector{<:AbstractMatrix}) where T
    length(u_ann_list) == plans.n_ann ||
        throw(ArgumentError("expected $(plans.n_ann) annular fields, got $(length(u_ann_list))"))
    u_hat_full = Matrix{Complex{T}}(undef, plans.Nx, plans.Ny)
    buf = Vector{ComplexF64}(undef, _n_total(plans))
    return all_annular_to_fourier!(u_hat_full, plans, [Matrix{T}(u) for u in u_ann_list], buf)
end
