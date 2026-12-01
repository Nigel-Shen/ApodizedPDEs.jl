# API Reference

Last updated: `2026-05-26`

Quick-reference for all exported structs, enums, and functions.

---

## Grid (`src/grid/`)

### boundary_curve.jl

```julia
struct FourierBoundaryCurve{T<:AbstractFloat}
    N::Int
    xhat::Vector{ComplexF64}; yhat::Vector{ComplexF64}
    x::Vector{T}; y::Vector{T}
    xs::Vector{T}; ys::Vector{T}       # dx/ds, dy/ds
    xss::Vector{T}; yss::Vector{T}     # d2x/ds2, d2y/ds2
    nx::Vector{T}; ny::Vector{T}       # outward normal
    phi::Vector{T}                     # speed |X_s|
    kappa::Vector{T}                   # signed curvature
end
```

| Function | Signature |
|----------|-----------|
| `fourier_wavenumbers` | `(N::Int) -> Vector{Int}` — `Int.(fftfreq(N, N))`, FFT order; the single wavenumber builder (any N) |
| `fourier_boundary_curve` | `(x_vals, y_vals; T=Float64) -> FourierBoundaryCurve{T}` |
| `fourier_boundary_curve` | `(f::Function, N; T=Float64, constant_speed=true, oversample=2) -> FourierBoundaryCurve{T}` |
| `constant_speed_nodes` | `(f::Function, N; T=Float64, oversample=4, newton_maxiter=20, newton_tol=1e-14) -> Vector{T}` |

### spectral_interp.jl

| Function | Signature |
|----------|-----------|
| `fourier_series_eval` | `(chat::AbstractVector{<:Complex}, s::AbstractVector, derivs=(0,)) -> Matrix{Complex{T}}` (length(s) × length(derivs)): trigonometric interpolant of the samples with DFT `chat` (FFT layout) and its derivatives at arbitrary points; one type-2 FINUFFT call (tol 1e-15) for Float32/64, direct summation otherwise. The Nyquist mode is split over ±N/2 |
| `evaluate_at` | `(curve::FourierBoundaryCurve{T}, s::Real) -> NamedTuple{(:x,:y,:xs,:ys,:xss,:yss,:nx,:ny,:phi,:kappa)}`; `(curve, s::AbstractVector)` returns the same fields as vectors (one NUFFT for all points) |
| `resample_fourier` | `(chat::Vector{ComplexF64}, N_old, N_new) -> Vector{ComplexF64}` |

### radial_basis.jl

```julia
abstract type AbstractRadialBasis{T<:AbstractFloat} end

abstract type LegendreNodeRule end           # GaussNodes() / LobattoNodes()

struct LegendreRadialBasis{T, Q<:LegendreNodeRule} <: AbstractRadialBasis{T}
    M::Int; rule::Q; nodes::Vector{T}; weights::Vector{T}
    DL::Matrix{T}              # modal differentiation
    forward::Matrix{T}         # collocation -> modes
    backward::Matrix{T}        # modes -> collocation
    D_nodal::Matrix{T}         # Gauss: backward * DL * forward; Lobatto: collocation diff matrix
    D_nodal_t::Matrix{T}       # transpose, for u * D_nodal_t
    lift_left::Vector{T}       # interpolation to xi=-1 (Lobatto: [1, 0, ..., 0])
    lift_right::Vector{T}      # interpolation to xi=+1 (Lobatto: [0, ..., 0, 1])
end

const LegendreGaussBasis{T}        = LegendreRadialBasis{T, GaussNodes}
const LegendreGaussLobattoBasis{T} = LegendreRadialBasis{T, LobattoNodes}
```

| Function | Signature |
|----------|-----------|
| `LegendreGaussBasis` | `(M; T=Float64, setup_precision=Double64) -> LegendreGaussBasis{T}` — matrices assembled in `setup_precision`, rounded to `T` |
| `LegendreGaussLobattoBasis` | `(M; T=Float64, setup_precision=Double64) -> LegendreGaussLobattoBasis{T}` |
| `nodal_derivative` | `(basis::LegendreRadialBasis) -> Matrix{T}` |

### spatial_hash.jl

```julia
struct BoundaryHash{T<:AbstractFloat}
    cell_size::T; x_min::T; y_min::T
    ncells_x::Int; ncells_y::Int
    node_indices::Vector{Int}   # CSR storage
    cell_start::Vector{Int}
end
```

| Function | Signature |
|----------|-----------|
| `build_hash` | `(curve::FourierBoundaryCurve{T}, cell_size) -> BoundaryHash{T}` |
| `query_nearest` | `(hash, curve, qx, qy) -> (nearest_index::Int, dist2::T)` |

### annular_domain.jl

```julia
@enum AnnularSide::Int8  INTERIOR_SIDE=-1  EXTERIOR_SIDE=1

struct AnnularDomain{T, RB<:AbstractRadialBasis{T}}
    curve::FourierBoundaryCurve{T}
    R::T; Rmax::T
    basis::RB; Ntheta::Int; side::AnnularSide
end
```

| Function | Signature |
|----------|-----------|
| `AnnularDomain` | `(curve, basis; R_factor=2/3, Rmax=nothing, Ntheta=curve.N, side=INTERIOR_SIDE)` |
| `annular_width` | `(curve; R_factor=2/3, Rmax=nothing, side=INTERIOR_SIDE) -> (; R, Rmax)` — width from curvature only, no basis needed |
| `radial_mapping` | `(R::T, side::AnnularSide, xi::T) -> T` |
| `radial_nodes` | `(domain::AnnularDomain{T}) -> Vector{T}` |

### annular_metric.jl

```julia
struct AnnularMetric{T<:AbstractFloat}
    X::Matrix{T}; Y::Matrix{T}                           # physical positions (Ntheta x M)
    Jxi_x::Matrix{T}; Jxi_y::Matrix{T}                   # contravariant metric
    Jeta_x::Matrix{T}; Jeta_y::Matrix{T}
    J::Matrix{T}                                          # Jacobian determinant
    Jxi_x_boundary::Vector{T}; Jxi_y_boundary::Vector{T}; J_boundary::Vector{T}
    Jxi_x_interface::Vector{T}; Jxi_y_interface::Vector{T}; J_interface::Vector{T}
end
```

| Function | Signature |
|----------|-----------|
| `compute_metric` | `(domain::AnnularDomain{T, <:LegendreRadialBasis}; setup_precision=Double64) -> AnnularMetric{T}` |

### annular_grid.jl

```julia
struct AnnularGrid{T, RB<:AbstractRadialBasis{T}}
    domain::AnnularDomain{T, RB}; metric::AnnularMetric{T}
    eta::Vector{T}; r_nodes::Vector{T}
    x_curve::Vector{T}; y_curve::Vector{T}
    nx_curve::Vector{T}; ny_curve::Vector{T}; phi_curve::Vector{T}
    quad_weights::Matrix{T}   # W = J .* wLeg' .* 2π/Nθ, assembled in setup precision
end
```

| Function | Signature |
|----------|-----------|
| `AnnularGrid` | `(domain::AnnularDomain{T, <:LegendreRadialBasis}; setup_precision=Double64) -> AnnularGrid` |

### cartesian_grid.jl

```julia
struct CartesianSpec{T<:AbstractFloat}
    Nx::Int; Ny::Int; x::Vector{T}; y::Vector{T}; dx::T; dy::T
end
```

| Function | Signature |
|----------|-----------|
| `CartesianSpec` | `(x::AbstractVector{T}, y::AbstractVector{T})` |
| `CartesianSpec` | `(Nx, Ny, Lx::T, Ly::T; center=(0,0))` |

### classify.jl

```julia
@enum PointCategory::UInt8  EXTERIOR=0  FAITHFUL=1  ANNULAR_BOUNDARY=2  ANNULAR_INTERFACE=3
is_annular(cat::PointCategory) -> Bool   # true for ANNULAR_BOUNDARY or ANNULAR_INTERFACE

struct AnnularPointData{T}
    indices::Vector{CartesianIndex{2}}; s::Vector{T}; r::Vector{T}
end

struct MultiDomainClassification{T}
    Nx::Int; Ny::Int
    category::Matrix{PointCategory}
    boundary_index::Matrix{Int16}
    normalized_dist::Matrix{T}          # |r|/R ∈ [0,1] for annular pts; -1 otherwise
    annular_data::Vector{AnnularPointData{T}}
    curve_interior::Vector{BitMatrix}   # [k][ix,jy] = true if inside curve k (used by build_wave_speed_field)
end
```

| Function | Signature |
|----------|-----------|
| `shifted_polygon` | `(curve, offset) -> (px, py)` |
| `winding_number` | `(poly_x, poly_y, qx, qy) -> Int` |
| `newton_find_closest!` | `(s_out, r_out, converged, qx, qy, s_init, curve; maxiter=10, tol=1e-13)` (curve evaluated with `fourier_series_eval`) |
| `classify_grid` | `(annular_grid, x_grid, y_grid; kwargs...) -> MultiDomainClassification{T}` |
| `classify_multi_grid` | `(annular_grids, x_grid, y_grid; safety_factor=2.0, newton_maxiter=10, newton_tol=1e-13) -> MultiDomainClassification{T}` |

### composite_grid.jl

```julia
struct CompositeGrid{T, RB<:AbstractRadialBasis{T}}
    cartesian::CartesianSpec{T}
    annular_grids::Vector{AnnularGrid{T, RB}}
    classification::MultiDomainClassification{T}
end
```

| Function | Signature |
|----------|-----------|
| `build_composite_grid` | `(cartesian, annular_grids; safety_factor=2.0, newton_maxiter=10, newton_tol=1e-13) -> CompositeGrid` |
| `build_composite_grid` | `(Lx, Ly, Nx, Ny, curves::Vector{FourierBoundaryCurve{T}}, sides::Vector{AnnularSide}; ntheta_ratio=2.0, R_factor=2/3, Rmax=nothing, center=(0,0), M_min=8, setup_precision=Double64, safety_factor=2.0, ...) -> CompositeGrid` — auto-computes Nθ and M from Nyquist sampling requirement |

---

## Operators (`src/operators/`)

### fourier_diff.jl

```julia
struct FourierDiffOps{T, PF, PI}
    Nx::Int; Ny::Int; Lx::T; Ly::T
    ikx::Vector{Complex{T}}; iky::Matrix{Complex{T}}; neg_ksq::Matrix{T}
    plan_fwd::PF; plan_inv::PI
    u_hat::Matrix{Complex{T}}; tmp_hat::Matrix{Complex{T}}; tmp_phys::Matrix{T}
end
```

| Function | Signature |
|----------|-----------|
| `build_fourier_diff` | `(Nx, Ny, Lx::T, Ly::T; flags=FFTW.MEASURE) -> FourierDiffOps{T}` |
| `build_fourier_diff` | `(cart::CartesianSpec{T}; kwargs...) -> FourierDiffOps{T}` |
| `forward!` | `(ops, u) -> ops.u_hat` |
| `forward!` | `(u_hat, ops, u) -> u_hat` |
| `inverse!` | `(u, ops, u_hat) -> u` (preserves `u_hat`) |
| `rfft_to_fft!` | `(u_full, ops, u_hat) -> u_full` |
| `rfft_to_fft!` | `(u_full, ops) -> u_full` (uses `ops.u_hat`) |
| `rfft_to_fft` | `(ops, u_hat) -> Matrix{Complex{T}}` |
| `fft_to_rfft!` | `(u_hat, ops, u_full) -> u_hat` |
| `∂x!` | `(du_hat, ops, u_hat)` — `du_hat .= ikx .* u_hat` |
| `∂x` | `(ops, u_hat) -> Matrix{Complex{T}}` |
| `∂y!` | `(du_hat, ops, u_hat)` — `du_hat .= iky .* u_hat` |
| `∂y` | `(ops, u_hat) -> Matrix{Complex{T}}` |
| `nabla_sq!` | `(du_hat, ops, u_hat)` |
| `div!` | `(du_hat, ops, fx_hat, fy_hat)` |
| `skew_advect!` | `(Su_hat, ops, ax, ay, u, fws::FourierWorkspace)` (variable velocity; physical `u`) |
| `skew_advect!` | `(Su_hat, ops, ax::Real, ay::Real, u_hat)` (constant velocity) |

### annular_diff.jl

```julia
struct AnnularDiffCache{T<:AbstractFloat, PF, PB}   # PF, PB: AbstractFFTs plan types
    plan_rfft1::PF           # rfft along dim 1
    plan_brfft1::PB          # unnormalized c2r (brfft) along dim 1
    ik::Vector{Complex{T}}   # i·k/Nθ, k = 0…Nθ/2 (Nyquist zeroed)
    hat::Matrix{Complex{T}}  # (Nθ÷2+1, M) scratch
    phys::Matrix{T}          # (Nθ, M) scratch; its type is the plans' array type
end
```

| Function | Signature |
|----------|-----------|
| `build_annular_diff_cache` | `(grid::AnnularGrid{T}; flags=FFTW.MEASURE) -> AnnularDiffCache{T, PF, PB}` |
| `diff_xi` | `(grid::AnnularGrid{T}, u::Matrix{T}) -> Matrix{T}` (wrapper of `diff_xi!`) |
| `diff_xi!` | `(result, grid, u) -> result` |
| `diff_eta` | `(grid::AnnularGrid{T}, u::Matrix{T}) -> Matrix{T}` (wrapper of `diff_eta!` with a temporary cache) |
| `diff_eta!` | `(result, grid, u, cache::AnnularDiffCache) -> result` |
| `annular_gradient!` | `(dux, duy, grid, u, diff_cache, scratch) -> (dux, duy)` — zero-allocation (`scratch`: ≥ 2 Nθ×M matrices); `(dux, duy, grid, u)` allocates the workspace |
| `annular_gradient` | `(grid, u) -> (dux, duy)` |
| `annular_divergence!` | `(result, grid, Vx, Vy, diff_cache, scratch) -> result` — zero-allocation (`scratch`: ≥ 4 Nθ×M matrices); `(result, grid, Vx, Vy)` allocates the workspace |
| `annular_divergence` | `(grid, Vx, Vy) -> Matrix{T}` |
| `annular_skew_advect!` | `(result, grid, ax, ay, u, diff_cache, scratch4, Vξ, Vη) -> result` (returns +S; `ax`, `ay` scalar or array) |
| `annular_skew_advect` | `(grid, ax, ay, u) -> Matrix{T}` |

### quadrature.jl

| Function | Signature |
|----------|-----------|
| `build_quadrature_weights` | `(grid::AnnularGrid{T}) -> Matrix{T}` (Ntheta x M, `W = J .* wLeg' .* 2pi/Ntheta`; a copy of `grid.quad_weights`, the only stored copy) |

### penalty.jl

| Function | Signature |
|----------|-----------|
| `extract_boundary` | `(grid, u::Matrix{T}) -> Vector{T}` (length Ntheta) |
| `extract_interface` | `(grid, u::Matrix{T}) -> Vector{T}` (length Ntheta) |
| `apply_penalty_boundary` | `(grid, flux::Vector{T}) -> Matrix{T}` (Ntheta x M) |
| `apply_penalty_interface` | `(grid, flux::Vector{T}) -> Matrix{T}` (Ntheta x M) |
| `extract_boundary!` / `extract_interface!` | `(out, grid, u) -> out` (not exported) |
| `apply_penalty_boundary!` / `apply_penalty_interface!` | `(pen_vol, grid, flux) -> pen_vol` — adds the lifted flux (not exported) |
| `extract_face` / `extract_face!` | `(grid, u, face)` / `(out, grid, u, face)` with `face = BoundaryFace()` or `InterfaceFace()` (not exported) |
| `apply_face_penalty` / `apply_face_penalty!` | `(grid, flux, face)` / `(pen_vol, grid, flux, face)` (not exported) |
| `face_data` | `(grid, face) -> AnnularFaceData` with fields `lift`, `sign`, `inv_mass`, `Jxi_x`, `Jxi_y` (not exported; references only, no allocation) |

Face selection (which ξ = ±1 face, lift vector, sign) is defined once in
`_face_lift` / `_face_sign` (annular_metric.jl); `face_data` bundles it with the
precomputed lift `s·ℓⱼ/(J[i,j]·wⱼ)` (`AnnularGrid.lift_boundary` /
`lift_interface`) and the face metric row, and every SAT kernel reads the face
through it. Allocating forms are wrappers of the in-place ones.

### advection/advection_penalty.jl

| Function | Signature |
|----------|-----------|
| `apply_advection_penalty_inplace!` | `(result, grid, u, Vξ, u_bc_bdy, u_bc_ifc, scratch_vecs::NTuple{6}, scratch_mat) -> result` — zero-allocation core (not exported) |
| `apply_advection_penalty!` | `(result, grid, ax, ay, u; u_bc_bdy=zeros, u_bc_ifc=zeros) -> result` (velocity matrices or scalars; wrapper of the core) |
| `apply_advection_penalty` | `(grid, ax, ay, u; kwargs...) -> Matrix{T}` |

### wave_penalty.jl

```julia
@enum BoundaryConditionType::UInt8  DIRICHLET_BC=0  NEUMANN_BC=1  ZERO_BC=2

struct WaveFaceBC{T}
struct WavePenaltyInput{T, A<:AbstractMatrix{T}, BB<:AbstractWaveFaceBC{T}, BI<:AbstractWaveFaceBC{T}}
struct WaveInterfaceInput{T, A<:AbstractMatrix{T}}
```

| Function | Signature |
|----------|-----------|
| `WavePenaltyInput` | `(grid, phi, Vx, Vy; bc_type_bdy, bc_type_ifc, c_bdy, c_ifc, phi_bc_bdy, Vx_bc_bdy, Vy_bc_bdy, skip_boundary=false)` |
| `apply_wave_penalty!` | `(div_pen, gradx_pen, grady_pen, grid, pin::WavePenaltyInput)` |
| `apply_wave_penalty` | `(grid, pin::WavePenaltyInput) -> (div_pen, gradx_pen, grady_pen)` |
| `apply_wave_interface_penalty!` | `(div_pen_ex, gradx_pen_ex, grady_pen_ex, div_pen_in, gradx_pen_in, grady_pen_in, grid_ex, grid_in, pin::WaveInterfaceInput)` |

### interpolation.jl

```julia
abstract type NUFFTBackend end
struct CPU_NUFFT <: NUFFTBackend end   # uses FINUFFT (always available)
struct GPU_NUFFT <: NUFFTBackend end   # uses cuFINUFFT (requires `using CUDA`)

# Single plan covering all annular grids (used by ProblemCache).
# A single annulus is a batch of one.
struct BatchedInterpolationPlans{T<:AbstractFloat, B<:NUFFTBackend, P, PV}
    backend::B
    plan_F2L::P; plan_L2F::P    # single NUFFT pair for all annuli concatenated
    plan_F2L_vec::PV; plan_L2F_vec::PV   # ntrans_vec fields per call, or nothing
    ntrans_vec::Int
    Nx::Int; Ny::Int            # Cartesian (Fourier) grid size
    n_ann::Int
    offsets::Vector{Int}        # 1-based start per annulus in flat buffer
    Nthetas::Vector{Int}; Ms::Vector{Int}
    W::Vector{Matrix{T}}        # per-annulus quadrature weights (references to grid.quad_weights)
    scale_F2L::T                # 1 / (Nx * Ny)
    scale_L2F::T                # Nx * Ny / (Lx * Ly)
end
```

| Function | Signature |
|----------|-----------|
| `auto_upsampfac` | `(tol, Nx, Ny) -> Union{Nothing,Float64}` — 1.25 for `tol ≥ 1e-9`; 1.6 for `max(Nx,Ny) ≥ 256`; else FINUFFT default |
| `build_batched_interpolation` | `(grid::CompositeGrid{T}; tol=1e-14, upsampfac=:auto, nthreads=0, fftw_flags=FFTW.MEASURE, ntrans_vec=0) -> BatchedInterpolationPlans{T, CPU_NUFFT}` — all annuli, one NUFFT pair (plus an `ntrans_vec` pair if > 0) |
| `build_batched_interpolation_gpu` | `(grid::CompositeGrid{T}; tol=1e-13) -> BatchedInterpolationPlans{T, GPU_NUFFT}` — GPU, via CUDA ext; includes the `ntrans = 3` pair |
| `fourier_to_all_annular!` | `(u_ann, plans::BatchedInterpolationPlans, u_hat_full, buf_out, fields=(1,))` — one type-2 NUFFT for all annuli. One field (default): `u_hat_full` is a full FFT `(Nx, Ny)`, `u_ann[k]` one matrix per annulus (or `u_ann[k][fields[1]]` for a nested list), `buf_out` length `N_total`; uses the `ntrans = 1` plans. `ntrans_vec` fields: `u_hat_full[:,:,f]` → `u_ann[k][fields[f]]`, `buf_out` `(N_total, ntrans_vec)`; uses the vectorized plans. Shape mismatches throw `ArgumentError` |
| `all_annular_to_fourier!` | `(u_hat_full, plans::BatchedInterpolationPlans, u_ann, buf_in, fields=(1,))` — one type-1 NUFFT for all annuli; same layouts and plan choice as F2L |
| `fourier_to_all_annular` | `(plans, u_hat_full) -> Vector{Matrix{T}}` — allocating; one matrix per annulus |
| `all_annular_to_fourier` | `(plans, u_ann_list) -> Matrix{Complex{T}}` — allocating; full FFT `(Nx, Ny)` output |

> **GPU note**: `build_batched_interpolation_gpu(grid)` lives in `ext/ApodizedPDEsCUDAExt.jl` and requires `using CUDA`. The GPU methods take host arrays (the transfer to the device happens inside `cufinufft_exec`).

---

## Heaviside / Masking (`src/heaviside/`)

### dpss.jl

| Function | Signature |
|----------|-----------|
| `dpss_taper` | `(N, bandwidth; T=Float64) -> Vector{T}` |

### smooth_step.jl

```julia
struct SmoothHeaviside{T<:AbstractFloat}
    cheb_coeffs::Vector{T}    # Chebyshev expansion coefficients
end
```

| Function | Signature |
|----------|-----------|
| `SmoothHeaviside` | `(; nw=8.0, N=384, M=56, T=Float64, exact_endpoints=true)`; `exact_endpoints` enforces `h(±1) ∈ {0,1}`, `h'(±1) = 0`, `h(x)+h(-x) = 1` to rounding |
| `(h::SmoothHeaviside)(x)` | callable, evaluates via Clenshaw recurrence for Chebyshev polynomials |

### masking.jl

```julia
struct DomainMasks{T<:AbstractFloat}
    H_cartesian::Matrix{T}
    H_annular::Vector{Matrix{T}}; G_annular::Vector{Matrix{T}}
    active_cartesian::Matrix{Bool}
end
```

| Function | Signature |
|----------|-----------|
| `build_masks` | `(grid::CompositeGrid{T}, h::SmoothHeaviside{T}) -> DomainMasks{T}` |

---

## Time Integration (`src/timestepping/`)

### state.jl

```julia
struct PDEStateLayout
    n_fields::Int; n_annular_grids::Int; field_names::Vector{Symbol}
end

struct PDEState{T<:AbstractFloat}
    fields::Vector{Matrix{T}}; layout::PDEStateLayout
end
```

| Function | Signature |
|----------|-----------|
| `PDEState` | `(layout, grid::CompositeGrid{T}) -> PDEState{T}` |
| `fourier_field` | `(state, i::Int) -> Matrix{T}` |
| `fourier_field` | `(state, name::Symbol) -> Matrix{T}` |
| `annular_field` | `(state, i::Int, k::Int) -> Matrix{T}` |
| `annular_field` | `(state, name::Symbol, k::Int) -> Matrix{T}` |
| `similar` | `(s::PDEState) -> PDEState` |
| `copy` | `(s::PDEState) -> PDEState` |
| `zero` | `(s::PDEState) -> PDEState` |
| `+` | `(a::PDEState, b::PDEState) -> PDEState` |
| `*` | `(alpha::Real, s::PDEState) -> PDEState` |

### rk4.jl

```julia
struct RK4Cache{T<:AbstractFloat}
    k1::PDEState{T}; k2::PDEState{T}; k3::PDEState{T}; k4::PDEState{T}; tmp::PDEState{T}
end
```

| Function | Signature |
|----------|-----------|
| `RK4Cache` | `(state::PDEState{T}) -> RK4Cache{T}` |
| `rk4_step!` | `(state, rhs!, cache, t, dt; stage_bc=true) -> state`; calls `rhs!(ds, s, τ)` with `τ::StageBoundaryTime` (stage-consistent boundary data); `stage_bc=false` passes the plain stage time instead (kept for comparison) |
| `StageBoundaryTime` | `(t_base, weight, t_rate)`; stage-consistent boundary time: `g(t_base) + weight * ∂g/∂t(t_rate)`; stage time `t_base + weight` |
| `stage_time` | `(t::Real) -> t`, `(s::StageBoundaryTime) -> s.t_base + s.weight` — numeric time of an RHS time argument |
| `stage_boundary_value` | `(g, g_t, x, y, stage::StageBoundaryTime)` or `(g, g_t, x, y, t::Real) = g(x, y, t)`; `g` may return a scalar, array, or tuple of arrays; `g_t=nothing` uses a centered time difference |

---

## Problem Assembly (`src/problems/`)

### problem_cache.jl

```julia
struct ProblemCache{T, RB<:AbstractRadialBasis{T}, IP<:BatchedInterpolationPlans{T}, PF, PI}
    grid::CompositeGrid{T, RB}
    masks::DomainMasks{T}
    fourier_ops::FourierDiffOps{T, PF, PI}
    interp::IP                          # single BatchedInterpolationPlans for all annular grids
    quad_weights::Vector{Matrix{T}}     # W per annular grid (references to grid.annular_grids[k].quad_weights)
    heaviside::SmoothHeaviside{T}
    threads::NamedTuple{(:fftw, :nufft), Tuple{Int, Int}}   # thread counts the plans use
    thread_tuning::NamedTuple           # selection report (selected, measurements, ...)
    upsampfac::Union{Nothing, Float64}  # NUFFT oversampling used (nothing = FINUFFT default)
end

struct RHSWorkspace{T<:AbstractFloat, DC<:AnnularDiffCache{T}}
    fourier::FourierWorkspace{T}                    # scratch for the Fourier operators
    fft_scratch::Matrix{Complex{T}}                 # (Nx, Ny) full-FFT scratch for rfft_to_fft!
    fourier_hat::Vector{Matrix{Complex{T}}}         # [field] = (Nx÷2+1, Ny)
    fourier_phys::Vector{Matrix{T}}                 # [field] = (Nx, Ny)
    annular_scratch::Vector{Vector{Matrix{T}}}      # [grid_k][field] = (Nθ_k, M_k)
    bdy_vals::Vector{Vector{Vector{T}}}             # [grid_k][field] = length Nθ_k
    ann_diff_cache::Vector{DC}                      # [grid_k] FFT plans + scratch
    ann_skew_scratch::Vector{NTuple{4, Matrix{T}}}  # [grid_k] 4 work matrices for skew_advect
    ann_Vxi::Vector{Matrix{T}}                      # [grid_k] contravariant velocity ξ
    ann_Veta::Vector{Matrix{T}}                     # [grid_k] contravariant velocity η
    ann_pen_vecs::Vector{NTuple{6, Vector{T}}}      # [grid_k] 6 penalty scratch vectors
    ann_zero_bc::Vector{Vector{T}}                  # [grid_k] permanently-zeroed BC
    finufft_buf_L2F::Vector{ComplexF64}             # flat FINUFFT input buffer, length N_total
    finufft_buf_F2L::Vector{ComplexF64}             # flat FINUFFT output buffer, length N_total
    coupling_ann::Vector{Matrix{T}}                 # [grid_k] annular coupling result
    fft_scratch_vec::Array{Complex{T}, 3}           # (Nx, Ny, ntrans_vec) or empty
    finufft_buf_vec::Matrix{ComplexF64}             # (N_total, ntrans_vec) or empty
end
```

| Function | Signature |
|----------|-----------|
| `optimal_heaviside_params` | `(R::Real, dx::Real) -> nw::Float64` — auto bandwidth from grid resolution |
| `build_problem_cache` | `(grid; use_gpu_nufft=false, tol=1e-13, upsampfac=:auto, threads=:auto, thread_candidates=(1,2,4,8), tuning_samples=3, tuning_tolerance=0.05, max_threads=nothing, heaviside_bandwidth=nothing, heaviside_N=nothing, heaviside_M=nothing) -> ProblemCache` — see *Performance defaults* in README; `cache.interp` always includes an `ntrans = 3` NUFFT pair, used by `wave_rhs!` / `gordon_rhs!` |
| `RHSWorkspace` | `(cache::ProblemCache{T}, n_fields::Int) -> RHSWorkspace{T, DC}` |

### solver_api.jl

```julia
abstract type AbstractPDEParams{T<:AbstractFloat} end
```

| Function | Signature |
|----------|-----------|
| `n_annular_grids` | `(cache::ProblemCache) -> Int` |

### advection/advection.jl

```julia
struct AdvectionParams{T<:AbstractFloat, F, FT} <: AbstractPDEParams{T}
    velocity::NTuple{2, T}
    bc::F
    bc_dt::FT      # ∂bc/∂t, or `nothing` (centered difference) — used for stage-consistent boundary data (the `rk4_step!` default)
end
```

| Function | Signature |
|----------|-----------|
| `AdvectionParams` | `(::Type{T}=Float64; velocity=(1.0,0.0), bc=(x,y,t)->0, bc_dt=nothing) -> AdvectionParams{T}` |
| `advection_rhs!` | `(dstate, state, cache, ws, ap::AdvectionParams, t)` — `t::Union{Real, StageBoundaryTime}` |

### wave/wave.jl

Wave speed hierarchy, parameter struct, and RHS are all defined in one file:

```julia
abstract type AbstractWaveSpeed{T<:AbstractFloat} end

struct UnitSpeed{T} <: AbstractWaveSpeed{T} end          # c = 1 everywhere; all c² multiplications are no-ops
UnitSpeed(::Type{T}=Float64) -> UnitSpeed{T}

struct ConstantSpeed{T} <: AbstractWaveSpeed{T}
    c_sq_fourier::T             # c² scalar for Fourier domain
    c_sq_annular::Vector{T}     # c² scalar per annular grid
end
ConstantSpeed(c::Real, n_ann::Int) -> ConstantSpeed{T}   # uniform c on all domains

struct SpatialSpeed{T} <: AbstractWaveSpeed{T}
    c_sq_fourier::Matrix{T}             # c²(x,y) on Nx×Ny Fourier grid
    c_sq_annular::Vector{Matrix{T}}     # c²(x,y) per annular grid (Nθ×M)
    c_bdy::Vector{Vector{T}}            # precomputed sqrt(c²) at boundary face per grid
    c_ifc::Vector{Vector{T}}            # precomputed sqrt(c²) at interface face per grid
end
SpatialSpeed(grid, c_sq_fourier, c_sq_annular) -> SpatialSpeed{T}   # computes c_bdy / c_ifc

struct WaveParams{T, WS<:AbstractWaveSpeed{T}, G, GT, F}
    speed::WS
    bc_type::BoundaryConditionType
    bc_func::G       # nothing, or pointwise (x,y,t) -> (phi_ex, Vx_ex, Vy_ex) scalars
    bc_dt_func::GT   # ∂bc_func/∂t (pointwise), or `nothing` (centered difference) — used for stage-consistent boundary data (the `rk4_step!` default)
    source_func::F   # nothing, or pointwise (x,y,t) -> S_phi
    interface_pairs::Union{Nothing, Vector{Tuple{Int,Int}}}  # [(k_ex, k_in), ...]
end
```

| Function | Signature |
|----------|-----------|
| `WaveParams` | `(cache; speed=UnitSpeed{T}(), bc_type=DIRICHLET_BC, bc_func=nothing, bc_dt_func=nothing, source_func=nothing, c_sq_fourier=nothing, c_sq_annular=nothing, interface_pairs=nothing) -> WaveParams` |
| `SpatialSpeed` | `(grid::CompositeGrid, c_sq_fourier, c_sq_annular) -> SpatialSpeed{T}` — the single place face speeds `√c²` are computed (`WaveParams(c_sq_fourier=…, c_sq_annular=…)` and `build_wave_speed_field` use it) |
| `build_wave_speed_field` | `(grid, c_in, c_ex, curve_idx=1) -> SpatialSpeed{T}` — builds from `grid.classification.curve_interior` |
| `wave_rhs!` | `(dstate, state, cache, ws, wp::WaveParams, t; pml=NoPML{T}()) -> dstate` — `t::Union{Real, StageBoundaryTime}` — unified 3-field / 5-field (ADE PML) wave RHS |

**Usage examples:**
```julia
# Simplest: c=1, Dirichlet (no PML — 3-field state)
wp = WaveParams(cache)
wave_rhs!(dstate, state, cache, ws, wp, t)

# Constant speed
wp = WaveParams(cache; speed=ConstantSpeed(2.0, length(grid.annular_grids)))

# Interface problem with spatially varying speed
speed = build_wave_speed_field(grid, c_in, c_ex)   # reads curve_interior automatically
wp = WaveParams(cache; speed, interface_pairs=[(k_ex, k_in)])

# PML absorption (5-field state; qₓ, q_y auto-zero on annular grids)
pml = build_pml_params(cache; pml_fraction=0.15)
wave_rhs!(dstate, state, cache, ws5, wp, t; pml=pml)

# Stage-consistent time-dependent boundary data in RK4
rhs! = (ds, s, t) -> wave_rhs!(ds, s, cache, ws, wp, t)
rk4_step!(state, rhs!, rk4, t, dt)   # stage-consistent boundary data by default
```

`NoPML{T}` is an internal sentinel used as the default; every PML hook in
`wave_rhs!` elides under `@inline` dispatch, so the non-PML hot path is
identical in emitted code to a bespoke 3-field implementation.

### gordon/gordon.jl

Klein-Gordon and sine-Gordon solvers use a 4-field first-order state
`(:u, :phi, :Vx, :Vy)` with `phi = u_t` and `V = -∇u`:

```
u_t    = phi
phi_t  = -c² div(V) - N(u) + S
Vx_t   = -∂x(phi)
Vy_t   = -∂y(phi)
```

```julia
abstract type AbstractGordonNonlinearity{T<:AbstractFloat} end

struct ZeroGordonNonlinearity{T} <: AbstractGordonNonlinearity{T} end

struct KleinGordonMass{T} <: AbstractGordonNonlinearity{T}
    mass_sq::T
end

struct SineGordonNonlinearity{T} <: AbstractGordonNonlinearity{T}
    coefficient::T
end

struct GordonParams{T, WS<:AbstractWaveSpeed{T}, NL<:AbstractGordonNonlinearity{T}, G, GT, F} <: AbstractPDEParams{T}
    speed::WS
    nonlinearity::NL
    bc_type::BoundaryConditionType
    bc_func::G       # pointwise (x,y,t) -> (u,phi,Vx,Vy) or (phi,Vx,Vy) scalars
    bc_dt_func::GT   # ∂bc_func/∂t (same shape), or `nothing` (centered difference) — used for stage-consistent boundary data (the `rk4_step!` default)
    source_func::F   # pointwise (x,y,t,u,c_sq) -> S_phi at one node
    interface_pairs::Union{Nothing, Vector{Tuple{Int,Int}}}
end
```

| Function | Signature |
|----------|-----------|
| `ZeroGordonNonlinearity` | `(::Type{T}=Float64) -> ZeroGordonNonlinearity{T}` |
| `KleinGordonMass` | `(mass::Real) -> KleinGordonMass` with `mass_sq = mass^2` |
| `SineGordonNonlinearity` | `(coefficient::Real=1.0) -> SineGordonNonlinearity` |
| `GordonParams` | `(cache; speed=nothing, nonlinearity=ZeroGordonNonlinearity(T), bc_type=DIRICHLET_BC, bc_func=nothing, bc_dt_func=nothing, source_func=nothing, c_sq_fourier=nothing, c_sq_annular=nothing, interface_pairs=nothing) -> GordonParams` |
| `KleinGordonParams` | `(cache; mass=1.0, kwargs...) -> GordonParams` |
| `SineGordonParams` | `(cache; coefficient=1.0, kwargs...) -> GordonParams` |
| `gordon_rhs!` | `(dstate, state, cache, ws, gp::GordonParams, t) -> dstate` — `t::Union{Real, StageBoundaryTime}` |

**Usage examples:**
```julia
n_ann = length(grid.annular_grids)
layout = PDEStateLayout(4, n_ann, [:u, :phi, :Vx, :Vy])
state  = PDEState(layout, grid)
ws     = RHSWorkspace(cache, 4)

kg = KleinGordonParams(cache; mass=1.0)
sg = SineGordonParams(cache; c_sq_fourier=c_sq_F, c_sq_annular=c_sq_A,
                      bc_func=bc_mms, source_func=source_mms)

gordon_rhs!(dstate, state, cache, ws, sg, t)
```

### wave/wave_pml.jl

Unsplit ADE PML parameters for the 5-field system `(φ, Vx, Vy, qx, qy)`:

```
∂φ/∂t  = -c²(∂Vx/∂x + ∂Vy/∂y + qx + qy)
∂Vx/∂t = -∂φ/∂x - σx·Vx
∂Vy/∂t = -∂φ/∂y - σy·Vy
∂qx/∂t = -σx·(∂Vx/∂x + qx)
∂qy/∂t = -σy·(∂Vy/∂y + qy)
```

σx, σy are C∞ profiles built from `SmoothHeaviside`. Annular grids are assumed away from the outer PML region (σ=0 there), so auxiliary fields qx/qy vanish on all annular grids. The 5-field RHS is evaluated by `wave_rhs!(...; pml=<PMLParams>)` — there is no separate `wave_pml_rhs!`.

```julia
struct PMLParams{T<:AbstractFloat}
    sigma_x::Matrix{T}     # σx(x,y) on Cartesian grid  (Nx × Ny)
    sigma_y::Matrix{T}     # σy(x,y) on Cartesian grid  (Nx × Ny)
    sigma_max::T           # peak damping coefficient
    pml_fraction::T        # fraction of each half-domain covered by PML
end
```

| Function | Signature |
|----------|-----------|
| `optimal_pml_params` | `(cache; pml_fraction=0.2, c=1.0, target_reflection=1e-15) -> (sigma_max::T, nw::Float64)` |
| `build_pml_params` | `(cache; pml_fraction=0.2, sigma_max=nothing, nw=nothing, c=1.0, N=384, M=56) -> PMLParams{T}` |

**Usage:**
```julia
pml = build_pml_params(cache; pml_fraction=0.15)

# 5-field state: phi, Vx, Vy, qx, qy
layout = PDEStateLayout(5, n_ann, [:phi, :Vx, :Vy, :qx, :qy])
state  = PDEState(layout, grid)
ws     = RHSWorkspace(cache, 5)

rhs! = (ds, s, t) -> wave_rhs!(ds, s, cache, ws, wp, t; pml=pml)
rk4_step!(state, rhs!, rk4, t, dt)
```

`σ_max` is chosen by reflection theory: `σ_max = -2·ln(R_target)·c / L_pml`. The `nw` bandwidth follows the same `clamp(N_pml/4.4, 2, 11)` formula as `optimal_heaviside_params`.

### diagnostics.jl

General per-field weighted energy and coupling-mismatch accumulator for any
PDE built on the composite Fourier+annular grid framework. Each field
carries optional inner-product weights `wF / wAᵏ`, each of which is
`Nothing` (unit inner product — fast path), a scalar `T`, or an
`AbstractMatrix{T}` sized to the field.

```julia
struct PDEDiagnostics{T<:AbstractFloat}
    times::Vector{T}
    field_energies::Vector{Vector{T}}    # [i][step] = ⟨H₁ wF uᵢ_F, uᵢ_F⟩ + Σ⟨G₁ wAᵏ uᵢ_A, uᵢ_A⟩_W
    field_mismatches::Vector{Vector{T}}  # [i][step] = overlap mismatch norm
    weight_F::Vector{Any}                # length n_fields; Nothing | Number | Matrix{T}
    weight_A::Vector{Any}                # length n_fields; Nothing | Vector of the above
    # ... (internal scratch)
end
```

| Function | Signature |
|----------|-----------|
| `PDEDiagnostics` | `(cache::ProblemCache{T}, n_fields::Int) -> PDEDiagnostics{T}` — unit weights |
| `PDEDiagnostics` | `(cache::ProblemCache{T}, weight_F::AbstractVector, weight_A::AbstractVector) -> PDEDiagnostics{T}` — explicit weights: scalar or matrix per field (`weight_A[i]` one weight for all annuli or one per annulus); stored as `Union{T, Matrix{T}}`, `1` = unit weight |
| `record_diagnostics!` | `(diags, state, cache, t)` — append weighted energies and mismatch norms |
| `weighted_error_norms` | `(e_F, e_A::Vector, cache) -> NamedTuple` — standard error measures: `L2_F = √∫H₁e_F²`, `L2_A = √ΣₖG₁ᵏ-weighted ∫e_A²`, `L2_total` (RSS), `Linf_F = max H₁\|e_F\|`, `Linf_A = maxₖ max G₁ᵏ\|e_A\|`, `Linf_total` (bound `Linf_F + Σₖ`), plus per-annulus `L2_A_grids`, `Linf_A_grids` |
| `weighted_errors` | `(state, cache, field, exact, t)` with `exact(x, y, t)`, or `(state, cache, field, exact_F, exact_A)` with reference arrays → `weighted_error_norms` |

**Wave-specific factory + accessors** (defined in `wave/wave.jl`):

| Function | Signature |
|----------|-----------|
| `wave_diagnostics` | `(cache::ProblemCache{T}, wp::WaveParams{T}; n_fields=3) -> PDEDiagnostics{T}` — preloads `1/c²` weight on φ from `wp.speed`, leaves `Vₓ`, `V_y` unweighted |
| `energy_phi_c` | `(diags::PDEDiagnostics) -> Vector{T}` — `E(φ/c)` over time (= `diags.field_energies[1]`) |
| `energy_V` | `(diags::PDEDiagnostics) -> Vector{T}` — `E(Vₓ) + E(V_y)` |
| `energy_total` | `(diags::PDEDiagnostics) -> Vector{T}` — `E(φ/c) + E(V)` (conserved for non-divergence form) |

**Usage:**
```julia
# 3-field wave
diags = wave_diagnostics(cache, wp)
record_diagnostics!(diags, state, cache, 0.0)
# ...time loop...
record_diagnostics!(diags, state, cache, t)
Etot = energy_total(diags)

# 5-field wave + PML (qₓ, q_y tracked unweighted as fields 4, 5)
diags5 = wave_diagnostics(cache, wp; n_fields=5)
```

---

## GPU Extension (`ext/ApodizedPDEsCUDAExt.jl`)

Activated automatically by `using CUDA` before loading `ApodizedPDEs`. Provides cuFINUFFT-backed plan constructors and execution methods for all interpolation types.

| Function | Signature |
|----------|-----------|
| `build_batched_interpolation_gpu` | `(grid::CompositeGrid{T}; tol=1e-13) -> BatchedInterpolationPlans{T, GPU_NUFFT}` — all annuli, one cuFINUFFT pair |

`fourier_to_all_annular[!]` and `all_annular_to_fourier[!]` dispatch to cuFINUFFT when called with `GPU_NUFFT` plans. They take host `Array`s; the CPU↔GPU transfer happens inside `cufinufft_exec`. There is currently no device-resident (`CuArray`) path.

**Recommended entry point**: pass `use_gpu_nufft=true` to `build_problem_cache` — it selects the GPU path internally.

**Platforms**: cuFINUFFT comes from `cufinufft_jll` (through FINUFFT.jl's CUDA extension), which ships x86_64 Linux binaries only. On Windows, run under WSL2.

---

## Visualization (`ext/ApodizedPDEsMakieExt.jl`)

The methods live in the package extension `ext/ApodizedPDEsMakieExt.jl`, which
Julia loads automatically once CairoMakie is loaded (`using ApodizedPDEs, CairoMakie`).
`src/visualization.jl` holds only the exported function stubs; without CairoMakie,
calling them raises a `MethodError` with a hint to load it.

| Function | Signature |
|----------|-----------|
| `publication_theme` | `(; fontsize=10, font="CMU Serif", size=(504,360), figure_padding=8, kwargs...) -> Theme` |
| `plot_field!` | `(ax, grid::CompositeGrid{T}, data::AbstractMatrix{T}; state, field_index=1, annular_data, mask_exterior=true, colormap=:RdBu, colorrange, symmetric_colorrange=true, show_boundary=true, show_annular=true, shade=false, shade_azimuth=315, shade_altitude=45, shade_blend=0.36, shade_exaggeration=2) -> NamedTuple` |
| `plot_field` | `(grid, data; colorbar=true, colorbar_label="", title="", size=(600,500), shade=false, inset=nothing, kwargs...) -> Figure` |
| `plot_grid!` | `(ax, grid::CompositeGrid{T}; show_classification=true, show_annular_lines=true, show_boundary=true, exterior_color, faithful_color, annular_bdy_color, annular_ifc_color, radial_color, azimuthal_color, line_width=0.5, boundary_color, boundary_linewidth=2) -> nothing` |
| `plot_grid` | `(grid; size=(600,600), kwargs...) -> Figure` |
| `plot_state` | `(grid::CompositeGrid{T}, state::PDEState{T}; field_names=state.layout.field_names, size=(500*n_fields,450), kwargs...) -> Figure` |

**Notes:**
- `plot_field!` returns a `NamedTuple` with a `heatmap` field (for attaching a `Colorbar`).
- `inset` keyword accepts a `NamedTuple` with fields `xlim`, `ylim`, `position`, and optionally `border_color`.
- `plot_state` auto-generates LaTeX-style panel titles from `field_names` (e.g. `:phi` → `L"\phi"`).
