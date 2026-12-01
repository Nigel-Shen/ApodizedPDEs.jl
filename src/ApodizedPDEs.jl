module ApodizedPDEs

using LinearAlgebra
using FFTW
using FINUFFT
using GaussQuadrature
using LegendrePolynomials
using DoubleFloats: Double64

# ---- Layer 0-2: Grid ----
include("grid/setup_precision.jl")
include("grid/boundary_curve.jl")
include("grid/spectral_interp.jl")
include("grid/radial_basis.jl")
include("grid/spatial_hash.jl")
include("grid/annular_domain.jl")
include("grid/annular_metric.jl")
include("grid/annular_grid.jl")
include("grid/cartesian_grid.jl")
include("grid/classify.jl")
include("grid/composite_grid.jl")

# ---- Layer 3: Operators ----
include("operators/fourier_diff.jl")
include("operators/annular_diff.jl")
include("operators/quadrature.jl")
include("operators/interpolation.jl")
include("operators/penalty.jl")
include("operators/thread_tuning.jl")   # FFTW/FINUFFT thread selection for plans

# ---- Layer 4: Smooth Heaviside / masking ----
include("heaviside/dpss.jl")
include("heaviside/smooth_step.jl")
include("heaviside/masking.jl")

# ---- Layer 5: Time integration ----
include("timestepping/state.jl")
include("timestepping/rk4.jl")

# ---- Layer 6: Problem assembly ----
include("problems/problem_cache.jl")
include("problems/solver_api.jl")

# ---- Layer 6.5: General diagnostics (needed by wave.jl for wave_diagnostics factory) ----
include("diagnostics.jl")

include("problems/advection/advection_penalty.jl")
include("problems/advection/advection.jl")
include("problems/wave/wave_penalty.jl")
include("problems/wave/wave_pml.jl")     # PMLParams, NoPML + PML hooks
include("problems/wave/wave_kernel.jl")  # shared (φ, V) operator for wave_rhs! / gordon_rhs!
include("problems/wave/wave.jl")
include("problems/gordon/gordon.jl")

# ---- Layer 7: Visualization stubs (methods in ext/ApodizedPDEsMakieExt.jl) ----
include("visualization.jl")

function __init__()
    Base.Experimental.register_error_hint(_plotting_error_hint, MethodError)
end

# ---- Exports: Grid ----
export FourierBoundaryCurve, fourier_boundary_curve
export evaluate_at, fourier_series_eval
export AbstractRadialBasis, LegendreGaussBasis, LegendreGaussLobattoBasis
export AnnularSide, INTERIOR_SIDE, EXTERIOR_SIDE
export AnnularDomain, annular_width, radial_nodes
export AnnularMetric, compute_metric
export AnnularGrid
export CartesianSpec
export BoundaryHash, build_hash, query_nearest
export PointCategory, EXTERIOR, FAITHFUL, ANNULAR_BOUNDARY, ANNULAR_INTERFACE, is_annular
export AnnularPointData, classify_grid
export MultiDomainClassification, classify_multi_grid
export CompositeGrid, build_composite_grid, next_fft_size

# ---- Exports: Operators ----
export FourierDiffOps, FourierWorkspace, build_fourier_diff
export forward!, inverse!
export rfft_to_fft!, rfft_to_fft, fft_to_rfft!
export ∂x, ∂x!, ∂y, ∂y!
export ∇²!
export div!
export skew_advect!
export diff_xi, diff_xi!, diff_eta, diff_eta!
export AnnularDiffCache, build_annular_diff_cache
export annular_gradient, annular_gradient!
export annular_divergence, annular_divergence!
export annular_skew_advect, annular_skew_advect!
export build_quadrature_weights
export NUFFTBackend, CPU_NUFFT, GPU_NUFFT, auto_upsampfac
export BatchedInterpolationPlans, build_batched_interpolation, build_batched_interpolation_gpu
export fourier_to_all_annular, fourier_to_all_annular!, all_annular_to_fourier, all_annular_to_fourier!
export extract_boundary, extract_interface
export apply_penalty_boundary, apply_penalty_interface
export apply_advection_penalty, apply_advection_penalty!

# ---- Exports: Heaviside ----
export dpss_taper
export SmoothHeaviside
export DomainMasks, build_masks

# ---- Exports: Time integration ----
export PDEState, PDEStateLayout
export fourier_field, annular_field
export RK4Cache, rk4_step!
export StageBoundaryTime, stage_time, stage_boundary_value

# ---- Exports: Problems ----
export ProblemCache, build_problem_cache, optimal_heaviside_params
export RHSWorkspace
export AbstractPDEParams, n_annular_grids
export AdvectionParams
export advection_rhs!
export BoundaryConditionType, DIRICHLET_BC, NEUMANN_BC, ZERO_BC
export WaveFaceBC, WavePenaltyInput, WaveInterfaceInput
export apply_wave_penalty, apply_wave_penalty!, apply_wave_interface_penalty!
export AbstractWaveSpeed, UnitSpeed, ConstantSpeed, SpatialSpeed
export WaveParams, build_wave_speed_field
export wave_rhs!
export PMLParams, optimal_pml_params, build_pml_params
export AbstractGordonNonlinearity
export ZeroGordonNonlinearity, KleinGordonMass, SineGordonNonlinearity
export GordonParams, KleinGordonParams, SineGordonParams
export gordon_rhs!

# ---- Exports: Diagnostics ----
export PDEDiagnostics, record_diagnostics!
export weighted_error_norms, weighted_errors
export wave_diagnostics, energy_phi_c, energy_V, energy_total

"""
    build_batched_interpolation_gpu(grid::CompositeGrid; tol=1e-13)

GPU version of `build_batched_interpolation` using cuFINUFFT plans.
Requires `using CUDA` to activate the CUDA extension.
Returns `BatchedInterpolationPlans{T, GPU_NUFFT}`.
"""
function build_batched_interpolation_gpu end

# ---- Exports: Visualization (methods added by ApodizedPDEsMakieExt) ----
export publication_theme, plot_field, plot_field!, plot_grid, plot_grid!, plot_state

end # module
