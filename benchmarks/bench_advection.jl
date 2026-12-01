#!/usr/bin/env julia
# --------------------------------------------------------------------------
# Advection solver benchmarks: micro-benchmarks + full RHS/RK4 timing
#
# Usage:
#   julia --project=. benchmarks/bench_advection.jl
#
# With AppleAccelerate (macOS only):
#   julia --project=. benchmarks/bench_advection.jl --apple
# --------------------------------------------------------------------------

using ApodizedPDEs
using BenchmarkTools
using LinearAlgebra
using FFTW
using Printf
using Profile

# Optional AppleAccelerate (installed globally, not in project)
# NOTE: AppleAccelerate's vDSP FFT only supports power-of-2 sizes and would break
# annular operators (Nθ is typically non-power-of-2). We load it ONLY for BLAS
# acceleration (Accelerate vecLib) by importing just the BLAS forwarding.
const USE_APPLE = "--apple" in ARGS
if USE_APPLE
    default_env = joinpath(first(DEPOT_PATH), "environments", "v$(VERSION.major).$(VERSION.minor)")
    push!(LOAD_PATH, default_env)
    @info "Loading AppleAccelerate for BLAS only (not FFT)..."
    # Load the package but prevent FFT method override by loading FFTW first
    using FFTW  # ensure FFTW methods are registered
    # Forward BLAS to Accelerate without FFT overrides
    BLAS.lbt_forward(
        "/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate";
        clear=false)
    filter!(p -> p != default_env, LOAD_PATH)
    @info "BLAS config:" BLAS.get_config()
end

# ======================================================================
#  Setup
# ======================================================================

println("=" ^ 70)
println("  Advection Solver Benchmarks")
println("  Apple Accelerate: $USE_APPLE")
println("  BLAS threads: $(BLAS.get_num_threads())")
println("  Julia threads: $(Threads.nthreads())")
println("=" ^ 70)
println()

# Grid parameters
const Nx, Ny = 128, 128
const Lx, Ly = 4.0, 4.0
const radius = 1.0
const Ncurve = 128

println("Building grid (Nx=$Nx, Ny=$Ny, Ncurve=$Ncurve)...")
curve = fourier_boundary_curve(s -> (radius*cos(s), radius*sin(s)), Ncurve)
grid = build_composite_grid(Lx, Ly, Nx, Ny, [curve], [INTERIOR_SIDE])

ag = grid.annular_grids[1]
Nθ = ag.domain.Ntheta
M = ag.domain.basis.M
println("  Annular grid: Nθ=$Nθ, M=$M")
println("  Cartesian: $Nx × $Ny")

println("Building problem cache...")
cache = build_problem_cache(grid)
ops = cache.fourier_ops

# State setup
n_ann = length(grid.annular_grids)
layout = PDEStateLayout(1, n_ann, [:u])
state = PDEState(layout, grid)
dstate = PDEState(layout, grid)
ws = RHSWorkspace(cache, 1)
rk4_cache = RK4Cache(state)

vel = (1.0, 1.0)
ax, ay = 1.0, 1.0
u_exact(x, y, t) = sinpi(2*(x - vel[1]*t)/Lx) * sinpi(2*(y - vel[2]*t)/Ly)

# Set initial condition
cart = grid.cartesian
u_F = fourier_field(state, 1)
for jy in 1:cart.Ny, ix in 1:cart.Nx
    u_F[ix, jy] = u_exact(cart.x[ix], cart.y[jy], 0.0)
end
@. u_F *= cache.masks.active_cartesian

for k in 1:n_ann
    u_A = annular_field(state, 1, k)
    Xk = grid.annular_grids[k].metric.X
    Yk = grid.annular_grids[k].metric.Y
    for j in axes(u_A, 2), i in axes(u_A, 1)
        u_A[i, j] = u_exact(Xk[i, j], Yk[i, j], 0.0)
    end
end

# ======================================================================
#  Helper: print benchmark result
# ======================================================================

function print_bench(name, trial; show_allocs=true)
    t_med = median(trial).time / 1e6  # ms
    t_min = minimum(trial).time / 1e6
    allocs = trial.allocs
    mem = trial.memory
    if show_allocs
        @printf("  %-40s  %8.3f ms (min: %8.3f ms)  %5d allocs  %8.1f KiB\n",
                name, t_med, t_min, allocs, mem / 1024)
    else
        @printf("  %-40s  %8.3f ms (min: %8.3f ms)\n", name, t_med, t_min)
    end
    return trial
end

# ======================================================================
#  1. FFT Micro-benchmarks
# ======================================================================

println("\n--- FFT Operations (Nx=$Nx, Ny=$Ny) ---")

u_phys = rand(Nx, Ny)
u_hat = zeros(Complex{Float64}, Nx÷2+1, Ny)
u_out = zeros(Nx, Ny)

print_bench("forward! (rfft)",
    @benchmark forward!($u_hat, $ops, $u_phys))

print_bench("inverse! (irfft)",
    @benchmark inverse!($u_out, $ops, $u_hat, $(similar(u_hat))))

u_full = zeros(Complex{Float64}, Nx, Ny)
print_bench("rfft_to_fft!",
    @benchmark rfft_to_fft!($u_full, $ops, $u_hat))

print_bench("fft_to_rfft!",
    @benchmark fft_to_rfft!($u_hat, $ops, $u_full))

# ======================================================================
#  2. Fourier Differentiation
# ======================================================================

println("\n--- Fourier Differentiation ---")

forward!(u_hat, ops, u_phys)
Su_hat = similar(u_hat)

print_bench("skew_advect! (const vel)",
    @benchmark skew_advect!($Su_hat, $ops, $ax, $ay, $u_hat))

# ======================================================================
#  3. Annular Differentiation
# ======================================================================

println("\n--- Annular Differentiation (Nθ=$Nθ, M=$M) ---")

u_ann = rand(Nθ, M)
ax_mat = fill(ax, Nθ, M)
ay_mat = fill(ay, Nθ, M)
result_ann = similar(u_ann)

print_bench("diff_xi (radial deriv)",
    @benchmark diff_xi($ag, $u_ann))

print_bench("diff_eta (azimuthal deriv)",
    @benchmark diff_eta($ag, $u_ann))

print_bench("annular_skew_advect!",
    @benchmark annular_skew_advect!($result_ann, $ag, $ax_mat, $ay_mat, $u_ann,
        $(ApodizedPDEs.build_annular_diff_cache(ag)), $(ntuple(_ -> similar(u_ann), 4)), $(similar(u_ann)), $(similar(u_ann))))

# ======================================================================
#  4. FINUFFT Interpolation
# ======================================================================

println("\n--- FINUFFT Interpolation ---")

interp_plans = cache.interp      # one batched plan for all annuli
u_hat_full = zeros(Complex{Float64}, Nx, Ny)
rfft_to_fft!(u_hat_full, ops, u_hat)
u_ann_list = [zeros(size(g.metric.X)) for g in grid.annular_grids]
nufft_buf = zeros(ComplexF64, sum(length, u_ann_list; init=0))

print_bench("fourier_to_all_annular! (F2L)",
    @benchmark fourier_to_all_annular!($u_ann_list, $interp_plans, $u_hat_full, $nufft_buf))

u_ann_interp = [rand(size(g.metric.X)...) for g in grid.annular_grids]
print_bench("all_annular_to_fourier! (L2F)",
    @benchmark all_annular_to_fourier!($u_hat_full, $interp_plans, $u_ann_interp, $nufft_buf))

# ======================================================================
#  5. Penalty Operators
# ======================================================================

println("\n--- Penalty Operators ---")

u_bc = zeros(Nθ)
print_bench("apply_advection_penalty!",
    @benchmark apply_advection_penalty!($result_ann, $ag, $ax_mat, $ay_mat, $u_ann;
                                         u_bc_bdy=$u_bc, u_bc_ifc=$u_bc))

# ======================================================================
#  6. Full RHS + RK4
# ======================================================================

println("\n--- Full Solver ---")

ap = AdvectionParams(Float64; velocity=vel, bc=u_exact)
rhs_closure! = (ds, s, t) -> advection_rhs!(ds, s, cache, ws, ap, t)

# Warmup
advection_rhs!(dstate, state, cache, ws, ap, 0.0)

trial_rhs = @benchmark advection_rhs!($dstate, $state, $cache, $ws, $ap, 0.0)
print_bench("advection_rhs! (full)", trial_rhs)

# Allocation budget for RHS
n_allocs_rhs = @allocated advection_rhs!(dstate, state, cache, ws, ap, 0.0)
@printf("  RHS allocation budget: %.1f KiB (%d bytes)\n", n_allocs_rhs / 1024, n_allocs_rhs)

trial_rk4 = @benchmark rk4_step!($state, $rhs_closure!, $rk4_cache, 0.0, 1e-3)
print_bench("rk4_step! (full timestep)", trial_rk4)

n_allocs_rk4 = @allocated rk4_step!(state, rhs_closure!, rk4_cache, 0.0, 1e-3)
@printf("  RK4 allocation budget: %.1f KiB (%d bytes)\n", n_allocs_rk4 / 1024, n_allocs_rk4)

# ======================================================================
#  7. Allocation Breakdown
# ======================================================================

println("\n--- Allocation Breakdown (per advection_rhs! call) ---")

function measure_allocs(f, args...; kwargs...)
    f(args...; kwargs...)  # warmup
    return @allocated f(args...; kwargs...)
end

alloc_fwd = measure_allocs(forward!, u_hat, ops, u_phys)
alloc_inv = measure_allocs(inverse!, u_out, ops, u_hat, similar(u_hat))
alloc_skew = measure_allocs(skew_advect!, Su_hat, ops, ax, ay, u_hat)
alloc_dxi = measure_allocs(diff_xi, ag, u_ann)
alloc_deta = measure_allocs(diff_eta, ag, u_ann)
alloc_skew_ann = measure_allocs(annular_skew_advect!, result_ann, ag, ax_mat, ay_mat, u_ann,
    ApodizedPDEs.build_annular_diff_cache(ag), ntuple(_ -> similar(u_ann), 4), similar(u_ann), similar(u_ann))
alloc_f2l = measure_allocs(fourier_to_all_annular!, u_ann_list, interp_plans, u_hat_full, nufft_buf)
alloc_l2f = measure_allocs(all_annular_to_fourier!, u_hat_full, interp_plans, u_ann_interp, nufft_buf)
alloc_pen = measure_allocs(apply_advection_penalty!, result_ann, ag, ax_mat, ay_mat, u_ann;
                            u_bc_bdy=u_bc, u_bc_ifc=u_bc)

@printf("  %-35s  %8d bytes\n", "forward!", alloc_fwd)
@printf("  %-35s  %8d bytes\n", "inverse!", alloc_inv)
@printf("  %-35s  %8d bytes\n", "skew_advect! (const vel)", alloc_skew)
@printf("  %-35s  %8d bytes\n", "diff_xi", alloc_dxi)
@printf("  %-35s  %8d bytes\n", "diff_eta", alloc_deta)
@printf("  %-35s  %8d bytes\n", "annular_skew_advect!", alloc_skew_ann)
@printf("  %-35s  %8d bytes\n", "fourier_to_all_annular! (F2L)", alloc_f2l)
@printf("  %-35s  %8d bytes\n", "all_annular_to_fourier! (L2F)", alloc_l2f)
@printf("  %-35s  %8d bytes\n", "apply_advection_penalty!", alloc_pen)

# ======================================================================
#  8. Profile (optional, flat output)
# ======================================================================

println("\n--- Profile (100 RHS calls, flat top-20) ---")
Profile.clear()
# Warmup
for _ in 1:5
    advection_rhs!(dstate, state, cache, ws, ap, 0.0)
end
Profile.@profile for _ in 1:100
    advection_rhs!(dstate, state, cache, ws, ap, 0.0)
end
Profile.print(format=:flat, sortedby=:count, maxdepth=20, mincount=5)

println("\n" * "=" ^ 70)
println("  Benchmark complete.")
println("=" ^ 70)
