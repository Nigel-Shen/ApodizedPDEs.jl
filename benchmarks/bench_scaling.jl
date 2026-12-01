#!/usr/bin/env julia
# --------------------------------------------------------------------------
# Scaling study: measure how operator costs scale with grid size
#
# Usage:
#   julia --project=. benchmarks/bench_scaling.jl
# --------------------------------------------------------------------------

using ApodizedPDEs
using BenchmarkTools
using LinearAlgebra
using Printf

# Optional AppleAccelerate (installed globally, not in project)
const USE_APPLE = "--apple" in ARGS
if USE_APPLE
    default_env = joinpath(first(DEPOT_PATH), "environments", "v$(VERSION.major).$(VERSION.minor)")
    push!(LOAD_PATH, default_env)
    @info "Loading AppleAccelerate from global environment..."
    using AppleAccelerate
    filter!(p -> p != default_env, LOAD_PATH)
end

println("=" ^ 70)
println("  Scaling Study")
println("  Apple Accelerate: $USE_APPLE")
println("=" ^ 70)

# ======================================================================
#  1. FFT scaling with Nx=Ny
# ======================================================================

println("\n--- FFT Scaling (rfft + irfft round trip) ---")
@printf("  %6s  %12s  %12s\n", "N", "rfft (ms)", "irfft (ms)")
@printf("  %6s  %12s  %12s\n", "------", "----------", "-----------")

for N in [64, 128, 256, 512]
    cart = CartesianSpec(N, N, 4.0, 4.0)
    fops = build_fourier_diff(cart)
    u = rand(N, N)
    uh = zeros(Complex{Float64}, N÷2+1, N)
    uout = zeros(N, N)

    t_fwd = median(@benchmark forward!($uh, $fops, $u)).time / 1e6
    t_inv = median(@benchmark inverse!($uout, $fops, $uh, $(similar(uh)))).time / 1e6
    @printf("  %6d  %12.4f  %12.4f\n", N, t_fwd, t_inv)
end

# ======================================================================
#  2. Annular operator scaling with Nθ
# ======================================================================

println("\n--- Annular Operator Scaling (M=12 fixed) ---")
@printf("  %6s  %12s  %12s  %12s  %12s\n",
        "Nθ", "diff_xi", "diff_eta", "skew_advect", "penalty")
@printf("  %6s  %12s  %12s  %12s  %12s\n",
        "------", "----------", "----------", "-----------", "----------")

const radius_s = 1.0
for Nθ_target in [64, 128, 256]
    Ncurve_s = Nθ_target
    M_s = 12
    curve_s = fourier_boundary_curve(s -> (radius_s*cos(s), radius_s*sin(s)), Ncurve_s)
    basis_s = LegendreGaussBasis(M_s)
    dom_s = AnnularDomain(curve_s, basis_s; Ntheta=Ncurve_s, side=INTERIOR_SIDE)
    ag_s = AnnularGrid(dom_s)
    Nθ_actual = ag_s.domain.Ntheta

    u_s = rand(Nθ_actual, M_s)
    ax_s = fill(1.0, Nθ_actual, M_s)
    ay_s = fill(1.0, Nθ_actual, M_s)
    r_s = similar(u_s)
    bc_s = zeros(Nθ_actual)

    t_dxi  = median(@benchmark diff_xi($ag_s, $u_s)).time / 1e6
    t_deta = median(@benchmark diff_eta($ag_s, $u_s)).time / 1e6
    t_skew = median(@benchmark annular_skew_advect!($r_s, $ag_s, $ax_s, $ay_s, $u_s,
        $(ApodizedPDEs.build_annular_diff_cache(ag_s)), $(ntuple(_ -> similar(u_s), 4)), $(similar(u_s)), $(similar(u_s)))).time / 1e6
    t_pen  = median(@benchmark apply_advection_penalty!($r_s, $ag_s, $ax_s, $ay_s, $u_s;
                                                          u_bc_bdy=$bc_s, u_bc_ifc=$bc_s)).time / 1e6

    @printf("  %6d  %12.4f  %12.4f  %12.4f  %12.4f\n",
            Nθ_actual, t_dxi, t_deta, t_skew, t_pen)
end

# ======================================================================
#  3. Annular operator scaling with M (radial)
# ======================================================================

println("\n--- Annular Operator Scaling (Nθ=128 fixed) ---")
@printf("  %6s  %12s  %12s  %12s\n",
        "M", "diff_xi", "diff_eta", "skew_advect")
@printf("  %6s  %12s  %12s  %12s\n",
        "------", "----------", "----------", "-----------")

const Nθ_fixed = 128
curve_m = fourier_boundary_curve(s -> (radius_s*cos(s), radius_s*sin(s)), Nθ_fixed)

for M_target in [8, 12, 16, 24]
    basis_m = LegendreGaussBasis(M_target)
    dom_m = AnnularDomain(curve_m, basis_m; Ntheta=Nθ_fixed, side=INTERIOR_SIDE)
    ag_m = AnnularGrid(dom_m)

    u_m = rand(Nθ_fixed, M_target)
    ax_m = fill(1.0, Nθ_fixed, M_target)
    ay_m = fill(1.0, Nθ_fixed, M_target)
    r_m = similar(u_m)

    t_dxi  = median(@benchmark diff_xi($ag_m, $u_m)).time / 1e6
    t_deta = median(@benchmark diff_eta($ag_m, $u_m)).time / 1e6
    t_skew = median(@benchmark annular_skew_advect!($r_m, $ag_m, $ax_m, $ay_m, $u_m,
        $(ApodizedPDEs.build_annular_diff_cache(ag_m)), $(ntuple(_ -> similar(u_m), 4)), $(similar(u_m)), $(similar(u_m)))).time / 1e6

    @printf("  %6d  %12.4f  %12.4f  %12.4f\n", M_target, t_dxi, t_deta, t_skew)
end

# ======================================================================
#  4. FINUFFT scaling
# ======================================================================

println("\n--- FINUFFT Scaling (Nθ varies, Nx=Ny=128) ---")
@printf("  %6s  %6s  %12s  %12s\n", "Nx", "Nθ", "F2L (ms)", "L2F (ms)")
@printf("  %6s  %6s  %12s  %12s\n", "------", "------", "----------", "----------")

for (N_cart, Nθ_f) in [(64, 64), (128, 128), (128, 256), (256, 256)]
    curve_f = fourier_boundary_curve(s -> (radius_s*cos(s), radius_s*sin(s)), Nθ_f)
    grid_f = build_composite_grid(4.0, 4.0, N_cart, N_cart, [curve_f], [INTERIOR_SIDE])
    interp_f = build_batched_interpolation(grid_f)   # batch of one annulus

    ag_f = grid_f.annular_grids[1]
    Nθ_act = ag_f.domain.Ntheta
    M_f = ag_f.domain.basis.M

    uh_f = rand(Complex{Float64}, N_cart, N_cart)
    ua_f = [rand(Nθ_act, M_f)]
    buf_f = zeros(ComplexF64, Nθ_act * M_f)
    uh_out = similar(uh_f)

    t_f2l = median(@benchmark fourier_to_all_annular!($ua_f, $interp_f, $uh_f, $buf_f)).time / 1e6
    t_l2f = median(@benchmark all_annular_to_fourier!($uh_out, $interp_f, $ua_f, $buf_f)).time / 1e6

    @printf("  %6d  %6d  %12.4f  %12.4f\n", N_cart, Nθ_act, t_f2l, t_l2f)
end

# ======================================================================
#  5. Full RHS scaling
# ======================================================================

println("\n--- Full advection_rhs! Scaling ---")
@printf("  %6s  %6s  %6s  %12s  %12s  %10s\n",
        "Nx", "Nθ", "M", "time (ms)", "allocs", "KiB")
@printf("  %6s  %6s  %6s  %12s  %12s  %10s\n",
        "------", "------", "------", "----------", "----------", "--------")

for N_rhs in [64, 128, 256]
    Ncurve_rhs = N_rhs
    curve_rhs = fourier_boundary_curve(s -> (radius_s*cos(s), radius_s*sin(s)), Ncurve_rhs)
    grid_rhs = build_composite_grid(4.0, 4.0, N_rhs, N_rhs, [curve_rhs], [INTERIOR_SIDE])
    cache_rhs = build_problem_cache(grid_rhs)

    ag_rhs = grid_rhs.annular_grids[1]
    Nθ_rhs = ag_rhs.domain.Ntheta
    M_rhs = ag_rhs.domain.basis.M
    n_ann_rhs = length(grid_rhs.annular_grids)

    layout_rhs = PDEStateLayout(1, n_ann_rhs, [:u])
    state_rhs = PDEState(layout_rhs, grid_rhs)
    dstate_rhs = PDEState(layout_rhs, grid_rhs)
    ws_rhs = RHSWorkspace(cache_rhs, 1)

    # Set IC
    u_F_rhs = fourier_field(state_rhs, 1)
    cr = grid_rhs.cartesian
    for jy in 1:cr.Ny, ix in 1:cr.Nx
        u_F_rhs[ix, jy] = sinpi(2*cr.x[ix]/4.0) * sinpi(2*cr.y[jy]/4.0)
    end

    for k in 1:n_ann_rhs
        u_A_rhs = annular_field(state_rhs, 1, k)
        Xk = grid_rhs.annular_grids[k].metric.X
        Yk = grid_rhs.annular_grids[k].metric.Y
        for j in axes(u_A_rhs, 2), i in axes(u_A_rhs, 1)
            u_A_rhs[i, j] = sinpi(2*Xk[i,j]/4.0) * sinpi(2*Yk[i,j]/4.0)
        end
    end

    # Warmup
    ap_rhs = AdvectionParams(Float64; velocity=(1.0, 1.0), bc=(x, y, t) -> 0.0)
    advection_rhs!(dstate_rhs, state_rhs, cache_rhs, ws_rhs, ap_rhs, 0.0)

    trial = @benchmark advection_rhs!($dstate_rhs, $state_rhs, $cache_rhs, $ws_rhs, $ap_rhs, 0.0)
    t_ms = median(trial).time / 1e6
    @printf("  %6d  %6d  %6d  %12.4f  %12d  %10.1f\n",
            N_rhs, Nθ_rhs, M_rhs, t_ms, trial.allocs, trial.memory / 1024)
end

println("\n" * "=" ^ 70)
println("  Scaling study complete.")
println("=" ^ 70)
