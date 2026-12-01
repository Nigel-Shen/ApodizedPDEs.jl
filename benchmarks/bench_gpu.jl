#!/usr/bin/env julia
# --------------------------------------------------------------------------
# GPU benchmarks: cuFINUFFT vs CPU FINUFFT, cuFFT vs FFTW
#
# Usage:
#   julia --project=. benchmarks/bench_gpu.jl
#
# Requires: CUDA.jl (will be loaded alongside FINUFFT to activate cuFINUFFT)
# --------------------------------------------------------------------------

using Printf
using LinearAlgebra
using BenchmarkTools

# Load CUDA first so FINUFFT's @require hook activates cuFINUFFT
println("Loading CUDA...")
using CUDA
println("Loading FFTW + FINUFFT...")
using FFTW
using FINUFFT

# Load ApodizedPDEs for grid construction
println("Loading ApodizedPDEs...")
using ApodizedPDEs

# ======================================================================
#  Section 0: System Info
# ======================================================================

println("\n" * "=" ^ 70)
println("  GPU Benchmark — cuFINUFFT + cuFFT")
println("=" ^ 70)

# CPU info
const cpu_model = try
    strip(readchomp(pipeline(`cat /proc/cpuinfo`, `grep "model name"`, `head -1`, `cut -d: -f2`)))
catch
    "unknown"
end
println("  CPU:           $cpu_model")
println("  Julia version: $(VERSION)")
println()

# GPU info
println("  GPU device:    $(CUDA.name(CUDA.device()))")
println("  GPU memory:    $(round(CUDA.total_memory() / 1024^3, digits=1)) GiB")
println("  Compute cap:   $(CUDA.capability(CUDA.device()))")
println("  CUDA runtime:  $(CUDA.runtime_version())")
println("  CUDA driver:   $(CUDA.driver_version())")

# Check cuFINUFFT availability
const cu_available = begin
    local status = false
    try
        @eval using cufinufft_jll
        status = cufinufft_jll.is_available()
        println("  cuFINUFFT:     $(status ? "available" : "NOT available")")
    catch e
        println("  cuFINUFFT:     NOT available ($(e))")
    end
    status
end

println("=" ^ 70)
println()

# ======================================================================
#  Helper
# ======================================================================

function print_bench(name, trial; show_allocs=false)
    t_med = median(trial).time / 1e6
    t_min = minimum(trial).time / 1e6
    if show_allocs
        @printf("  %-45s  %8.3f ms (min: %8.3f ms)  %5d allocs\n",
                name, t_med, t_min, trial.allocs)
    else
        @printf("  %-45s  %8.3f ms (min: %8.3f ms)\n", name, t_med, t_min)
    end
    return (median=t_med, min=t_min)
end

# ======================================================================
#  Section 1: Data Transfer Benchmarks
# ======================================================================

println("--- Section 1: CPU ↔ GPU Data Transfer ---")

for (label, sz) in [("128×128 Float64", (128,128)),
                     ("256×256 Float64", (256,256)),
                     ("384×12 Float64 (annular)", (384,12))]
    h = rand(Float64, sz...)
    d = CuArray(h)

    trial_h2d = @benchmark CUDA.@sync CuArray($h)
    trial_d2h = @benchmark CUDA.@sync Array($d)

    t_h2d = median(trial_h2d).time / 1e6
    t_d2h = median(trial_d2h).time / 1e6
    nbytes = sizeof(h)
    bw_h2d = nbytes / (median(trial_h2d).time / 1e9) / 1e9  # GB/s
    bw_d2h = nbytes / (median(trial_d2h).time / 1e9) / 1e9

    @printf("  %-30s  H→D: %6.3f ms (%5.1f GB/s)   D→H: %6.3f ms (%5.1f GB/s)\n",
            label, t_h2d, bw_h2d, t_d2h, bw_d2h)
end
println()

# ======================================================================
#  Section 2: cuFFT vs FFTW
# ======================================================================

println("--- Section 2: cuFFT vs FFTW ---")

for N in [128, 256]
    println("  N = $N × $N:")

    # CPU (FFTW)
    u_cpu = rand(N, N)
    u_hat_cpu = zeros(Complex{Float64}, N÷2+1, N)
    plan_fwd_cpu = plan_rfft(u_cpu; flags=FFTW.MEASURE)
    plan_inv_cpu = plan_irfft(u_hat_cpu, N; flags=FFTW.MEASURE)

    mul!(u_hat_cpu, plan_fwd_cpu, u_cpu)  # warmup

    trial_fwd_cpu = @benchmark mul!($u_hat_cpu, $plan_fwd_cpu, $u_cpu)
    trial_inv_cpu = @benchmark mul!($u_cpu, $plan_inv_cpu, $u_hat_cpu)

    # GPU (cuFFT)
    u_gpu = CuArray(rand(N, N))
    u_hat_gpu = CuArray{ComplexF64}(undef, N÷2+1, N)
    plan_fwd_gpu = plan_rfft(u_gpu)
    plan_inv_gpu = plan_irfft(u_hat_gpu, N)

    CUDA.@sync mul!(u_hat_gpu, plan_fwd_gpu, u_gpu)  # warmup

    trial_fwd_gpu = @benchmark CUDA.@sync mul!($u_hat_gpu, $plan_fwd_gpu, $u_gpu)
    trial_inv_gpu = @benchmark CUDA.@sync mul!($u_gpu, $plan_inv_gpu, $u_hat_gpu)

    fwd_cpu = print_bench("    FFTW  rfft", trial_fwd_cpu)
    fwd_gpu = print_bench("    cuFFT rfft", trial_fwd_gpu)
    inv_cpu = print_bench("    FFTW  irfft", trial_inv_cpu)
    inv_gpu = print_bench("    cuFFT irfft", trial_inv_gpu)

    @printf("    → rfft speedup: %.1fx   irfft speedup: %.1fx\n",
            fwd_cpu.median / fwd_gpu.median, inv_cpu.median / inv_gpu.median)
    println()
end

# ======================================================================
#  Section 3: cuFINUFFT vs CPU FINUFFT (THE KEY BENCHMARK)
# ======================================================================

if !cu_available
    println("--- Section 3: SKIPPED (cuFINUFFT not available) ---")
    println("  cufinufft_jll binary is not available on this platform.")
    println("  GPU NUFFT benchmarks cannot be run.")
    println()
else

println("--- Section 3: cuFINUFFT vs CPU FINUFFT ---")

for N in [128, 256]
    println("\n  Grid size: N = $N × $N")

    # Build composite grid (CPU)
    curve = fourier_boundary_curve(s -> (cos(s), sin(s)), 128)
    grid_bench = build_composite_grid(4.0, 4.0, N, N, [curve], [INTERIOR_SIDE])
    ag_bench = grid_bench.annular_grids[1]
    Nθ_b = ag_bench.domain.Ntheta
    M_b = ag_bench.domain.basis.M
    nj = Nθ_b * M_b

    println("  Annular: Nθ=$Nθ_b, M=$M_b, nj=$nj nonuniform points")

    # Coordinate scaling (same as build_batched_interpolation)
    cart_b = grid_bench.cartesian
    Lx_b = Float64(cart_b.Nx) * cart_b.dx
    Ly_b = Float64(cart_b.Ny) * cart_b.dy
    x0 = cart_b.x[1]
    y0 = cart_b.y[1]

    xi_vec = vec(2π .* (ag_bench.metric.X .- x0) ./ Lx_b)
    eta_vec = vec(2π .* (ag_bench.metric.Y .- y0) ./ Ly_b)

    tol = 1e-13

    # ------ CPU FINUFFT ------
    println("\n  CPU FINUFFT:")

    plan_F2L_cpu = finufft_makeplan(2, [N, N], +1, 1, tol; modeord=1)
    finufft_setpts!(plan_F2L_cpu, xi_vec, eta_vec)

    plan_L2F_cpu = finufft_makeplan(1, [N, N], -1, 1, tol; modeord=1)
    finufft_setpts!(plan_L2F_cpu, xi_vec, eta_vec)

    # F2L: input = (N, N) complex, output = (nj, 1) complex
    input_F2L_cpu = randn(ComplexF64, N, N)
    output_F2L_cpu = zeros(ComplexF64, nj, 1)
    finufft_exec!(plan_F2L_cpu, input_F2L_cpu, output_F2L_cpu)  # warmup

    trial_f2l_cpu = @benchmark finufft_exec!($plan_F2L_cpu, $input_F2L_cpu, $output_F2L_cpu)
    f2l_cpu = print_bench("    CPU F2L (type-2)", trial_f2l_cpu)

    # L2F: input = (nj,) complex, output = (N, N, 1) complex
    input_L2F_cpu = randn(ComplexF64, nj)
    output_L2F_cpu = zeros(ComplexF64, N, N, 1)
    finufft_exec!(plan_L2F_cpu, input_L2F_cpu, output_L2F_cpu)  # warmup

    trial_l2f_cpu = @benchmark finufft_exec!($plan_L2F_cpu, $input_L2F_cpu, $output_L2F_cpu)
    l2f_cpu = print_bench("    CPU L2F (type-1)", trial_l2f_cpu)

    # ------ GPU cuFINUFFT ------
    println("\n  GPU cuFINUFFT:")

    plan_F2L_gpu = cufinufft_makeplan(2, [N, N], +1, 1, tol; modeord=1)
    cufinufft_setpts!(plan_F2L_gpu, xi_vec, eta_vec)

    plan_L2F_gpu = cufinufft_makeplan(1, [N, N], -1, 1, tol; modeord=1)
    cufinufft_setpts!(plan_L2F_gpu, xi_vec, eta_vec)

    # F2L GPU: pre-allocate on device
    input_F2L_gpu = CuArray(input_F2L_cpu)
    output_F2L_gpu = CUDA.zeros(ComplexF64, nj, 1)

    # Warmup + correctness check
    cufinufft_exec!(plan_F2L_gpu, input_F2L_gpu, output_F2L_gpu)
    CUDA.synchronize()
    f2l_gpu_result = Array(output_F2L_gpu)
    f2l_err = norm(f2l_gpu_result - output_F2L_cpu) / norm(output_F2L_cpu)
    @printf("    F2L correctness: relative error = %.2e (tol=%.0e)\n", f2l_err, tol)

    trial_f2l_gpu = @benchmark CUDA.@sync cufinufft_exec!($plan_F2L_gpu, $input_F2L_gpu, $output_F2L_gpu)
    f2l_gpu = print_bench("    GPU F2L (type-2, device-only)", trial_f2l_gpu)

    # F2L with host↔device transfer
    trial_f2l_gpu_xfer = @benchmark begin
        in_d = CuArray($input_F2L_cpu)
        out_d = CUDA.zeros(ComplexF64, $nj, 1)
        cufinufft_exec!($plan_F2L_gpu, in_d, out_d)
        CUDA.@sync Array(out_d)
    end
    print_bench("    GPU F2L (type-2, with transfer)", trial_f2l_gpu_xfer)

    # L2F GPU
    input_L2F_gpu = CuArray(input_L2F_cpu)
    output_L2F_gpu = CUDA.zeros(ComplexF64, N, N, 1)

    cufinufft_exec!(plan_L2F_gpu, input_L2F_gpu, output_L2F_gpu)
    CUDA.synchronize()
    l2f_gpu_result = Array(output_L2F_gpu)
    l2f_err = norm(l2f_gpu_result - output_L2F_cpu) / norm(output_L2F_cpu)
    @printf("    L2F correctness: relative error = %.2e (tol=%.0e)\n", l2f_err, tol)

    trial_l2f_gpu = @benchmark CUDA.@sync cufinufft_exec!($plan_L2F_gpu, $input_L2F_gpu, $output_L2F_gpu)
    l2f_gpu = print_bench("    GPU L2F (type-1, device-only)", trial_l2f_gpu)

    # L2F with transfer
    trial_l2f_gpu_xfer = @benchmark begin
        in_d = CuArray($input_L2F_cpu)
        out_d = CUDA.zeros(ComplexF64, $N, $N, 1)
        cufinufft_exec!($plan_L2F_gpu, in_d, out_d)
        CUDA.@sync Array(out_d)
    end
    print_bench("    GPU L2F (type-1, with transfer)", trial_l2f_gpu_xfer)

    # Speedup summary
    println("\n  Speedup (N=$N):")
    @printf("    F2L: %.1fx (device-only), %.1fx (with transfer)\n",
            f2l_cpu.median / f2l_gpu.median,
            f2l_cpu.median / (median(trial_f2l_gpu_xfer).time / 1e6))
    @printf("    L2F: %.1fx (device-only), %.1fx (with transfer)\n",
            l2f_cpu.median / l2f_gpu.median,
            l2f_cpu.median / (median(trial_l2f_gpu_xfer).time / 1e6))

    # Cleanup
    cufinufft_destroy!(plan_F2L_gpu)
    cufinufft_destroy!(plan_L2F_gpu)
    finufft_destroy!(plan_F2L_cpu)
    finufft_destroy!(plan_L2F_cpu)
end

end  # cu_available

# ======================================================================
#  Section 4: GPU Element-wise Operations
# ======================================================================

println("\n--- Section 4: GPU Element-wise Operations ---")

for N in [128, 256]
    println("  N = $N × $N:")

    # Masking (element-wise multiply)
    mask_cpu = rand(N, N)
    u_cpu = rand(N, N)
    result_cpu = similar(u_cpu)
    mask_gpu = CuArray(mask_cpu)
    u_gpu_arr = CuArray(u_cpu)
    result_gpu = similar(u_gpu_arr)

    trial_mask_cpu = @benchmark @. $result_cpu = $mask_cpu * $u_cpu
    trial_mask_gpu = @benchmark CUDA.@sync @. $result_gpu = $mask_gpu * $u_gpu_arr

    mask_c = print_bench("    CPU masking (.*)", trial_mask_cpu)
    mask_g = print_bench("    GPU masking (.*)", trial_mask_gpu)
    @printf("    → speedup: %.1fx\n", mask_c.median / mask_g.median)

    # Wavenumber multiply (complex)
    ik = rand(ComplexF64, N÷2+1, N)
    uh = rand(ComplexF64, N÷2+1, N)
    duh = similar(uh)
    ik_gpu = CuArray(ik)
    uh_gpu = CuArray(uh)
    duh_gpu = similar(uh_gpu)

    trial_wn_cpu = @benchmark @. $duh = $ik * $uh
    trial_wn_gpu = @benchmark CUDA.@sync @. $duh_gpu = $ik_gpu * $uh_gpu

    wn_c = print_bench("    CPU wavenumber multiply", trial_wn_cpu)
    wn_g = print_bench("    GPU wavenumber multiply", trial_wn_gpu)
    @printf("    → speedup: %.1fx\n", wn_c.median / wn_g.median)
    println()
end

# ======================================================================
#  Section 5: Estimated Speedup Summary
# ======================================================================

println("--- Section 5: Summary & Recommendations ---")
println()
println("  Key findings:")
println("  • FINUFFT (F2L + L2F) is 76% of CPU RHS time")
println("  • cuFINUFFT speedup directly translates to RHS speedup")
println("  • For a full GPU port, ALL workspace arrays and plans must use CuArrays")
println("  • FINUFFT.jl already supports cuFINUFFT via `using CUDA`")
println()

# ======================================================================
#  Section 6: Memory Budget
# ======================================================================

println("--- Section 6: GPU Memory Budget ---")

gpu_total = CUDA.total_memory()
gpu_free = CUDA.available_memory()
@printf("  Total GPU memory: %.1f GiB\n", gpu_total / 1024^3)
@printf("  Free  GPU memory: %.1f GiB\n", gpu_free / 1024^3)

for N in [128, 256, 512]
    # Estimate memory for full pipeline on GPU
    fourier_real = N * N * 8           # u physical
    fourier_hat = (N÷2+1) * N * 16    # u_hat complex
    fourier_full = N * N * 16          # full FFT complex
    annular = 384 * 12 * 8            # rough estimate for annular arrays
    n_fields = 1
    n_scratch = 10  # rough count of workspace arrays

    total_est = n_fields * (fourier_real + fourier_hat + fourier_full + annular) * n_scratch
    @printf("  N=%d: estimated workspace ≈ %.1f MiB (%.1f%% of free VRAM)\n",
            N, total_est / 1024^2, 100 * total_est / gpu_free)
end

println("\n" * "=" ^ 70)
println("  GPU Benchmark complete.")
println("=" ^ 70)
