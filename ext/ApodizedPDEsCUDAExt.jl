# --------------------------------------------------------------------------
# CUDA extension: cuFINUFFT-based interpolation for GPU arrays
#
# Activated automatically when the user loads CUDA.jl:
#   using CUDA
#   using ApodizedPDEs
#
# cuFINUFFT comes from cufinufft_jll (via FINUFFT.jl's CUDA extension), which
# ships x86_64 Linux binaries only. On Windows, run under WSL2.
# --------------------------------------------------------------------------
module ApodizedPDEsCUDAExt

using ApodizedPDEs
using ApodizedPDEs: GPU_NUFFT, BatchedInterpolationPlans, CompositeGrid
using CUDA

import FINUFFT

# ======================================================================
#  Batched GPU plan construction
# ======================================================================

"""
    build_batched_interpolation_gpu(grid::CompositeGrid{T}; tol=1e-13)

Build a single pair of cuFINUFFT plans covering all annular grids in `grid`.
Returns `BatchedInterpolationPlans{T, GPU_NUFFT}`.
"""
function ApodizedPDEs.build_batched_interpolation_gpu(grid::CompositeGrid{T, RB};
                                                       tol::Real=1e-13) where {T<:AbstractFloat, RB<:AbstractRadialBasis{T}}
    _ensure_cufinufft()

    pts = ApodizedPDEs._nufft_points(grid)
    # Scalar pair, plus the vectorized pair for the wave-family solvers (ϕ, Vₓ, V_y)
    nv = ApodizedPDEs.WAVE_NTRANS
    return ApodizedPDEs._batched_plans(GPU_NUFFT(), pts, T,
                                       _gpu_nufft_plans(pts, tol, 1),
                                       _gpu_nufft_plans(pts, tol, nv), nv)
end

# cuFINUFFT type-2 (F2L) / type-1 (L2F) plan pair on the `_nufft_points` result
function _gpu_nufft_plans(pts, tol::Real, ntrans::Integer)
    modes = [pts.Nx, pts.Ny]
    plan_F2L = FINUFFT.cufinufft_makeplan(2, modes, +1, Int(ntrans), Float64(tol); modeord=1)
    FINUFFT.cufinufft_setpts!(plan_F2L, pts.xi_all, pts.eta_all)
    plan_L2F = FINUFFT.cufinufft_makeplan(1, modes, -1, Int(ntrans), Float64(tol); modeord=1)
    FINUFFT.cufinufft_setpts!(plan_L2F, pts.xi_all, pts.eta_all)
    return plan_F2L, plan_L2F
end

# ======================================================================
#  Batched GPU execution — host-array path (cufinufft_exec handles transfer)
# ======================================================================

# One field (ntrans = 1 plans) or `ntrans_vec` fields (vectorized plans);
# same contract, checks and pack/unpack as the CPU methods.
function ApodizedPDEs.fourier_to_all_annular!(
        u_ann::AbstractVector,
        plans::BatchedInterpolationPlans{T, GPU_NUFFT},
        u_hat_full::AbstractArray{Complex{T}},
        buf_out::AbstractVecOrMat{ComplexF64},
        fields::NTuple{N, Int}=(1,)) where {T, N}
    ApodizedPDEs._check_transfer(plans, u_ann, u_hat_full, buf_out, N)
    # (N_total,) or (N_total, N), allocated by cufinufft_exec
    result = FINUFFT.cufinufft_exec(ApodizedPDEs._plan_F2L(plans, N), ComplexF64.(u_hat_full))
    return ApodizedPDEs._unpack_F2L!(u_ann, plans, result, fields)
end

function ApodizedPDEs.all_annular_to_fourier!(
        u_hat_full::AbstractArray{Complex{T}},
        plans::BatchedInterpolationPlans{T, GPU_NUFFT},
        u_ann::AbstractVector,
        buf_in::AbstractVecOrMat{ComplexF64},
        fields::NTuple{N, Int}=(1,)) where {T, N}
    ApodizedPDEs._check_transfer(plans, u_ann, u_hat_full, buf_in, N)
    ApodizedPDEs._pack_L2F!(buf_in, plans, u_ann, fields)
    src = buf_in isa Array ? buf_in : Array(buf_in)
    result = FINUFFT.cufinufft_exec(ApodizedPDEs._plan_L2F(plans, N), src)   # (Nx, Ny, N)
    scale = plans.scale_L2F
    @inbounds for idx in eachindex(u_hat_full)
        u_hat_full[idx] = Complex{T}(result[idx]) * scale
    end
    return u_hat_full
end

# ======================================================================
#  Internal helpers
# ======================================================================

function _ensure_cufinufft()
    if !isdefined(FINUFFT, :cufinufft_makeplan)
        error("cuFINUFFT functions not available in FINUFFT.jl. " *
              "Ensure CUDA.jl is loaded and cufinufft_jll is available on your platform.")
    end

    finufft_ext = Base.get_extension(FINUFFT, :CUFINUFFTExt)
    if finufft_ext === nothing
        error("FINUFFT's CUDA extension is not loaded. Load CUDA.jl before building " *
              "GPU NUFFT plans, e.g. `using CUDA; using ApodizedPDEs`.")
    end

    cuda_ok = try
        CUDA.functional()
    catch
        false
    end
    if !cuda_ok
        error("CUDA.jl is loaded, but CUDA.functional() is false. Check that the " *
              "NVIDIA driver is visible to Julia before using `use_gpu_nufft=true`.")
    end

    cufinufft_ok = try
        getproperty(finufft_ext, :cufinufft_jll).is_available()
    catch
        nothing
    end
    if cufinufft_ok === false
        platform_note = Sys.iswindows() ?
            "cufinufft_jll ships x86_64 Linux binaries only; on Windows, run under WSL2." :
            "cufinufft_jll has no binary for this platform (x86_64 Linux only)."
        error("cuFINUFFT is not available. " * platform_note *
              " Use `use_gpu_nufft=false` for CPU FINUFFT.")
    end
    return nothing
end

end # module ApodizedPDEsCUDAExt
