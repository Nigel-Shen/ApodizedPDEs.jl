# --------------------------------------------------------------------------
# ProblemCache: precomputed data for the PDE time loop
# --------------------------------------------------------------------------

"""
    ProblemCache{T<:AbstractFloat, RB<:AbstractRadialBasis{T}}

Bundles all precomputed operators, masks, and grid data needed by the
RHS functions during time integration. Built once before the time loop
via `build_problem_cache`.

This is the central struct that RHS functions (`advection_rhs!`, `wave_rhs!`)
receive as their workspace argument.

`threads` records the FFTW / FINUFFT thread counts the FFT and NUFFT plans were
built with (`RHSWorkspace` builds its annular FFT plans with the same FFTW
count); `thread_tuning` is the selection report and `upsampfac` the NUFFT
oversampling actually used (`nothing` = FINUFFT default).
"""
struct ProblemCache{T<:AbstractFloat, RB<:AbstractRadialBasis{T}, IP<:BatchedInterpolationPlans{T}, PF, PI}
    grid::CompositeGrid{T, RB}
    masks::DomainMasks{T}
    fourier_ops::FourierDiffOps{T, PF, PI}
    interp::IP                               # single batched plan for all annular grids
    quad_weights::Vector{Matrix{T}}          # W per annular grid: references to grid.annular_grids[k].quad_weights
    heaviside::SmoothHeaviside{T}            # for diagnostics / re-masking
    threads::NamedTuple{(:fftw, :nufft), Tuple{Int, Int}}
    thread_tuning::NamedTuple
    upsampfac::Union{Nothing, Float64}
end

"""
    optimal_heaviside_params(R::Real, dx::Real) -> nw

Compute optimal `SmoothHeaviside` parameters from the Fourier grid resolution.

The bandwidth `nw` is chosen so that the Heaviside transition occupies roughly one
Cartesian grid cell at the annular boundary: `Nann = R / dx` is the number of grid cells
spanning the annular width, and `nw = min(Nann / 4.4, 11.0)` (empirical formula from
`FI2D-new.ipynb`). The Fourier construction resolution `N` is set by `N ≈ 3.4 · nw`,
and the Chebyshev modes `M_cheb` are chosen to give ~1e-14 accuracy for the resulting
bandwidth.
"""
function optimal_heaviside_params(R::Real, dx::Real)
    Nann = R / dx
    nw = min(max(2.0, Nann / 4.4), 11.0)
    return nw
end

"""
    build_problem_cache(grid::CompositeGrid{T, RB};
                        use_gpu_nufft=false,
                        tol=1e-13,
                        upsampfac=:auto,
                        threads=:auto,
                        thread_candidates=(1, 2, 4, 8),
                        tuning_samples=3,
                        tuning_tolerance=0.05,
                        max_threads=nothing,
                        heaviside_bandwidth=nothing,
                        heaviside_N=nothing,
                        heaviside_M=nothing) where {T, RB}

Construct a `ProblemCache` by building all operators from the composite grid:
1. Fourier differential operators from `grid.cartesian`
2. FINUFFT interpolation plans for each annular grid
3. Quadrature weights for each annular grid
4. Smooth Heaviside masks from the classification data

If `heaviside_bandwidth` is not specified, it is automatically chosen based on the
Fourier grid resolution via `optimal_heaviside_params`: `nw = min(R/dx / 4.4, 11.0)`
where `dx = min(cart.dx, cart.dy)` and `R` is the minimum annular domain radius.
Pass explicit values to override the adaptive selection.

Besides the single-field NUFFT pair (advection, diagnostics), the cache always
holds a vectorized pair that transfers three fields per call (FINUFFT
`ntrans = 3`); `wave_rhs!` / `gordon_rhs!` move (ϕ, Vₓ, V_y) with it.

Set `use_gpu_nufft=true` to use cuFINUFFT plans instead of CPU FINUFFT. Requires
`using CUDA` before calling this function to load the CUDA extension.

# Performance defaults
- `upsampfac=:auto`: CPU NUFFT oversampling from `auto_upsampfac(tol, Nx, Ny)`
  (1.6 for `tol < 1e-9` at ≥ 256 points per direction). `nothing` keeps the
  FINUFFT default. Ignored for GPU plans.
- `threads=:auto`: build the FFT/NUFFT plans for each of `thread_candidates`
  (same count for FFTW and FINUFFT; candidates above the detected CPU/OpenMP
  budget, or `max_threads`, are dropped), time a warmed representative
  transfer cycle (`rfft` → F2L → L2F → `irfft` plus annular η-FFTs)
  `tuning_samples` times, and keep the fewest workers within
  `tuning_tolerance` of the fastest. Pass an integer or `(fftw=, nufft=)`
  to skip the search; `cache.thread_tuning` holds the measurements.
  Julia and BLAS thread settings are left to the caller, and the global FFTW
  planner default is restored afterwards.
"""
function build_problem_cache(grid::CompositeGrid{T, RB};
                             use_gpu_nufft::Bool=false,
                             tol::Real=1e-13,
                             upsampfac=:auto,
                             threads=:auto,
                             thread_candidates=(1, 2, 4, 8),
                             tuning_samples::Integer=3,
                             tuning_tolerance::Real=0.05,
                             max_threads=nothing,
                             heaviside_bandwidth::Union{Nothing,Real}=nothing,
                             heaviside_N::Union{Nothing,Int}=nothing,
                             heaviside_M::Union{Nothing,Int}=nothing) where {T, RB<:AbstractRadialBasis{T}}
    # Auto-compute Heaviside bandwidth from Fourier grid resolution
    dx = min(grid.cartesian.dx, grid.cartesian.dy)
    nw_auto = isempty(grid.annular_grids) ? 8.0 :
              optimal_heaviside_params(minimum(ag.domain.R for ag in grid.annular_grids), dx)

    nw    = heaviside_bandwidth === nothing ? nw_auto  : heaviside_bandwidth
    N_h   = heaviside_N         === nothing ? 384      : heaviside_N
    Mch_h = heaviside_M         === nothing ? 56       : heaviside_M

    h = SmoothHeaviside(; nw=nw, N=N_h, M=Mch_h, T=T)
    masks = build_masks(grid, h)
    n_ann = length(grid.annular_grids)
    quad_weights = [ag.quad_weights for ag in grid.annular_grids]   # shared, not copied

    cart = grid.cartesian
    over = use_gpu_nufft ? nothing : _resolve_upsampfac(upsampfac, tol, cart.Nx, cart.Ny)
    build = choice -> _build_transfer_ops(grid, choice; tol, upsampfac=over, use_gpu_nufft)
    ops, report = _tune_threads(build, _transfer_probe(grid);
        threads, thread_candidates, tuning_samples, tuning_tolerance, max_threads)

    # Vectorized (ntrans = 3) CPU NUFFT plans: built once, with the selected
    # thread count (GPU plans already include them)
    interp = (use_gpu_nufft || isempty(grid.annular_grids)) ? ops.interp :
        FFTW.set_num_threads(report.selected.fftw) do
            _with_vec_plans(ops.interp, grid, WAVE_NTRANS;
                            tol, upsampfac=over, nthreads=report.selected.nufft)
        end
    return ProblemCache(grid, masks, ops.fourier_ops, interp, quad_weights, h,
                        report.selected, report, over)
end

# Cartesian FFT plans, NUFFT plans, and (probe-only) annular FFT plans built with
# one FFTW / FINUFFT thread choice. The ambient FFTW default is restored.
function _build_transfer_ops(grid::CompositeGrid, choice; tol, upsampfac, use_gpu_nufft)
    return FFTW.set_num_threads(choice.fftw) do
        fourier_ops = build_fourier_diff(grid.cartesian)
        interp = use_gpu_nufft ? build_batched_interpolation_gpu(grid; tol=tol) :
            build_batched_interpolation(grid; tol, upsampfac, nthreads=choice.nufft)
        ann_diff = [build_annular_diff_cache(ag) for ag in grid.annular_grids]
        return (; fourier_ops, interp, ann_diff)
    end
end

# Representative per-field transfer work of the RHS hot path, on fixed data.
function _transfer_probe(grid::CompositeGrid{T}) where T
    cart = grid.cartesian
    Nx, Ny = cart.Nx, cart.Ny
    u = [sin(T(0.17) * i) + cos(T(0.31) * j) for i in 1:Nx, j in 1:Ny]
    u_out = similar(u)
    u_full = zeros(Complex{T}, Nx, Ny)
    u_hat = zeros(Complex{T}, Nx ÷ 2 + 1, Ny)
    ann = [zeros(T, ag.domain.Ntheta, ag.domain.basis.M) for ag in grid.annular_grids]
    ann_out = [similar(a) for a in ann]
    buf = zeros(ComplexF64, sum(length, ann; init=0))
    return function (ops)
        f = ops.fourier_ops
        forward!(u_hat, f, u)
        rfft_to_fft!(u_full, f, u_hat)
        if !isempty(ann)
            fourier_to_all_annular!(ann, ops.interp, u_full, buf)
            for k in eachindex(ann)
                diff_eta!(ann_out[k], grid.annular_grids[k], ann[k], ops.ann_diff[k])
            end
            all_annular_to_fourier!(u_full, ops.interp, ann_out, buf)
        end
        fft_to_rfft!(u_hat, f, u_full)
        inverse!(u_out, f, u_hat, u_hat)
        return nothing
    end
end

# --------------------------------------------------------------------------
# RHSWorkspace: mutable scratch arrays for zero-allocation RHS evaluation
# --------------------------------------------------------------------------

"""
    RHSWorkspace{T<:AbstractFloat, DC<:AnnularDiffCache{T}}

PDE-specific scratch arrays for zero-allocation RHS evaluation in the time loop.
Created once before integration via `RHSWorkspace(cache, n_fields)`.

The number of fields depends on the PDE: 1 for advection, 3 for the wave equation.
When `cache.interp` has vectorized NUFFT plans and `n_fields ≥ ntrans_vec`, the
workspace also holds their `(Nx, Ny, ntrans_vec)` spectra and NUFFT buffer.
"""
struct RHSWorkspace{T<:AbstractFloat, DC<:AnnularDiffCache{T}}
    fourier::FourierWorkspace{T}               # scratch for the Fourier operators
    fft_scratch::Matrix{Complex{T}}            # (Nx, Ny) for rfft_to_fft!

    fourier_hat::Vector{Matrix{Complex{T}}}    # n_fields × (Nx÷2+1, Ny)
    fourier_phys::Vector{Matrix{T}}            # n_fields × (Nx, Ny)

    annular_scratch::Vector{Vector{Matrix{T}}} # [grid_k][field] = (Nθ_k, M_k)
    bdy_vals::Vector{Vector{Vector{T}}}        # [grid_k][field] = length Nθ_k

    ann_diff_cache::Vector{DC}                         # [grid_k] FFT plans + scratch
    ann_skew_scratch::Vector{NTuple{4, Matrix{T}}}     # [grid_k] 4 work matrices for skew_advect
    ann_Vxi::Vector{Matrix{T}}                         # [grid_k] contravariant velocity ξ
    ann_Veta::Vector{Matrix{T}}                        # [grid_k] contravariant velocity η
    ann_pen_vecs::Vector{NTuple{6, Vector{T}}}         # [grid_k] 6 scratch vectors for penalty
    ann_zero_bc::Vector{Vector{T}}                     # [grid_k] permanently zeroed BC vector
    finufft_buf_L2F::Vector{ComplexF64}                # flat FINUFFT input buffer, length N_total
    finufft_buf_F2L::Vector{ComplexF64}                # flat FINUFFT output buffer, length N_total
    coupling_ann::Vector{Matrix{T}}                    # [grid_k] annular coupling result

    # Vectorized NUFFT (cache.interp.ntrans_vec fields per call); empty when unused
    fft_scratch_vec::Array{Complex{T}, 3}              # (Nx, Ny, ntrans_vec) full spectra
    finufft_buf_vec::Matrix{ComplexF64}                # (N_total, ntrans_vec) NUFFT buffer
end

"""
    RHSWorkspace(cache::ProblemCache{T}, n_fields::Int) where T

Allocate scratch arrays sized to match the grids in `cache`.
"""
function RHSWorkspace(cache::ProblemCache{T}, n_fields::Int) where T
    cart = cache.grid.cartesian
    Nx, Ny = cart.Nx, cart.Ny
    Nkx = Nx ÷ 2 + 1
    n_ann = length(cache.grid.annular_grids)

    fourier = FourierWorkspace(cache.fourier_ops)
    fft_scratch = zeros(Complex{T}, Nx, Ny)
    fourier_hat = [zeros(Complex{T}, Nkx, Ny) for _ in 1:n_fields]
    fourier_phys = [zeros(T, Nx, Ny) for _ in 1:n_fields]

    annular_scratch = [
        [zeros(T, cache.grid.annular_grids[k].domain.Ntheta,
               cache.grid.annular_grids[k].domain.basis.M) for _ in 1:n_fields]
        for k in 1:n_ann]

    bdy_vals = [
        [zeros(T, cache.grid.annular_grids[k].domain.Ntheta) for _ in 1:n_fields]
        for k in 1:n_ann]

    # --- Phase C: zero-allocation workspace ---
    # Annular FFT plans use the cache's selected FFTW thread count.
    ann_diff_cache = FFTW.set_num_threads(cache.threads.fftw) do
        [build_annular_diff_cache(cache.grid.annular_grids[k]) for k in 1:n_ann]
    end

    ann_skew_scratch = [
        ntuple(_ -> zeros(T, cache.grid.annular_grids[k].domain.Ntheta,
                          cache.grid.annular_grids[k].domain.basis.M), 4)
        for k in 1:n_ann]

    ann_Vxi = [zeros(T, cache.grid.annular_grids[k].domain.Ntheta,
                     cache.grid.annular_grids[k].domain.basis.M) for k in 1:n_ann]
    ann_Veta = [zeros(T, cache.grid.annular_grids[k].domain.Ntheta,
                      cache.grid.annular_grids[k].domain.basis.M) for k in 1:n_ann]

    ann_pen_vecs = [
        ntuple(_ -> zeros(T, cache.grid.annular_grids[k].domain.Ntheta), 6)
        for k in 1:n_ann]

    ann_zero_bc = [zeros(T, cache.grid.annular_grids[k].domain.Ntheta) for k in 1:n_ann]

    # Single flat FINUFFT buffers of total size N_total = ∑ Nθ_k * M_k
    N_total = n_ann == 0 ? 0 :
              sum(cache.grid.annular_grids[k].domain.Ntheta *
                  cache.grid.annular_grids[k].domain.basis.M for k in 1:n_ann)
    finufft_buf_L2F = zeros(ComplexF64, N_total)
    finufft_buf_F2L = zeros(ComplexF64, N_total)

    coupling_ann = [zeros(T, cache.grid.annular_grids[k].domain.Ntheta,
                          cache.grid.annular_grids[k].domain.basis.M) for k in 1:n_ann]

    nvec = cache.interp.ntrans_vec
    use_vec = nvec > 0 && n_fields >= nvec   # wave / Gordon workspaces
    fft_scratch_vec = use_vec ? zeros(Complex{T}, Nx, Ny, nvec) : zeros(Complex{T}, 0, 0, 0)
    finufft_buf_vec = use_vec ? zeros(ComplexF64, N_total, nvec) : zeros(ComplexF64, 0, 0)

    # Every annulus gets the same plan types; their element type is the DC parameter
    DC = n_ann == 0 ? AnnularDiffCache{T} : typeof(first(ann_diff_cache))
    return RHSWorkspace{T, DC}(fourier, fft_scratch, fourier_hat, fourier_phys,
                            annular_scratch, bdy_vals,
                            convert(Vector{DC}, ann_diff_cache), ann_skew_scratch,
                            ann_Vxi, ann_Veta, ann_pen_vecs, ann_zero_bc,
                            finufft_buf_L2F, finufft_buf_F2L, coupling_ann,
                            fft_scratch_vec, finufft_buf_vec)
end
