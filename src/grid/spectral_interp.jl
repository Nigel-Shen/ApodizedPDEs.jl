# --------------------------------------------------------------------------
# Spectral interpolation: Fourier series and curve quantities at arbitrary s
# --------------------------------------------------------------------------

# ==========================================================================
# Fourier series at arbitrary points: the single implementation
# ==========================================================================

# Run `f()` and restore FFTW's global planner thread count afterwards (also on
# error): FINUFFT may change it while planning, which would silently alter
# later FFTW plans.
_preserving_fftw_threads(f) = FFTW.set_num_threads(f, FFTW.get_num_threads())

# Requested FINUFFT tolerance: the smallest it accepts without a warning in
# double precision (observed error ≈ 1e-14 relative to the largest value).
const FOURIER_SERIES_NUFFT_TOL = 1e-15

"""
    fourier_series_eval(chat, s, derivs=(0,)) -> Matrix{Complex{T}}

Evaluate, at arbitrary points `s`, the trigonometric interpolant of `N`
equispaced samples (`s_j = 2πj/N`) whose DFT is `chat` (unnormalized, standard
FFT layout as returned by `fft`), together with its derivatives. Column `j` of
the result (size `length(s) × length(derivs)`) holds the derivative of order
`derivs[j]`:

    f(s) = (1/N) [ Σ_{|k|<N/2} ĉₖ e^{iks} + ĉ_{N/2} cos(Ns/2) ]

The Nyquist mode is split evenly between `±N/2`, so real samples give a real
interpolant; derivatives are the exact derivatives of `f`. For a curve, pass
`ẑ = x̂ + i·ŷ` and read `x`, `y` from the real and imaginary parts.

For `Float32` / `Float64` coefficients this is one type-2 NUFFT (FINUFFT,
`ntrans = length(derivs)`, tolerance `1e-15`, one thread, computed in double
precision);
other number types fall back to exact direct summation in that type.
"""
function fourier_series_eval(chat::AbstractVector{<:Complex}, s::AbstractVector{<:Real},
                             derivs::Tuple{Vararg{Int}}=(0,))
    T = real(eltype(chat))
    N = length(chat)
    iseven(N) || throw(ArgumentError("fourier_series_eval: length(chat) must be even, got $N"))
    K = N ÷ 2
    # Centred modes k = -K, …, K (N + 1 of them), Nyquist split over ±K
    fk = Matrix{Complex{T}}(undef, N + 1, length(derivs))
    @inbounds for (j, d) in enumerate(derivs), m in 1:N+1
        k = m - 1 - K
        c = abs(k) == K ? chat[K+1] / 2 : chat[mod(k, N) + 1]
        fk[m, j] = Complex{T}((im * k)^d) * c / N
    end
    return _eval_centred_modes(fk, s)
end

# Type-2 NUFFT for FINUFFT-supported types (always run in double precision)
function _eval_centred_modes(fk::Matrix{Complex{T}}, s::AbstractVector{<:Real}) where T<:Union{Float32, Float64}
    isempty(s) && return Matrix{Complex{T}}(undef, 0, size(fk, 2))
    x  = Float64[mod(Float64(si), 2π) for si in s]
    fk64 = Matrix{ComplexF64}(fk)
    # Small one-off 1D transforms: a single thread avoids OpenMP start-up cost
    c = _preserving_fftw_threads() do
        nufft1d2(x, +1, FOURIER_SERIES_NUFFT_TOL, fk64; modeord=0, nthreads=1)
    end
    return Matrix{Complex{T}}(reshape(c, length(s), size(fk, 2)))
end

# Direct summation for any other number type (e.g. Double64)
function _eval_centred_modes(fk::Matrix{Complex{T}}, s::AbstractVector{<:Real}) where T
    K = (size(fk, 1) - 1) ÷ 2
    out = zeros(Complex{T}, length(s), size(fk, 2))
    @inbounds for (p, sp) in enumerate(s)
        e1 = cis(T(sp)); e = cis(-K * T(sp))     # e^{iks}, starting at k = -K
        for m in axes(fk, 1)
            for j in axes(fk, 2)
                out[p, j] += fk[m, j] * e
            end
            e *= e1
        end
    end
    return out
end

"""
    evaluate_at(curve::FourierBoundaryCurve{T}, s::Real) -> NamedTuple
    evaluate_at(curve::FourierBoundaryCurve{T}, s::AbstractVector) -> NamedTuple of vectors

Evaluate the boundary curve position, first and second derivatives, normal,
speed and curvature at arbitrary parameter values `s`, from the stored Fourier
coefficients (`fourier_series_eval` on `x̂ + i·ŷ`, one NUFFT for all points).

Returns a `NamedTuple` with fields `x, y, xs, ys, xss, yss, nx, ny, phi, kappa`
(scalars for scalar `s`, vectors for a vector of points). Evaluate many points
with one call rather than one call per point.
"""
function evaluate_at(curve::FourierBoundaryCurve{T}, s::AbstractVector{<:Real}) where T
    Z = fourier_series_eval(curve.xhat .+ im .* curve.yhat, s, (0, 1, 2))
    x,  y   = real.(Z[:, 1]), imag.(Z[:, 1])
    xs, ys  = real.(Z[:, 2]), imag.(Z[:, 2])
    xss, yss = real.(Z[:, 3]), imag.(Z[:, 3])
    phi = @. sqrt(xs^2 + ys^2)
    nx = ys ./ phi
    ny = -(xs ./ phi)
    kappa = @. -(nx * xss + ny * yss) / phi^2
    return (x=x, y=y, xs=xs, ys=ys, xss=xss, yss=yss, nx=nx, ny=ny, phi=phi, kappa=kappa)
end

evaluate_at(curve::FourierBoundaryCurve{T}, s::Real) where T =
    map(first, evaluate_at(curve, T[s]))

"""
    resample_fourier(chat::Vector{Complex{T}}, N_old::Int, N_new::Int)

Resample Fourier coefficients from length `N_old` to `N_new` by zero-padding
(upsampling) or truncating (downsampling) in the frequency domain.

Preserves the standard FFT layout: [0, 1, ..., N/2-1, -N/2, ..., -1].
The output is scaled so that `ifft(result)` gives correctly scaled values.
The coefficient scalar type is retained, so setup can resample in extended
precision.
"""
function resample_fourier(chat::Vector{Complex{T}}, N_old::Int, N_new::Int) where T
    N_old == N_new && return copy(chat)

    result = zeros(Complex{T}, N_new)
    half_old = N_old ÷ 2
    half_new = N_new ÷ 2

    # Number of positive frequencies to copy (excluding Nyquist)
    n_pos = min(half_old, half_new)
    # Number of negative frequencies to copy
    n_neg = min(half_old, half_new)

    # Copy positive frequencies: indices 1..n_pos (wavenumbers 0..n_pos-1)
    for j in 1:n_pos
        result[j] = chat[j]
    end

    # Copy negative frequencies: from end of old to end of new
    for j in 1:n_neg
        result[N_new - j + 1] = chat[N_old - j + 1]
    end

    # Scale to account for different IFFT normalization: ifft divides by N
    # old: x = ifft(chat) divides by N_old → chat = N_old * X_k
    # new: x_new = ifft(result) divides by N_new → result should be N_new * X_k
    scale = T(N_new) / T(N_old)
    result .*= scale

    return result
end
