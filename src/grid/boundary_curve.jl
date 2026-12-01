# --------------------------------------------------------------------------
# FourierBoundaryCurve: Fourier-parameterized closed boundary curve in 2D
# --------------------------------------------------------------------------

"""
    FourierBoundaryCurve{T<:AbstractFloat}

A closed 2D boundary curve parameterized by arc-length-like parameter `s ∈ [0, 2π)`,
represented by N equispaced samples and their Fourier coefficients.

Fields are stored in **SoA layout** (separate x, y arrays) for FFT compatibility
and SIMD-friendly geometric operations.
"""
struct FourierBoundaryCurve{T<:AbstractFloat}
    N::Int
    # Fourier coefficients for spectral interpolation at arbitrary s
    xhat::Vector{Complex{T}}
    yhat::Vector{Complex{T}}
    # Evaluated geometry at equispaced nodes s_j = 2π·j/N, j = 0, ..., N-1
    x::Vector{T}
    y::Vector{T}
    xs::Vector{T}       # dx/ds
    ys::Vector{T}       # dy/ds
    xss::Vector{T}      # d²x/ds²
    yss::Vector{T}      # d²y/ds²
    nx::Vector{T}       # outward normal x-component
    ny::Vector{T}       # outward normal y-component
    phi::Vector{T}      # speed |X_s|
    kappa::Vector{T}    # signed curvature
end

"""
    fourier_wavenumbers(N) -> Vector{Int}

Integer wavenumbers of a length-`N` DFT in standard FFT order,
`[0, 1, ..., N/2-1, -N/2, ..., -1]` for even `N` (the Nyquist mode is `-N/2`)
and `[0, 1, ..., (N-1)/2, -(N-1)/2, ..., -1]` for odd `N`. This is
`FFTW.fftfreq(N, N)` as integers and the one place the package builds them.
"""
fourier_wavenumbers(N::Int) = Int.(fftfreq(N, N))

"""
    fourier_boundary_curve(x_vals, y_vals; T=Float64)

Construct a `FourierBoundaryCurve` from sampled positions `(x_vals[j], y_vals[j])`
at equispaced nodes `s_j = 2π·j/N`, `j = 0, ..., N-1`.

Computes derivatives via FFT spectral differentiation, then derives normals,
speed, and curvature.

The curve is assumed to be **counter-clockwise** for an interior domain, so that
the outward normal points away from the enclosed region.
"""
function fourier_boundary_curve(x_vals::AbstractVector, y_vals::AbstractVector;
                                T::Type{<:AbstractFloat}=Float64)
    N = length(x_vals)
    @assert length(y_vals) == N
    @assert iseven(N) "N must be even"

    x_T = T.(x_vals)
    y_T = T.(y_vals)

    # Fourier coefficients
    xhat = fft(x_T)
    yhat = fft(y_T)

    # Wavenumbers
    k = fourier_wavenumbers(N)
    ik = im .* k

    # First derivative: multiply by ik, IFFT
    xs_hat = ik .* xhat
    ys_hat = ik .* yhat
    xs_T = real.(ifft(xs_hat))
    ys_T = real.(ifft(ys_hat))

    # Second derivative: multiply by (ik)²
    ik2 = -(k .* k)  # (ik)² = -k²
    xss_hat = ik2 .* xhat
    yss_hat = ik2 .* yhat
    xss_T = real.(ifft(xss_hat))
    yss_T = real.(ifft(yss_hat))

    # Speed
    phi_T = @. sqrt(xs_T^2 + ys_T^2)

    # Outward normal for CCW interior domain: n = (ys/φ, -xs/φ)
    nx_T = ys_T ./ phi_T
    ny_T = -(xs_T ./ phi_T)

    # Signed curvature: κ = -(n · X_ss) / φ²
    kappa_T = @. -(nx_T * xss_T + ny_T * yss_T) / phi_T^2

    return FourierBoundaryCurve{T}(
        N, xhat, yhat,
        x_T, y_T, xs_T, ys_T, xss_T, yss_T,
        nx_T, ny_T, phi_T, kappa_T
    )
end

"""
    constant_speed_nodes(f, N; T=Float64, oversample=4, newton_maxiter=20, newton_tol=1e-14)

Compute N parameter values `s_i` such that the curve `f(s_i)` is sampled at
constant arc-length spacing.

Algorithm:
1. Sample `f` on an oversampled equispaced grid (M = oversample·N points),
   compute speed `σ(s) = |X'(s)|` via FFT. Oversampling avoids aliasing
   in `σ = √(x_s² + y_s²)` which is non-bandlimited.
2. Decompose `σ = σ_mean + σ̃` (zero-mean part), integrate `σ̃` spectrally.
3. Newton iteration to invert the arc-length map `α(s) = s + L̃(s)/σ_mean`,
   evaluating `L̃` and `L̃'` at the iterates with `fourier_series_eval`.
"""
function constant_speed_nodes(f::Function, N::Int;
                               T::Type{<:AbstractFloat}=Float64,
                               oversample::Int=4,
                               newton_maxiter::Int=20,
                               newton_tol::Real=1e-14)
    s_eq = T.(range(T(0), T(2π); length=N+1)[1:N])

    # Oversample to resolve σ(s) = |X'(s)| accurately
    M = oversample * N
    M = iseven(M) ? M : M + 1 # Force M to be even for clean Nyquist logic
    half_M = M ÷ 2
    
    s_fine = T.(range(T(0), T(2π); length=M+1)[1:M])

    # Sample the parametric function
    x_fine = Vector{T}(undef, M)
    y_fine = Vector{T}(undef, M)
    for j in 1:M
        x_fine[j], y_fine[j] = f(s_fine[j])
    end

    k_fine = fourier_wavenumbers(M)

    # Spectral differentiation
    xhat_fine = fft(x_fine)
    yhat_fine = fft(y_fine)
    ik_fine = im .* k_fine
    xs_fine = T.(real.(ifft(ik_fine .* xhat_fine)))
    ys_fine = T.(real.(ifft(ik_fine .* yhat_fine)))
    sigma = @. sqrt(xs_fine^2 + ys_fine^2)

    # Check if already constant speed
    sigma_max = maximum(sigma)
    sigma_min = minimum(sigma)
    if (sigma_max - sigma_min) / sigma_max < 16 * eps(T)
        return s_eq
    end

    # Spectral integration
    sigma_hat = fft(sigma)
    sigma_mean = real(sigma_hat[1]) / M
    L_tilde_hat = zeros(Complex{T}, M)
    for j in 2:M
        kj = k_fine[j]
        abs(kj) == half_M && continue   # skip Nyquist for integration
        L_tilde_hat[j] = sigma_hat[j] / (im * kj)
    end

    # Newton iteration on α(s) = s + L̃(s)/σ_mean, α'(s) = 1 + L̃'(s)/σ_mean;
    # L̃ and L̃' at the unconverged nodes come from one fourier_series_eval call.
    s_result = copy(s_eq)
    active = collect(1:N)
    for iter in 1:newton_maxiter
        isempty(active) && break
        E = fourier_series_eval(L_tilde_hat, view(s_result, active), (0, 1))
        n_left = 0
        @inbounds for (a, i) in enumerate(active)
            s = s_result[i]
            alpha_val   = s + real(E[a, 1]) / sigma_mean
            alpha_prime = one(T) + real(E[a, 2]) / sigma_mean
            ds = (alpha_val - s_eq[i]) / alpha_prime
            s_result[i] = s - ds
            if abs(ds) >= T(newton_tol)
                n_left += 1
                active[n_left] = i
            end
        end
        resize!(active, n_left)
    end

    return mod.(s_result, T(2π))
end

"""
    fourier_boundary_curve(parametric_func, N; T=Float64, constant_speed=true)

Construct a `FourierBoundaryCurve` by sampling a parametric function
`parametric_func(s) -> (x, y)` at N nodes.

When `constant_speed=true` (default), the nodes are chosen so that the
resulting discrete curve has constant speed `φ = |X_s| = const`. This is
achieved by reparameterizing to arc-length via spectral integration and
Newton iteration.
"""
function fourier_boundary_curve(f::Function, N::Int;
                                T::Type{<:AbstractFloat}=Float64,
                                constant_speed::Bool=true, oversample=2)
    if constant_speed
        s_nodes = constant_speed_nodes(f, N; T=T, oversample=oversample)
    else
        s_nodes = T.(range(T(0), T(2π); length=N+1)[1:N])
    end
    x_vals = Vector{T}(undef, N)
    y_vals = Vector{T}(undef, N)
    for j in 1:N
        xj, yj = f(s_nodes[j])
        x_vals[j] = xj
        y_vals[j] = yj
    end
    return fourier_boundary_curve(x_vals, y_vals; T=T)
end
