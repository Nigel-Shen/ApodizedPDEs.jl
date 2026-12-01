# --------------------------------------------------------------------------
# Smooth Heaviside step function via DPSS + Chebyshev projection
# --------------------------------------------------------------------------

"""
    SmoothHeaviside{T<:AbstractFloat}

A smooth step function `h: [-1, 1] → [0, 1]` constructed from DPSS tapers and
stored as a Chebyshev polynomial expansion.

The construction pipeline:
1. Compute DPSS taper of length N with bandwidth parameter `nw`
2. Take Fourier antiderivative to form a smooth cumulative function
3. Mirror-extend to create a rising step on [0, π]
4. Evaluate at Chebyshev-Lobatto nodes (`fourier_series_eval`, a type-2 NUFFT)
5. Compute Chebyshev coefficients via DCT-I
6. Enforce exact step structure (`_enforce_step_endpoints!`, on by default via
   `exact_endpoints=true`): `h(x) + h(-x) = 1`, `h(±1) ∈ {0, 1}` and
   `h'(±1) = 0` to rounding

The function is callable: `h(x)` evaluates the smooth step at `x ∈ [-1, 1]`
via Clenshaw recurrence. `h(-1) ≈ 0`, `h(1) ≈ 1`.
"""
struct SmoothHeaviside{T<:AbstractFloat}
    cheb_coeffs::Vector{T}    # Chebyshev expansion coefficients
end

"""
    SmoothHeaviside(; nw::Real=8.0, N::Int=384, M::Int=56, T::Type{<:AbstractFloat}=Float64,
                      exact_endpoints::Bool=true)

Construct a `SmoothHeaviside` with the given DPSS bandwidth `nw`, Fourier
resolution `N` for the intermediate computation, and `M` Chebyshev modes
for the final expansion.

With `exact_endpoints=true` (default), the Chebyshev coefficients are
corrected so that `h(-1) = 0`, `h(1) = 1`, `h'(±1) = 0` and
`h(x) + h(-x) = 1` hold to rounding. `exact_endpoints=false` keeps the raw
DPSS projection, whose endpoint defects are ~1e-14 in value and ~1e-12 in slope.
"""
function SmoothHeaviside(; nw::Real=8.0, N::Int=384, M::Int=56,
                           T::Type{<:AbstractFloat}=Float64,
                           exact_endpoints::Bool=true)
    # Step 1: DPSS taper with periodic-even symmetry (trimmed of near-zero tails)
    # periodic=true computes DPSS of N+1 points and takes [1:N], giving u[j]=u[N+2-j]
    # symmetry. This ensures the Fourier antiderivative is exactly antisymmetric about π,
    # so the step function satisfies h(0) = 0.5 to machine precision.
    u = dpss_taper(N, nw; T=T, periodic=true)
    Nx = length(u)

    # Step 2: Fourier antiderivative
    u_hat = fft(u)
    u_mean = real(u_hat[1]) / Nx   # DC = mean of taper

    lambda = Complex{T}.(im .* fourier_wavenumbers(Nx))
    lambda[1] = one(Complex{T})  # avoid division by zero

    u_anti_hat = u_hat ./ lambda
    u_anti_hat[1] = zero(Complex{T})  # zero DC of antiderivative
    # The Nyquist mode (even Nx) has no antiderivative on the grid: its
    # contribution to real(ifft) vanishes at the nodes, so drop it.
    iseven(Nx) && (u_anti_hat[Nx ÷ 2 + 1] = zero(Complex{T}))

    x_uniform = [T(2π) * (j - 1) / Nx for j in 1:Nx]
    u_anti = real.(ifft(u_anti_hat)) .+ x_uniform .* u_mean
    u_anti ./= (T(2π) * u_mean)  # normalize: ~0 → ~1 over [0, 2π)

    # Step 3: Mirror-extend → rising step on [0, π], falling on [π, 2π)
    step_extend = vcat(u_anti, reverse(u_anti))
    step_hat = fft(step_extend)

    # Step 4: Evaluate at Chebyshev-Lobatto nodes via NUFFT type-2
    # Chebyshev-Lobatto nodes (decreasing): x_j = cos(π j / (M-1)), j = 0,...,M-1
    # Map to θ ∈ [0, π]: θ_j = (x_j + 1) π / 2
    cheb_nodes = [cos(T(π) * j / (M - 1)) for j in 0:(M-1)]
    theta_nodes = (cheb_nodes .+ 1) .* T(π) / 2

    f_vals = real.(fourier_series_eval(step_hat, theta_nodes)[:, 1])

    # Step 5: DCT-I → Chebyshev coefficients
    raw = FFTW.r2r(T.(f_vals), FFTW.REDFT00)
    cheb_coeffs = raw ./ (M - 1)
    cheb_coeffs[1] /= 2
    cheb_coeffs[end] /= 2

    # Step 6: exact endpoints. The DPSS taper is not exactly zero at its ends,
    # so the raw expansion misses 0/1 by ~1e-14 and has end slopes of ~1e-12.
    # Masks are clamped beyond ±1, so these defects become jumps/kinks, and the
    # annular interface SAT (data 0 for G₁·u) amplifies 1 - h(1) by 1/w_end ∝ M².
    exact_endpoints && _enforce_step_endpoints!(cheb_coeffs)

    return SmoothHeaviside{T}(cheb_coeffs)
end

# Make the Chebyshev expansion an exact step: h(x) + h(-x) = 1 (c₀ = 1/2, even
# coefficients zero), then subtract the odd cubic d₁T₁ + d₃T₃ that matches
# h(1) - 1 and h'(1) (using Tₙ(1) = 1, Tₙ'(1) = n²). By oddness the conditions
# at x = -1 follow. The change to h is of the size of the removed defects
# (≲ 1e-12 for nw ≥ 10; ~1e-10 for nw = 8).
function _enforce_step_endpoints!(c::AbstractVector{T}) where T
    M = length(c)
    M >= 4 || return c
    c[1] = one(T) / 2
    for k in 3:2:M                 # index k ↔ degree k-1: T₂, T₄, ...
        c[k] = zero(T)
    end
    v1 = sum(c) - one(T)                          # h(1) - 1
    s1 = sum(T((k - 1)^2) * c[k] for k in 1:M)    # h'(1) = Σ n² cₙ
    d3 = (s1 - v1) / 8
    d1 = v1 - d3
    c[2] -= d1
    c[4] -= d3
    return c
end

"""
    (h::SmoothHeaviside{T})(x::Real) where T

Evaluate the smooth step function at `x ∈ [-1, 1]` via Clenshaw recurrence
for Chebyshev polynomials. Returns ≈ 0 at x = -1, ≈ 1 at x = 1.
"""
function (h::SmoothHeaviside{T})(x::Real) where T
    t = clamp(T(x), -one(T), one(T))
    coeffs = h.cheb_coeffs
    M = length(coeffs)

    # Clenshaw recurrence for Chebyshev T_n:
    #   T_{n+1}(t) = 2t T_n(t) - T_{n-1}(t)
    # Evaluate S = sum_{k=0}^{M-1} a_k T_k(t)
    b_kp2 = zero(T)
    b_kp1 = zero(T)
    @inbounds for k in (M-1):-1:1
        b_k = 2t * b_kp1 - b_kp2 + coeffs[k+1]
        b_kp2 = b_kp1
        b_kp1 = b_k
    end
    return coeffs[1] + t * b_kp1 - b_kp2
end
