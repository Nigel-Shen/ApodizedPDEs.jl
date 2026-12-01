# --------------------------------------------------------------------------
# DPSS (Discrete Prolate Spheroidal Sequence) computation
# --------------------------------------------------------------------------

"""
    dpss_taper(N::Int, bandwidth::Real; T::Type{<:AbstractFloat}=Float64, periodic::Bool=false)

Compute the first DPSS (Slepian) taper of length `N` with half-bandwidth `bandwidth`.

The DPSS taper is the discrete sequence that maximizes energy concentration in the
frequency band `[-bandwidth/N, bandwidth/N]`. It is computed as the leading eigenvector
of a symmetric tridiagonal matrix (the Slepian matrix).

If `periodic=true`, compute DPSS of length `N+1` and return the first `N` elements
(before trimming). This gives the periodic-even symmetry `u[j] = u[N+2-j]` needed for
the Fourier antiderivative in `SmoothHeaviside` to be exactly antisymmetric about π.

The returned taper is trimmed of near-zero tails and normalized by `√N`.

Returns a vector of length ≤ `N`.
"""
function dpss_taper(N::Int, bandwidth::Real; T::Type{<:AbstractFloat}=Float64,
                    periodic::Bool=false)
    Ncomp = periodic ? N + 1 : N
    W = bandwidth / Ncomp  # half-bandwidth in [0, 0.5]

    # Build symmetric tridiagonal Slepian matrix
    # Diagonal: ((Ncomp-1)/2 - i)^2 * cos(2π W),  i = 0, ..., Ncomp-1
    # Off-diagonal: i*(Ncomp-i)/2,  i = 1, ..., Ncomp-1
    half = T(Ncomp - 1) / 2
    cos2piW = cos(2 * T(π) * W)
    diag_main = [(half - T(i))^2 * cos2piW for i in 0:(Ncomp-1)]
    diag_off = [T(i) * T(Ncomp - i) / 2 for i in 1:(Ncomp-1)]

    S = SymTridiagonal(diag_main, diag_off)

    # Leading eigenvector (largest eigenvalue)
    eig = eigen(S)
    idx = argmax(eig.values)
    v = T.(eig.vectors[:, idx])

    # Normalize by √N to match DSP.jl convention
    v .*= sqrt(T(Ncomp))

    # Enforce positive-center convention
    if v[Ncomp ÷ 2 + 1] < 0
        v .*= -1
    end

    # For periodic mode: drop the last element to get periodic-even symmetry
    if periodic
        v = v[1:N]
    end

    # Trim near-zero tails symmetrically
    threshold = T(1e-12)
    Nt = 0
    for i in 1:N
        abs(v[i]) > threshold && break
        Nt += 1
    end

    return v[(Nt+1):(N-Nt)]
end
