# --------------------------------------------------------------------------
# Extended-precision setup helpers
# --------------------------------------------------------------------------

"""
    DEFAULT_SETUP_PRECISION

Scalar type used for one-time geometry setup (Legendre basis matrices, annular
metric, Jacobian, quadrature weights) before rounding to the runtime type.
`Double64` (~32 digits) removes the roundoff that Float64 assembly of the
Legendre spectral operators accumulates at large radial order. Runtime
operators never touch extended arithmetic.
"""
const DEFAULT_SETUP_PRECISION = Double64

# Never downgrade: a BigFloat (or Double64) runtime grid keeps its own precision.
_setup_type(::Type{T}, ::Type{S}) where {T, S} = precision(S) > precision(T) ? S : T

_rounded(::Type{T}, x::AbstractArray) where T = T.(x)
_rounded(::Type{T}, x) where T = x

"""Rebuild a struct `W{S}` as `W{T}` by converting every array field to `T`."""
_round_fields(::Type{W}, ::Type{T}, x) where {W, T} =
    W{T}((_rounded(T, getfield(x, f)) for f in fieldnames(typeof(x)))...)

"""
    _setup_dft(v; inverse=false)

DFT used during geometry setup, with the same convention as `fft`/`ifft`.
Float32/Float64 data go through FFTW. Other (extended) types, which FFTW does
not support, use a direct DFT in the scalar type of `v`: exact-zero input
coefficients are skipped, so resampled (zero-padded) curve spectra cost
O(nnz · n), threaded over output entries.
"""
_setup_dft(v::AbstractVector{<:Union{Complex{Float32}, Complex{Float64}}}; inverse::Bool=false) =
    inverse ? ifft(v) : fft(v)

function _setup_dft(v::AbstractVector{<:Number}; inverse::Bool=false)
    S = real(float(eltype(v)))
    n = length(v)
    roots = [cispi(S(inverse ? 2 : -2) * S(j) / S(n)) for j in 0:(n-1)]
    nz = [j for j in 0:(n-1) if !iszero(v[j+1])]
    vals = Complex{S}.(v[nz .+ 1])
    out = zeros(Complex{S}, n)
    Threads.@threads for k in 0:(n-1)
        acc = zero(Complex{S})
        @inbounds for (j, vj) in zip(nz, vals)
            acc += vj * roots[rem(j * k, n) + 1]
        end
        out[k+1] = inverse ? acc / S(n) : acc
    end
    return out
end
