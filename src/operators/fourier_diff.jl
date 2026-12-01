# --------------------------------------------------------------------------
# Fourier spectral differentiation on the Cartesian background grid
# --------------------------------------------------------------------------

"""
    FourierDiffOps{T, PF, PI}

Precomputed wavenumber multipliers and FFT plans for spectral differentiation
on a periodic Cartesian grid `Nx × Ny` with period `Lx × Ly`.

Uses `rfft`/`irfft` internally; Fourier-space arrays have size `(Nx÷2+1, Ny)`.
For FINUFFT interop, use `rfft_to_fft!` to reconstruct the full `(Nx, Ny)`
spectrum via conjugate symmetry.

`FourierDiffOps` holds no mutable scratch: every operator writes only to the
arrays it is given. Scratch lives in a separate [`FourierWorkspace`](@ref).

# Typical workflow

    fws = FourierWorkspace(ops)
    forward!(û, ops, u)               # û = rfft(u)
    ∂x!(dûx, ops, û)                  # dûx = ikx .* û
    ∂y!(dûy, ops, û)                  # dûy = iky .* û
    inverse!(dux, ops, dûx, fws.tmp_hat)   # back to physical space (dûx preserved)
    rfft_to_fft!(û_full, ops, û)      # expand for FINUFFT

# Thread safety

The operator itself is read-only after construction. Concurrent calls from
several threads are safe as long as each thread uses its own output arrays
and its own `FourierWorkspace`.
"""
struct FourierDiffOps{T<:AbstractFloat, PF, PI}
    Nx::Int
    Ny::Int
    Lx::T
    Ly::T
    # Wavenumber multipliers
    ikx::Vector{Complex{T}}            # im·kx, length Nx÷2+1, Nyquist zeroed
    iky::Matrix{Complex{T}}            # im·ky, size (1, Ny), Nyquist zeroed
    neg_ksq::Matrix{T}                 # -(kx² + ky²), size (Nx÷2+1, Ny)
    # FFT plans
    plan_fwd::PF                       # rfft:  (Nx, Ny) → (Nx÷2+1, Ny)
    plan_inv::PI                       # irfft: (Nx÷2+1, Ny) → (Nx, Ny)
end

"""
    FourierWorkspace{T}
    FourierWorkspace(ops::FourierDiffOps{T})

Scratch arrays for the Fourier operators that need temporaries
(`inverse!`, variable-velocity `skew_advect!`) and for RHS code that needs a
spare half-spectrum.

| field       | size          | role                                             |
|-------------|---------------|--------------------------------------------------|
| `u_hat`     | `(Nx÷2+1, Ny)` | spare half-spectrum                              |
| `tmp_hat`   | `(Nx÷2+1, Ny)` | c2r scratch (`irfft` destroys its input)          |
| `tmp_phys`  | `(Nx, Ny)`    | physical scratch                                 |
| `tmp_phys2` | `(Nx, Ny)`    | second physical scratch                          |

Use one workspace per thread (or per concurrently running RHS).
"""
struct FourierWorkspace{T<:AbstractFloat}
    u_hat::Matrix{Complex{T}}
    tmp_hat::Matrix{Complex{T}}
    tmp_phys::Matrix{T}
    tmp_phys2::Matrix{T}
end

function FourierWorkspace(ops::FourierDiffOps{T}) where T
    Nkx = ops.Nx ÷ 2 + 1
    return FourierWorkspace{T}(zeros(Complex{T}, Nkx, ops.Ny),
                               zeros(Complex{T}, Nkx, ops.Ny),
                               zeros(T, ops.Nx, ops.Ny),
                               zeros(T, ops.Nx, ops.Ny))
end

# ======================================================================
#  Constructors
# ======================================================================

"""
    build_fourier_diff(Nx, Ny, Lx, Ly; flags=FFTW.MEASURE)

Construct `FourierDiffOps` for a periodic domain of period `Lx × Ly` with
`Nx × Ny` grid points.  Both `Nx` and `Ny` must be even.

Wavenumber layout (rfft):
- `kx = [0, 1, …, Nx/2] · 2π/Lx`  (length `Nx÷2+1`)
- `ky = [0, 1, …, Ny/2−1, −Ny/2, …, −1] · 2π/Ly`  (length `Ny`)
- Nyquist zeroed in `ikx`, `iky`; kept in `neg_ksq`.
"""
function build_fourier_diff(Nx::Int, Ny::Int, Lx::T, Ly::T;
                            flags=FFTW.MEASURE) where T<:AbstractFloat
    @assert iseven(Nx) && iseven(Ny) "Nx and Ny must be even"
    @assert Lx > 0 && Ly > 0 "Domain sizes must be positive"

    Nkx = Nx ÷ 2 + 1
    kx_int = 0:Nx÷2                    # rfft half spectrum along x
    ky_int = fourier_wavenumbers(Ny)   # full FFT order along y
    sx = T(2π) / Lx
    sy = T(2π) / Ly

    # First-derivative multipliers (Nyquist zeroed)
    ikx = [im * T(k) * sx for k in kx_int]
    ikx[end] = zero(Complex{T})

    iky = Matrix{Complex{T}}(undef, 1, Ny)
    for j in 1:Ny
        iky[1, j] = im * T(ky_int[j]) * sy
    end
    iky[1, Ny÷2+1] = zero(Complex{T})

    # Laplacian multiplier (Nyquist NOT zeroed)
    neg_ksq = Matrix{T}(undef, Nkx, Ny)
    for j in 1:Ny, i in 1:Nkx
        neg_ksq[i, j] = -((T(kx_int[i]) * sx)^2 + (T(ky_int[j]) * sy)^2)
    end

    # FFT plans
    plan_phys = Matrix{T}(undef, Nx, Ny)
    plan_hat  = Matrix{Complex{T}}(undef, Nkx, Ny)
    plan_fwd  = plan_rfft(plan_phys; flags=flags)
    plan_inv  = plan_irfft(plan_hat, Nx; flags=flags)

    return FourierDiffOps{T, typeof(plan_fwd), typeof(plan_inv)}(
        Nx, Ny, Lx, Ly, ikx, iky, neg_ksq, plan_fwd, plan_inv)
end

"""
    build_fourier_diff(cart::CartesianSpec; kwargs...)

Construct from a `CartesianSpec`.  Period inferred as `Lx = Nx·dx`, `Ly = Ny·dy`.
"""
function build_fourier_diff(cart::CartesianSpec{T}; kwargs...) where T
    return build_fourier_diff(cart.Nx, cart.Ny,
                              T(cart.Nx) * cart.dx, T(cart.Ny) * cart.dy; kwargs...)
end

# ======================================================================
#  Transforms
# ======================================================================

"""
    forward!(û, ops, u) → û

Compute `rfft(u)` into `û` (size `(Nx÷2+1, Ny)`).
"""
function forward!(û::AbstractMatrix{<:Complex},
                  ops::FourierDiffOps, u::AbstractMatrix)
    mul!(û, ops.plan_fwd, u)
    return û
end

"""
    inverse!(u, ops, û, scratch) → u
    inverse!(u, ops, û)          → u   (allocates)

Compute `irfft(û)` into `u`. FFTW's c2r transform destroys its input, so `û`
is first copied into `scratch` (a `(Nx÷2+1, Ny)` complex array, e.g.
`fws.tmp_hat`) and `û` is preserved. Passing `scratch === û` skips the copy
and lets the transform overwrite `û`.

The 3-argument form allocates a fresh scratch array; use the 4-argument form
in hot loops.
"""
function inverse!(u::AbstractMatrix, ops::FourierDiffOps,
                  û::AbstractMatrix{<:Complex}, scratch::AbstractMatrix{<:Complex})
    scratch === û || copyto!(scratch, û)
    mul!(u, ops.plan_inv, scratch)
    return u
end

inverse!(u::AbstractMatrix, ops::FourierDiffOps, û::AbstractMatrix{<:Complex}) =
    inverse!(u, ops, û, copy(û))

# ======================================================================
#  Spectrum conversion  (rfft ↔ full FFT for FINUFFT)
# ======================================================================

"""
    rfft_to_fft!(û_full, ops, û) → û_full

Reconstruct the full `(Nx, Ny)` complex spectrum from the half-spectrum
`(Nx÷2+1, Ny)` using conjugate symmetry of real-valued data.
Output uses standard FFT layout, compatible with FINUFFT `modeord=1`.
"""
function rfft_to_fft!(û_full::AbstractMatrix{Complex{T}},
                      ops::FourierDiffOps{T},
                      û::AbstractMatrix{<:Complex}) where T
    Nx, Ny = ops.Nx, ops.Ny
    Nkx = Nx ÷ 2 + 1

    @views û_full[1:Nkx, :] .= û

    for i in Nkx+1:Nx
        i_conj = Nx - i + 2
        for j in 1:Ny
            j_conj = j == 1 ? 1 : Ny - j + 2
            û_full[i, j] = conj(û[i_conj, j_conj])
        end
    end
    return û_full
end

"""
    rfft_to_fft(ops, û) → û_full

Allocating version.
"""
function rfft_to_fft(ops::FourierDiffOps{T}, û::AbstractMatrix{<:Complex}) where T
    û_full = Matrix{Complex{T}}(undef, ops.Nx, ops.Ny)
    return rfft_to_fft!(û_full, ops, û)
end

"""
    fft_to_rfft!(û, ops, û_full) → û

Extract the half-spectrum `(Nx÷2+1, Ny)` from a full `(Nx, Ny)` spectrum.
"""
function fft_to_rfft!(û::AbstractMatrix{<:Complex}, ops::FourierDiffOps,
                      û_full::AbstractMatrix{<:Complex})
    Nkx = ops.Nx ÷ 2 + 1
    @views û .= û_full[1:Nkx, :]
    return û
end

# ======================================================================
#  Fourier-space differential operators
# ======================================================================

"""    ∂x!(dû, ops, û)    Partial derivative `∂/∂x` in Fourier space: `dû .= ikx .* û`."""
function ∂x!(dû::AbstractMatrix{<:Complex},
             ops::FourierDiffOps, û::AbstractMatrix)
    @. dû = ops.ikx * û
    return dû
end

"""    ∂x(ops, û)    Allocating `∂/∂x` in Fourier space."""
∂x(ops::FourierDiffOps, û::AbstractMatrix) = ops.ikx .* û

"""    ∂y!(dû, ops, û)    Partial derivative `∂/∂y` in Fourier space: `dû .= iky .* û`."""
function ∂y!(dû::AbstractMatrix{<:Complex},
             ops::FourierDiffOps, û::AbstractMatrix)
    @. dû = ops.iky * û
    return dû
end

"""    ∂y(ops, û)    Allocating `∂/∂y` in Fourier space."""
∂y(ops::FourierDiffOps, û::AbstractMatrix) = ops.iky .* û

"""    ∇²!(dû, ops, û)    Laplacian in Fourier space: `dû .= -(kx² + ky²) .* û`.
Symmetric (self-adjoint) and negative semi-definite."""
function ∇²!(dû::AbstractMatrix{<:Complex},
             ops::FourierDiffOps, û::AbstractMatrix)
    @. dû = ops.neg_ksq * û
    return dû
end

"""    div!(dû, ops, f̂x, f̂y)    Divergence in Fourier space: `dû .= ikx .* f̂x .+ iky .* f̂y`.
Satisfies `⟨∇u, v⟩ = -⟨u, ∇·v⟩` on periodic domains."""
function div!(dû::AbstractMatrix{<:Complex}, ops::FourierDiffOps,
              f̂x::AbstractMatrix{<:Complex}, f̂y::AbstractMatrix{<:Complex})
    @. dû = ops.ikx * f̂x + ops.iky * f̂y
    return dû
end

# ======================================================================
#  Skew-symmetric advection (pseudo-spectral)
# ======================================================================

"""
    skew_advect!(Ŝu, ops, ax, ay, u, fws::FourierWorkspace) → Ŝu

Pseudo-spectral skew-symmetric advection with variable velocity:

    S(a, u) = ½ (a · ∇u + ∇ · (au))

**Inputs**: physical-space field `u` and velocity `(ax, ay)`, all `(Nx, Ny)`.
**Output**: `Ŝu` — rfft coefficients of `S(a, u)`, size `(Nx÷2+1, Ny)`.
`Ŝu` must not alias any array in `fws`.

On the grid this is `S = ½(A D + D A)` with `A = diag(a)` and `D` the
(skew-symmetric) spectral derivative, so `⟨u, S(a,u)⟩ = 0` to rounding
regardless of `∇·a`.

Cost: 4 forward + 2 inverse real FFTs (û, ∂ₓu, ∂ᵧu, FFT(a·∇u), FFT(aₓu),
FFT(a_y u)). The advective term is summed in physical space before its single
forward transform.
"""
function skew_advect!(Ŝu::AbstractMatrix{Complex{T}}, ops::FourierDiffOps{T},
                      ax::AbstractMatrix{T}, ay::AbstractMatrix{T},
                      u::AbstractMatrix{T}, fws::FourierWorkspace{T}) where T
    û, tmp_hat = fws.u_hat, fws.tmp_hat
    ux, uy     = fws.tmp_phys, fws.tmp_phys2

    # --- Gradient in physical space ---
    mul!(û, ops.plan_fwd, u)
    @. tmp_hat = ops.ikx * û
    mul!(ux, ops.plan_inv, tmp_hat)                 # ∂u/∂x (tmp_hat destroyed)
    @. tmp_hat = ops.iky * û
    mul!(uy, ops.plan_inv, tmp_hat)                 # ∂u/∂y

    # --- Advective term: Ŝu = FFT(a · ∇u) ---
    @. ux = ax * ux + ay * uy
    mul!(Ŝu, ops.plan_fwd, ux)

    # --- Divergence term: ikx·FFT(ax·u) + iky·FFT(ay·u) ---
    @. ux = ax * u
    mul!(û, ops.plan_fwd, ux)
    @. Ŝu += ops.ikx * û
    @. ux = ay * u
    mul!(û, ops.plan_fwd, ux)
    @. Ŝu = T(0.5) * (Ŝu + ops.iky * û)
    return Ŝu
end

"""
    skew_advect!(Ŝu, ops, ax::Real, ay::Real, û)

Skew-symmetric advection for **constant** velocity, which reduces to `a · ∇u`.
Takes and returns rfft coefficients (`û` → `Ŝu`); pure wavenumber
multiplication, no FFTs. `Ŝu` may alias `û`.
"""
function skew_advect!(Ŝu::AbstractMatrix{<:Complex}, ops::FourierDiffOps{T},
                      ax::Real, ay::Real, û::AbstractMatrix{<:Complex}) where T
    ax_T = T(ax)
    ay_T = T(ay)
    @. Ŝu = (ax_T * ops.ikx + ay_T * ops.iky) * û
    return Ŝu
end
