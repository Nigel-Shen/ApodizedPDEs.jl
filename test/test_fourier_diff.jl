using Test
using ApodizedPDEs
using FFTW

@testset "Fourier Differentiation Operators" begin

    # ---- Setup: periodic grid on [0, Lx) × [0, Ly) ----
    Nx, Ny = 64, 48
    Lx, Ly = 2π, 4.0
    ops = build_fourier_diff(Nx, Ny, Lx, Ly; flags=FFTW.ESTIMATE)

    dx = Lx / Nx
    dy = Ly / Ny
    x = [j * dx for j in 0:Nx-1]
    y = [k * dy for k in 0:Ny-1]

    X = [x[i] for i in 1:Nx, j in 1:Ny]
    Y = [y[j] for i in 1:Nx, j in 1:Ny]
    ky_scale = 2π / Ly

    Nkx = Nx ÷ 2 + 1

    @testset "Construction" begin
        @test ops.Nx == Nx
        @test ops.Ny == Ny
        @test ops.Lx ≈ Lx
        @test ops.Ly ≈ Ly
        @test length(ops.ikx) == Nkx
        @test size(ops.iky) == (1, Ny)
        @test size(ops.neg_ksq) == (Nkx, Ny)
        @test ops.ikx[end] == 0
        @test ops.iky[1, Ny÷2+1] == 0
    end

    @testset "CartesianSpec constructor" begin
        cart = CartesianSpec(Nx, Ny, Lx, Ly)
        ops2 = build_fourier_diff(cart; flags=FFTW.ESTIMATE)
        @test ops2.Nx == Nx
        @test ops2.Ny == Ny
    end

    # ================================================================
    #  Transform helpers
    # ================================================================

    @testset "forward! / inverse! round-trip" begin
        u = @. sin(3X) * cos(2ky_scale * Y)
        û = forward!(similar(u, ComplexF64, Nkx, Ny), ops, u)
        û_ref = copy(û)
        fws = FourierWorkspace(ops)

        u_rec = similar(u)
        inverse!(u_rec, ops, û, fws.tmp_hat)
        @test maximum(abs.(u_rec .- u)) < 1e-13
        @test û == û_ref          # preserved: copied into scratch first

        # Allocating 3-argument form also preserves û
        u_rec2 = similar(u)
        inverse!(u_rec2, ops, û)
        @test maximum(abs.(u_rec2 .- u)) < 1e-13
        @test û == û_ref

        # scratch === û: no copy, û may be overwritten, result still correct
        u_rec3 = similar(u)
        inverse!(u_rec3, ops, û, û)
        @test maximum(abs.(u_rec3 .- u)) < 1e-13
    end

    @testset "forward! into user-provided array" begin
        u = @. cos(X) * sin(ky_scale * Y)
        my_hat = Matrix{ComplexF64}(undef, Nkx, Ny)
        ret = forward!(my_hat, ops, u)
        @test ret === my_hat
        @test my_hat ≈ rfft(u)
    end

    # ================================================================
    #  Spectrum conversion (rfft ↔ full FFT)
    # ================================================================

    @testset "rfft_to_fft! correctness" begin
        u = @. sin(3X) * cos(5ky_scale * Y) + 0.7cos(2X + 0.3)
        û = rfft(u)
        û_full_ref = fft(u)

        û_full = Matrix{ComplexF64}(undef, Nx, Ny)
        rfft_to_fft!(û_full, ops, û)

        @test maximum(abs.(û_full .- û_full_ref)) < 1e-12
    end

    @testset "rfft_to_fft allocating" begin
        u = @. sin(X) * cos(ky_scale * Y)
        û = rfft(u)
        û_full = rfft_to_fft(ops, û)
        @test size(û_full) == (Nx, Ny)
        @test maximum(abs.(û_full .- fft(u))) < 1e-12
    end

    @testset "fft_to_rfft! round-trip" begin
        u = @. sin(2X) * cos(3ky_scale * Y) + cos(X)
        û_ref = rfft(u)
        û_full = fft(u)

        û_rec = Matrix{ComplexF64}(undef, Nkx, Ny)
        fft_to_rfft!(û_rec, ops, û_full)
        @test maximum(abs.(û_rec .- û_ref)) < 1e-12
    end

    @testset "rfft → fft → rfft round-trip" begin
        u = @. sin(5X + 1.0) * cos(7ky_scale * Y - 0.5)
        û = rfft(u)
        û_full = rfft_to_fft(ops, û)
        û2 = Matrix{ComplexF64}(undef, Nkx, Ny)
        fft_to_rfft!(û2, ops, û_full)
        @test maximum(abs.(û2 .- û)) < 1e-13
    end

    # ================================================================
    #  Fourier-space differential operators
    # ================================================================

    @testset "∂x! / ∂y!" begin
        u = @. sin(2X) * cos(3ky_scale * Y)
        û = rfft(u)

        dux_exact = @. 2cos(2X) * cos(3ky_scale * Y)
        duy_exact = @. -sin(2X) * 3ky_scale * sin(3ky_scale * Y)

        # Allocating versions
        dux = irfft(∂x(ops, û), Nx)
        duy = irfft(∂y(ops, û), Nx)
        @test maximum(abs.(dux .- dux_exact)) < 1e-12
        @test maximum(abs.(duy .- duy_exact)) < 1e-12

        # In-place versions
        dû = similar(û)
        ∂x!(dû, ops, û)
        @test dû ≈ ∂x(ops, û)
        ∂y!(dû, ops, û)
        @test dû ≈ ∂y(ops, û)
    end

    @testset "Spectrum reuse: forward! + ∂x/∂y + inverse!" begin
        u = @. sin(5X) * cos(2ky_scale * Y)
        dux_exact = @. 5cos(5X) * cos(2ky_scale * Y)
        duy_exact = @. -sin(5X) * 2ky_scale * sin(2ky_scale * Y)

        û = forward!(similar(u, ComplexF64, Nkx, Ny), ops, u)

        dux_hat = ∂x(ops, û)
        duy_hat = ∂y(ops, û)

        dux = similar(u)
        duy = similar(u)
        inverse!(dux, ops, dux_hat)
        inverse!(duy, ops, duy_hat)

        @test maximum(abs.(dux .- dux_exact)) < 1e-12
        @test maximum(abs.(duy .- duy_exact)) < 1e-12
    end

    # ================================================================
    #  Gradient–divergence adjoint relation
    # ================================================================

    @testset "Gradient-divergence adjoint" begin
        u  = @. cos(2X) + sin(ky_scale * Y)
        v1 = @. sin(2X)
        v2 = @. cos(ky_scale * Y)

        û  = rfft(u)
        v̂1 = rfft(v1)
        v̂2 = rfft(v2)

        # ∇u in physical space
        dux = irfft(∂x(ops, û), Nx)
        duy = irfft(∂y(ops, û), Nx)

        # ∇·v in physical space
        div_hat = similar(v̂1)
        div!(div_hat, ops, v̂1, v̂2)
        div_v = irfft(div_hat, Nx)

        lhs = sum(dux .* v1 .+ duy .* v2)
        rhs = -sum(u .* div_v)
        @test abs(lhs) > 1
        @test abs(lhs - rhs) / abs(lhs) < 1e-12
    end

    # ================================================================
    #  Laplacian
    # ================================================================

    @testset "∇²! eigenvalue" begin
        u = @. cos(2X) * cos(3ky_scale * Y)
        eigenvalue = -(4.0 + (3ky_scale)^2)

        û = rfft(u)
        lap_hat = similar(û)
        ∇²!(lap_hat, ops, û)
        lap = irfft(lap_hat, Nx)

        lap_exact = eigenvalue .* u
        @test maximum(abs.(lap .- lap_exact)) < 1e-11
    end

    @testset "Laplacian symmetry" begin
        u = @. cos(2X) + sin(ky_scale * Y)
        v = @. 3cos(2X) - 2sin(ky_scale * Y)

        û = rfft(u)
        v̂ = rfft(v)

        lap_u_hat = similar(û)
        lap_v_hat = similar(v̂)
        ∇²!(lap_u_hat, ops, û)
        ∇²!(lap_v_hat, ops, v̂)

        lap_u = irfft(lap_u_hat, Nx)
        lap_v = irfft(lap_v_hat, Nx)

        lhs = sum(lap_u .* v)
        rhs = sum(u .* lap_v)
        @test abs(lhs) > 1
        @test abs(lhs - rhs) / abs(lhs) < 1e-11
    end

    @testset "Laplacian negative semi-definite" begin
        u = @. sin(2X) * cos(3ky_scale * Y) + 0.5cos(X)
        û = rfft(u)
        lap_hat = similar(û)
        ∇²!(lap_hat, ops, û)
        lap = irfft(lap_hat, Nx)
        @test sum(u .* lap) ≤ 0
    end

    @testset "Laplacian = div(grad)" begin
        u = @. sin(3X + 0.7) * cos(5ky_scale * Y + 1.3)
        û = rfft(u)

        # Method 1: ∇²
        lap_hat = similar(û)
        ∇²!(lap_hat, ops, û)
        lap1 = irfft(lap_hat, Nx)

        # Method 2: ∇·(∇u)
        dux_hat = ∂x(ops, û)
        duy_hat = ∂y(ops, û)
        div_hat = similar(û)
        div!(div_hat, ops, dux_hat, duy_hat)
        lap2 = irfft(div_hat, Nx)

        @test maximum(abs.(lap1 .- lap2)) < 1e-11
    end

    # ================================================================
    #  Skew-symmetric advection
    # ================================================================

    @testset "Skew-symmetric (variable velocity)" begin
        ax = @. 1.0 + 0.3sin(2X) * cos(ky_scale * Y)
        ay = @. 0.5 + 0.2cos(3X) * sin(3ky_scale * Y)
        u  = @. sin(4X) * cos(5ky_scale * Y)

        û = rfft(u)
        Ŝu = similar(û)
        fws = FourierWorkspace(ops)
        skew_advect!(Ŝu, ops, ax, ay, u, fws)
        Su = irfft(Ŝu, Nx)

        # Energy preservation: ⟨u, S(a,u)⟩ = 0
        @test abs(sum(u .* Su)) / sum(u.^2) < 1e-11

        # Matches ½(a·∇u + ∇·(au)) built from separate transforms
        dux = irfft(∂x(ops, û), Nx); duy = irfft(∂y(ops, û), Nx)
        div_au = irfft(ops.ikx .* rfft(ax .* u) .+ ops.iky .* rfft(ay .* u), Nx)
        @test maximum(abs.(Su .- 0.5 .* (ax .* dux .+ ay .* duy .+ div_au))) < 1e-11

        # Energy preservation for a generic (non-smooth) field
        v = sin.(1:Nx) * cos.(1:Ny)' .+ 0.3 .* cos.(3 .* (1:Nx)) * ones(Ny)'
        Sv = irfft(skew_advect!(similar(û), ops, ax, ay, v, fws), Nx)
        @test abs(sum(v .* Sv)) / sum(v.^2) < 1e-12

        # Zero allocations
        skew_advect!(Ŝu, ops, ax, ay, u, fws)
        @test (@allocated skew_advect!(Ŝu, ops, ax, ay, u, fws)) == 0
    end

    @testset "Skew = advective for div-free velocity" begin
        # Build div-free velocity from stream function
        ψ = @. sin(2X) * cos(3ky_scale * Y)
        ψ̂ = rfft(ψ)
        ax = irfft(∂y(ops, ψ̂), Nx)      # ∂ψ/∂y
        ay = -irfft(∂x(ops, ψ̂), Nx)     # -∂ψ/∂x

        u = @. cos(X) * sin(ky_scale * Y)
        û = rfft(u)

        Ŝu = similar(û)
        skew_advect!(Ŝu, ops, ax, ay, u, FourierWorkspace(ops))
        skew = irfft(Ŝu, Nx)

        # Advective form: a · ∇u
        dux = irfft(∂x(ops, û), Nx)
        duy = irfft(∂y(ops, û), Nx)
        advective = @. ax * dux + ay * duy

        @test maximum(abs.(skew .- advective)) < 1e-11
    end

    @testset "Skew-symmetric (constant velocity)" begin
        ax_c, ay_c = 1.7, -0.3
        u = @. sin(4X) * cos(2ky_scale * Y)
        û = rfft(u)

        # Constant-velocity dispatch
        Ŝu_const = similar(û)
        skew_advect!(Ŝu_const, ops, ax_c, ay_c, û)
        result_const = irfft(Ŝu_const, Nx)

        # Variable-velocity dispatch with constant arrays
        ax_mat = fill(Float64(ax_c), Nx, Ny)
        ay_mat = fill(Float64(ay_c), Nx, Ny)
        Ŝu_var = similar(û)
        skew_advect!(Ŝu_var, ops, ax_mat, ay_mat, u, FourierWorkspace(ops))
        result_var = irfft(Ŝu_var, Nx)

        @test maximum(abs.(result_const .- result_var)) < 1e-12

        # Verify against analytic
        dux_exact = @. 4cos(4X) * cos(2ky_scale * Y)
        duy_exact = @. -sin(4X) * 2ky_scale * sin(2ky_scale * Y)
        analytic = @. ax_c * dux_exact + ay_c * duy_exact
        @test maximum(abs.(result_const .- analytic)) < 1e-12
    end

    # ================================================================
    #  Accuracy and edge cases
    # ================================================================

    @testset "High-wavenumber accuracy" begin
        kx_test = Nx ÷ 2 - 2
        ky_test = Ny ÷ 2 - 2
        ky_phys = ky_test * ky_scale
        u = @. cos(kx_test * X) * cos(ky_phys * Y)
        û = rfft(u)

        dux = irfft(∂x(ops, û), Nx)
        duy = irfft(∂y(ops, û), Nx)
        @test maximum(abs.(dux .- @.(- kx_test * sin(kx_test * X) * cos(ky_phys * Y)))) < 1e-11
        @test maximum(abs.(duy .- @.(-cos(kx_test * X) * ky_phys * sin(ky_phys * Y)))) < 1e-11
    end

    @testset "Non-square domain" begin
        u = @. sin(X) * cos(ky_scale * Y)
        û = rfft(u)
        dux = irfft(∂x(ops, û), Nx)
        duy = irfft(∂y(ops, û), Nx)
        @test maximum(abs.(dux .- @.(cos(X) * cos(ky_scale * Y)))) < 1e-13
        @test maximum(abs.(duy .- @.(-sin(X) * ky_scale * sin(ky_scale * Y)))) < 1e-13
    end

    @testset "In-place aliasing (result === input)" begin
        u = @. sin(3X) * cos(ky_scale * Y)
        û = rfft(u)
        û_copy = copy(û)

        # ∇² in-place: output overwrites input
        ∇²!(û, ops, û)
        ref = similar(û_copy)
        ∇²!(ref, ops, û_copy)
        @test maximum(abs.(û .- ref)) < 1e-14
    end

end
