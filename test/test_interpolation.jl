using Test
using ApodizedPDEs
using FFTW
using FINUFFT

@testset "FINUFFT Interpolation" begin

    # ---- Setup: circle boundary, periodic Cartesian domain ----
    Nx, Ny = 64, 64
    Lx, Ly = 2π, 2π

    # Cartesian grid: [0, 2π) × [0, 2π)
    dx = Lx / Nx
    dy = Ly / Ny
    x_cart = collect(range(0.0, step=dx, length=Nx))
    y_cart = collect(range(0.0, step=dy, length=Ny))
    cart = CartesianSpec(x_cart, y_cart)

    # Circle boundary centered at (π, π) with radius 1
    circle(s) = (cos(s) + π, sin(s) + π)
    Ntheta = 64
    M = 16
    curve = fourier_boundary_curve(circle, Ntheta)
    basis = LegendreGaussBasis(M)
    domain = AnnularDomain(curve, basis; side=INTERIOR_SIDE)
    ann = AnnularGrid(domain)

    # Build composite grid and interpolation plans (a batch of one annulus)
    grid = build_composite_grid(cart, [ann])
    plans = build_batched_interpolation(grid)
    W = build_quadrature_weights(ann)

    # Physical coordinates of annular grid
    X_ann = ann.metric.X
    Y_ann = ann.metric.Y

    # ================================================================
    #  Test 1: F2L interpolation accuracy
    # ================================================================
    @testset "F2L accuracy" begin
        # Smooth test function well-resolved at N=64
        f(x, y) = sin(4x) * cos(4y)

        # Evaluate on Cartesian grid and compute full FFT
        X_bg = [x_cart[i] for i in 1:Nx, j in 1:Ny]
        Y_bg = [y_cart[j] for i in 1:Nx, j in 1:Ny]
        f_phys = f.(X_bg, Y_bg)
        f_hat = fft(f_phys)

        # Interpolate to annular grid
        f_ann = only(fourier_to_all_annular(plans, f_hat))

        # Compare with exact values
        f_exact = f.(X_ann, Y_ann)
        err = maximum(abs, f_ann .- f_exact)
        @test err < 1e-10
    end

    # ================================================================
    #  Test 2: Adjoint identity  ⟨F2L(û), v⟩_ann = ⟨û, L2F(v)⟩_F
    # ================================================================
    @testset "Adjoint identity" begin
        # Random real-valued Fourier field
        u_phys = randn(Nx, Ny)
        u_hat = fft(u_phys)

        # Random real-valued annular field
        v_ann = randn(size(X_ann))

        # LHS: annular inner product ⟨F2L(û), v⟩_ann = Σ F2L(û) · v · W
        f2l_u = only(fourier_to_all_annular(plans, u_hat))
        lhs = sum(f2l_u .* v_ann .* W)

        # RHS: Fourier coefficient inner product
        #   ⟨û, L2F(v)⟩_F = (Lx·Ly)/(Nx·Ny)² · Σ conj(û) · L2F(v)
        l2f_v = all_annular_to_fourier(plans, [v_ann])
        rhs = Lx * Ly / (Nx * Ny)^2 * real(sum(conj(u_hat) .* l2f_v))

        rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
        @test rel_err < 1e-10
    end

    # ================================================================
    #  Test 3: F2L with higher-frequency function
    # ================================================================
    @testset "F2L accuracy (higher frequency)" begin
        f(x, y) = cos(8x) * sin(6y) + sin(2x - 3y)

        X_bg = [x_cart[i] for i in 1:Nx, j in 1:Ny]
        Y_bg = [y_cart[j] for i in 1:Nx, j in 1:Ny]
        f_hat = fft(f.(X_bg, Y_bg))

        f_ann = only(fourier_to_all_annular(plans, f_hat))
        f_exact = f.(X_ann, Y_ann)
        err = maximum(abs, f_ann .- f_exact)
        @test err < 1e-10
    end

    # ================================================================
    #  Test 4: allocating and in-place batched transfers agree
    # ================================================================
    @testset "Allocating vs in-place" begin
        u_hat = fft(randn(Nx, Ny))
        v_ann = randn(size(X_ann))
        buf = zeros(ComplexF64, length(X_ann))

        u_ann = [zeros(size(X_ann))]
        fourier_to_all_annular!(u_ann, plans, u_hat, buf)
        @test u_ann[1] ≈ only(fourier_to_all_annular(plans, u_hat)) rtol=1e-13

        out = zeros(ComplexF64, Nx, Ny)
        all_annular_to_fourier!(out, plans, [v_ann], buf)
        # Multithreaded type-1 spreading is not bitwise reproducible
        @test out ≈ all_annular_to_fourier(plans, [v_ann]) rtol=1e-13
        @test (plans.Nx, plans.Ny) == (Nx, Ny)
        @test_throws ArgumentError all_annular_to_fourier(plans, [v_ann, v_ann])
    end

    # ================================================================
    #  Vectorized (ntrans) transfers agree with one call per field
    # ================================================================
    @testset "Vectorized ntrans transfers" begin
        @test isconcretetype(typeof(plans))
        @test plans.plan_F2L_vec === nothing && plans.ntrans_vec == 0
        vplans = build_batched_interpolation(grid; ntrans_vec=3)
        @test vplans.ntrans_vec == 3 && isconcretetype(typeof(vplans))
        Ntot = length(X_ann)

        # F2L
        u_hat = cat((fft(randn(Nx, Ny)) for _ in 1:3)...; dims=3)
        u_ann = [[zeros(size(X_ann)) for _ in 1:4]]          # [k][field] workspace layout
        fourier_to_all_annular!(u_ann, vplans, u_hat, zeros(ComplexF64, Ntot, 3), (1, 2, 4))
        for (f, slot) in zip(1:3, (1, 2, 4))
            ref = only(fourier_to_all_annular(plans, u_hat[:, :, f]))
            @test maximum(abs.(u_ann[1][slot] .- ref)) < 1e-12 * maximum(abs, ref)
        end
        @test all(iszero, u_ann[1][3])

        # L2F
        v = [[randn(size(X_ann)) for _ in 1:3]]
        out = zeros(ComplexF64, Nx, Ny, 3)
        all_annular_to_fourier!(out, vplans, v, zeros(ComplexF64, Ntot, 3), (3, 1, 2))
        for (f, slot) in zip(1:3, (3, 1, 2))
            ref = all_annular_to_fourier(plans, [v[1][slot]])
            @test maximum(abs.(out[:, :, f] .- ref)) < 1e-12 * maximum(abs, ref)
        end

        @test_throws ArgumentError all_annular_to_fourier!(out, plans, v,
                                                           zeros(ComplexF64, Ntot, 3), (1, 2, 3))
        @test_throws ArgumentError all_annular_to_fourier!(out[:, :, 1:2], vplans, v,
                                                           zeros(ComplexF64, Ntot, 2), (1, 2))

        # One field from a nested [k][slot] list uses the ntrans = 1 plans and
        # matches the one-matrix-per-annulus form exactly (single thread)
        p1 = build_batched_interpolation(grid; nthreads=1)
        b1 = zeros(ComplexF64, Ntot)
        h_flat = zeros(ComplexF64, Nx, Ny); h_slot = zeros(ComplexF64, Nx, Ny)
        all_annular_to_fourier!(h_flat, p1, [v[1][2]], b1)
        all_annular_to_fourier!(h_slot, p1, v, b1, (2,))
        @test h_slot == h_flat
        o_flat = [zeros(size(X_ann))]
        fourier_to_all_annular!(o_flat, p1, u_hat[:, :, 1], b1)
        fourier_to_all_annular!(u_ann, p1, u_hat[:, :, 1], b1, (3,))
        @test u_ann[1][3] == o_flat[1]

        # Shape errors are ArgumentErrors, not FINUFFT assertions
        @test_throws ArgumentError fourier_to_all_annular!(o_flat, vplans, u_hat,
                                                           zeros(ComplexF64, Ntot, 3), (1, 2, 3))
        @test_throws ArgumentError fourier_to_all_annular!(o_flat, p1, u_hat, b1)
        @test_throws ArgumentError fourier_to_all_annular!(o_flat, p1, u_hat[:, :, 1], zeros(ComplexF64, 3))
        @test_throws ArgumentError all_annular_to_fourier!(h_flat, p1, [v[1][1], v[1][2]], b1)

        # The one-field transfer allocates nothing
        f2l_allocs(o, p, u, b) = (fourier_to_all_annular!(o, p, u, b, (1,)); @allocated fourier_to_all_annular!(o, p, u, b, (1,)))
        l2f_allocs(h, p, u, b) = (all_annular_to_fourier!(h, p, u, b, (1,)); @allocated all_annular_to_fourier!(h, p, u, b, (1,)))
        uh1 = u_hat[:, :, 1]
        @test f2l_allocs(u_ann, p1, uh1, b1) == 0
        @test l2f_allocs(h_slot, p1, v, b1) == 0
    end

end
