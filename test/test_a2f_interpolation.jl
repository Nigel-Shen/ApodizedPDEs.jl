using Test
using ApodizedPDEs
using FFTW

@testset "A→F Interpolation Accuracy" begin

    # Helper: evaluate G₁·H₂·f on the Cartesian grid using classification data.
    # This serves as the "ground truth" for the L2F Fourier coefficient comparison.
    function g1h2f_on_cartesian(cls, h, f, x_cart, y_cart, Nx, Ny)
        g_cart = zeros(Nx, Ny)
        for jy in 1:Ny, ix in 1:Nx
            cat = cls.category[ix, jy]
            nd = cls.normalized_dist[ix, jy]
            if cat == ANNULAR_INTERFACE
                h1_val = nd >= 0.5 ? h(4.0 * nd - 3.0) : 0.0
                g1_val = 1.0 - h1_val
                h2_val = h(clamp(4.0 * nd - 1.0, -1.0, 1.0))
                g_cart[ix, jy] = g1_val * h2_val * f(x_cart[ix], y_cart[jy])
            elseif cat == ANNULAR_BOUNDARY
                h2_val = h(clamp(4.0 * nd - 1.0, -1.0, 1.0))
                g_cart[ix, jy] = h2_val * f(x_cart[ix], y_cart[jy])
            end
        end
        return g_cart
    end

    # Helper: build composite grid + masks + plans
    function build_setup(; Nx=64, Ntheta=128, M=16, nw=8.0)
        Lx = 2π
        dx = Lx / Nx
        x_c = collect(range(0.0, step=dx, length=Nx))
        y_c = copy(x_c)
        cart = CartesianSpec(x_c, y_c)

        circle(s) = (cos(s) + π, sin(s) + π)
        curve = fourier_boundary_curve(circle, Ntheta)
        basis = LegendreGaussBasis(M)
        domain = AnnularDomain(curve, basis; side=INTERIOR_SIDE)
        ann = AnnularGrid(domain)

        cg = build_composite_grid(cart, [ann])
        h = SmoothHeaviside(; nw=nw)
        masks = build_masks(cg, h)
        plans = build_batched_interpolation(cg)

        return (; cg, masks, plans, ann, h, x_c, y_c)
    end

    # ================================================================
    #  Test 1: L2F Fourier coefficient accuracy
    #
    #  Compare all_annular_to_fourier(G₁·H₂·f) with fft(G₁·H₂·f on Cartesian).
    #  Both approximate the true Fourier coefficients of G₁·H₂·f; they
    #  should agree to the accuracy of the Cartesian sampling.
    # ================================================================
    @testset "L2F coefficient accuracy" begin
        s = build_setup(; Nx=128, Ntheta=256, M=24)
        (; cg, masks, plans, ann, h, x_c, y_c) = s
        Nx = 128

        G1 = masks.G_annular[1]; H2 = masks.H_annular[1]
        X_ann = ann.metric.X; Y_ann = ann.metric.Y

        f(x, y) = sin(2x) * cos(2y)

        # L2F: from annular quadrature
        u_hat_l2f = all_annular_to_fourier(plans, [G1 .* H2 .* f.(X_ann, Y_ann)])

        # Reference: from Cartesian grid sampling
        g_cart = g1h2f_on_cartesian(cg.classification, h, f, x_c, y_c, Nx, Nx)
        g_hat_cart = fft(g_cart)

        rel_err = maximum(abs, u_hat_l2f .- g_hat_cart) / maximum(abs, g_hat_cart)
        @test rel_err < 0.01
    end

    # ================================================================
    #  Test 2: Spectral convergence
    #
    #  As Cartesian + annular resolution increases together, the L2F
    #  coefficients converge spectrally to the Cartesian FFT reference.
    # ================================================================
    @testset "Spectral convergence" begin
        f(x, y) = cos(3x) * sin(3y) + sin(x + 2y)

        errors = Float64[]
        configs = [(64, 128, 16), (96, 192, 24), (128, 256, 32), (192, 384, 32)]

        for (N, Nth, Mr) in configs
            s = build_setup(; Nx=N, Ntheta=Nth, M=Mr)
            (; cg, masks, plans, ann, h, x_c, y_c) = s

            G1 = masks.G_annular[1]; H2 = masks.H_annular[1]
            u_hat = all_annular_to_fourier(plans, [G1 .* H2 .* f.(ann.metric.X, ann.metric.Y)])
            g_cart = g1h2f_on_cartesian(cg.classification, h, f, x_c, y_c, N, N)
            g_hat = fft(g_cart)

            push!(errors, maximum(abs, u_hat .- g_hat) / maximum(abs, g_hat))
        end

        # Each step should reduce error (spectral convergence)
        for i in 2:length(errors)
            @test errors[i] < errors[i-1]
        end
        # Finest resolution should be very accurate
        @test errors[end] < 1e-3
    end

    # ================================================================
    #  Test 3: Nyquist aliasing
    #
    #  When Ntheta << Nx, the annular grid's max physical spacing
    #  exceeds the Cartesian spacing, causing aliasing in L2F.
    # ================================================================
    @testset "Nyquist aliasing" begin
        Nx = 96
        f(x, y) = sin(4x) * cos(4y)

        function l2f_error(Ntheta, M_rad)
            s = build_setup(; Nx=Nx, Ntheta=Ntheta, M=M_rad)
            (; cg, masks, plans, ann, h, x_c, y_c) = s
            G1 = masks.G_annular[1]; H2 = masks.H_annular[1]
            u_hat = all_annular_to_fourier(plans, [G1 .* H2 .* f.(ann.metric.X, ann.metric.Y)])
            g_cart = g1h2f_on_cartesian(cg.classification, h, f, x_c, y_c, Nx, Nx)
            g_hat = fft(g_cart)
            return maximum(abs, u_hat .- g_hat) / maximum(abs, g_hat)
        end

        err_coarse = l2f_error(48, 12)   # Ntheta = Nx/2 (Nyquist violated)
        err_fine = l2f_error(192, 24)     # Ntheta = 2*Nx (well-resolved)

        @test err_coarse > 5 * err_fine   # Under-resolved is much worse
        @test err_fine < 0.02             # Well-resolved is accurate
    end

    # ================================================================
    #  Test 4: Masking produces compact support
    #
    #  G₁·H₂·f is zero at both edges of the annulus (boundary and
    #  interface). Verify this on the annular grid.
    # ================================================================
    @testset "G₁·H₂ compact support" begin
        s = build_setup(; Nx=64, Ntheta=128, M=16)
        (; masks, ann) = s

        G1 = masks.G_annular[1]; H2 = masks.H_annular[1]
        R = ann.domain.R; M_rad = ann.domain.basis.M

        f(x, y) = sin(4x) * cos(4y)
        u = G1 .* H2 .* f.(ann.metric.X, ann.metric.Y)

        # Near-boundary radial points (small nd → H₂ ≈ 0)
        nd_first = abs(ann.r_nodes[M_rad]) / R   # nd closest to boundary
        @test nd_first < 0.02
        @test maximum(abs, u[:, M_rad]) < 1e-8

        # Near-interface radial points (large nd → G₁ ≈ 0)
        nd_last = abs(ann.r_nodes[1]) / R   # nd closest to interface
        @test nd_last > 0.98
        @test maximum(abs, u[:, 1]) < 1e-8
    end

end
