using Test
using ApodizedPDEs
using LinearAlgebra
using FFTW

@testset "FourierBoundaryCurve" begin

    @testset "Circle: analytic verification" begin
        a = 1.3  # radius
        N = 128
        circle(s) = (a * cos(s), a * sin(s))
        curve = fourier_boundary_curve(circle, N)

        @test curve.N == N

        s_nodes = range(0.0, 2π; length=N+1)[1:N]

        # Positions
        @test maximum(abs.(curve.x .- a .* cos.(s_nodes))) < 1e-13
        @test maximum(abs.(curve.y .- a .* sin.(s_nodes))) < 1e-13

        # Tangent: X_s = (-a sin s, a cos s)
        @test maximum(abs.(curve.xs .- (-a .* sin.(s_nodes)))) < 1e-12
        @test maximum(abs.(curve.ys .- (a .* cos.(s_nodes)))) < 1e-12

        # Speed: |X_s| = a
        @test maximum(abs.(curve.phi .- a)) < 1e-13

        # Second derivative: X_ss = (-a cos s, -a sin s)
        @test maximum(abs.(curve.xss .- (-a .* cos.(s_nodes)))) < 1e-11
        @test maximum(abs.(curve.yss .- (-a .* sin.(s_nodes)))) < 1e-11

        # Outward normal for CCW circle: n = (cos s, sin s)
        @test maximum(abs.(curve.nx .- cos.(s_nodes))) < 1e-13
        @test maximum(abs.(curve.ny .- sin.(s_nodes))) < 1e-13

        # Curvature: κ = 1/a for a circle
        @test maximum(abs.(curve.kappa .- 1/a)) < 1e-12
    end

    @testset "Circle: spectral interpolation at arbitrary s" begin
        a = 0.9
        N = 64
        curve = fourier_boundary_curve(s -> (a*cos(s), a*sin(s)), N)

        # Test at several non-node points
        for s_test in [0.3, 1.7, π, 4.2, 5.9]
            ev = evaluate_at(curve, s_test)
            @test abs(ev.x - a*cos(s_test)) < 1e-13
            @test abs(ev.y - a*sin(s_test)) < 1e-13
            @test abs(ev.xs - (-a*sin(s_test))) < 1e-12
            @test abs(ev.ys - (a*cos(s_test))) < 1e-12
            @test abs(ev.phi - a) < 1e-13
            @test abs(ev.kappa - 1/a) < 1e-12
        end
    end

    @testset "Starfish: constant-speed reparameterization" begin
        N = 256
        starfish(s) = ((1 + 0.3cos(5s)) * cos(s), (1 + 0.3cos(5s)) * sin(s))
        curve = fourier_boundary_curve(starfish, N)

        @test curve.N == N
        # Speed should be positive everywhere
        @test all(curve.phi .> 0)
        # Curvature should have both positive and negative values (non-convex)
        @test any(curve.kappa .> 0)
        @test any(curve.kappa .< 0)

        # Constant-speed: φ should be nearly uniform (limited by spectral truncation
        # of σ = √(xs²+ys²) which is non-bandlimited; converges exponentially with N)
        phi_mean = sum(curve.phi) / N
        @test maximum(abs.(curve.phi .- phi_mean)) / phi_mean < 1e-2

        # Verify spectral convergence: doubling N should dramatically reduce variation
        curve_fine = fourier_boundary_curve(starfish, 2N)
        phi_mean_fine = sum(curve_fine.phi) / (2N)
        var_coarse = maximum(abs.(curve.phi .- phi_mean)) / phi_mean
        var_fine = maximum(abs.(curve_fine.phi .- phi_mean_fine)) / phi_mean_fine
        @test var_fine < var_coarse / 5   # spectral convergence: much faster than 2x

        # Self-consistency: evaluate_at at grid nodes reproduces stored values
        for j in 1:16:N
            s_j = 2π * (j - 1) / N
            ev = evaluate_at(curve, s_j)
            @test abs(ev.x - curve.x[j]) < 1e-12
            @test abs(ev.y - curve.y[j]) < 1e-12
        end

        # Curve still lies on the starfish shape (centered at origin)
        for j in 1:N
            theta = atan(curve.y[j], curve.x[j])
            r_expected = 1 + 0.3cos(5theta)
            r_actual = sqrt(curve.x[j]^2 + curve.y[j]^2)
            @test abs(r_actual - r_expected) < 1e-12
        end
    end

    @testset "Starfish: constant_speed=false preserves old behavior" begin
        N = 256
        starfish(s) = ((1 + 0.3cos(5s)) * cos(s), (1 + 0.3cos(5s)) * sin(s))
        curve = fourier_boundary_curve(starfish, N; constant_speed=false)

        # Without reparameterization, evaluate_at matches parametric function
        s_test = 1.23
        ev = evaluate_at(curve, s_test)
        x_exact, y_exact = starfish(s_test)
        @test abs(ev.x - x_exact) < 1e-12
        @test abs(ev.y - y_exact) < 1e-12
    end

    @testset "fourier_series_eval: trig polynomial and derivatives" begin
        # f(s) = 0.3 + cos(2s) - 0.5 sin(5s) + 0.2 cos(8s), sampled at N = 16
        # (k = 8 is the Nyquist mode, which the interpolant keeps as cos(8s))
        f(s)   = 0.3 + cos(2s) - 0.5sin(5s) + 0.2cos(8s)
        fs(s)  = -2sin(2s) - 2.5cos(5s) - 1.6sin(8s)
        fss(s) = -4cos(2s) + 12.5sin(5s) - 12.8cos(8s)
        N = 16
        chat = fft(f.(2π .* (0:N-1) ./ N))
        s = collect(range(-1.0, 8.0; length=37))       # includes points outside [0, 2π)
        E = fourier_series_eval(chat, s, (0, 1, 2))
        @test size(E) == (length(s), 3)
        @test maximum(abs.(imag.(E))) < 1e-13         # real samples → real interpolant
        @test maximum(abs.(real.(E[:, 1]) .- f.(s)))   < 1e-13
        @test maximum(abs.(real.(E[:, 2]) .- fs.(s)))  < 1e-12
        @test maximum(abs.(real.(E[:, 3]) .- fss.(s))) < 1e-11
        # default derivs = (0,)
        @test fourier_series_eval(chat, s) ≈ E[:, 1:1]
        # exact generic path (direct summation) agrees with the NUFFT path
        Eb = fourier_series_eval(Complex{BigFloat}.(chat), big.(s), (0, 1, 2))
        @test maximum(abs.(Eb .- E)) < 1e-12
        @test size(fourier_series_eval(chat, Float64[], (0, 1))) == (0, 2)
        @test_throws ArgumentError fourier_series_eval(chat[1:end-1], s)
    end

    @testset "evaluate_at: vector and scalar forms agree" begin
        starfish(s) = ((1 + 0.2cos(3s)) * cos(s), (1 + 0.2cos(3s)) * sin(s))
        curve = fourier_boundary_curve(starfish, 128)
        s = [0.1, 1.7, 3.3, 5.9]
        ev = evaluate_at(curve, s)
        for (i, si) in enumerate(s)
            e1 = evaluate_at(curve, si)
            @test all(isapprox(getfield(e1, k), getfield(ev, k)[i]; atol=1e-13) for k in keys(e1))
        end
        # at the nodes the stored geometry is reproduced
        sj = 2π .* (0:127) ./ 128
        en = evaluate_at(curve, sj)
        @test maximum(abs.(en.x .- curve.x)) < 1e-13
        @test maximum(abs.(en.xss .- curve.xss)) < 1e-11
        @test maximum(abs.(en.kappa .- curve.kappa)) < 1e-11
    end
end
