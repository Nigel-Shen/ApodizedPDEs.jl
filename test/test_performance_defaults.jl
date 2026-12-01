using Test
using ApodizedPDEs
using LinearAlgebra
using FFTW

const AP = ApodizedPDEs

function _star_curve(N=128; amp=0.2, k=3)
    s = range(0, 2π; length=N+1)[1:N]
    r = 1 .+ amp .* cos.(k .* s)
    return fourier_boundary_curve(r .* cos.(s), r .* sin.(s))
end

@testset "Performance defaults" begin

    @testset "Extended-precision Legendre basis" begin
        for (Basis, rule) in ((LegendreGaussBasis, AP.GaussNodes()),
                              (LegendreGaussLobattoBasis, AP.LobattoNodes()))
            M = 64
            ref = setprecision(256) do
                AP._legendre_basis(BigFloat, M, rule)
            end
            fast = Basis(M; setup_precision=Float64)
            accurate = Basis(M)
            err(b) = opnorm(b.D_nodal .- ref.D_nodal, Inf) / opnorm(ref.D_nodal, Inf)
            @test err(accurate) < 4eps()
            @test err(accurate) <= err(fast)
            @test maximum(abs.(accurate.lift_left .- ref.lift_left)) < 4eps()
            @test eltype(accurate.D_nodal) == Float64
        end

        # Legacy path is bit-for-bit the previous Float64 assembly
        b = LegendreGaussBasis(24; setup_precision=Float64)
        @test b.D_nodal == b.backward * b.DL * b.forward
    end

    @testset "Extended-precision annular metric and quadrature" begin
        curve = _star_curve()
        for side in (INTERIOR_SIDE, EXTERIOR_SIDE)
            basis = LegendreGaussBasis(32)
            domain = AnnularDomain(curve, basis; Ntheta=256, side=side)
            ag = AnnularGrid(domain)
            ag64 = AnnularGrid(AnnularDomain(curve, LegendreGaussBasis(32; setup_precision=Float64);
                                             Ntheta=256, side=side); setup_precision=Float64)
            R = domain.R

            # Straight normal rays: ∂X/∂ξ = (R/2)·n exactly
            exact_x = (R / 2) .* ag.nx_curve
            exact_y = (R / 2) .* ag.ny_curve
            @test maximum(abs.(ag.metric.Jeta_y .- exact_x)) < 4eps()
            @test maximum(abs.(ag.metric.Jeta_x .+ exact_y)) < 4eps()
            @test maximum(abs.(ag.metric.Jeta_y .- exact_x)) <=
                  maximum(abs.(ag64.metric.Jeta_y .- (R / 2) .* ag64.nx_curve))

            # Same discretization: paths agree to Float64 roundoff of the legacy path
            @test maximum(abs.(ag.metric.X .- ag64.metric.X)) < 1e-13
            @test maximum(abs.(ag.metric.J .- ag64.metric.J)) < 1e-9

            # compute_metric matches the grid's metric
            @test compute_metric(domain).J == ag.metric.J

            # Quadrature weights are stored and returned by build_quadrature_weights
            W = build_quadrature_weights(ag)
            @test W == ag.quad_weights
            @test W !== ag.quad_weights
            @test ag64.quad_weights ==
                  ag64.metric.J .* ag64.domain.basis.weights' .* (2π / ag64.domain.Ntheta)

            # Quadrature integrates the area of a circular annulus exactly
            circle = _star_curve(64; amp=0.0)
            cdom = AnnularDomain(circle, LegendreGaussBasis(16); Rmax=0.5, Ntheta=128, side=side)
            ca = AnnularGrid(cdom)
            Rc = cdom.R
            exact_area = side == INTERIOR_SIDE ? π * (1 - (1 - Rc)^2) : π * ((1 + Rc)^2 - 1)
            # Sum in BigFloat: Float64 `sum` order (SIMD vs. bounds-checked) alone costs ~n·eps
            @test isapprox(Float64(sum(big.(ca.quad_weights))), exact_area; rtol=4eps())
        end
    end

    @testset "Composite grid forwards setup_precision" begin
        curve = _star_curve()
        g = build_composite_grid(2π, 2π, 64, 64, [curve], [INTERIOR_SIDE])
        g64 = build_composite_grid(2π, 2π, 64, 64, [curve], [INTERIOR_SIDE];
                                   setup_precision=Float64)
        a, a64 = g.annular_grids[1], g64.annular_grids[1]
        @test size(a.metric.J) == size(a64.metric.J)
        @test a.metric.J != a64.metric.J
        @test maximum(abs.(a.metric.J .- a64.metric.J)) < 1e-9
    end

    @testset "NUFFT oversampling policy" begin
        @test auto_upsampfac(1e-6, 512, 512) == 1.25
        @test auto_upsampfac(1e-13, 512, 128) == 1.6
        @test auto_upsampfac(1e-13, 128, 128) === nothing
        @test AP._resolve_upsampfac(nothing, 1e-13, 512, 512) === nothing
        @test AP._resolve_upsampfac(2.0, 1e-13, 512, 512) == 2.0
        @test_throws ArgumentError AP._resolve_upsampfac(1.0, 1e-13, 512, 512)

        curve = _star_curve()
        n = 256
        g = build_composite_grid(2π, 2π, n, n, [curve], [INTERIOR_SIDE])
        # Deterministic, spectrally broad data
        uhat = [complex(sin(0.37i + 0.11j^2), cos(0.23i^2 - 0.41j)) for i in 1:n, j in 1:n]
        uann = [[sin(0.29i + 1.3j) + cos(0.07i * j) for i in 1:a.domain.Ntheta, j in 1:a.domain.basis.M]
                for a in g.annular_grids]
        buf = zeros(ComplexF64, sum(length, uann))
        ref = build_batched_interpolation(g; tol=1e-15, upsampfac=2.0)
        tuned = build_batched_interpolation(g; tol=1e-13)
        o_ref, o = [zeros(size(a)) for a in uann], [zeros(size(a)) for a in uann]
        fourier_to_all_annular!(o_ref, ref, uhat, buf)
        fourier_to_all_annular!(o, tuned, uhat, buf)
        @test maximum(abs.(o[1] .- o_ref[1])) / maximum(abs.(o_ref[1])) < 1e-12
        h_ref, h = zeros(ComplexF64, n, n), zeros(ComplexF64, n, n)
        all_annular_to_fourier!(h_ref, ref, uann, buf)
        all_annular_to_fourier!(h, tuned, uann, buf)
        @test maximum(abs.(h .- h_ref)) / maximum(abs.(h_ref)) < 1e-12
    end

    @testset "Thread selection" begin
        # Pure selection rule: fewest workers within tolerance of the best
        ms = [(threads=(fftw=4, nufft=4), median_seconds=1.00),
              (threads=(fftw=2, nufft=2), median_seconds=1.04),
              (threads=(fftw=1, nufft=1), median_seconds=1.50)]
        @test AP._select_thread_measurement(ms, 0.05) == 2
        @test AP._select_thread_measurement(ms, 0.0) == 1
        @test AP._thread_choice(3) == (fftw=3, nufft=3)
        @test AP._thread_choice((fftw=1, nufft=4)) == (fftw=1, nufft=4)
        @test_throws ArgumentError AP._thread_choice(0)
        @test [c.fftw for c in AP._thread_candidates((1, 2, 4, 8), 4)] == [4, 2, 1]

        curve = _star_curve()
        grid = build_composite_grid(2π, 2π, 64, 64, [curve], [INTERIOR_SIDE])
        fftw_before = FFTW.get_num_threads()

        fixed = build_problem_cache(grid; threads=1)
        @test fixed.threads == (fftw=1, nufft=1)
        @test fixed.thread_tuning.method == :explicit
        @test isempty(fixed.thread_tuning.measurements)

        auto = build_problem_cache(grid; thread_candidates=(1, 2), tuning_samples=2)
        report = auto.thread_tuning
        @test report.method == :measured
        @test auto.threads == report.selected
        @test max(auto.threads...) <= report.max_threads
        @test all(m -> length(m.samples_seconds) == 2, report.measurements)
        @test FFTW.get_num_threads() == fftw_before

        # Workspaces from tuned caches still produce the same RHS
        ws = RHSWorkspace(auto, 3)
        @test length(ws.ann_diff_cache) == length(grid.annular_grids)
        @test_throws ArgumentError build_problem_cache(grid; threads=4, max_threads=2)
    end

    @testset "Shared storage: quadrature weights, wave speeds, mask profiles" begin
        curve = _star_curve(96)
        grid = build_composite_grid(3.0, 3.0, 48, 48, [curve], [INTERIOR_SIDE])
        cache = build_problem_cache(grid)
        for (k, ag) in enumerate(grid.annular_grids)
            @test cache.quad_weights[k] === ag.quad_weights
            @test cache.interp.W[k] === ag.quad_weights
        end

        # SpatialSpeed(grid, c²_F, c²_A) == build_wave_speed_field for piecewise-constant c
        sp = build_wave_speed_field(grid, 2.0, 1.0)
        sp2 = SpatialSpeed(grid, sp.c_sq_fourier, sp.c_sq_annular)
        @test sp2.c_bdy == sp.c_bdy && sp2.c_ifc == sp.c_ifc
        @test sp2.c_sq_fourier == sp.c_sq_fourier && sp2.c_sq_annular == sp.c_sq_annular
        # ConstantSpeed and SpatialSpeed share the c² methods
        cs = ConstantSpeed(1.5, length(grid.annular_grids))
        A = ones(3, 3); AP._mul_c_sq_ann!(A, cs, 1)
        @test all(A .== 2.25)
        @test AP._c_inv_sq_fourier(cs, nothing) == inv(2.25)

        # Mask profiles: H₁ = 0 on the boundary half, 1 at the interface; H₂ the mirror
        h = cache.heaviside
        @test AP._fourier_mask_profile(h, 0.3) == 0
        @test AP._fourier_mask_profile(h, 1.0) ≈ 1
        @test AP._annular_mask_profile(h, 0.0) ≈ 0 atol=1e-14
        @test AP._annular_mask_profile(h, 0.8) ≈ 1
    end
end
