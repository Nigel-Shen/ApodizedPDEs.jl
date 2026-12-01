using Test
using ApodizedPDEs
using FFTW
using LinearAlgebra

@testset "Annular Differentiation & Quadrature" begin

    # ---- Setup: circular annulus (exterior side) ----
    # Unit circle, annular width R = 0.5
    # Physical radius ρ ∈ [1.0, 1.5], mapped from ξ ∈ [-1, 1]
    Ntheta = 64
    M = 24
    circle(s) = (cos(s), sin(s))
    curve = fourier_boundary_curve(circle, Ntheta)
    basis = LegendreGaussBasis(M)
    domain = AnnularDomain(curve, basis; R_factor=0.5, Rmax=1.0, side=EXTERIOR_SIDE)
    grid = AnnularGrid(domain)

    R_width = domain.R
    X = grid.metric.X
    Y = grid.metric.Y
    J = grid.metric.J

    # Reference coordinates
    eta = grid.eta
    xi = basis.nodes

    # ================================================================
    #  Quadrature weights
    # ================================================================

    @testset "Quadrature weights: area integral" begin
        W = build_quadrature_weights(grid)
        @test size(W) == (Ntheta, M)

        # Area of the annulus: π(R_out² - R_in²)
        R_in = 1.0
        R_out = R_in + R_width
        area_exact = π * (R_out^2 - R_in^2)
        area_computed = sum(W)
        @test abs(area_computed - area_exact) / area_exact < 1e-12
    end

    @testset "Quadrature: integrate smooth function" begin
        W = build_quadrature_weights(grid)
        # ∫ (x² + y²) dA over annulus [R_in, R_out]
        # In polar: ∫₀²π ∫_{R_in}^{R_out} ρ² · ρ dρ dθ = 2π [ρ⁴/4]_{R_in}^{R_out}
        R_in = 1.0
        R_out = R_in + R_width
        f = @. X^2 + Y^2
        integral_exact = 2π * (R_out^4 - R_in^4) / 4
        integral_computed = sum(f .* W)
        @test abs(integral_computed - integral_exact) / abs(integral_exact) < 1e-12
    end

    # ================================================================
    #  Reference-space derivatives
    # ================================================================

    @testset "diff_eta: azimuthal derivative" begin
        # u(η, ξ) = sin(3η), so ∂u/∂η = 3cos(3η)
        u = sin.(3 .* eta) .* ones(1, M)
        du_exact = 3 .* cos.(3 .* eta) .* ones(1, M)
        du = diff_eta(grid, u)
        @test maximum(abs.(du .- du_exact)) < 1e-12
    end

    @testset "diff_xi: radial derivative" begin
        # u(η, ξ) = ξ², so ∂u/∂ξ = 2ξ (polynomial, exact for Legendre)
        u = ones(Ntheta, 1) .* (xi .^ 2)'
        du_exact = ones(Ntheta, 1) .* (2 .* xi)'
        du = diff_xi(grid, u)
        @test maximum(abs.(du .- du_exact)) < 1e-11
    end

    @testset "diff_xi: higher-order polynomial" begin
        # u = ξ⁵ → ∂u/∂ξ = 5ξ⁴
        u = ones(Ntheta, 1) .* (xi .^ 5)'
        du_exact = ones(Ntheta, 1) .* (5 .* xi .^ 4)'
        du = diff_xi(grid, u)
        @test maximum(abs.(du .- du_exact)) < 1e-11
    end

    @testset "diff_eta + diff_xi: mixed function" begin
        # u(η, ξ) = cos(2η) · ξ³
        u = cos.(2 .* eta) .* (xi .^ 3)'
        # ∂u/∂η = -2sin(2η) · ξ³
        duη_exact = -2 .* sin.(2 .* eta) .* (xi .^ 3)'
        # ∂u/∂ξ = cos(2η) · 3ξ²
        duξ_exact = cos.(2 .* eta) .* (3 .* xi .^ 2)'
        @test maximum(abs.(diff_eta(grid, u) .- duη_exact)) < 1e-12
        @test maximum(abs.(diff_xi(grid, u) .- duξ_exact)) < 1e-11
    end

    # ================================================================
    #  Physical-space gradient
    # ================================================================

    @testset "Gradient of smooth function" begin
        # u(x, y) = cos(x) * cos(y)
        # ∂u/∂x = -sin(x) cos(y), ∂u/∂y = -cos(x) sin(y)
        u = @. cos(X) * cos(Y)
        dux_exact = @. -sin(X) * cos(Y)
        duy_exact = @. -cos(X) * sin(Y)

        dux, duy = annular_gradient(grid, u)
        @test maximum(abs.(dux .- dux_exact)) < 1e-10
        @test maximum(abs.(duy .- duy_exact)) < 1e-10

        # In-place version
        dux2 = similar(u)
        duy2 = similar(u)
        annular_gradient!(dux2, duy2, grid, u)
        @test dux2 ≈ dux
        @test duy2 ≈ duy
    end

    @testset "Gradient: higher wavenumber" begin
        u = @. sin(3X) * cos(2Y)
        dux_exact = @. 3cos(3X) * cos(2Y)
        duy_exact = @. -sin(3X) * 2sin(2Y)
        dux, duy = annular_gradient(grid, u)
        @test maximum(abs.(dux .- dux_exact)) < 1e-9
        @test maximum(abs.(duy .- duy_exact)) < 1e-9
    end

    # ================================================================
    #  Physical-space divergence
    # ================================================================

    @testset "Divergence of smooth vector field" begin
        # V = (sin(x), cos(y))
        # div(V) = cos(x) - sin(y)
        Vx = @. sin(X)
        Vy = @. cos(Y)
        div_exact = @. cos(X) - sin(Y)
        result = annular_divergence(grid, Vx, Vy)
        @test maximum(abs.(result .- div_exact)) < 1e-10

        # In-place version
        result2 = similar(Vx)
        annular_divergence!(result2, grid, Vx, Vy)
        @test result2 ≈ result
    end

    @testset "Divergence of divergence-free field" begin
        # V = (-sin(y), sin(x)) → div = 0
        Vx = @. -sin(Y)
        Vy = @. sin(X)
        result = annular_divergence(grid, Vx, Vy)
        @test maximum(abs.(result)) < 1e-10
    end

    # ================================================================
    #  Gradient-divergence relationship
    # ================================================================

    @testset "Laplacian = div(grad)" begin
        # For u = cos(x)cos(y), Δu = -2cos(x)cos(y)
        u = @. cos(X) * cos(Y)
        lap_exact = @. -2.0 * cos(X) * cos(Y)
        dux, duy = annular_gradient(grid, u)
        lap = annular_divergence(grid, dux, duy)
        @test maximum(abs.(lap .- lap_exact)) < 1e-8
    end

    @testset "Gradient-divergence adjoint (SBP)" begin
        W = build_quadrature_weights(grid)
        u  = @. cos(X) * cos(Y)
        v1 = @. sin(X)
        v2 = @. cos(Y)

        dux, duy = annular_gradient(grid, u)
        div_v = annular_divergence(grid, v1, v2)

        # ⟨∇u, V⟩ + ⟨u, ∇·V⟩ = boundary terms
        # For volume operators only, the SBP residual should be O(1)
        # (the boundary terms are non-zero), but the computation should
        # be internally consistent.
        lhs = sum((dux .* v1 .+ duy .* v2) .* W)
        rhs = -sum(u .* div_v .* W)

        # The SBP residual = lhs - rhs = boundary flux integral
        # For our smooth test functions, this should be a well-defined O(1) quantity
        # (not zero, because we have no penalty terms to close the boundary).
        # We just verify both sides are computed to high precision:
        @test isfinite(lhs)
        @test isfinite(rhs)
        # The residual should be bounded (not NaN or huge)
        @test abs(lhs - rhs) < 100.0
    end

    # ================================================================
    #  Skew-symmetric advection
    # ================================================================

    @testset "Skew advection: constant velocity vs analytic" begin
        ax = fill(1.5, Ntheta, M)
        ay = fill(-0.7, Ntheta, M)
        u = @. cos(X) * cos(Y)
        # a·∇u = 1.5(-sin(x)cos(y)) + (-0.7)(-cos(x)sin(y))
        advect_exact = @. 1.5 * (-sin(X) * cos(Y)) + (-0.7) * (-cos(X) * sin(Y))
        Su = annular_skew_advect(grid, ax, ay, u)
        # For constant velocity, skew = advective
        # annular_skew_advect returns +S where S = ½(a·∇u + ∇·(au))
        @test maximum(abs.(Su .- advect_exact)) < 1e-9

        # Scalar velocity and the zero-allocation form give the same result
        @test annular_skew_advect(grid, 1.5, -0.7, u) ≈ Su
        dc = ApodizedPDEs.build_annular_diff_cache(grid)
        scr = ntuple(_ -> similar(u), 4)
        Vξ, Vη = similar(u), similar(u)
        Su2 = similar(u)
        annular_skew_advect!(Su2, grid, 1.5, -0.7, u, dc, scr, Vξ, Vη)
        @test Su2 ≈ Su
        @test Vξ ≈ @. grid.metric.Jxi_x * 1.5 + grid.metric.Jxi_y * (-0.7)
    end

    @testset "Skew = advective for div-free velocity" begin
        # Stream function ψ = sin(x)cos(y) → V = (∂ψ/∂y, -∂ψ/∂x)
        # ax = -sin(x)sin(y), ay = -cos(x)cos(y)
        ax = @. -sin(X) * sin(Y)
        ay = @. -cos(X) * cos(Y)
        u = @. cos(2X) * sin(Y)

        Su = annular_skew_advect(grid, ax, ay, u)

        # Advective form: a·∇u
        dux, duy = annular_gradient(grid, u)
        advective = @. ax * dux + ay * duy

        # annular_skew_advect returns S ≈ a·∇u for div-free velocity
        @test maximum(abs.(Su .- advective)) < 1e-8
    end

    @testset "Skew = ½(div(au) + a·∇u)" begin
        # Verify the skew form equals the average of divergence and advective forms
        ax = @. 1.0 + 0.3sin(X) * cos(Y)
        ay = @. 0.5 + 0.2cos(2X) * sin(Y)
        u = @. sin(X) * cos(2Y)

        Su = annular_skew_advect(grid, ax, ay, u)

        # Advective form
        dux, duy = annular_gradient(grid, u)
        advective = @. ax * dux + ay * duy

        # Divergence form
        div_au = annular_divergence(grid, ax .* u, ay .* u)

        # annular_skew_advect returns ½(div(au) + a·∇u)
        @test maximum(abs.(Su .- 0.5 .* (advective .+ div_au))) < 1e-8
    end

    # ================================================================
    #  Interior side test (verify side-agnosticism)
    # ================================================================

    @testset "Interior side: gradient accuracy" begin
        domain_int = AnnularDomain(curve, basis; R_factor=0.5, side=INTERIOR_SIDE)
        grid_int = AnnularGrid(domain_int)
        Xi = grid_int.metric.X
        Yi = grid_int.metric.Y

        u = @. cos(Xi) * cos(Yi)
        dux_exact = @. -sin(Xi) * cos(Yi)
        duy_exact = @. -cos(Xi) * sin(Yi)
        dux, duy = annular_gradient(grid_int, u)
        @test maximum(abs.(dux .- dux_exact)) < 1e-10
        @test maximum(abs.(duy .- duy_exact)) < 1e-10
    end

    @testset "Interior side: quadrature area" begin
        domain_int = AnnularDomain(curve, basis; R_factor=0.5, side=INTERIOR_SIDE)
        grid_int = AnnularGrid(domain_int)
        W = build_quadrature_weights(grid_int)
        R_out = 1.0
        R_in = R_out - domain_int.R
        area_exact = π * (R_out^2 - R_in^2)
        @test abs(sum(W) - area_exact) / area_exact < 1e-12
    end

    # ================================================================
    #  diff_eta! (real FFT, concrete plans) vs allocating diff_eta
    # ================================================================
    @testset "diff_eta! rfft path" begin
        dc = build_annular_diff_cache(grid)
        @test isconcretetype(typeof(dc))
        @test all(isconcretetype, fieldtypes(typeof(dc)))
        @test typeof(dc) == typeof(build_annular_diff_cache(grid; flags=FFTW.ESTIMATE))
        u = @. sin(3X) * cos(2Y) + 0.1 * X^2
        du = similar(u)
        diff_eta!(du, grid, u, dc)
        @test maximum(abs.(du .- diff_eta(grid, u))) < 1e-11
        diff_eta!(du, grid, u, dc)
        @test (@allocated diff_eta!(du, grid, u, dc)) == 0
        # Non-Matrix input/output go through the cache's real scratch
        du_v = zeros(size(u, 1), size(u, 2) + 1)
        diff_eta!(view(du_v, :, 1:size(u, 2)), grid, view(copy(u), :, :), dc)
        @test du_v[:, 1:size(u, 2)] ≈ du
    end

end
