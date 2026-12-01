using Test
using ApodizedPDEs

@testset "AnnularGrid" begin

    # ---------------------------------------------------------------
    # Circle: analytic Jacobian verification
    # ---------------------------------------------------------------
    @testset "Circle metric (interior)" begin
        a = 1.0
        N = 128
        M = 16
        curve = fourier_boundary_curve(s -> (a*cos(s), a*sin(s)), N)
        basis = LegendreGaussBasis(M)
        domain = AnnularDomain(curve, basis; side=INTERIOR_SIDE)
        grid = AnnularGrid(domain)

        @test size(grid.metric.X) == (N, M)
        @test size(grid.metric.J) == (N, M)
        @test all(grid.metric.J .> 0)

        # Analytic: J = (R/2) * (a + r_nodes[i])
        R = domain.R
        J_analytic = (R / 2) .* (a .+ grid.r_nodes)
        max_err = maximum(abs(grid.metric.J[j, i] - J_analytic[i])
                          for j in 1:N, i in 1:M)
        @test max_err < 1e-12

        # Radial nodes should be in [-R, 0] for interior side
        @test all(grid.r_nodes .>= -R - eps())
        @test all(grid.r_nodes .<= eps())

        # Boundary J at the curve (ξ=+1)
        J_bdy_analytic = (R / 2) * a   # r=0 at curve
        @test all(abs.(grid.metric.J_boundary .- J_bdy_analytic) .< 1e-12)

        # Interface J (ξ=-1)
        J_ifc_analytic = (R / 2) * (a - R)   # r=-R at interface
        @test all(abs.(grid.metric.J_interface .- J_ifc_analytic) .< 1e-12)
    end

    @testset "Circle metric (exterior)" begin
        a = 1.0
        N = 128
        M = 16
        curve = fourier_boundary_curve(s -> (a*cos(s), a*sin(s)), N)
        basis = LegendreGaussBasis(M)
        domain = AnnularDomain(curve, basis; Rmax=a, side=EXTERIOR_SIDE)
        grid = AnnularGrid(domain)

        @test all(grid.metric.J .> 0)

        R = domain.R
        J_analytic = (R / 2) .* (a .+ grid.r_nodes)
        max_err = maximum(abs(grid.metric.J[j, i] - J_analytic[i])
                          for j in 1:N, i in 1:M)
        @test max_err < 1e-12

        # Radial nodes should be in [0, R] for exterior side
        @test all(grid.r_nodes .>= -eps())
        @test all(grid.r_nodes .<= R + eps())

        # Boundary J at the curve (ξ=-1)
        J_bdy_analytic = (R / 2) * a
        @test all(abs.(grid.metric.J_boundary .- J_bdy_analytic) .< 1e-12)

        # Interface J (ξ=+1)
        J_ifc_analytic = (R / 2) * (a + R)
        @test all(abs.(grid.metric.J_interface .- J_ifc_analytic) .< 1e-12)
    end

    # ---------------------------------------------------------------
    # Starfish: J > 0 and position consistency
    # ---------------------------------------------------------------
    @testset "Starfish metric" begin
        starfish(s) = ((1 + 0.3cos(5s)) * cos(s), (1 + 0.3cos(5s)) * sin(s))
        curve = fourier_boundary_curve(starfish, 256)
        basis = LegendreGaussBasis(12)
        domain = AnnularDomain(curve, basis)
        grid = AnnularGrid(domain)

        @test all(grid.metric.J .> 0)

        # Position consistency: X[j,i] = x_curve[j] + r[i]*nx[j]
        Ntheta = domain.Ntheta
        M = basis.M
        for j in 1:Ntheta, i in 1:M
            x_expect = grid.x_curve[j] + grid.r_nodes[i] * grid.nx_curve[j]
            y_expect = grid.y_curve[j] + grid.r_nodes[i] * grid.ny_curve[j]
            @test grid.metric.X[j, i] ≈ x_expect atol=1e-14
            @test grid.metric.Y[j, i] ≈ y_expect atol=1e-14
        end

        # Boundary and interface J should be positive
        @test all(grid.metric.J_boundary .> 0)
        @test all(grid.metric.J_interface .> 0)
    end

    # ---------------------------------------------------------------
    # Resampling: Ntheta != curve.N
    # ---------------------------------------------------------------
    @testset "Resampled Ntheta" begin
        a = 1.0
        curve = fourier_boundary_curve(s -> (a*cos(s), a*sin(s)), 128)
        basis = LegendreGaussBasis(8)
        domain = AnnularDomain(curve, basis; Ntheta=64)
        grid = AnnularGrid(domain)

        @test size(grid.metric.X) == (64, 8)
        @test length(grid.eta) == 64
        @test length(grid.x_curve) == 64
        @test all(grid.metric.J .> 0)

        # Circle J should still be analytic
        R = domain.R
        J_analytic = (R / 2) .* (a .+ grid.r_nodes)
        max_err = maximum(abs(grid.metric.J[j, i] - J_analytic[i])
                          for j in 1:64, i in 1:8)
        @test max_err < 1e-12
    end

    # ---------------------------------------------------------------
    # CartesianSpec
    # ---------------------------------------------------------------
    @testset "CartesianSpec" begin
        x = collect(range(-1.0, 1.0; length=100))
        y = collect(range(-1.5, 1.5; length=150))
        cs = CartesianSpec(x, y)
        @test cs.Nx == 100
        @test cs.Ny == 150
        @test cs.dx ≈ 2.0 / 99
        @test cs.dy ≈ 3.0 / 149

        cs2 = CartesianSpec(50, 50, 2.0, 2.0)
        @test cs2.Nx == 50
        @test cs2.x[1] ≈ -1.0
        @test cs2.x[end] ≈ 1.0 - 2.0/50
    end
end
