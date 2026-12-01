using Test
using ApodizedPDEs
using LinearAlgebra

@testset "Radial Basis" begin

    @testset "LegendreGaussBasis: nodes and weights" begin
        M = 16
        basis = LegendreGaussBasis(M)

        @test basis.M == M
        @test length(basis.nodes) == M
        @test length(basis.weights) == M

        # Nodes should be in (-1, 1), sorted ascending
        @test all(-1 .< basis.nodes .< 1)
        @test issorted(basis.nodes)

        # Weights should be positive and sum to 2
        @test all(basis.weights .> 0)
        @test abs(sum(basis.weights) - 2.0) < 1e-14

        # Gauss quadrature should integrate polynomials up to degree 2M-1 exactly
        # Test: ∫₋₁¹ x⁴ dx = 2/5
        integral = sum(basis.weights .* basis.nodes .^ 4)
        @test abs(integral - 2/5) < 1e-14
    end

    @testset "LegendreGaussBasis: differentiation matrix" begin
        M = 20
        basis = LegendreGaussBasis(M)

        # Test differentiation of sin(πx) at collocation points
        u = sin.(π .* basis.nodes)
        u_exact = π .* cos.(π .* basis.nodes)

        # Nodal derivative (column-vector convention): D = backward * DL * forward
        D_nodal = ApodizedPDEs.nodal_derivative(basis)
        u_approx = D_nodal * u

        @test maximum(abs.(u_approx - u_exact)) < 1e-10
    end

    @testset "LegendreGaussBasis: boundary interpolation" begin
        M = 16
        basis = LegendreGaussBasis(M)

        # Interpolate a polynomial of degree < M to endpoints
        # u(x) = x³ + 2x - 1
        u = basis.nodes .^ 3 .+ 2 .* basis.nodes .- 1

        u_left  = dot(basis.lift_left, u)
        u_right = dot(basis.lift_right, u)

        @test abs(u_left - ((-1)^3 + 2*(-1) - 1)) < 1e-13   # u(-1) = -4
        @test abs(u_right - (1^3 + 2*1 - 1)) < 1e-13         # u(+1) = 2
    end

    @testset "LegendreGaussLobattoBasis: nodes and weights" begin
        M = 8
        basis = LegendreGaussLobattoBasis(M)

        @test basis.M == M
        @test length(basis.nodes) == M
        @test length(basis.weights) == M

        # Nodes should include endpoints ±1, sorted ascending
        @test abs(basis.nodes[1] - (-1.0)) < 1e-15
        @test abs(basis.nodes[M] - 1.0) < 1e-15
        @test issorted(basis.nodes)

        # Weights should be positive and sum to 2
        @test all(basis.weights .> 0)
        @test abs(sum(basis.weights) - 2.0) < 1e-14

        # LGL quadrature integrates degree 2M-3 exactly
        # For M=8, test degree 12 (even, so nonzero integral): ∫₋₁¹ x¹² dx = 2/13
        deg = 2M - 4  # use even degree within accuracy limit
        integral = sum(basis.weights .* basis.nodes .^ deg)
        exact = 2.0 / (deg + 1)
        @test abs(integral - exact) < 1e-13
    end

    @testset "LegendreGaussLobattoBasis: trivial lift vectors" begin
        M = 8
        basis = LegendreGaussLobattoBasis(M)

        @test basis.lift_left[1] == 1.0
        @test all(basis.lift_left[2:end] .== 0.0)
        @test basis.lift_right[M] == 1.0
        @test all(basis.lift_right[1:end-1] .== 0.0)
    end

    @testset "LegendreGaussLobattoBasis: SBP property" begin
        for M in [4, 8, 12]
            basis = LegendreGaussLobattoBasis(M)
            D = ApodizedPDEs.nodal_derivative(basis)
            w = basis.weights
            eL = basis.lift_left
            eR = basis.lift_right

            Q = Diagonal(w) * D
            B = eR * eR' - eL * eL'
            residual = norm(Q + Q' - B)
            @test residual < 1e-13
        end
    end

    @testset "LegendreGaussLobattoBasis: differentiation" begin
        M = 8
        basis = LegendreGaussLobattoBasis(M)
        D = ApodizedPDEs.nodal_derivative(basis)

        # Exact for all degrees up to M-1
        x = basis.nodes
        for deg in 1:(M-1)
            u = x .^ deg
            du_exact = deg .* x .^ (deg - 1)
            du_num = D * u
            @test norm(du_num - du_exact) < 1e-12
        end
    end

    @testset "LegendreGaussLobattoBasis: forward/backward round-trip" begin
        M = 8
        basis = LegendreGaussLobattoBasis(M)

        # For degree ≤ M-2, round-trip should be exact (LGL quadrature limit)
        # Row-vector convention: modes = u * forward', values = modes * backward'
        x = basis.nodes
        u_row = (x .^ 3 .+ 2 .* x .- 1.0)'  # 1 × M row vector
        uhat = u_row * basis.forward'
        u_rec = uhat * basis.backward'
        @test norm(u_rec - u_row) < 1e-13
    end
end
