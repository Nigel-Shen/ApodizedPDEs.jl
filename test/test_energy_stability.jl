using Test
using ApodizedPDEs
using LinearAlgebra

@testset "Energy Stability" begin

    # ================================================================
    #  1D SBP identity verification
    # ================================================================

    @testset "1D SBP identity: Q + Q^T = B (Gauss-Legendre)" begin
        for M in [4, 8, 12, 16]
            basis = LegendreGaussBasis(M)
            D = ApodizedPDEs.nodal_derivative(basis)
            w = basis.weights
            eL = basis.lift_left
            eR = basis.lift_right

            Q = Diagonal(w) * D
            B = eR * eR' - eL * eL'
            residual = norm(Q + Q' - B)

            @test residual < 1e-12
        end
    end

    # ================================================================
    #  Boundary aliasing error measurement
    # ================================================================

    @testset "Aliasing error: nonzero for degree-1 Vξ on Gauss nodes" begin
        M = 8
        basis = LegendreGaussBasis(M)
        xi = basis.nodes
        eR = basis.lift_right
        eL = basis.lift_left

        # Vξ = degree 1, u = degree M-1 → product is degree M (aliased on M nodes)
        Vxi = 1.0 .+ 0.5 .* xi
        u = xi .^ (M - 1)
        Fxi = Vxi .* u

        # Aliasing at ξ = +1
        Delta_R = dot(eR, Fxi) - dot(eR, Vxi) * dot(eR, u)
        @test abs(Delta_R) > 1e-4   # nonzero aliasing

        # Aliasing at ξ = -1
        Delta_L = dot(eL, Fxi) - dot(eL, Vxi) * dot(eL, u)
        @test abs(Delta_L) > 1e-4   # nonzero aliasing
    end

    @testset "No aliasing for constant Vξ on Gauss nodes" begin
        M = 8
        basis = LegendreGaussBasis(M)
        xi = basis.nodes
        eR = basis.lift_right

        # Vξ = constant → product has same degree as u → no aliasing
        Vxi = fill(2.0, M)
        u = xi .^ (M - 1)
        Fxi = Vxi .* u

        Delta_R = dot(eR, Fxi) - dot(eR, Vxi) * dot(eR, u)
        @test abs(Delta_R) < 1e-13
    end

    # ================================================================
    #  Helper: build advection operator matrix
    # ================================================================

    function build_advection_operator(grid, ax, ay)
        Nθ = grid.domain.Ntheta
        M = grid.domain.basis.M
        N_dof = Nθ * M
        A = zeros(Float64, N_dof, N_dof)
        for k in 1:N_dof
            e_k = zeros(Float64, Nθ, M)
            e_k[k] = 1.0
            rhs = -annular_skew_advect(grid, ax, ay, e_k) +
                   apply_advection_penalty(grid, ax, ay, e_k)
            A[:, k] = vec(rhs)
        end
        return A
    end

    function max_energy_eigenvalue(grid, ax, ay)
        A = build_advection_operator(grid, ax, ay)
        W = build_quadrature_weights(grid)
        W_diag = Diagonal(vec(W))
        S = W_diag * A + A' * W_diag
        return maximum(eigvals(Symmetric(S)))
    end

    # ================================================================
    #  Energy stability: Gauss-Legendre with outflow correction
    # ================================================================

    circle(s) = (cos(s), sin(s))
    star(s) = ((1 + 0.3cos(5s)) * cos(s), (1 + 0.3cos(5s)) * sin(s))

    @testset "Energy stability: circle, EXTERIOR_SIDE" begin
        Nθ = 16; M = 8
        curve = fourier_boundary_curve(circle, Nθ)
        basis = LegendreGaussBasis(M)
        domain = AnnularDomain(curve, basis; R_factor=0.5, Rmax=1.0, side=EXTERIOR_SIDE)
        grid = AnnularGrid(domain)

        ax = fill(0.0, Nθ, M); ay = fill(1.0, Nθ, M)
        @test max_energy_eigenvalue(grid, ax, ay) < 1e-12
    end

    @testset "Energy stability: circle, INTERIOR_SIDE" begin
        Nθ = 16; M = 8
        curve = fourier_boundary_curve(circle, Nθ)
        basis = LegendreGaussBasis(M)
        domain = AnnularDomain(curve, basis; R_factor=0.5, side=INTERIOR_SIDE)
        grid = AnnularGrid(domain)

        ax = fill(1.0, Nθ, M); ay = fill(0.0, Nθ, M)
        @test max_energy_eigenvalue(grid, ax, ay) < 1e-12
    end

    @testset "Energy stability: star, multiple velocities" begin
        Nθ = 24; M = 8
        curve = fourier_boundary_curve(star, Nθ; oversample=2, constant_speed=true)
        basis = LegendreGaussBasis(M)
        domain = AnnularDomain(curve, basis; R_factor=0.5, side=EXTERIOR_SIDE)
        grid = AnnularGrid(domain)

        for (ax_val, ay_val) in [(0.0, 1.0), (1.0, 0.0), (1.0, 0.5), (-0.7, 1.3)]
            ax = fill(ax_val, Nθ, M); ay = fill(ay_val, Nθ, M)
            λ_max = max_energy_eigenvalue(grid, ax, ay)
            @test λ_max < 1e-12
        end
    end

    @testset "Energy stability: wide annulus (R_factor=0.9)" begin
        # Previously the wide annulus had the worst positive eigenvalues;
        # after the fix it should be exactly stable.
        Nθ = 16; M = 8
        curve = fourier_boundary_curve(circle, Nθ)
        basis = LegendreGaussBasis(M)
        domain = AnnularDomain(curve, basis; R_factor=0.9, Rmax=1.0, side=EXTERIOR_SIDE)
        grid = AnnularGrid(domain)

        ax = fill(0.0, Nθ, M); ay = fill(1.0, Nθ, M)
        @test max_energy_eigenvalue(grid, ax, ay) < 1e-12
    end

    # ================================================================
    #  LGL basis: zero aliasing and structural energy stability
    # ================================================================

    @testset "LGL: zero boundary aliasing" begin
        M = 8
        basis = LegendreGaussLobattoBasis(M)
        xi = basis.nodes
        eR = basis.lift_right
        eL = basis.lift_left

        # Degree-1 Vξ × degree-(M-1) u → product degree M
        Vxi = 1.0 .+ 0.5 .* xi
        u = xi .^ (M - 1)
        Fxi = Vxi .* u

        # At LGL boundary nodes, interpolation is exact → no aliasing
        Delta_R = dot(eR, Fxi) - dot(eR, Vxi) * dot(eR, u)
        Delta_L = dot(eL, Fxi) - dot(eL, Vxi) * dot(eL, u)
        @test abs(Delta_R) < 1e-14
        @test abs(Delta_L) < 1e-14
    end

    @testset "LGL: 1D SBP identity" begin
        for M in [4, 8, 12]
            basis = LegendreGaussLobattoBasis(M)
            D = ApodizedPDEs.nodal_derivative(basis)
            w = basis.weights
            eL = basis.lift_left
            eR = basis.lift_right

            Q = Diagonal(w) * D
            B = eR * eR' - eL * eL'
            @test norm(Q + Q' - B) < 1e-13
        end
    end

    @testset "LGL energy stability: circle, EXTERIOR_SIDE" begin
        Nθ = 16; M = 8
        curve = fourier_boundary_curve(circle, Nθ)
        basis = LegendreGaussLobattoBasis(M)
        domain = AnnularDomain(curve, basis; R_factor=0.5, Rmax=1.0, side=EXTERIOR_SIDE)
        grid = AnnularGrid(domain)

        ax = fill(0.0, Nθ, M); ay = fill(1.0, Nθ, M)
        @test max_energy_eigenvalue(grid, ax, ay) < 1e-12
    end

    @testset "LGL energy stability: star, multiple velocities" begin
        Nθ = 24; M = 8
        curve = fourier_boundary_curve(star, Nθ; oversample=2, constant_speed=true)
        basis = LegendreGaussLobattoBasis(M)
        domain = AnnularDomain(curve, basis; R_factor=0.5, side=EXTERIOR_SIDE)
        grid = AnnularGrid(domain)

        for (ax_val, ay_val) in [(0.0, 1.0), (1.0, 0.0), (1.0, 0.5)]
            ax = fill(ax_val, Nθ, M); ay = fill(ay_val, Nθ, M)
            @test max_energy_eigenvalue(grid, ax, ay) < 1e-12
        end
    end

    @testset "Spectral stability: no RHP eigenvalues (star)" begin
        Nθ = 24; M = 8
        curve = fourier_boundary_curve(star, Nθ; oversample=2, constant_speed=true)
        basis = LegendreGaussBasis(M)
        domain = AnnularDomain(curve, basis; R_factor=0.5, side=EXTERIOR_SIDE)
        grid = AnnularGrid(domain)

        ax = fill(1.0, Nθ, M); ay = fill(0.5, Nθ, M)
        A = build_advection_operator(grid, ax, ay)
        evals = eigvals(A)
        @test maximum(real.(evals)) < 1e-10
    end

end
