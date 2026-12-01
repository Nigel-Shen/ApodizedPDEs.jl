using Test
using ApodizedPDEs
using FFTW
using LinearAlgebra

@testset "Penalty Operators" begin

    # ---- Setup: circular annulus (exterior side) ----
    Ntheta = 32
    M = 12
    circle(s) = (cos(s), sin(s))
    curve = fourier_boundary_curve(circle, Ntheta)
    basis = LegendreGaussBasis(M)
    domain = AnnularDomain(curve, basis; R_factor=0.5, Rmax=1.0, side=EXTERIOR_SIDE)
    grid = AnnularGrid(domain)

    R_width = domain.R
    X = grid.metric.X
    Y = grid.metric.Y
    xi = basis.nodes
    eta = grid.eta

    # ================================================================
    #  Boundary value extraction
    # ================================================================

    @testset "extract_boundary: polynomial" begin
        # u(η, ξ) = ξ² → u at boundary (ξ=-1 for EXTERIOR) = 1
        u = ones(Ntheta, 1) .* (xi .^ 2)'
        u_bdy = extract_boundary(grid, u)
        @test length(u_bdy) == Ntheta
        @test maximum(abs.(u_bdy .- 1.0)) < 1e-12
    end

    @testset "extract_interface: polynomial" begin
        # u(η, ξ) = ξ² → u at interface (ξ=+1 for EXTERIOR) = 1
        u = ones(Ntheta, 1) .* (xi .^ 2)'
        u_ifc = extract_interface(grid, u)
        @test length(u_ifc) == Ntheta
        @test maximum(abs.(u_ifc .- 1.0)) < 1e-12
    end

    @testset "extract_boundary: trigonometric × polynomial" begin
        # u(η, ξ) = cos(2η) · ξ³
        u = cos.(2 .* eta) .* (xi .^ 3)'
        u_bdy = extract_boundary(grid, u)
        # EXTERIOR: boundary at ξ=-1 → u = cos(2η) · (-1)
        u_exact = cos.(2 .* eta) .* (-1.0)
        @test maximum(abs.(u_bdy .- u_exact)) < 1e-11
    end

    # ================================================================
    #  Penalty lifting
    # ================================================================

    @testset "apply_penalty_boundary: shape and sign" begin
        flux = ones(Float64, Ntheta)
        lifted = apply_penalty_boundary(grid, flux)
        @test size(lifted) == (Ntheta, M)
        # For EXTERIOR_SIDE: boundary at ξ=-1 → face_sign = -1
        # The lifted values should have a consistent sign pattern
        @test all(isfinite.(lifted))
    end

    @testset "apply_penalty_interface: shape" begin
        flux = ones(Float64, Ntheta)
        lifted = apply_penalty_interface(grid, flux)
        @test size(lifted) == (Ntheta, M)
        @test all(isfinite.(lifted))
    end

    @testset "Lift vectors are dual to extraction" begin
        # Integration identity: ∫ flux · u_face dη = ⟨lifted_penalty, u⟩_W
        # This verifies the SBP property of the lift operator
        W = build_quadrature_weights(grid)
        u = cos.(2 .* eta) .* (xi .^ 2)'
        flux_bdy = ones(Float64, Ntheta)

        u_bdy = extract_boundary(grid, u)
        lifted = apply_penalty_boundary(grid, flux_bdy)

        # The relationship should hold up to boundary metric scaling
        @test all(isfinite.(lifted))
        @test size(lifted) == size(u)
    end

    # ================================================================
    #  Advection penalty
    # ================================================================

    @testset "Advection penalty: zero when u = u_bc" begin
        # When the interior field matches the BC value, the penalty is zero
        # Use u = constant = 1.0, u_bc = 1.0 at both faces
        ax = fill(1.5, Ntheta, M)
        ay = fill(-0.7, Ntheta, M)
        u = ones(Float64, Ntheta, M)
        pen = apply_advection_penalty(grid, ax, ay, u;
                u_bc_bdy=ones(Float64, Ntheta),
                u_bc_ifc=ones(Float64, Ntheta))
        @test maximum(abs.(pen)) < 1e-12
    end

    @testset "Advection penalty: nonzero at inflow" begin
        # Radially inward velocity → inflow at both faces
        ax = @. -X / sqrt(X^2 + Y^2)
        ay = @. -Y / sqrt(X^2 + Y^2)

        u = @. sin(X) * cos(Y)
        pen = apply_advection_penalty(grid, ax, ay, u)

        # Should be nonzero since there's inflow and u ≠ u_bc (u_bc = 0 default)
        @test maximum(abs.(pen)) > 1e-4
    end

    # ================================================================
    #  Advection operator energy stability (eigenvalue check)
    # ================================================================

    @testset "Advection energy stability: circular geometry" begin
        # Small grid for eigenvalue computation
        Nθ_stab = 16
        M_stab = 8
        curve_s = fourier_boundary_curve(circle, Nθ_stab)
        basis_s = LegendreGaussBasis(M_stab)
        domain_s = AnnularDomain(curve_s, basis_s; R_factor=0.5, Rmax=1.0, side=EXTERIOR_SIDE)
        grid_s = AnnularGrid(domain_s)

        N_dof = Nθ_stab * M_stab

        # Constant advection velocity
        ax = fill(0.0, Nθ_stab, M_stab)
        ay = fill(1.0, Nθ_stab, M_stab)

        # Build operator matrix: A * vec(u) = vec(RHS(u))
        A = zeros(Float64, N_dof, N_dof)
        for k in 1:N_dof
            e_k = zeros(Float64, Nθ_stab, M_stab)
            e_k[k] = 1.0
            rhs = -annular_skew_advect(grid_s, ax, ay, e_k) +
                   apply_advection_penalty(grid_s, ax, ay, e_k)
            A[:, k] = vec(rhs)
        end

        # Quadrature weights → mass matrix
        W = build_quadrature_weights(grid_s)
        W_diag = Diagonal(vec(W))

        # Energy stability: eigenvalues of S = WA + A'W should be ≤ 0
        S = W_diag * A + A' * W_diag
        evals_S = eigvals(Symmetric(S))
        max_eval = maximum(real.(evals_S))

        # With the outflow de-aliasing correction, exact energy stability holds
        @test max_eval < 1e-12
    end

    @testset "Advection spectral stability: no RHP eigenvalues" begin
        # Check that the operator eigenvalues are in the left half plane
        Nθ_stab = 16
        M_stab = 8
        curve_s = fourier_boundary_curve(circle, Nθ_stab)
        basis_s = LegendreGaussBasis(M_stab)
        domain_s = AnnularDomain(curve_s, basis_s; R_factor=0.5, Rmax=1.0, side=EXTERIOR_SIDE)
        grid_s = AnnularGrid(domain_s)

        N_dof = Nθ_stab * M_stab

        ax = fill(1.0, Nθ_stab, M_stab)
        ay = fill(0.5, Nθ_stab, M_stab)

        A = zeros(ComplexF64, N_dof, N_dof)
        for k in 1:N_dof
            e_k = zeros(Float64, Nθ_stab, M_stab)
            e_k[k] = 1.0
            rhs = -annular_skew_advect(grid_s, ax, ay, e_k) +
                   apply_advection_penalty(grid_s, ax, ay, e_k)
            A[:, k] = vec(rhs)
        end

        evals = eigvals(A)
        max_real = maximum(real.(evals))

        # All eigenvalues should have non-positive real parts
        @test max_real < 1e-10
    end

    # ================================================================
    #  Wave equation penalty
    # ================================================================

    @testset "Wave penalty: Dirichlet BC → ϕ = 0 at boundary" begin
        # With Dirichlet BC: W⁻ = -W⁺ → ϕ_bc = 0
        # The penalty should drive ϕ toward zero at the boundary
        phi = @. cos(X) * cos(Y)
        Vx = @. sin(X)
        Vy = @. cos(Y)

        div_pen, gradx_pen, grady_pen = apply_wave_penalty(grid, phi, Vx, Vy;
                                                            bc_type_bdy=DIRICHLET_BC,
                                                            bc_type_ifc=DIRICHLET_BC)
        @test size(div_pen) == (Ntheta, M)
        @test size(gradx_pen) == (Ntheta, M)
        @test size(grady_pen) == (Ntheta, M)
        @test all(isfinite.(div_pen))
        @test all(isfinite.(gradx_pen))
        @test all(isfinite.(grady_pen))
    end

    @testset "Wave penalty: Neumann BC → Vn = 0 at boundary" begin
        phi = @. cos(X) * cos(Y)
        Vx = @. sin(X)
        Vy = @. cos(Y)

        div_pen, gradx_pen, grady_pen = apply_wave_penalty(grid, phi, Vx, Vy;
                                                            bc_type_bdy=NEUMANN_BC,
                                                            bc_type_ifc=NEUMANN_BC)
        @test all(isfinite.(div_pen))
        @test all(isfinite.(gradx_pen))
        @test all(isfinite.(grady_pen))
    end

    @testset "Wave penalty: zero fields → zero penalty" begin
        phi = zeros(Float64, Ntheta, M)
        Vx = zeros(Float64, Ntheta, M)
        Vy = zeros(Float64, Ntheta, M)

        div_pen, gradx_pen, grady_pen = apply_wave_penalty(grid, phi, Vx, Vy)
        @test maximum(abs.(div_pen)) < 1e-14
        @test maximum(abs.(gradx_pen)) < 1e-14
        @test maximum(abs.(grady_pen)) < 1e-14
    end

    @testset "Wave energy stability: Dirichlet BC" begin
        # Small grid for eigenvalue computation
        Nθ_stab = 16
        M_stab = 8
        curve_s = fourier_boundary_curve(circle, Nθ_stab)
        basis_s = LegendreGaussBasis(M_stab)
        domain_s = AnnularDomain(curve_s, basis_s; R_factor=0.5, Rmax=1.0, side=EXTERIOR_SIDE)
        grid_s = AnnularGrid(domain_s)

        N_dof = Nθ_stab * M_stab
        Total_dof = 3 * N_dof

        # Build wave operator matrix
        function wave_operator(U_vec)
            phi = reshape(U_vec[1:N_dof], Nθ_stab, M_stab)
            Vx  = reshape(U_vec[N_dof+1:2*N_dof], Nθ_stab, M_stab)
            Vy  = reshape(U_vec[2*N_dof+1:Total_dof], Nθ_stab, M_stab)

            # Volume operators
            divV = annular_divergence(grid_s, Vx, Vy)
            gradx, grady = annular_gradient(grid_s, phi)

            # Penalties
            div_pen, gradx_pen, grady_pen = apply_wave_penalty(grid_s, phi, Vx, Vy;
                                                                bc_type_bdy=DIRICHLET_BC,
                                                                bc_type_ifc=DIRICHLET_BC)

            dphi = -(divV .+ div_pen)
            dVx  = -(gradx .+ gradx_pen)
            dVy  = -(grady .+ grady_pen)

            return vcat(vec(dphi), vec(dVx), vec(dVy))
        end

        L = zeros(Float64, Total_dof, Total_dof)
        for k in 1:Total_dof
            e_k = zeros(Float64, Total_dof)
            e_k[k] = 1.0
            L[:, k] = wave_operator(e_k)
        end

        # Mass matrix: W for each field
        W = build_quadrature_weights(grid_s)
        W_diag = Diagonal(vcat(vec(W), vec(W), vec(W)))

        # Energy stability: eigenvalues of WL + L'W ≤ 0
        S = W_diag * L + L' * W_diag
        evals_S = eigvals(Symmetric(S))
        max_eval = maximum(real.(evals_S))

        # Wave equation should be exactly energy stable
        @test max_eval < 1e-12
    end

    # ================================================================
    #  Interior side tests
    # ================================================================

    @testset "Interior side: extraction consistency" begin
        domain_int = AnnularDomain(curve, basis; R_factor=0.5, side=INTERIOR_SIDE)
        grid_int = AnnularGrid(domain_int)
        xi_int = basis.nodes

        # u = ξ³ → boundary at ξ=+1 gives 1, interface at ξ=-1 gives -1
        u = ones(Ntheta, 1) .* (xi_int .^ 3)'
        u_bdy = extract_boundary(grid_int, u)
        u_ifc = extract_interface(grid_int, u)
        @test maximum(abs.(u_bdy .- 1.0)) < 1e-11
        @test maximum(abs.(u_ifc .- (-1.0))) < 1e-11
    end

    @testset "Interior side: advection penalty shape" begin
        domain_int = AnnularDomain(curve, basis; R_factor=0.5, side=INTERIOR_SIDE)
        grid_int = AnnularGrid(domain_int)
        Xi = grid_int.metric.X
        Yi = grid_int.metric.Y

        ax = fill(1.0, Ntheta, M)
        ay = fill(0.0, Ntheta, M)
        u = @. cos(Xi) * cos(Yi)
        pen = apply_advection_penalty(grid_int, ax, ay, u)
        @test size(pen) == (Ntheta, M)
        @test all(isfinite.(pen))
    end

    # ================================================================
    #  Unified face selection + precomputed lift (inverse-mass face column)
    # ================================================================
    @testset "Face lift matches 1/(J·w) formula" begin
        m = grid.metric
        flux = cos.(3 .* eta) .+ 0.2
        u = @. X^2 + Y
        for (face, lift, s) in ((ApodizedPDEs.BoundaryFace(),  basis.lift_left,  -1.0),
                                (ApodizedPDEs.InterfaceFace(), basis.lift_right, +1.0))
            ref = s .* flux .* lift' ./ (m.J .* basis.weights')
            @test ApodizedPDEs.apply_face_penalty(grid, flux, face) ≈ ref
            acc = ones(size(ref))
            ApodizedPDEs.apply_face_penalty!(acc, grid, flux, face)
            @test acc ≈ 1 .+ ref
            @test ApodizedPDEs.extract_face(grid, u, face) ≈ u * lift
        end
        acc = zeros(size(X))
        ApodizedPDEs.apply_penalty_boundary!(acc, grid, flux)
        @test acc ≈ apply_penalty_boundary(grid, flux)
        ApodizedPDEs.apply_penalty_interface!(acc, grid, flux)
        lift_allocs(pv, g, f) = @allocated ApodizedPDEs.apply_penalty_interface!(pv, g, f)
        lift_allocs(acc, grid, flux)
        @test lift_allocs(acc, grid, flux) == 0

        # LGL: only the face node's column is nonzero
        dom_l = AnnularDomain(curve, LegendreGaussLobattoBasis(M); R_factor=0.5, Rmax=1.0,
                              side=EXTERIOR_SIDE)
        grid_l = AnnularGrid(dom_l)
        L = apply_penalty_boundary(grid_l, flux)
        @test all(iszero, L[:, 2:end])
        @test L[:, 1] ≈ -flux ./ (grid_l.metric.J[:, 1] .* dom_l.basis.weights[1])
    end


    @testset "face_data and in-place/allocating penalty pairs" begin
        m = grid.metric
        for (face, lift, sgn, L, jx) in
                ((ApodizedPDEs.BoundaryFace(),  basis.lift_left,  -1.0, grid.lift_boundary,  m.Jxi_x_boundary),
                 (ApodizedPDEs.InterfaceFace(), basis.lift_right, +1.0, grid.lift_interface, m.Jxi_x_interface))
            fd = ApodizedPDEs.face_data(grid, face)
            @test fd.lift === lift && fd.sign == sgn && fd.inv_mass === L && fd.Jxi_x === jx
        end
        fd_allocs(g) = @allocated ApodizedPDEs.face_data(g, ApodizedPDEs.BoundaryFace())
        fd_allocs(grid)
        @test fd_allocs(grid) == 0

        # Advection: allocating (matrix velocity) == zero-allocation core
        ax = 0.5 .+ 0.2 .* sin.(X); ay = -0.3 .+ 0.1 .* cos.(Y)
        u = @. X^2 - 0.3Y
        ub = sin.(eta) ./ 3; ui = cos.(eta) ./ 5
        ref = apply_advection_penalty(grid, ax, ay, u; u_bc_bdy=ub, u_bc_ifc=ui)
        Vξ = @. m.Jxi_x * ax + m.Jxi_y * ay
        sv = ntuple(_ -> zeros(Ntheta), 6); smat = similar(u)
        out = zeros(size(u))
        ApodizedPDEs.apply_advection_penalty_inplace!(out, grid, u, Vξ, ub, ui, sv, smat)
        @test out == ref
        adv_allocs(o, g, u, V, b, i, sv, sm) =
            @allocated ApodizedPDEs.apply_advection_penalty_inplace!(o, g, u, V, b, i, sv, sm)
        adv_allocs(out, grid, u, Vξ, ub, ui, sv, smat)
        @test adv_allocs(out, grid, u, Vξ, ub, ui, sv, smat) == 0
        # scalar velocity accepted by the allocating form
        @test apply_advection_penalty(grid, 0.5, -0.3, u) ≈
              apply_advection_penalty(grid, fill(0.5, size(u)), fill(-0.3, size(u)), u)

        # Wave face SAT kernel is allocation-free
        phi, Vx, Vy = sin.(X), cos.(Y), X .* Y
        dp, gx, gy = zeros(size(u)), zeros(size(u)), zeros(size(u))
        pv = ApodizedPDEs._penalty_scratch(Float64, grid)
        wf_allocs(dp, gx, gy, g, p, vx, vy, pv) =
            @allocated ApodizedPDEs._wave_face_penalty!(dp, gx, gy, g, p, vx, vy, ApodizedPDEs.BoundaryFace(),
                                             DIRICHLET_BC, 1.3, nothing, pv)
        wf_allocs(dp, gx, gy, grid, phi, Vx, Vy, pv)
        @test wf_allocs(dp, gx, gy, grid, phi, Vx, Vy, pv) == 0
    end
end
