using Test
using ApodizedPDEs
using LinearAlgebra

@testset "PML Solver" begin

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    # Total wave energy (fields 1–3) weighted by partition-of-unity masks.
    function wave_energy(state, cache)
        cart = cache.grid.cartesian
        E = sum((fourier_field(state,1).^2 + fourier_field(state,2).^2 +
                 fourier_field(state,3).^2) .* cache.masks.H_cartesian) * cart.dx * cart.dy
        for k in 1:length(cache.grid.annular_grids)
            W = cache.quad_weights[k]
            E += sum(W .* (annular_field(state,1,k).^2 + annular_field(state,2,k).^2 +
                           annular_field(state,3,k).^2) .* cache.masks.G_annular[k])
        end
        return E
    end

    # Gaussian IC on phi (fields 2..n_fields zeroed).
    function set_gaussian_ic!(state, grid, cache; sigma=0.3, x0=0.0, y0=0.0, n_fields=3)
        cart  = grid.cartesian
        phi_F = fourier_field(state, 1)
        for i in 2:n_fields; fill!(fourier_field(state, i), 0.0); end
        for jy in 1:cart.Ny, ix in 1:cart.Nx
            phi_F[ix, jy] = exp(-((cart.x[ix] - x0)^2 + (cart.y[jy] - y0)^2) / (2*sigma^2))
        end
        @. phi_F *= cache.masks.active_cartesian
        for k in 1:length(grid.annular_grids)
            phi_A = annular_field(state, 1, k)
            for i in 2:n_fields; fill!(annular_field(state, i, k), 0.0); end
            Xk = grid.annular_grids[k].metric.X
            Yk = grid.annular_grids[k].metric.Y
            for j in axes(phi_A,2), i in axes(phi_A,1)
                phi_A[i,j] = exp(-((Xk[i,j]-x0)^2 + (Yk[i,j]-y0)^2) / (2*sigma^2))
            end
        end
    end

    # ---------------------------------------------------------------
    # Test 1: PMLParams construction
    # ---------------------------------------------------------------
    @testset "PMLParams construction" begin
        Nx, Ny = 64, 64
        Lx, Ly = 4π, 4π
        ann_grids = AnnularGrid{Float64, LegendreGaussBasis{Float64}}[]
        grid  = build_composite_grid(CartesianSpec(Nx, Ny, Lx, Ly), ann_grids)
        cache = build_problem_cache(grid)

        σ_opt, nw_opt = optimal_pml_params(cache; pml_fraction=0.2)
        pml = build_pml_params(cache; pml_fraction=0.2)

        # Returned parameters are consistent
        @test σ_opt > 0
        @test isapprox(pml.sigma_max, σ_opt, rtol=1e-10)
        @test isapprox(pml.pml_fraction, 0.2)
        @test 2.0 ≤ nw_opt ≤ 11.0

        # σ profiles: zero at center, ≈ σ_max at all four edges
        cx, cy = Nx÷2, Ny÷2
        @test pml.sigma_x[cx, cy] < 1e-10
        @test pml.sigma_y[cx, cy] < 1e-10
        @test pml.sigma_x[1,  cy] > 0.9 * pml.sigma_max
        @test pml.sigma_x[Nx, cy] > 0.9 * pml.sigma_max
        @test pml.sigma_y[cx, 1 ] > 0.9 * pml.sigma_max
        @test pml.sigma_y[cx, Ny] > 0.9 * pml.sigma_max

        # σx is non-decreasing from center toward the left edge (sigma grows away from center)
        for i in cx-1:-1:2
            @test pml.sigma_x[i, cy] ≥ pml.sigma_x[i+1, cy] - 1e-12
        end

        println("  PMLParams: sigma_max=$(round(σ_opt,digits=2)), nw=$(round(nw_opt,digits=2))")
    end

    # ---------------------------------------------------------------
    # Test 2: RHS smoke test (Fourier-only domain)
    # ---------------------------------------------------------------
    @testset "RHS smoke test (Fourier-only)" begin
        Nx, Ny = 64, 64
        Lx, Ly = 4π, 4π
        ann_grids = AnnularGrid{Float64, LegendreGaussBasis{Float64}}[]
        grid  = build_composite_grid(CartesianSpec(Nx, Ny, Lx, Ly), ann_grids)
        cache = build_problem_cache(grid)

        layout = PDEStateLayout(5, 0, [:phi, :Vx, :Vy, :qx, :qy])
        state  = PDEState(layout, grid)
        dstate = PDEState(layout, grid)
        set_gaussian_ic!(state, grid, cache; n_fields=5)
        # Non-zero q-fields so their effect on dphi is exercised
        fourier_field(state, 4) .= 0.01 .* fourier_field(state, 1)
        fourier_field(state, 5) .= 0.01 .* fourier_field(state, 1)

        wp  = WaveParams(cache)
        pml = build_pml_params(cache; pml_fraction=0.2)
        ws  = RHSWorkspace(cache, 5)

        wave_rhs!(dstate, state, cache, ws, wp, 0.0; pml=pml)

        for f in 1:5
            @test all(isfinite.(fourier_field(dstate, f)))
        end
        # dVx = -∂phi/∂x ≠ 0; dphi affected by qx + qy term ≠ 0
        @test !all(fourier_field(dstate, 1) .== 0)
        @test !all(fourier_field(dstate, 2) .== 0)
    end

    # ---------------------------------------------------------------
    # Test 3: RHS smoke test (composite grid, exterior scatterer)
    # ---------------------------------------------------------------
    @testset "RHS smoke test (composite grid, exterior)" begin
        Nx, Ny = 48, 48
        Lx, Ly = 4.0, 4.0
        curve = fourier_boundary_curve(s -> (0.5*cos(s), 0.5*sin(s)), 64)
        grid  = build_composite_grid(Lx, Ly, Nx, Ny, [curve], [EXTERIOR_SIDE]; Rmax=0.3)
        cache = build_problem_cache(grid)
        n_ann = length(grid.annular_grids)

        layout = PDEStateLayout(5, n_ann, [:phi, :Vx, :Vy, :qx, :qy])
        state  = PDEState(layout, grid)
        dstate = PDEState(layout, grid)
        set_gaussian_ic!(state, grid, cache; x0=1.0, n_fields=5)

        wp  = WaveParams(cache; bc_type=DIRICHLET_BC)
        pml = build_pml_params(cache; pml_fraction=0.2)
        ws  = RHSWorkspace(cache, 5)

        wave_rhs!(dstate, state, cache, ws, wp, 0.0; pml=pml)

        for f in 1:5
            @test all(isfinite.(fourier_field(dstate, f)))
        end
        for k in 1:n_ann
            @test all(isfinite.(annular_field(dstate, 1, k)))
            @test all(isfinite.(annular_field(dstate, 2, k)))
            @test all(isfinite.(annular_field(dstate, 3, k)))
            # q-fields vanish on annular grids (σ=0 there)
            @test all(annular_field(dstate, 4, k) .== 0)
            @test all(annular_field(dstate, 5, k) .== 0)
        end
    end

    # ---------------------------------------------------------------
    # Test 4: σ=0 PML reduces exactly to wave_rhs!
    # ---------------------------------------------------------------
    @testset "Zero sigma reduces to wave_rhs!" begin
        Nx, Ny = 48, 48
        Lx, Ly = 4.0, 4.0
        curve  = fourier_boundary_curve(s -> (0.5*cos(s), 0.5*sin(s)), 64)
        grid   = build_composite_grid(Lx, Ly, Nx, Ny, [curve], [INTERIOR_SIDE])
        cache  = build_problem_cache(grid)
        n_ann  = length(grid.annular_grids)

        pml_zero = PMLParams{Float64}(zeros(Nx, Ny), zeros(Nx, Ny), 0.0, 0.2)

        layout3 = PDEStateLayout(3, n_ann, [:phi, :Vx, :Vy])
        layout5 = PDEStateLayout(5, n_ann, [:phi, :Vx, :Vy, :qx, :qy])
        state3  = PDEState(layout3, grid)
        state5  = PDEState(layout5, grid)
        set_gaussian_ic!(state3, grid, cache; n_fields=3)
        # Copy fields 1–3; q-fields remain zero
        for f in 1:3
            copyto!(fourier_field(state5, f), fourier_field(state3, f))
            for k in 1:n_ann
                copyto!(annular_field(state5, f, k), annular_field(state3, f, k))
            end
        end

        wp  = WaveParams(cache; bc_type=DIRICHLET_BC)
        ws3 = RHSWorkspace(cache, 3)
        ws5 = RHSWorkspace(cache, 5)
        ds3 = PDEState(layout3, grid)
        ds5 = PDEState(layout5, grid)

        wave_rhs!(ds3, state3, cache, ws3, wp, 0.0)
        wave_rhs!(ds5, state5, cache, ws5, wp, 0.0; pml=pml_zero)

        for f in 1:3
            @test fourier_field(ds3, f) ≈ fourier_field(ds5, f)  atol=1e-12
            for k in 1:n_ann
                @test annular_field(ds3, f, k) ≈ annular_field(ds5, f, k)  atol=1e-12
            end
        end

        println("  Zero-sigma identity: wave_rhs! == wave_rhs!(pml=σ=0)")
    end

    # ---------------------------------------------------------------
    # Test 5: PML energy absorption (Fourier-only)
    # ---------------------------------------------------------------
    @testset "PML energy absorption (Fourier-only)" begin
        # Gaussian pulse at origin on a Fourier-only periodic domain.
        # PML fraction = 0.15; with Lx=4π the wave front (c=1) reaches the PML
        # at t ≈ 0.85·Lx/2 ≈ 5.3 and is well-absorbed by t = 10.
        Nx, Ny = 128, 128
        Lx, Ly = 4π, 4π        # smaller domain → wave reaches PML in time
        ann_grids = AnnularGrid{Float64, LegendreGaussBasis{Float64}}[]
        grid  = build_composite_grid(CartesianSpec(Nx, Ny, Lx, Ly), ann_grids)
        cache = build_problem_cache(grid)
        cart  = grid.cartesian
        dt    = 0.25 * cart.dx

        wp  = WaveParams(cache)
        pml = build_pml_params(cache; pml_fraction=0.15)

        layout = PDEStateLayout(5, 0, [:phi, :Vx, :Vy, :qx, :qy])
        state  = PDEState(layout, grid)
        set_gaussian_ic!(state, grid, cache; sigma=0.5, n_fields=5)
        E0 = wave_energy(state, cache)

        ws   = RHSWorkspace(cache, 5)
        rk4  = RK4Cache(state)
        rhs! = (ds, s, t) -> wave_rhs!(ds, s, cache, ws, wp, t; pml=pml)

        nsteps = round(Int, 10.0 / dt)
        t = 0.0
        for _ in 1:nsteps
            rk4_step!(state, rhs!, rk4, t, dt)
            t += dt
        end
        E_final = wave_energy(state, cache)
        ratio   = E_final / E0

        println("  Fourier-only PML: E/E0 = $(round(ratio, sigdigits=3)) at t=$(round(t,digits=1))")

        @test isfinite(E_final)
        @test ratio < 1e-2   # > 99 % absorbed
    end

    # ---------------------------------------------------------------
    # Test 6: PML vs periodic — exterior scattering off a circle
    # ---------------------------------------------------------------
    @testset "PML vs periodic (exterior scatterer)" begin
        # Rigid circle scatterer (EXTERIOR_SIDE), Gaussian pulse off-center.
        # No-PML: energy conserved (periodic re-entry).
        # With PML: energy decreases as outgoing wave exits through the layer.
        # Nx=64 and t_final=3 keep the test lightweight; the absorption ratio
        # at t=3 is sufficient to distinguish the two cases.
        Nx, Ny = 64, 64
        Lx, Ly = 8.0, 8.0
        curve = fourier_boundary_curve(s -> (cos(s), sin(s)), 64)
        grid  = build_composite_grid(Lx, Ly, Nx, Ny, [curve], [EXTERIOR_SIDE]; Rmax=0.4)
        cache = build_problem_cache(grid)
        n_ann = length(grid.annular_grids)
        cart  = grid.cartesian

        # Exterior annular CFL is tighter than the Fourier CFL → use smaller dt
        dt = 0.05 * cart.dx

        wp  = WaveParams(cache; bc_type=DIRICHLET_BC)
        pml = build_pml_params(cache; pml_fraction=0.2)

        # --- No PML (3-field, periodic) ---
        layout3 = PDEStateLayout(3, n_ann, [:phi, :Vx, :Vy])
        state3  = PDEState(layout3, grid)
        set_gaussian_ic!(state3, grid, cache; sigma=0.2, x0=2.0, n_fields=3)
        E0_np = wave_energy(state3, cache)
        ws3   = RHSWorkspace(cache, 3)
        rk4_3 = RK4Cache(state3)
        rhs3! = (ds, s, t) -> wave_rhs!(ds, s, cache, ws3, wp, t)

        # --- With PML (5-field) ---
        layout5 = PDEStateLayout(5, n_ann, [:phi, :Vx, :Vy, :qx, :qy])
        state5  = PDEState(layout5, grid)
        set_gaussian_ic!(state5, grid, cache; sigma=0.2, x0=2.0, n_fields=5)
        E0_wp = wave_energy(state5, cache)
        ws5   = RHSWorkspace(cache, 5)
        rk4_5 = RK4Cache(state5)
        rhs5! = (ds, s, t) -> wave_rhs!(ds, s, cache, ws5, wp, t; pml=pml)

        nsteps = round(Int, 3.0 / dt)
        t = 0.0
        for _ in 1:nsteps
            rk4_step!(state3, rhs3!, rk4_3, t, dt)
            rk4_step!(state5, rhs5!, rk4_5, t, dt)
            t += dt
        end
        ratio_np = wave_energy(state3, cache) / E0_np
        ratio_wp = wave_energy(state5, cache) / E0_wp

        println("  Exterior scattering at t=$(round(t,digits=1)):")
        println("    No PML: E/E0 = $(round(ratio_np, sigdigits=3))  (should stay ≈ 1)")
        println("    PML:    E/E0 = $(round(ratio_wp, sigdigits=3))  (should < no-PML)")

        @test isfinite(ratio_np) && ratio_np > 0.5      # periodic: energy largely conserved
        @test isfinite(ratio_wp) && ratio_wp < 0.8 * ratio_np  # PML absorbs significantly more
    end

end
