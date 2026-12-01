using Test
using ApodizedPDEs
using LinearAlgebra

@testset "Gordon Solvers" begin
    radius = 1.0
    Ncurve = 96
    Nx, Ny = 48, 48
    Lx, Ly = 4.0, 4.0

    curve = fourier_boundary_curve(s -> (radius * cos(s), radius * sin(s)), Ncurve)
    grid = build_composite_grid(Lx, Ly, Nx, Ny, [curve], [INTERIOR_SIDE])
    cache = build_problem_cache(grid)
    cart = grid.cartesian
    n_ann = length(grid.annular_grids)
    base_grid = grid
    base_cache = cache
    base_cart = cart
    base_n_ann = n_ann

    g_layout = PDEStateLayout(4, n_ann, [:u, :phi, :Vx, :Vy])
    w_layout = PDEStateLayout(3, n_ann, [:phi, :Vx, :Vy])

    X_F = cart.x .* ones(Ny)'
    Y_F = ones(Nx) .* cart.y'

    function fill_gordon_state!(state, grid, cache, t)
        A = 0.3
        cart_local = grid.cartesian
        X_local = cart_local.x .* ones(cart_local.Ny)'
        Y_local = ones(cart_local.Nx) .* cart_local.y'
        uF   = fourier_field(state, 1)
        phiF = fourier_field(state, 2)
        VxF  = fourier_field(state, 3)
        VyF  = fourier_field(state, 4)
        @. uF   = A * cos(X_local) * cos(Y_local) * sin(t) * cache.masks.active_cartesian
        @. phiF = A * cos(X_local) * cos(Y_local) * cos(t) * cache.masks.active_cartesian
        @. VxF  = A * sin(X_local) * cos(Y_local) * sin(t) * cache.masks.active_cartesian
        @. VyF  = A * cos(X_local) * sin(Y_local) * sin(t) * cache.masks.active_cartesian

        for k in 1:length(grid.annular_grids)
            ag = grid.annular_grids[k]
            X, Y = ag.metric.X, ag.metric.Y
            uA   = annular_field(state, 1, k)
            phiA = annular_field(state, 2, k)
            VxA  = annular_field(state, 3, k)
            VyA  = annular_field(state, 4, k)
            @. uA   = A * cos(X) * cos(Y) * sin(t)
            @. phiA = A * cos(X) * cos(Y) * cos(t)
            @. VxA  = A * sin(X) * cos(Y) * sin(t)
            @. VyA  = A * cos(X) * sin(Y) * sin(t)
        end
        return state
    end

    function copy_wave_fields!(wave_state, gordon_state)
        fourier_field(wave_state, 1) .= fourier_field(gordon_state, 2)
        fourier_field(wave_state, 2) .= fourier_field(gordon_state, 3)
        fourier_field(wave_state, 3) .= fourier_field(gordon_state, 4)
        for k in 1:n_ann
            annular_field(wave_state, 1, k) .= annular_field(gordon_state, 2, k)
            annular_field(wave_state, 2, k) .= annular_field(gordon_state, 3, k)
            annular_field(wave_state, 3, k) .= annular_field(gordon_state, 4, k)
        end
        return wave_state
    end


    """Fill a Gordon state with smooth periodic data on a transparent interface grid."""
    function fill_interface_periodic_state!(state, grid, cache; L=2.5, A=0.2, phi_A=0.15)
        cart = grid.cartesian
        k0 = 2π / L
        X_F = cart.x .* ones(cart.Ny)'
        Y_F = ones(cart.Nx) .* cart.y'

        # Use V = -grad(u) so the four-field Gordon state is initially consistent.
        uF = fourier_field(state, 1)
        phiF = fourier_field(state, 2)
        VxF = fourier_field(state, 3)
        VyF = fourier_field(state, 4)
        @. uF = A * cos(k0 * X_F) * cos(k0 * Y_F) * cache.masks.active_cartesian
        @. phiF = phi_A * sin(k0 * X_F) * cos(k0 * Y_F) * cache.masks.active_cartesian
        @. VxF = A * k0 * sin(k0 * X_F) * cos(k0 * Y_F) * cache.masks.active_cartesian
        @. VyF = A * k0 * cos(k0 * X_F) * sin(k0 * Y_F) * cache.masks.active_cartesian

        for k in 1:length(grid.annular_grids)
            X = grid.annular_grids[k].metric.X
            Y = grid.annular_grids[k].metric.Y
            annular_field(state, 1, k) .= @. A * cos(k0 * X) * cos(k0 * Y)
            annular_field(state, 2, k) .= @. phi_A * sin(k0 * X) * cos(k0 * Y)
            annular_field(state, 3, k) .= @. A * k0 * sin(k0 * X) * cos(k0 * Y)
            annular_field(state, 4, k) .= @. A * k0 * cos(k0 * X) * sin(k0 * Y)
        end
        return state
    end

    """
        fill_breather_like_interface_state!(state, grid, cache; L, omega, sigma, x0, y0)

    Sample a phase-zero, breather-like sine-Gordon packet on a periodic square.
    This is a smooth 2D periodic analogue of the 1D breather profile, not an
    exact closed-form solution of the 2D sine-Gordon equation.
    """
    function fill_breather_like_interface_state!(state, grid, cache;
                                                 L=2.5, omega=0.65, sigma=0.35,
                                                 x0=0.0, y0=0.0)
        eta = sqrt(1 - omega^2)
        cart = grid.cartesian
        X_F = cart.x .* ones(cart.Ny)'
        Y_F = ones(cart.Nx) .* cart.y'
        dx = @. (L / π) * sin(π * (X_F - x0) / L)
        dy = @. (L / π) * sin(π * (Y_F - y0) / L)
        rho = @. sqrt(dx^2 + dy^2)

        uF = fourier_field(state, 1)
        phiF = fourier_field(state, 2)
        VxF = fourier_field(state, 3)
        VyF = fourier_field(state, 4)
        fill!(uF, 0.0)
        @. phiF = 4 * eta / cosh(rho / sigma) * cache.masks.active_cartesian
        fill!(VxF, 0.0)
        fill!(VyF, 0.0)

        for k in 1:length(grid.annular_grids)
            X = grid.annular_grids[k].metric.X
            Y = grid.annular_grids[k].metric.Y
            dx_A = @. (L / π) * sin(π * (X - x0) / L)
            dy_A = @. (L / π) * sin(π * (Y - y0) / L)
            rho_A = @. sqrt(dx_A^2 + dy_A^2)
            fill!(annular_field(state, 1, k), 0.0)
            annular_field(state, 2, k) .= @. 4 * eta / cosh(rho_A / sigma)
            fill!(annular_field(state, 3, k), 0.0)
            fill!(annular_field(state, 4, k), 0.0)
        end
        return state
    end

    @testset "RHS smoke test and u_t field" begin
        state = PDEState(g_layout, grid)
        dstate = PDEState(g_layout, grid)
        ws = RHSWorkspace(cache, 4)
        fill_gordon_state!(state, grid, cache, 0.25)

        gp = KleinGordonParams(cache; mass=1.5,
                               speed=ConstantSpeed(1.2, n_ann),
                               bc_type=NEUMANN_BC)
        gordon_rhs!(dstate, state, cache, ws, gp, 0.25)

        @test all(isfinite.(fourier_field(dstate, 1)))
        @test all(isfinite.(fourier_field(dstate, 2)))
        @test all(isfinite.(fourier_field(dstate, 3)))
        @test all(isfinite.(fourier_field(dstate, 4)))
        @test fourier_field(dstate, 1) ≈ fourier_field(state, 2) .* cache.masks.active_cartesian
        for k in 1:n_ann
            @test all(isfinite.(annular_field(dstate, 2, k)))
            @test annular_field(dstate, 1, k) ≈ annular_field(state, 2, k)
        end
    end

    @testset "Zero reaction agrees with wave RHS" begin
        g_state = PDEState(g_layout, grid)
        g_dstate = PDEState(g_layout, grid)
        g_ws = RHSWorkspace(cache, 4)
        fill_gordon_state!(g_state, grid, cache, 0.2)

        w_state = PDEState(w_layout, grid)
        w_dstate = PDEState(w_layout, grid)
        w_ws = RHSWorkspace(cache, 3)
        copy_wave_fields!(w_state, g_state)

        gp = GordonParams(cache; nonlinearity=ZeroGordonNonlinearity(Float64),
                          bc_type=DIRICHLET_BC)
        wp = WaveParams(cache; bc_type=DIRICHLET_BC)
        gordon_rhs!(g_dstate, g_state, cache, g_ws, gp, 0.2)
        wave_rhs!(w_dstate, w_state, cache, w_ws, wp, 0.2)

        @test fourier_field(g_dstate, 2) ≈ fourier_field(w_dstate, 1)
        @test fourier_field(g_dstate, 3) ≈ fourier_field(w_dstate, 2)
        @test fourier_field(g_dstate, 4) ≈ fourier_field(w_dstate, 3)
        for k in 1:n_ann
            @test annular_field(g_dstate, 2, k) ≈ annular_field(w_dstate, 1, k)
            @test annular_field(g_dstate, 3, k) ≈ annular_field(w_dstate, 2, k)
            @test annular_field(g_dstate, 4, k) ≈ annular_field(w_dstate, 3, k)
        end
    end


    @testset "Zero reaction agrees with wave RHS at transparent interface" begin
        L_ifc = 2.5
        radius_ifc = 0.65
        N_ifc = 32
        curve_ifc = fourier_boundary_curve(s -> (radius_ifc * cos(s), radius_ifc * sin(s)), 96)
        grid_ifc = build_composite_grid(L_ifc, L_ifc, N_ifc, N_ifc,
                                        [curve_ifc, curve_ifc],
                                        [EXTERIOR_SIDE, INTERIOR_SIDE];
                                        Rmax=0.25, ntheta_ratio=1.2, M_min=8)
        cache_ifc = build_problem_cache(grid_ifc)
        n_ann_ifc = length(grid_ifc.annular_grids)

        g_layout_ifc = PDEStateLayout(4, n_ann_ifc, [:u, :phi, :Vx, :Vy])
        w_layout_ifc = PDEStateLayout(3, n_ann_ifc, [:phi, :Vx, :Vy])
        g_state = PDEState(g_layout_ifc, grid_ifc)
        g_dstate = PDEState(g_layout_ifc, grid_ifc)
        w_state = PDEState(w_layout_ifc, grid_ifc)
        w_dstate = PDEState(w_layout_ifc, grid_ifc)
        fill_interface_periodic_state!(g_state, grid_ifc, cache_ifc; L=L_ifc)

        fourier_field(w_state, 1) .= fourier_field(g_state, 2)
        fourier_field(w_state, 2) .= fourier_field(g_state, 3)
        fourier_field(w_state, 3) .= fourier_field(g_state, 4)
        for k in 1:n_ann_ifc
            annular_field(w_state, 1, k) .= annular_field(g_state, 2, k)
            annular_field(w_state, 2, k) .= annular_field(g_state, 3, k)
            annular_field(w_state, 3, k) .= annular_field(g_state, 4, k)
        end

        gp = GordonParams(cache_ifc; nonlinearity=ZeroGordonNonlinearity(Float64),
                          speed=UnitSpeed(Float64), interface_pairs=[(1, 2)])
        wp = WaveParams(cache_ifc; speed=UnitSpeed(Float64), interface_pairs=[(1, 2)])
        gordon_rhs!(g_dstate, g_state, cache_ifc, RHSWorkspace(cache_ifc, 4), gp, 0.0)
        wave_rhs!(w_dstate, w_state, cache_ifc, RHSWorkspace(cache_ifc, 3), wp, 0.0)

        @test isapprox(fourier_field(g_dstate, 2), fourier_field(w_dstate, 1); atol=5e-10, rtol=5e-10)
        @test isapprox(fourier_field(g_dstate, 3), fourier_field(w_dstate, 2); atol=5e-10, rtol=5e-10)
        @test isapprox(fourier_field(g_dstate, 4), fourier_field(w_dstate, 3); atol=5e-10, rtol=5e-10)
        for k in 1:n_ann_ifc
            @test isapprox(annular_field(g_dstate, 2, k), annular_field(w_dstate, 1, k); atol=5e-10, rtol=5e-10)
            @test isapprox(annular_field(g_dstate, 3, k), annular_field(w_dstate, 2, k); atol=5e-10, rtol=5e-10)
            @test isapprox(annular_field(g_dstate, 4, k), annular_field(w_dstate, 3, k); atol=5e-10, rtol=5e-10)
        end
    end

    @testset "Sine-Gordon transparent interface breather-like packet" begin
        L_ifc = 2.5
        radius_ifc = 0.65
        N_ifc = 32
        curve_ifc = fourier_boundary_curve(s -> (radius_ifc * cos(s), radius_ifc * sin(s)), 96)
        grid_ifc = build_composite_grid(L_ifc, L_ifc, N_ifc, N_ifc,
                                        [curve_ifc, curve_ifc],
                                        [EXTERIOR_SIDE, INTERIOR_SIDE];
                                        Rmax=0.25, ntheta_ratio=1.2, M_min=8)
        cache_ifc = build_problem_cache(grid_ifc)
        n_ann_ifc = length(grid_ifc.annular_grids)
        layout_ifc = PDEStateLayout(4, n_ann_ifc, [:u, :phi, :Vx, :Vy])
        state_ifc = PDEState(layout_ifc, grid_ifc)
        fill_breather_like_interface_state!(state_ifc, grid_ifc, cache_ifc; L=L_ifc)

        ws_ifc = RHSWorkspace(cache_ifc, 4)
        rk_ifc = RK4Cache(state_ifc)
        gp_ifc = SineGordonParams(cache_ifc; coefficient=1.0,
                                  speed=UnitSpeed(Float64), interface_pairs=[(1, 2)])
        rhs_ifc! = (ds, s, time) -> gordon_rhs!(ds, s, cache_ifc, ws_ifc, gp_ifc, time)

        diags = PDEDiagnostics(cache_ifc, 4)
        record_diagnostics!(diags, state_ifc, cache_ifc, 0.0)
        t = 0.0
        dt = 2e-4
        for _ in 1:3
            rk4_step!(state_ifc, rhs_ifc!, rk_ifc, t, dt)
            t += dt
        end
        record_diagnostics!(diags, state_ifc, cache_ifc, t)

        @test all(isfinite, fourier_field(state_ifc, 1))
        @test all(isfinite, fourier_field(state_ifc, 2))
        for k in 1:n_ann_ifc
            @test all(isfinite, annular_field(state_ifc, 1, k))
            @test all(isfinite, annular_field(state_ifc, 2, k))
        end

        # The interface is artificial and same-speed; mismatch should remain bounded
        # at this coarse regression resolution. The notebook performs the sharper sweep.
        @test diags.field_mismatches[1][end] < 5.0
        @test diags.field_mismatches[2][end] < 5.0
    end

    @testset "Klein-Gordon manufactured local source" begin
        state = PDEState(g_layout, base_grid)
        dstate = PDEState(g_layout, base_grid)
        ws = RHSWorkspace(base_cache, 4)
        mass = 1.7

        X_local = base_cart.x .* ones(base_cart.Ny)'
        Y_local = ones(base_cart.Nx) .* base_cart.y'
        uF = fourier_field(state, 1)
        @. uF = cos(X_local) * cos(Y_local) * base_cache.masks.active_cartesian
        for k in 1:base_n_ann
            ag = base_grid.annular_grids[k]
            uA = annular_field(state, 1, k)
            @. uA = cos(ag.metric.X) * cos(ag.metric.Y)
        end

        target_source(X, Y, t, u, c_sq) = @. mass^2 * u + 0.125
        gp = KleinGordonParams(base_cache; mass, source_func=target_source)
        gordon_rhs!(dstate, state, base_cache, ws, gp, 0.0)

        @test fourier_field(dstate, 2) ≈ 0.125 .* base_cache.masks.active_cartesian
        for k in 1:base_n_ann
            @test annular_field(dstate, 2, k) ≈ fill(0.125, size(annular_field(dstate, 2, k)))
        end
    end

    @testset "Sine-Gordon MMS with spatial speed and 4-field BC" begin
        state = PDEState(g_layout, base_grid)
        dstate = PDEState(g_layout, base_grid)
        ws = RHSWorkspace(base_cache, 4)
        A = 0.3
        t = 0.2
        fill_gordon_state!(state, base_grid, base_cache, t)

        X_local = base_cart.x .* ones(base_cart.Ny)'
        Y_local = ones(base_cart.Nx) .* base_cart.y'
        c_sq_fn(X, Y) = @. 1.0 + 0.5 * sin(X) * sin(Y)
        c_sq_F = c_sq_fn(X_local, Y_local)
        c_sq_A = [c_sq_fn(ag.metric.X, ag.metric.Y) for ag in base_grid.annular_grids]

        source(X, Y, time, u, c_sq) =
            @. A * (2 * c_sq - 1) * cos(X) * cos(Y) * sin(time) + sin(u)
        bc_func(x, y, time) = (
            (@. A * cos(x) * cos(y) * sin(time)),
            (@. A * cos(x) * cos(y) * cos(time)),
            (@. A * sin(x) * cos(y) * sin(time)),
            (@. A * cos(x) * sin(y) * sin(time)),
        )

        gp = SineGordonParams(base_cache; c_sq_fourier=c_sq_F, c_sq_annular=c_sq_A,
                              bc_type=DIRICHLET_BC, bc_func, source_func=source)
        gordon_rhs!(dstate, state, base_cache, ws, gp, t)

        err2 = 0.0
        n_pts = 0
        for jy in 1:base_cart.Ny, ix in 1:base_cart.Nx
            x, y = base_cart.x[ix], base_cart.y[jy]
            if sqrt(x^2 + y^2) < 0.45 && base_cache.masks.active_cartesian[ix, jy]
                expected = -A * cos(x) * cos(y) * sin(t)
                err2 += (fourier_field(dstate, 2)[ix, jy] - expected)^2
                n_pts += 1
            end
        end
        rms = sqrt(err2 / n_pts)
        @test isfinite(rms)
        @test rms < 5e-2
    end

    @testset "Sine-Gordon stage-consistent boundary data" begin
        A = 0.3
        X_base = base_cart.x .* ones(base_cart.Ny)'
        Y_base = ones(base_cart.Nx) .* base_cart.y'
        c_sq_fn(X, Y) = @. 1.0 + 0.5 * sin(X) * sin(Y)
        c_sq_F = c_sq_fn(X_base, Y_base)
        c_sq_A = [c_sq_fn(ag.metric.X, ag.metric.Y) for ag in base_grid.annular_grids]
        source(X, Y, time, u, c_sq) =
            @. A * (2 * c_sq - 1) * cos(X) * cos(Y) * sin(time) + sin(u)
        bc_func(x, y, time) = (
            (@. A * cos(x) * cos(y) * sin(time)),
            (@. A * cos(x) * cos(y) * cos(time)),
            (@. A * sin(x) * cos(y) * sin(time)),
            (@. A * cos(x) * sin(y) * sin(time)),
        )
        bc_dt_func(x, y, time) = (
            (@.  A * cos(x) * cos(y) * cos(time)),
            (@. -A * cos(x) * cos(y) * sin(time)),
            (@.  A * sin(x) * cos(y) * cos(time)),
            (@.  A * cos(x) * sin(y) * cos(time)),
        )
        make_gp(bc_dt) = SineGordonParams(base_cache; c_sq_fourier=c_sq_F, c_sq_annular=c_sq_A,
                                          bc_type=DIRICHLET_BC, bc_func, bc_dt_func=bc_dt,
                                          source_func=source)
        gp_exact = make_gp(bc_dt_func)

        # A weight-0 stage reproduces the legacy RHS (up to NUFFT thread-order roundoff)
        state = PDEState(g_layout, base_grid)
        fill_gordon_state!(state, base_grid, base_cache, 0.2)
        ws = RHSWorkspace(base_cache, 4)
        d_plain = PDEState(g_layout, base_grid)
        d_stage = PDEState(g_layout, base_grid)
        gordon_rhs!(d_plain, state, base_cache, ws, gp_exact, 0.2)
        gordon_rhs!(d_stage, state, base_cache, ws, gp_exact, StageBoundaryTime(0.2))
        @test all(isapprox.(d_plain.fields, d_stage.fields; rtol=1e-13, atol=1e-12))

        # Time integration with stage-consistent data: analytic bc_dt vs fallback
        T_end, dt = 0.1, 1e-3
        function run_stage(gp_run)
            st = PDEState(g_layout, base_grid)
            fill_gordon_state!(st, base_grid, base_cache, 0.0)
            rk = RK4Cache(st)
            w = RHSWorkspace(base_cache, 4)
            rhs! = (ds, s, t_arg) -> gordon_rhs!(ds, s, base_cache, w, gp_run, t_arg)
            t = 0.0
            for _ in 1:round(Int, T_end / dt)
                rk4_step!(st, rhs!, rk, t, dt; stage_bc=true)
                t += dt
            end
            return st, t
        end
        st_exact, tf = run_stage(gp_exact)
        st_fd, _ = run_stage(make_gp(nothing))

        ag = base_grid.annular_grids[1]
        phi_A = annular_field(st_exact, 2, 1)
        err_A = sqrt(sum(abs2, phi_A .- bc_func(ag.metric.X, ag.metric.Y, tf)[2]) / length(phi_A))
        act = base_cache.masks.active_cartesian
        err_F = sqrt(sum(abs2, (fourier_field(st_exact, 2) .- bc_func(X_base, Y_base, tf)[2]) .* act) /
                     count(act))
        @test err_F < 1e-2
        @test err_A < 1e-2
        @test maximum(maximum(abs.(a .- b)) for (a, b) in zip(st_exact.fields, st_fd.fields)) < 1e-10
    end

    # ---------------------------------------------------------------
    # Gordon + PML (shared wave kernel)
    # ---------------------------------------------------------------
    @testset "Zero reaction + PML agrees with wave + PML" begin
        curve_e = fourier_boundary_curve(s -> (cos(s), sin(s)), 64)
        grid_e  = build_composite_grid(8.0, 8.0, 64, 64, [curve_e], [EXTERIOR_SIDE]; Rmax=0.4)
        cache_e = build_problem_cache(grid_e)
        n_e     = length(grid_e.annular_grids)
        pml     = build_pml_params(cache_e; pml_fraction=0.2)

        g_state  = PDEState(PDEStateLayout(6, n_e, [:u, :phi, :Vx, :Vy, :qx, :qy]), grid_e)
        g_dstate = similar(g_state)
        w_state  = PDEState(PDEStateLayout(5, n_e, [:phi, :Vx, :Vy, :qx, :qy]), grid_e)
        w_dstate = similar(w_state)

        cart_e = grid_e.cartesian
        Xe = cart_e.x .* ones(cart_e.Ny)'; Ye = ones(cart_e.Nx) .* cart_e.y'
        f(i, x, y) = 0.3 * cos(x + 0.4i) * cos(0.7y - 0.2i)    # nonzero q fields too
        for i in 1:6
            fourier_field(g_state, i) .= f.(i, Xe, Ye)
            for k in 1:n_e
                m = grid_e.annular_grids[k].metric
                annular_field(g_state, i, k) .= f.(i, m.X, m.Y)
            end
        end
        for i in 1:5
            fourier_field(w_state, i) .= fourier_field(g_state, i + 1)
            for k in 1:n_e
                annular_field(w_state, i, k) .= annular_field(g_state, i + 1, k)
            end
        end

        gp = GordonParams(cache_e; nonlinearity=ZeroGordonNonlinearity(Float64))
        wp = WaveParams(cache_e)
        gordon_rhs!(g_dstate, g_state, cache_e, RHSWorkspace(cache_e, 5), gp, 0.1; pml=pml)
        wave_rhs!(w_dstate, w_state, cache_e, RHSWorkspace(cache_e, 5), wp, 0.1; pml=pml)

        for i in 1:5
            @test isapprox(fourier_field(g_dstate, i + 1), fourier_field(w_dstate, i); rtol=1e-12, atol=1e-12)
            for k in 1:n_e
                @test isapprox(annular_field(g_dstate, i + 1, k), annular_field(w_dstate, i, k); rtol=1e-12, atol=1e-12)
            end
        end
        @test fourier_field(g_dstate, 1) == cache_e.masks.active_cartesian .* fourier_field(g_state, 2)
        @test all(annular_field(g_dstate, 1, k) == annular_field(g_state, 2, k) for k in 1:n_e)
        @test any(!iszero, fourier_field(g_dstate, 5))      # q RHS is actually exercised

        # A 4-field Gordon state cannot carry the PML auxiliary fields
        st4 = PDEState(PDEStateLayout(4, n_e, [:u, :phi, :Vx, :Vy]), grid_e)
        @test_throws ArgumentError gordon_rhs!(similar(st4), st4, cache_e,
                                               RHSWorkspace(cache_e, 5), gp, 0.0; pml=pml)
        @test_throws ArgumentError gordon_rhs!(similar(g_state), g_state, cache_e,
                                               RHSWorkspace(cache_e, 4), gp, 0.0; pml=pml)
    end

    @testset "Klein-Gordon PML absorption (Fourier-only)" begin
        # Gaussian φ pulse, u = V = 0. Periodic: energy conserved. With PML: the
        # outgoing packet is absorbed (slower than for the wave equation: waves
        # near the mass gap have small group velocity, so m is kept moderate).
        Nx_p, L_p, mass = 64, 4π, 0.5
        grid_p  = build_composite_grid(CartesianSpec(Nx_p, Nx_p, L_p, L_p),
                                       AnnularGrid{Float64, LegendreGaussBasis{Float64}}[])
        cache_p = build_problem_cache(grid_p)
        cart_p  = grid_p.cartesian
        dt_p    = 0.25 * cart_p.dx
        Xp = cart_p.x .* ones(Nx_p)'; Yp = ones(Nx_p) .* cart_p.y'
        pml = build_pml_params(cache_p; pml_fraction=0.2)
        gp  = KleinGordonParams(cache_p; mass=mass)
        kg_energy(s) = sum((fourier_field(s, 2).^2 .+ fourier_field(s, 3).^2 .+
                            fourier_field(s, 4).^2 .+ mass^2 .* fourier_field(s, 1).^2) .*
                           cache_p.masks.H_cartesian) * cart_p.dx * cart_p.dy

        ratios = Float64[]
        for use_pml in (false, true)
            names = use_pml ? [:u, :phi, :Vx, :Vy, :qx, :qy] : [:u, :phi, :Vx, :Vy]
            st = PDEState(PDEStateLayout(length(names), 0, names), grid_p)
            fourier_field(st, 2) .= exp.(-(Xp.^2 .+ Yp.^2) ./ (2 * 0.5^2))
            ws_p = RHSWorkspace(cache_p, 5)
            rk   = RK4Cache(st)
            rhs! = use_pml ? ((d, s, t) -> gordon_rhs!(d, s, cache_p, ws_p, gp, t; pml=pml)) :
                             ((d, s, t) -> gordon_rhs!(d, s, cache_p, ws_p, gp, t))
            E0 = kg_energy(st); t = 0.0
            for _ in 1:round(Int, 10.0 / dt_p)
                rk4_step!(st, rhs!, rk, t, dt_p); t += dt_p
            end
            push!(ratios, kg_energy(st) / E0)
        end
        println("  Klein-Gordon (m=$mass) at t=10: no PML E/E0 = $(round(ratios[1], sigdigits=4)), " *
                "PML E/E0 = $(round(ratios[2], sigdigits=3))")
        @test isapprox(ratios[1], 1.0; atol=1e-2)   # periodic: conserved
        @test ratios[2] < 0.1                       # PML: > 90 % absorbed
    end

    @testset "Allocation-free Gordon RHS" begin
        rhs_allocs(ds, s, c, w, p) = (gordon_rhs!(ds, s, c, w, p, 0.0); @allocated gordon_rhs!(ds, s, c, w, p, 0.0))
        state, dstate = PDEState(g_layout, grid), PDEState(g_layout, grid)
        fill_gordon_state!(state, grid, cache, 0.2)
        ws = RHSWorkspace(cache, 4)
        for gp in (KleinGordonParams(cache; mass=1.3),
                   SineGordonParams(cache; bc_func=(x, y, t) -> (0.0, cos(x), sin(y), 0.0),
                                    source_func=(x, y, t, u, c2) -> 0.1 * c2 * u))
            @test rhs_allocs(dstate, state, cache, ws, gp) <= 512
        end
    end

end
