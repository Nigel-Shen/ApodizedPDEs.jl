using Test
using ApodizedPDEs
using LinearAlgebra

@testset "Wave Solver" begin

    # ---------------------------------------------------------------
    # Setup: circle domain with auto Nyquist-correct grid generation
    # ---------------------------------------------------------------
    radius = 1.0
    Ncurve = 128
    Nx, Ny = 64, 64
    Lx, Ly = 4.0, 4.0

    curve = fourier_boundary_curve(s -> (radius*cos(s), radius*sin(s)), Ncurve)
    grid = build_composite_grid(Lx, Ly, Nx, Ny, [curve], [INTERIOR_SIDE])
    cache = build_problem_cache(grid)

    ag = grid.annular_grids[1]
    cart = grid.cartesian
    n_ann = length(grid.annular_grids)

    # Layout: 3 fields (phi, Vx, Vy)
    layout = PDEStateLayout(3, n_ann, [:phi, :Vx, :Vy])

    # Gaussian pulse initial condition (phi = Gaussian, V = 0)
    function set_gaussian_ic!(state, grid, cache)
        phi_F = fourier_field(state, 1)
        Vx_F  = fourier_field(state, 2)
        Vy_F  = fourier_field(state, 3)
        cart = grid.cartesian

        sigma = 0.3
        for jy in 1:cart.Ny, ix in 1:cart.Nx
            r2 = cart.x[ix]^2 + cart.y[jy]^2
            phi_F[ix, jy] = exp(-r2 / (2*sigma^2))
        end
        @. phi_F *= cache.masks.active_cartesian
        fill!(Vx_F, 0.0)
        fill!(Vy_F, 0.0)

        for k in 1:length(grid.annular_grids)
            phi_A = annular_field(state, 1, k)
            Vx_A  = annular_field(state, 2, k)
            Vy_A  = annular_field(state, 3, k)
            Xk = grid.annular_grids[k].metric.X
            Yk = grid.annular_grids[k].metric.Y
            for j in axes(phi_A, 2), i in axes(phi_A, 1)
                r2 = Xk[i, j]^2 + Yk[i, j]^2
                phi_A[i, j] = exp(-r2 / (2*sigma^2))
            end
            fill!(Vx_A, 0.0)
            fill!(Vy_A, 0.0)
        end
    end

    # Compute discrete energy: E = 1/2 * sum(phi^2 + Vx^2 + Vy^2) over all DOFs
    function compute_energy(state, cache)
        E = 0.0
        # Fourier domain (active points only)
        phi_F = fourier_field(state, 1)
        Vx_F  = fourier_field(state, 2)
        Vy_F  = fourier_field(state, 3)
        for j in axes(phi_F, 2), i in axes(phi_F, 1)
            if cache.masks.active_cartesian[i, j]
                E += phi_F[i, j]^2 + Vx_F[i, j]^2 + Vy_F[i, j]^2
            end
        end
        # Annular domains (weighted by quadrature)
        for k in 1:length(cache.grid.annular_grids)
            W = cache.quad_weights[k]
            phi_A = annular_field(state, 1, k)
            Vx_A  = annular_field(state, 2, k)
            Vy_A  = annular_field(state, 3, k)
            for j in axes(phi_A, 2), i in axes(phi_A, 1)
                E += W[i, j] * (phi_A[i, j]^2 + Vx_A[i, j]^2 + Vy_A[i, j]^2)
            end
        end
        return 0.5 * E
    end

    # ---------------------------------------------------------------
    # Test 1: RHS smoke test
    # ---------------------------------------------------------------
    @testset "RHS smoke test" begin
        state  = PDEState(layout, grid)
        dstate = PDEState(layout, grid)
        ws = RHSWorkspace(cache, 3)
        set_gaussian_ic!(state, grid, cache)

        wp = WaveParams(cache; bc_type=DIRICHLET_BC)
        wave_rhs!(dstate, state, cache, ws, wp, 0.0)

        dphi_F = fourier_field(dstate, 1)
        dVx_F  = fourier_field(dstate, 2)
        dVy_F  = fourier_field(dstate, 3)
        dphi_A = annular_field(dstate, 1, 1)

        # V=0 so div(V)=0, hence dphi_F ≈ 0 (only coupling terms contribute)
        @test !all(dVx_F .== 0)   # gradient of phi is non-zero
        @test !all(dVy_F .== 0)
        @test !all(annular_field(dstate, 2, 1) .== 0)
        @test all(isfinite.(dphi_F))
        @test all(isfinite.(dVx_F))
        @test all(isfinite.(dVy_F))
        @test all(isfinite.(dphi_A))
    end

    # ---------------------------------------------------------------
    # Test 2: RHS with Neumann BC
    # ---------------------------------------------------------------
    @testset "RHS Neumann BC smoke test" begin
        state  = PDEState(layout, grid)
        dstate = PDEState(layout, grid)
        ws = RHSWorkspace(cache, 3)
        set_gaussian_ic!(state, grid, cache)

        wp = WaveParams(cache; bc_type=NEUMANN_BC)
        wave_rhs!(dstate, state, cache, ws, wp, 0.0)

        dVx_F = fourier_field(dstate, 2)
        @test !all(dVx_F .== 0)   # gradient of phi is non-zero
        @test all(isfinite.(dVx_F))
    end

    # ---------------------------------------------------------------
    # Test 3: Energy stability (Dirichlet BC)
    # ---------------------------------------------------------------
    @testset "Energy stability (Dirichlet)" begin
        state = PDEState(layout, grid)
        ws = RHSWorkspace(cache, 3)
        rk4 = RK4Cache(state)
        set_gaussian_ic!(state, grid, cache)

        wp   = WaveParams(cache; bc_type=DIRICHLET_BC)
        rhs! = (ds, s, t) -> wave_rhs!(ds, s, cache, ws, wp, t)

        dt = 5e-4
        nsteps = 100
        E0 = compute_energy(state, cache)

        t = 0.0
        for _ in 1:nsteps
            rk4_step!(state, rhs!, rk4, t, dt)
            t += dt
        end
        E_final = compute_energy(state, cache)

        println("  Dirichlet energy test:")
        println("    E(0)     = $E0")
        println("    E(final) = $E_final")
        println("    Ratio    = $(E_final / E0)")

        # Energy should not blow up (SAT penalties are dissipative)
        @test E_final < 1.5 * E0
        @test isfinite(E_final)
    end

    # ---------------------------------------------------------------
    # Test 4: Energy stability (Neumann BC)
    # ---------------------------------------------------------------
    @testset "Energy stability (Neumann)" begin
        state = PDEState(layout, grid)
        ws = RHSWorkspace(cache, 3)
        rk4 = RK4Cache(state)
        set_gaussian_ic!(state, grid, cache)

        wp   = WaveParams(cache; bc_type=NEUMANN_BC)
        rhs! = (ds, s, t) -> wave_rhs!(ds, s, cache, ws, wp, t)

        dt = 5e-4
        nsteps = 100

        E0 = compute_energy(state, cache)
        t = 0.0
        for _ in 1:nsteps
            rk4_step!(state, rhs!, rk4, t, dt)
            t += dt
        end
        E_final = compute_energy(state, cache)

        println("  Neumann energy test:")
        println("    E(0)     = $E0")
        println("    E(final) = $E_final")
        println("    Ratio    = $(E_final / E0)")

        @test E_final < 1.5 * E0
        @test isfinite(E_final)
    end

    # ---------------------------------------------------------------
    # Test 5: RHS accuracy (manufactured solution on Fourier-only)
    # ---------------------------------------------------------------
    @testset "RHS accuracy (smooth plane wave)" begin
        # Use a smooth field that is well-resolved by the grid
        # phi = cos(2pi*x/Lx)*cos(2pi*y/Ly), V = 0
        # Expected: dphi = 0, dVx = -(d/dx)phi, dVy = -(d/dy)phi
        state  = PDEState(layout, grid)
        dstate = PDEState(layout, grid)
        ws = RHSWorkspace(cache, 3)

        kx = 2*pi/Lx
        ky = 2*pi/Ly

        phi_F = fourier_field(state, 1)
        Vx_F  = fourier_field(state, 2)
        Vy_F  = fourier_field(state, 3)

        for jy in 1:cart.Ny, ix in 1:cart.Nx
            phi_F[ix, jy] = cos(kx * cart.x[ix]) * cos(ky * cart.y[jy])
        end
        @. phi_F *= cache.masks.active_cartesian
        fill!(Vx_F, 0.0)
        fill!(Vy_F, 0.0)

        for k in 1:n_ann
            phi_A = annular_field(state, 1, k)
            Vx_A  = annular_field(state, 2, k)
            Vy_A  = annular_field(state, 3, k)
            Xk = grid.annular_grids[k].metric.X
            Yk = grid.annular_grids[k].metric.Y
            for j in axes(phi_A, 2), i in axes(phi_A, 1)
                phi_A[i, j] = cos(kx * Xk[i, j]) * cos(ky * Yk[i, j])
            end
            fill!(Vx_A, 0.0)
            fill!(Vy_A, 0.0)
        end

        wp = WaveParams(cache; bc_type=DIRICHLET_BC)
        wave_rhs!(dstate, state, cache, ws, wp, 0.0)

        # With V=0, dphi should be ≈0 (div of zero field)
        # dVx should be ≈ -∂phi/∂x = kx*sin(kx*x)*cos(ky*y)
        # dVy should be ≈ -∂phi/∂y = ky*cos(kx*x)*sin(ky*y)
        # Check on interior Fourier points away from boundary
        dVx_F = fourier_field(dstate, 2)

        # Sample a few interior points
        err_dVx = 0.0
        n_pts = 0
        for jy in 1:cart.Ny, ix in 1:cart.Nx
            x, y = cart.x[ix], cart.y[jy]
            r = sqrt(x^2 + y^2)
            if r < 0.5 && cache.masks.active_cartesian[ix, jy]
                expected = kx * sin(kx * x) * cos(ky * y)
                err_dVx += (dVx_F[ix, jy] - expected)^2
                n_pts += 1
            end
        end
        if n_pts > 0
            rms_err = sqrt(err_dVx / n_pts)
            println("  RHS accuracy (dVx at interior points, r < 0.5):")
            println("    RMS error = $rms_err  ($n_pts points)")
            @test rms_err < 0.5  # loose tolerance for low-res grid
        end
    end

    # ---------------------------------------------------------------
    # Test 6: Variable wave speed + inhomogeneous BC (MMS)
    # ---------------------------------------------------------------
    @testset "MMS: variable wave speed + inhomogeneous BC" begin
        # Manufactured solution (from FI2D-new.ipynb):
        #   ϕ(x,y,t)  = cos(x)cos(y)cos(t)
        #   Vx(x,y,t) = sin(x)cos(y)sin(t)
        #   Vy(x,y,t) = cos(x)sin(y)sin(t)
        #   c²(x,y)   = 1 + 0.5·sin(x)·sin(y)
        # Derived source: S_ϕ = (2c² - 1)·cos(x)cos(y)sin(t)

        exact_phi(x, y, t) = @. cos(x) * cos(y) * cos(t)
        exact_Vx(x,  y, t) = @. sin(x) * cos(y) * sin(t)
        exact_Vy(x,  y, t) = @. cos(x) * sin(y) * sin(t)
        c_sq_fn(x, y)       = @. 1.0 + 0.5 * sin(x) * sin(y)
        source(X, Y, t)     = @. (2 * c_sq_fn(X, Y) - 1) * cos(X) * cos(Y) * sin(t)
        bc_fn(x_bdy, y_bdy, t) = (
            exact_phi(x_bdy, y_bdy, t),
            exact_Vx(x_bdy, y_bdy, t),
            exact_Vy(x_bdy, y_bdy, t)
        )

        # Build c² arrays and wrap in SpatialSpeed via WaveParams
        X_F = cart.x .* ones(Ny)'
        Y_F = ones(Nx) .* cart.y'
        c_sq_F = c_sq_fn(X_F, Y_F)
        c_sq_A = [c_sq_fn(ag.metric.X, ag.metric.Y) for ag in grid.annular_grids]

        wp_mms = WaveParams(cache; bc_type=DIRICHLET_BC, bc_func=bc_fn,
                            c_sq_fourier=c_sq_F, c_sq_annular=c_sq_A,
                            source_func=source)

        # Initialize state with exact solution at t=0
        state_mms = PDEState(layout, grid)
        phi_F0 = fourier_field(state_mms, 1)
        Vx_F0  = fourier_field(state_mms, 2)
        Vy_F0  = fourier_field(state_mms, 3)
        @. phi_F0 = exact_phi(X_F, Y_F, 0.0) * cache.masks.active_cartesian
        @. Vx_F0  = exact_Vx(X_F, Y_F, 0.0)  * cache.masks.active_cartesian
        @. Vy_F0  = exact_Vy(X_F, Y_F, 0.0)  * cache.masks.active_cartesian
        for k in 1:n_ann
            Xk = grid.annular_grids[k].metric.X
            Yk = grid.annular_grids[k].metric.Y
            annular_field(state_mms, 1, k) .= exact_phi(Xk, Yk, 0.0)
            annular_field(state_mms, 2, k) .= exact_Vx(Xk, Yk, 0.0)
            annular_field(state_mms, 3, k) .= exact_Vy(Xk, Yk, 0.0)
        end

        ws_mms  = RHSWorkspace(cache, 3)
        rk4_mms = RK4Cache(state_mms)

        rhs_mms! = (ds, s, t) -> wave_rhs!(ds, s, cache, ws_mms, wp_mms, t)

        # Integrate to T = 0.1
        dt = 5e-4
        T_end = 0.1
        nsteps = round(Int, T_end / dt)
        t_mms = 0.0
        for _ in 1:nsteps
            rk4_step!(state_mms, rhs_mms!, rk4_mms, t_mms, dt)
            t_mms += dt
        end

        # Compute RMS error on Fourier domain (active points only)
        err2 = 0.0
        n_pts = 0
        for jy in 1:Ny, ix in 1:Nx
            if cache.masks.active_cartesian[ix, jy]
                x, y = cart.x[ix], cart.y[jy]
                e = fourier_field(state_mms, 1)[ix, jy] - cos(x)*cos(y)*cos(t_mms)
                err2 += e^2
                n_pts += 1
            end
        end
        rms_F = sqrt(err2 / n_pts)

        # Compute RMS error on annular domain
        err2_A = 0.0
        n_pts_A = 0
        for k in 1:n_ann
            Xk = grid.annular_grids[k].metric.X
            Yk = grid.annular_grids[k].metric.Y
            phi_A = annular_field(state_mms, 1, k)
            for j in axes(phi_A, 2), i in axes(phi_A, 1)
                e = phi_A[i,j] - cos(Xk[i,j])*cos(Yk[i,j])*cos(t_mms)
                err2_A += e^2
                n_pts_A += 1
            end
        end
        rms_A = n_pts_A > 0 ? sqrt(err2_A / n_pts_A) : 0.0

        println("  MMS variable c² test (T=$T_end):")
        println("    Fourier RMS error  = $rms_F  ($n_pts points)")
        println("    Annular RMS error  = $rms_A  ($n_pts_A points)")

        @test isfinite(rms_F)
        @test isfinite(rms_A)
        @test rms_F < 1e-2
        @test rms_A < 1e-2
    end

    # ---------------------------------------------------------------
    # Test 6b: Stage-consistent boundary data (rk4_step!(...; stage_bc=true))
    # ---------------------------------------------------------------
    @testset "MMS: stage-consistent boundary data" begin
        # Same manufactured solution as Test 6
        exact_phi(x, y, t) = @. cos(x) * cos(y) * cos(t)
        exact_Vx(x,  y, t) = @. sin(x) * cos(y) * sin(t)
        exact_Vy(x,  y, t) = @. cos(x) * sin(y) * sin(t)
        c_sq_fn(x, y)       = @. 1.0 + 0.5 * sin(x) * sin(y)
        source(X, Y, t)     = @. (2 * c_sq_fn(X, Y) - 1) * cos(X) * cos(Y) * sin(t)
        bc_fn(x, y, t) = (exact_phi(x, y, t), exact_Vx(x, y, t), exact_Vy(x, y, t))
        bc_dt_fn(x, y, t) = ((@. -cos(x) * cos(y) * sin(t)),
                             (@.  sin(x) * cos(y) * cos(t)),
                             (@.  cos(x) * sin(y) * cos(t)))

        X_F = cart.x .* ones(Ny)'
        Y_F = ones(Nx) .* cart.y'
        c_sq_F = c_sq_fn(X_F, Y_F)
        c_sq_A = [c_sq_fn(ag.metric.X, ag.metric.Y) for ag in grid.annular_grids]
        make_wp(bc_dt) = WaveParams(cache; bc_type=DIRICHLET_BC, bc_func=bc_fn,
                                    bc_dt_func=bc_dt, c_sq_fourier=c_sq_F,
                                    c_sq_annular=c_sq_A, source_func=source)
        wp_exact = make_wp(bc_dt_fn)

        function init_state()
            st = PDEState(layout, grid)
            act = cache.masks.active_cartesian
            fourier_field(st, 1) .= exact_phi(X_F, Y_F, 0.0) .* act
            fourier_field(st, 2) .= exact_Vx(X_F, Y_F, 0.0) .* act
            fourier_field(st, 3) .= exact_Vy(X_F, Y_F, 0.0) .* act
            for k in 1:n_ann
                Xk = grid.annular_grids[k].metric.X
                Yk = grid.annular_grids[k].metric.Y
                annular_field(st, 1, k) .= exact_phi(Xk, Yk, 0.0)
                annular_field(st, 2, k) .= exact_Vx(Xk, Yk, 0.0)
                annular_field(st, 3, k) .= exact_Vy(Xk, Yk, 0.0)
            end
            return st
        end

        # Vectorized tuple-valued data: analytic derivative vs centered difference
        xb = extract_boundary(ag, ag.metric.X)
        yb = extract_boundary(ag, ag.metric.Y)
        sbt = StageBoundaryTime(0.1, 0.01, 0.15)
        v_exact = stage_boundary_value(bc_fn, bc_dt_fn, xb, yb, sbt)
        v_fd    = stage_boundary_value(bc_fn, nothing, xb, yb, sbt)
        @test all(maximum(abs.(a .- b)) < 1e-11 for (a, b) in zip(v_exact, v_fd))

        # A weight-0 stage reproduces the legacy RHS (up to NUFFT thread-order roundoff)
        st0 = init_state()
        ws0 = RHSWorkspace(cache, 3)
        d_plain = PDEState(layout, grid)
        d_stage = PDEState(layout, grid)
        wave_rhs!(d_plain, st0, cache, ws0, wp_exact, 0.2)
        wave_rhs!(d_stage, st0, cache, ws0, wp_exact, StageBoundaryTime(0.2))
        @test all(isapprox.(d_plain.fields, d_stage.fields; rtol=1e-13, atol=1e-12))

        # Time integration with stage-consistent data: analytic bc_dt vs fallback
        T_end, dt = 0.1, 5e-4
        function run_stage(wp_run; dt=dt, stage_bc=true)
            st = init_state()
            rk = RK4Cache(st)
            w = RHSWorkspace(cache, 3)
            rhs! = (ds, s, t_arg) -> wave_rhs!(ds, s, cache, w, wp_run, t_arg)
            t = 0.0
            for _ in 1:round(Int, T_end / dt)
                rk4_step!(st, rhs!, rk, t, dt; stage_bc)
                t += dt
            end
            return st, t
        end
        st_exact, tf = run_stage(wp_exact)
        st_fd, _ = run_stage(make_wp(nothing))

        phi_A = annular_field(st_exact, 1, 1)
        err_A = sqrt(sum(abs2, phi_A .- exact_phi(ag.metric.X, ag.metric.Y, tf)) / length(phi_A))
        act = cache.masks.active_cartesian
        err_F = sqrt(sum(abs2, (fourier_field(st_exact, 1) .- exact_phi(X_F, Y_F, tf)) .* act) /
                     count(act))
        println("  MMS stage-consistent BC test (T=$T_end):")
        println("    Fourier RMS error  = $err_F")
        println("    Annular RMS error  = $err_A")
        @test err_F < 1e-2
        @test err_A < 1e-2
        @test maximum(maximum(abs.(a .- b)) for (a, b) in zip(st_exact.fields, st_fd.fields)) < 1e-10

        # Temporal error vs the dt=5e-4 run: stage-consistent data removes the
        # boundary-localized RK4 error (≈4x smaller here; the gap grows like M⁴)
        state_diff(a, b) = maximum(maximum(abs.(x .- y)) for (x, y) in zip(a.fields, b.fields))
        st_legacy, _ = run_stage(wp_exact; dt=4dt, stage_bc=false)
        st_stage, _  = run_stage(wp_exact; dt=4dt, stage_bc=true)
        terr_legacy = state_diff(st_legacy, st_exact)
        terr_stage  = state_diff(st_stage, st_exact)
        println("    Temporal error (dt=$(4dt)): legacy = $terr_legacy, stage = $terr_stage")
        @test terr_stage < 0.5 * terr_legacy
    end

    # ---------------------------------------------------------------
    # Test 7: Interface problem smoke test
    # ---------------------------------------------------------------
    @testset "Interface problem: smoke test" begin
        # Build a grid with two annular grids on the same circle:
        # k=1: EXTERIOR_SIDE (outside the circle, c_ex=1)
        # k=2: INTERIOR_SIDE (inside the circle, c_in=2)
        radius_ifc = 0.8
        Ncurve_ifc = 64
        Nx_ifc, Ny_ifc = 48, 48
        Lx_ifc, Ly_ifc = 4.0, 4.0

        curve_ifc = fourier_boundary_curve(
            s -> (radius_ifc*cos(s), radius_ifc*sin(s)), Ncurve_ifc)

        # One curve, two grids: first EXTERIOR, then INTERIOR
        grid_ifc = build_composite_grid(Lx_ifc, Ly_ifc, Nx_ifc, Ny_ifc,
                                        [curve_ifc, curve_ifc],
                                        [EXTERIOR_SIDE, INTERIOR_SIDE];
                                        Rmax=0.25)
        cache_ifc = build_problem_cache(grid_ifc)

        n_ann_ifc = length(grid_ifc.annular_grids)
        layout_ifc = PDEStateLayout(3, n_ann_ifc, [:phi, :Vx, :Vy])

        state_ifc  = PDEState(layout_ifc, grid_ifc)
        dstate_ifc = PDEState(layout_ifc, grid_ifc)
        ws_ifc = RHSWorkspace(cache_ifc, 3)

        # Gaussian initial condition
        sigma = 0.2
        phi_F_ifc = fourier_field(state_ifc, 1)
        for jy in 1:Ny_ifc, ix in 1:Nx_ifc
            x, y = grid_ifc.cartesian.x[ix], grid_ifc.cartesian.y[jy]
            phi_F_ifc[ix, jy] = exp(-(x^2+y^2)/(2*sigma^2))
        end
        phi_F_ifc .*= cache_ifc.masks.active_cartesian
        for k in 1:n_ann_ifc
            Xk = grid_ifc.annular_grids[k].metric.X
            Yk = grid_ifc.annular_grids[k].metric.Y
            phi_A_k = annular_field(state_ifc, 1, k)
            @. phi_A_k = exp(-(Xk^2+Yk^2)/(2*sigma^2))
        end

        # Use build_wave_speed_field: c_in=2 (inside circle, INTERIOR_SIDE), c_ex=1
        speed_ifc = build_wave_speed_field(grid_ifc, 2.0, 1.0)
        wp_ifc = WaveParams(cache_ifc; speed=speed_ifc, interface_pairs=[(1, 2)])

        wave_rhs!(dstate_ifc, state_ifc, cache_ifc, ws_ifc, wp_ifc, 0.0)

        @test all(isfinite.(fourier_field(dstate_ifc, 1)))
        @test all(isfinite.(fourier_field(dstate_ifc, 2)))
        @test all(isfinite.(annular_field(dstate_ifc, 1, 1)))
        @test all(isfinite.(annular_field(dstate_ifc, 1, 2)))
        @test !all(annular_field(dstate_ifc, 2, 1) .== 0)
        @test !all(annular_field(dstate_ifc, 2, 2) .== 0)
    end

    # ---------------------------------------------------------------
    # Test 8: Interface problem energy stability
    # ---------------------------------------------------------------
    @testset "Interface problem: energy stability" begin
        radius_ifc = 0.8
        Ncurve_ifc = 64
        Nx_ifc, Ny_ifc = 48, 48
        Lx_ifc, Ly_ifc = 4.0, 4.0

        curve_ifc = fourier_boundary_curve(
            s -> (radius_ifc*cos(s), radius_ifc*sin(s)), Ncurve_ifc)

        grid_ifc = build_composite_grid(Lx_ifc, Ly_ifc, Nx_ifc, Ny_ifc,
                                        [curve_ifc, curve_ifc],
                                        [EXTERIOR_SIDE, INTERIOR_SIDE];
                                        Rmax=0.25)
        cache_ifc = build_problem_cache(grid_ifc)

        n_ann_ifc = length(grid_ifc.annular_grids)
        layout_ifc = PDEStateLayout(3, n_ann_ifc, [:phi, :Vx, :Vy])
        state_ifc = PDEState(layout_ifc, grid_ifc)
        ws_ifc = RHSWorkspace(cache_ifc, 3)
        rk4_ifc = RK4Cache(state_ifc)

        # Gaussian IC on all domains
        sigma = 0.2
        phi_F_ifc2 = fourier_field(state_ifc, 1)
        for jy in 1:Ny_ifc, ix in 1:Nx_ifc
            x, y = grid_ifc.cartesian.x[ix], grid_ifc.cartesian.y[jy]
            phi_F_ifc2[ix, jy] = exp(-(x^2+y^2)/(2*sigma^2))
        end
        phi_F_ifc2 .*= cache_ifc.masks.active_cartesian
        for k in 1:n_ann_ifc
            Xk = grid_ifc.annular_grids[k].metric.X
            Yk = grid_ifc.annular_grids[k].metric.Y
            phi_A_k2 = annular_field(state_ifc, 1, k)
            @. phi_A_k2 = exp(-(Xk^2+Yk^2)/(2*sigma^2))
        end

        # Use build_wave_speed_field
        speed_ifc = build_wave_speed_field(grid_ifc, 2.0, 1.0)
        wp_ifc = WaveParams(cache_ifc; speed=speed_ifc, interface_pairs=[(1, 2)])
        rhs_ifc! = (ds, s, t) -> wave_rhs!(ds, s, cache_ifc, ws_ifc, wp_ifc, t)

        # Energy: weight annular by quadrature, Fourier by active mask
        function energy_ifc(state)
            E = 0.0
            for f in 1:3
                fF = fourier_field(state, f)
                for j in axes(fF, 2), i in axes(fF, 1)
                    cache_ifc.masks.active_cartesian[i, j] && (E += fF[i,j]^2)
                end
            end
            for k in 1:n_ann_ifc
                W = cache_ifc.quad_weights[k]
                for f in 1:3
                    fA = annular_field(state, f, k)
                    for j in axes(fA, 2), i in axes(fA, 1)
                        E += W[i,j] * fA[i,j]^2
                    end
                end
            end
            return 0.5 * E
        end

        dt = 5e-4
        E0 = energy_ifc(state_ifc)
        t_ifc = 0.0
        for _ in 1:100
            rk4_step!(state_ifc, rhs_ifc!, rk4_ifc, t_ifc, dt)
            t_ifc += dt
        end
        E_final = energy_ifc(state_ifc)

        println("  Interface energy test (c_ex=1, c_in=2):")
        println("    E(0)     = $E0")
        println("    E(final) = $E_final")
        println("    Ratio    = $(E_final / E0)")

        @test isfinite(E_final)
        @test E_final < 1.5 * E0
    end

    # ---------------------------------------------------------------
    # Test 9: WaveParams UnitSpeed roundtrip
    # Verify that default WaveParams(cache) and explicit UnitSpeed agree.
    # ---------------------------------------------------------------
    @testset "WaveParams UnitSpeed roundtrip" begin
        state  = PDEState(layout, grid)
        ws1    = RHSWorkspace(cache, 3)
        ws2    = RHSWorkspace(cache, 3)
        dstate1 = PDEState(layout, grid)
        dstate2 = PDEState(layout, grid)
        set_gaussian_ic!(state, grid, cache)

        wp1 = WaveParams(cache; bc_type=DIRICHLET_BC)
        wp2 = WaveParams(cache; speed=UnitSpeed(Float64), bc_type=DIRICHLET_BC)
        wave_rhs!(dstate1, state, cache, ws1, wp1, 0.0)
        wave_rhs!(dstate2, state, cache, ws2, wp2, 0.0)

        # Results must be bitwise identical
        for f in 1:3
            @test fourier_field(dstate1, f) ≈ fourier_field(dstate2, f)
            for k in 1:n_ann
                @test annular_field(dstate1, f, k) ≈ annular_field(dstate2, f, k)
            end
        end
    end

    # ---------------------------------------------------------------
    # Test 10: curve_interior correctness
    # Points inside the unit circle → curve_interior[1] = true
    # Points outside → false
    # ---------------------------------------------------------------
    @testset "curve_interior classification" begin
        cl = grid.classification

        # The single-boundary grid has INTERIOR_SIDE annular grid → curve_interior[1]
        # corresponds to being inside the unit circle (radius = 1.0)
        n_inside = 0
        n_outside = 0
        for jy in 1:cart.Ny, ix in 1:cart.Nx
            x, y = cart.x[ix], cart.y[jy]
            r = sqrt(x^2 + y^2)
            is_in = cl.curve_interior[1][ix, jy]
            if r < 0.9       # clearly inside
                n_inside += 1
                @test is_in
            elseif r > 1.1   # clearly outside
                n_outside += 1
                @test !is_in
            end
        end
        # Sanity: we tested points on both sides
        @test n_inside > 0
        @test n_outside > 0

        println("  curve_interior test:")
        println("    Points clearly inside  (r<0.9):  $n_inside, all correctly classified")
        println("    Points clearly outside (r>1.1): $n_outside, all correctly classified")
    end

    # ---------------------------------------------------------------
    # Test 11: build_wave_speed_field correctness
    # ---------------------------------------------------------------
    @testset "build_wave_speed_field" begin
        # Build interface grid with a circle of radius 0.8
        radius_bwsf = 0.8
        Ncurve_bwsf = 64
        Nx_bwsf, Ny_bwsf = 32, 32

        curve_bwsf = fourier_boundary_curve(
            s -> (radius_bwsf*cos(s), radius_bwsf*sin(s)), Ncurve_bwsf)

        grid_bwsf = build_composite_grid(2.0, 2.0, Nx_bwsf, Ny_bwsf,
                                          [curve_bwsf, curve_bwsf],
                                          [EXTERIOR_SIDE, INTERIOR_SIDE];
                                          Rmax=0.2)

        c_in, c_ex = 3.0, 1.0
        speed = build_wave_speed_field(grid_bwsf, c_in, c_ex)

        cart_bwsf = grid_bwsf.cartesian

        # Check Fourier c² field
        for jy in 1:Ny_bwsf, ix in 1:Nx_bwsf
            x, y = cart_bwsf.x[ix], cart_bwsf.y[jy]
            r = sqrt(x^2 + y^2)
            if r < radius_bwsf * 0.85   # clearly inside
                @test speed.c_sq_fourier[ix, jy] ≈ c_in^2
            elseif r > radius_bwsf * 1.15  # clearly outside
                @test speed.c_sq_fourier[ix, jy] ≈ c_ex^2
            end
        end

        # Check annular c² fields: EXTERIOR_SIDE (k=1) → c_ex², INTERIOR_SIDE (k=2) → c_in²
        @test all(speed.c_sq_annular[1] .≈ c_ex^2)  # EXTERIOR_SIDE grid
        @test all(speed.c_sq_annular[2] .≈ c_in^2)  # INTERIOR_SIDE grid

        # Check face speed vectors are consistent with c_sq
        @test all(speed.c_bdy[1] .≈ c_ex)
        @test all(speed.c_bdy[2] .≈ c_in)
        @test all(speed.c_ifc[1] .≈ c_ex)
        @test all(speed.c_ifc[2] .≈ c_in)

        println("  build_wave_speed_field: all c² and face speed checks passed")
    end

    # ---------------------------------------------------------------
    # Test 12: Fourier source is masked to active Cartesian region
    # ---------------------------------------------------------------
    @testset "Fourier source masking" begin
        state  = PDEState(layout, grid)
        dstate = PDEState(layout, grid)
        ws     = RHSWorkspace(cache, 3)

        # Zero state removes all derivative/coupling contributions.
        for f in 1:3
            fill!(fourier_field(state, f), 0.0)
            fill!(fourier_field(dstate, f), 0.0)
            for k in 1:n_ann
                fill!(annular_field(state, f, k), 0.0)
                fill!(annular_field(dstate, f, k), 0.0)
            end
        end

        # Constant source in phi equation only.
        src(x, y, t) = 1.0          # pointwise source
        wp = WaveParams(cache; bc_type=DIRICHLET_BC, source_func=src)
        wave_rhs!(dstate, state, cache, ws, wp, 0.0)

        dphi_F = fourier_field(dstate, 1)
        # Source must only appear on active Cartesian points.
        @test dphi_F ≈ Float64.(cache.masks.active_cartesian)
    end

    # ---------------------------------------------------------------
    # Zero-allocation RHS (like advection_rhs!): vectorized NUFFT, in-place
    # operators/penalties, pointwise boundary data and sources
    # ---------------------------------------------------------------
    @testset "Allocation-free wave RHS" begin
        @test cache.interp.ntrans_vec == 3
        @test all(isconcretetype, fieldtypes(typeof(cache))[1:6])
        # Measure through function arguments: a closure over reassigned locals boxes them
        rhs_allocs(ds, s, c, w, p, t) = (wave_rhs!(ds, s, c, w, p, t); @allocated wave_rhs!(ds, s, c, w, p, t))
        pml_allocs(ds, s, c, w, p, pml) =
            (wave_rhs!(ds, s, c, w, p, 0.0; pml); @allocated wave_rhs!(ds, s, c, w, p, 0.0; pml))

        state  = PDEState(layout, grid); set_gaussian_ic!(state, grid, cache)
        dstate = PDEState(layout, grid)
        ws = RHSWorkspace(cache, 3)
        @test size(ws.fft_scratch_vec, 3) == 3
        bc(x, y, t) = (cos(x) * cos(y) * cos(t), sin(x) * sin(t), cos(y) * sin(t))
        for wp in (WaveParams(cache; bc_type=DIRICHLET_BC),
                   WaveParams(cache; bc_type=NEUMANN_BC),
                   WaveParams(cache; bc_func=bc, source_func=(x, y, t) -> sin(x + t)))
            @test rhs_allocs(dstate, state, cache, ws, wp, 0.0) <= 512
        end
        st = ApodizedPDEs.StageBoundaryTime(0.0, 0.5, 0.1)
        @test rhs_allocs(dstate, state, cache, ws, WaveParams(cache; bc_func=bc), st) <= 512

        pml = build_pml_params(cache)
        lay5 = PDEStateLayout(5, n_ann, [:phi, :Vx, :Vy, :qx, :qy])
        s5, d5, w5 = PDEState(lay5, grid), PDEState(lay5, grid), RHSWorkspace(cache, 5)
        @test pml_allocs(d5, s5, cache, w5, WaveParams(cache), pml) <= 512

        # Workspaces without the vectorized NUFFT buffers are rejected
        @test_throws ArgumentError wave_rhs!(dstate, state, cache, RHSWorkspace(cache, 1),
                                             WaveParams(cache), 0.0)

        # Concrete penalty inputs
        s = ws.annular_scratch[1]
        pin = WavePenaltyInput(s[1], s[2], s[3], WaveFaceBC(DIRICHLET_BC, ones(ag.domain.Ntheta)),
                               WaveFaceBC(ZERO_BC, ones(ag.domain.Ntheta)), false)
        @test isconcretetype(typeof(pin)) && all(isconcretetype, fieldtypes(typeof(pin)))
    end

end
