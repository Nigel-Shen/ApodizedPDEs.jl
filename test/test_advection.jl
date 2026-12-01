using Test
using ApodizedPDEs

@testset "Advection Solver" begin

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

    # Layout: 1 scalar field
    layout = PDEStateLayout(1, n_ann, [:u])

    # Advection velocity and exact solution
    vel = (1.0, 1.0)
    u_exact(x, y, t) = sinpi(2*(x - vel[1]*t)/Lx) * sinpi(2*(y - vel[2]*t)/Ly)

    # Helper: set initial condition on all domains
    function set_ic!(state, t0)
        u_F = fourier_field(state, 1)
        for jy in 1:cart.Nx, ix in 1:cart.Ny
            u_F[ix, jy] = u_exact(cart.x[ix], cart.y[jy], t0)
        end
        @. u_F *= cache.masks.active_cartesian

        for k in 1:n_ann
            u_A = annular_field(state, 1, k)
            Xk = grid.annular_grids[k].metric.X
            Yk = grid.annular_grids[k].metric.Y
            for j in axes(u_A, 2), i in axes(u_A, 1)
                u_A[i, j] = u_exact(Xk[i, j], Yk[i, j], t0)
            end
        end
    end

    # ---------------------------------------------------------------
    # Test: RHS runs without error
    # ---------------------------------------------------------------
    @testset "RHS smoke test" begin
        state  = PDEState(layout, grid)
        dstate = PDEState(layout, grid)
        ws = RHSWorkspace(cache, 1)
        set_ic!(state, 0.0)

        ap = AdvectionParams(Float64; velocity=vel, bc=u_exact)
        advection_rhs!(dstate, state, cache, ws, ap, 0.0)
        du_F = fourier_field(dstate, 1)
        du_A = annular_field(dstate, 1, 1)

        @test !all(du_F .== 0)
        @test !all(du_A .== 0)
        @test all(isfinite.(du_F))
        @test all(isfinite.(du_A))
    end

    # ---------------------------------------------------------------
    # Test: time integration convergence
    # ---------------------------------------------------------------
    @testset "RK4 convergence" begin
        t_final = 0.1
        dt = 1e-3
        nsteps = round(Int, t_final / dt)

        state = PDEState(layout, grid)
        ws = RHSWorkspace(cache, 1)
        rk4 = RK4Cache(state)
        set_ic!(state, 0.0)

        # Track the composite scalar energy and the Fourier-annular overlap
        # mismatch for the manufactured translating sine solution.
        diags = PDEDiagnostics(cache, 1)
        record_diagnostics!(diags, state, cache, 0.0)

        # Time-step
        t = 0.0
        ap = AdvectionParams(Float64; velocity=vel, bc=u_exact)
        rhs! = (ds, s, t_arg) -> advection_rhs!(ds, s, cache, ws, ap, t_arg)
        for _ in 1:nsteps
            rk4_step!(state, rhs!, rk4, t, dt)
            t += dt
        end
        record_diagnostics!(diags, state, cache, t)

        # Compare with exact solution on Fourier grid
        u_F_final = fourier_field(state, 1)
        err_F = 0.0
        n_active = 0
        for jy in 1:cart.Ny, ix in 1:cart.Nx
            if cache.masks.active_cartesian[ix, jy]
                err_F += (u_F_final[ix, jy] - u_exact(cart.x[ix], cart.y[jy], t))^2
                n_active += 1
            end
        end
        err_F = sqrt(err_F / max(n_active, 1))

        # Compare on annular grid
        Xk = ag.metric.X; Yk = ag.metric.Y
        u_A_final = annular_field(state, 1, 1)
        err_A = 0.0
        for j in axes(u_A_final, 2), i in axes(u_A_final, 1)
            err_A += (u_A_final[i, j] - u_exact(Xk[i, j], Yk[i, j], t))^2
        end
        err_A = sqrt(err_A / length(u_A_final))

        Nθ = ag.domain.Ntheta
        M_auto = ag.domain.basis.M
        E0 = diags.field_energies[1][1]
        Ef = diags.field_energies[1][end]
        energy_drift = abs(Ef / E0 - 1)
        overlap_mismatch = diags.field_mismatches[1][end]
        println("  Advection test (Nx=$Nx, Nθ=$Nθ, M=$M_auto, dt=$dt, t=$t):")
        println("    Fourier L2 error: $err_F")
        println("    Annular L2 error: $err_A")
        println("    Relative scalar energy drift: $energy_drift")
        println("    Overlap mismatch L2 norm: $overlap_mismatch")

        @test err_F < 0.1
        @test err_A < 0.1
        @test isfinite(energy_drift)
        @test isfinite(overlap_mismatch)
        @test energy_drift < 0.1
        @test overlap_mismatch < 1e-2
    end

    # ---------------------------------------------------------------
    # Test: stage-consistent boundary data (rk4_step!(...; stage_bc=true))
    # ---------------------------------------------------------------
    @testset "Stage-consistent boundary data" begin
        # ∂u/∂t of the manufactured solution (= -a·∇u)
        u_exact_t(x, y, t) =
            -(2π * vel[1] / Lx) * cospi(2*(x - vel[1]*t)/Lx) * sinpi(2*(y - vel[2]*t)/Ly) -
             (2π * vel[2] / Ly) * sinpi(2*(x - vel[1]*t)/Lx) * cospi(2*(y - vel[2]*t)/Ly)

        # By default rk4_step! hands each stage its StageBoundaryTime
        t0, h = 0.3, 0.01
        seen = StageBoundaryTime{Float64}[]
        rec! = (ds, s, τ) -> (push!(seen, τ); foreach(f -> fill!(f, 0), ds.fields); ds)
        st = PDEState(layout, grid)
        rk4_step!(st, rec!, RK4Cache(st), t0, h)
        @test stage_time.(seen) == [t0, t0 + h/2, t0 + h/2, t0 + h]
        @test all(x -> x.t_base == t0, seen)
        @test [x.weight for x in seen] ≈ [0, h/2, h/2, h]
        @test [x.t_rate for x in seen] ≈ [t0, t0, t0 + h/2, t0 + h/2]
        @test stage_time(0.25) == 0.25

        # stage_bc=false passes the plain stage times (kept for comparison)
        seen_t = Float64[]
        rec_t! = (ds, s, t) -> (push!(seen_t, t); foreach(f -> fill!(f, 0), ds.fields); ds)
        rk4_step!(st, rec_t!, RK4Cache(st), t0, h; stage_bc=false)
        @test seen_t == stage_time.(seen)

        # Data linear in time is reproduced exactly at the stage times
        g_lin(x, y, t) = 1.5 + 2.0x - 0.7y + 3.0t
        g_lin_t(x, y, t) = 3.0
        for sbt in seen
            ts = stage_time(sbt)
            @test stage_boundary_value(g_lin, g_lin_t, 0.2, -0.4, sbt) ≈ g_lin(0.2, -0.4, ts) atol=1e-14
            @test stage_boundary_value(g_lin, nothing, 0.2, -0.4, sbt) ≈ g_lin(0.2, -0.4, ts) atol=1e-10
        end
        # Centered-difference fallback for ∂g/∂t
        sbt = StageBoundaryTime(0.1, 1.0, 0.25)
        @test stage_boundary_value(u_exact, nothing, 0.3, 0.2, sbt) ≈
              stage_boundary_value(u_exact, u_exact_t, 0.3, 0.2, sbt) atol=1e-9

        # A weight-0 stage reproduces the legacy RHS (up to NUFFT thread-order roundoff)
        state  = PDEState(layout, grid)
        ws = RHSWorkspace(cache, 1)
        set_ic!(state, 0.0)
        ap = AdvectionParams(Float64; velocity=vel, bc=u_exact, bc_dt=u_exact_t)
        d_plain = PDEState(layout, grid)
        d_stage = PDEState(layout, grid)
        advection_rhs!(d_plain, state, cache, ws, ap, 0.2)
        advection_rhs!(d_stage, state, cache, ws, ap, StageBoundaryTime(0.2))
        @test all(isapprox.(d_plain.fields, d_stage.fields; rtol=1e-13, atol=1e-12))

        # Time integration with stage-consistent data: analytic bc_dt vs fallback
        t_final, dt = 0.1, 1e-3
        function run_stage(ap_run)
            st = PDEState(layout, grid)
            set_ic!(st, 0.0)
            rk = RK4Cache(st)
            w = RHSWorkspace(cache, 1)
            rhs! = (ds, s, t_arg) -> advection_rhs!(ds, s, cache, w, ap_run, t_arg)
            t = 0.0
            for _ in 1:round(Int, t_final / dt)
                rk4_step!(st, rhs!, rk, t, dt; stage_bc=true)
                t += dt
            end
            return st, t
        end
        st_exact, tf = run_stage(ap)
        st_fd, _ = run_stage(AdvectionParams(Float64; velocity=vel, bc=u_exact))

        u_A = annular_field(st_exact, 1, 1)
        Xk = ag.metric.X; Yk = ag.metric.Y
        err_A = sqrt(sum((u_A[i, j] - u_exact(Xk[i, j], Yk[i, j], tf))^2
                         for i in axes(u_A, 1), j in axes(u_A, 2)) / length(u_A))
        @test err_A < 0.1
        @test all(isfinite, fourier_field(st_exact, 1))
        @test maximum(maximum(abs.(a .- b)) for (a, b) in zip(st_exact.fields, st_fd.fields)) < 1e-10
    end

    # ---------------------------------------------------------------
    # Test: partition-of-unity weighted error norms (diagnostics.jl)
    # ---------------------------------------------------------------
    @testset "Weighted error norms" begin
        H1 = cache.masks.H_cartesian
        act = cache.masks.active_cartesian
        G1 = cache.masks.G_annular[1]
        W = cache.quad_weights[1]

        # The exact initial state has zero error in every measure
        st0 = PDEState(layout, grid)
        set_ic!(st0, 0.0)
        z = weighted_errors(st0, cache, 1, u_exact, 0.0)
        @test z.L2_total == 0
        @test z.Linf_total == 0

        # Constant errors give closed-form values
        r = weighted_error_norms(fill(2.0, size(H1)), [fill(-3.0, size(G1))], cache)
        @test r.L2_F ≈ 2 * sqrt(cart.dx * cart.dy * sum(H1[act]))
        @test r.L2_A ≈ 3 * sqrt(sum(W .* G1))
        @test r.L2_total ≈ hypot(r.L2_F, r.L2_A)
        @test r.Linf_F ≈ 2 * maximum(H1[act])
        @test r.Linf_A ≈ 3 * maximum(G1)
        @test r.Linf_total ≈ r.Linf_F + r.Linf_A
        @test r.L2_A_grids ≈ [r.L2_A]
        @test r.Linf_A_grids ≈ [r.Linf_A]

        # Function and reference-array forms agree; field names work
        st1 = PDEState(layout, grid)
        set_ic!(st1, 0.0)
        fourier_field(st1, 1) .+= 1e-3 .* act
        rf = weighted_errors(st1, cache, 1, u_exact, 0.0)
        exF = [u_exact(cart.x[ix], cart.y[jy], 0.0) for ix in 1:cart.Nx, jy in 1:cart.Ny]
        exA = [u_exact.(ag.metric.X, ag.metric.Y, 0.0)]
        ra = weighted_errors(st1, cache, 1, exF, exA)
        @test rf.L2_total ≈ ra.L2_total
        @test rf.Linf_total ≈ ra.Linf_total
        @test rf.Linf_F ≈ 1e-3 * maximum(H1[act])
        @test rf.Linf_A == 0
        @test weighted_errors(st1, cache, :u, u_exact, 0.0).L2_F == rf.L2_F
    end

end
