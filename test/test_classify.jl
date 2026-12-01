using Test
using ApodizedPDEs
using LinearAlgebra

@testset "Point Classification" begin

    @testset "Winding number: circle" begin
        N = 64
        s = range(0.0, 2π; length=N+1)[1:N]
        px = cos.(s)
        py = sin.(s)

        # Origin is inside
        @test ApodizedPDEs.winding_number(px, py, 0.0, 0.0) != 0

        # Point far outside
        @test ApodizedPDEs.winding_number(px, py, 5.0, 0.0) == 0

        # Point just inside
        @test ApodizedPDEs.winding_number(px, py, 0.5, 0.0) != 0

        # Point just outside
        @test ApodizedPDEs.winding_number(px, py, 1.1, 0.0) == 0
    end

    @testset "Spatial hash: nearest node" begin
        N = 128
        a = 1.0
        curve = fourier_boundary_curve(s -> (a*cos(s), a*sin(s)), N)
        hash = build_hash(curve, 0.5)

        # Query at (1.05, 0) — nearest node should be near s=0
        idx, dist2 = query_nearest(hash, curve, 1.05, 0.0)
        @test idx > 0
        @test sqrt(dist2) < 0.1

        # The nearest node should be close to (1, 0)
        @test abs(curve.x[idx] - a) < 0.05
        @test abs(curve.y[idx]) < 0.05
    end

    @testset "Circle: full classification" begin
        a = 1.0
        N = 128
        curve = fourier_boundary_curve(s -> (a*cos(s), a*sin(s)), N)
        basis = LegendreGaussBasis(8)
        domain = AnnularDomain(curve, basis; R_factor=0.5, Rmax=a)
        grid = AnnularGrid(domain)
        R = domain.R

        # Cartesian grid
        Ng = 64
        L = 3.0
        x_grid = collect(range(-L/2, L/2; length=Ng))
        y_grid = collect(range(-L/2, L/2; length=Ng))

        cls = classify_grid(grid, x_grid, y_grid)

        @test cls.Nx == Ng
        @test cls.Ny == Ng

        # Check that we have all three categories
        @test any(cls.category .== EXTERIOR)
        @test any(cls.category .== FAITHFUL)
        @test any(is_annular.(cls.category))

        # Verify annular point coordinates against analytic values
        ann = cls.annular_data[1]
        for k in 1:length(ann.s)
            idx = ann.indices[k]
            qx = x_grid[idx[1]]
            qy = y_grid[idx[2]]
            s_val = ann.s[k]
            r_val = ann.r[k]

            # Analytic values for circle
            rho = sqrt(qx^2 + qy^2)
            s_exact = mod(atan(qy, qx), 2π)
            r_exact = rho - a  # signed distance (negative for interior)

            # s should match atan2 (modulo 2π)
            s_diff = abs(mod(s_val - s_exact + π, 2π) - π)
            @test s_diff < 1e-10

            # r should match signed distance
            @test abs(r_val - r_exact) < 1e-10

            # Verify reconstruction: X(s) + r·n(s) ≈ (qx, qy)
            ev = evaluate_at(curve, s_val)
            recon_x = ev.x + r_val * ev.nx
            recon_y = ev.y + r_val * ev.ny
            @test abs(recon_x - qx) < 1e-10
            @test abs(recon_y - qy) < 1e-10

            # r should be in [-R, 0] for interior annular points
            @test -R <= r_val <= 0
        end
    end

    @testset "Starfish: reconstruction check" begin
        N = 256
        starfish(s) = ((1 + 0.3cos(5s)) * cos(s), (1 + 0.3cos(5s)) * sin(s))
        curve = fourier_boundary_curve(starfish, N)
        basis = LegendreGaussBasis(8)
        domain = AnnularDomain(curve, basis)
        grid = AnnularGrid(domain)
        R = domain.R

        # Cartesian grid
        Ng = 64
        L = 3.0
        x_grid = collect(range(-L/2, L/2; length=Ng))
        y_grid = collect(range(-L/2, L/2; length=Ng))

        cls = classify_grid(grid, x_grid, y_grid)

        # All three categories should be present
        @test any(cls.category .== EXTERIOR)
        @test any(cls.category .== FAITHFUL)
        @test any(is_annular.(cls.category))

        # Verify reconstruction for all annular points
        ann = cls.annular_data[1]
        max_recon_err = 0.0
        for k in 1:length(ann.s)
            idx = ann.indices[k]
            qx = x_grid[idx[1]]
            qy = y_grid[idx[2]]
            s_val = ann.s[k]
            r_val = ann.r[k]

            ev = evaluate_at(curve, s_val)
            recon_x = ev.x + r_val * ev.nx
            recon_y = ev.y + r_val * ev.ny
            err = sqrt((recon_x - qx)^2 + (recon_y - qy)^2)
            max_recon_err = max(max_recon_err, err)

            @test -R <= r_val <= 0
        end

        # Reconstruction should be near machine precision
        @test max_recon_err < 1e-10
    end
end
