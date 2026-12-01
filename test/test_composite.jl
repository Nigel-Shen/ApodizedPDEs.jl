using Test
using ApodizedPDEs

@testset "CompositeGrid" begin

    # ---------------------------------------------------------------
    # Helper: count categories
    # ---------------------------------------------------------------
    function count_categories(cls)
        n_ext = count(==(EXTERIOR), cls.category)
        n_fai = count(==(FAITHFUL), cls.category)
        n_ann = count(is_annular, cls.category)
        return (ext=n_ext, fai=n_fai, ann=n_ann)
    end

    # ---------------------------------------------------------------
    # Single circle: basic CompositeGrid construction
    # ---------------------------------------------------------------
    @testset "Single circle" begin
        a = 1.0
        N = 128
        curve = fourier_boundary_curve(s -> (a*cos(s), a*sin(s)), N)
        basis = LegendreGaussBasis(8)
        domain = AnnularDomain(curve, basis; side=INTERIOR_SIDE)
        grid = AnnularGrid(domain)

        cart = CartesianSpec(200, 200, 4.0, 4.0)
        cg = build_composite_grid(cart, [grid])

        @test length(cg.annular_grids) == 1
        cls = cg.classification
        @test cls.Nx == 200
        @test cls.Ny == 200

        counts = count_categories(cls)
        total = counts.ext + counts.fai + counts.ann
        @test total == 200 * 200

        # Annular points should exist
        @test counts.ann > 0
        # Faithful points inside the circle
        @test counts.fai > 0
        # Exterior points outside the circle
        @test counts.ext > 0

        # All annular points should reference boundary 1
        for idx in cls.annular_data[1].indices
            @test cls.boundary_index[idx[1], idx[2]] == Int16(1)
        end

        # Annular r values for interior side: r ∈ [-R, 0]
        R = domain.R
        @test all(cls.annular_data[1].r .>= -R - 1e-10)
        @test all(cls.annular_data[1].r .<= 1e-10)

        # Number of annular points should match sparse storage
        @test counts.ann == length(cls.annular_data[1].indices)
    end

    # ---------------------------------------------------------------
    # Two non-overlapping circles with EXTERIOR_SIDE (holes in a domain)
    # ---------------------------------------------------------------
    @testset "Two circles (exterior)" begin
        N = 64
        basis = LegendreGaussBasis(8)

        # Circle 1: centered at (-1.5, 0), radius 0.5
        c1 = fourier_boundary_curve(s -> (-1.5 + 0.5cos(s), 0.5sin(s)), N)
        d1 = AnnularDomain(c1, basis; Rmax=0.5, side=EXTERIOR_SIDE)
        g1 = AnnularGrid(d1)

        # Circle 2: centered at (1.5, 0), radius 0.5
        c2 = fourier_boundary_curve(s -> (1.5 + 0.5cos(s), 0.5sin(s)), N)
        d2 = AnnularDomain(c2, basis; Rmax=0.5, side=EXTERIOR_SIDE)
        g2 = AnnularGrid(d2)

        cart = CartesianSpec(100, 100, 6.0, 4.0)
        cg = build_composite_grid(cart, [g1, g2])

        cls = cg.classification
        counts = count_categories(cls)
        total = counts.ext + counts.fai + counts.ann
        @test total == 100 * 100

        # Both boundaries should have annular points
        @test length(cls.annular_data[1].indices) > 0
        @test length(cls.annular_data[2].indices) > 0

        # Boundary indices should be 1 or 2 for annular points
        unique_bi = unique(cls.boundary_index[is_annular.(cls.category)])
        @test sort(unique_bi) == [Int16(1), Int16(2)]

        # No overlap
        ann_count_1 = length(cls.annular_data[1].indices)
        ann_count_2 = length(cls.annular_data[2].indices)
        @test ann_count_1 + ann_count_2 == counts.ann

        # Interior of each circle should be EXTERIOR (excluded region)
        ix1 = argmin(abs.(cart.x .- (-1.5)))
        iy1 = argmin(abs.(cart.y .- 0.0))
        @test cls.category[ix1, iy1] == EXTERIOR

        ix2 = argmin(abs.(cart.x .- 1.5))
        iy2 = argmin(abs.(cart.y .- 0.0))
        @test cls.category[ix2, iy2] == EXTERIOR

        # Point far from both circles should be FAITHFUL (in the domain)
        @test cls.category[1, 1] == FAITHFUL

        # r values for exterior side: r ∈ [0, R]
        R1 = d1.R
        R2 = d2.R
        @test all(cls.annular_data[1].r .>= -1e-10)
        @test all(cls.annular_data[1].r .<= R1 + 1e-10)
        @test all(cls.annular_data[2].r .>= -1e-10)
        @test all(cls.annular_data[2].r .<= R2 + 1e-10)
    end

    # ---------------------------------------------------------------
    # Interface problem: both sides of a single boundary
    # ---------------------------------------------------------------
    @testset "Interface problem" begin
        a = 1.0
        N = 128
        curve = fourier_boundary_curve(s -> (a*cos(s), a*sin(s)), N)
        basis = LegendreGaussBasis(8)

        d_in = AnnularDomain(curve, basis; side=INTERIOR_SIDE)
        g_in = AnnularGrid(d_in)

        d_out = AnnularDomain(curve, basis; Rmax=a, side=EXTERIOR_SIDE)
        g_out = AnnularGrid(d_out)

        cart = CartesianSpec(200, 200, 4.0, 4.0)
        cg = build_composite_grid(cart, [g_in, g_out])

        cls = cg.classification
        counts = count_categories(cls)
        total = counts.ext + counts.fai + counts.ann
        @test total == 200 * 200

        # Both grids should have annular points
        @test length(cls.annular_data[1].indices) > 0  # interior side
        @test length(cls.annular_data[2].indices) > 0  # exterior side

        # Interior side: r ∈ [-R, 0]
        R_in = d_in.R
        @test all(cls.annular_data[1].r .>= -R_in - 1e-10)
        @test all(cls.annular_data[1].r .<= 1e-10)

        # Exterior side: r ∈ [0, R]
        R_out = d_out.R
        @test all(cls.annular_data[2].r .>= -1e-10)
        @test all(cls.annular_data[2].r .<= R_out + 1e-10)

        # Boundary indices: 1 for interior, 2 for exterior
        for idx in cls.annular_data[1].indices
            @test cls.boundary_index[idx[1], idx[2]] == Int16(1)
        end
        for idx in cls.annular_data[2].indices
            @test cls.boundary_index[idx[1], idx[2]] == Int16(2)
        end

        # Total annular count
        ann_1 = length(cls.annular_data[1].indices)
        ann_2 = length(cls.annular_data[2].indices)
        @test ann_1 + ann_2 == counts.ann

        # Center of circle should be FAITHFUL (deep interior)
        ix_c = argmin(abs.(cart.x))
        iy_c = argmin(abs.(cart.y))
        @test cls.category[ix_c, iy_c] == FAITHFUL

        # Far corner should be EXTERIOR or FAITHFUL (exterior region has exterior annular
        # grid, so points sufficiently far are FAITHFUL in the outer domain)
        # Actually with exterior side, points outside the exterior annulus should become
        # FAITHFUL (they pass winding_number check)
    end

    # ---------------------------------------------------------------
    # Consistency: CompositeGrid struct fields
    # ---------------------------------------------------------------
    @testset "CompositeGrid fields" begin
        a = 0.8
        curve = fourier_boundary_curve(s -> (a*cos(s), a*sin(s)), 64)
        basis = LegendreGaussBasis(6)
        domain = AnnularDomain(curve, basis)
        grid = AnnularGrid(domain)

        cart = CartesianSpec(50, 50, 3.0, 3.0)
        cg = build_composite_grid(cart, [grid])

        @test cg.cartesian === cart
        @test cg.annular_grids[1] === grid
        @test cg.classification.Nx == 50
        @test cg.classification.Ny == 50
        @test size(cg.classification.category) == (50, 50)
        @test size(cg.classification.boundary_index) == (50, 50)
    end

    # ---------------------------------------------------------------
    # Starfish: multiply connected with non-trivial geometry
    # ---------------------------------------------------------------
    @testset "Starfish composite" begin
        starfish(s) = ((1 + 0.3cos(5s)) * cos(s), (1 + 0.3cos(5s)) * sin(s))
        curve = fourier_boundary_curve(starfish, 256)
        basis = LegendreGaussBasis(10)
        domain = AnnularDomain(curve, basis; side=INTERIOR_SIDE)
        grid = AnnularGrid(domain)

        cart = CartesianSpec(150, 150, 4.0, 4.0)
        cg = build_composite_grid(cart, [grid])

        cls = cg.classification
        counts = count_categories(cls)
        @test counts.ext + counts.fai + counts.ann == 150 * 150
        @test counts.ann > 0
        @test counts.fai > 0

        # Annular r values in valid range
        R = domain.R
        @test all(cls.annular_data[1].r .>= -R - 1e-10)
        @test all(cls.annular_data[1].r .<= 1e-10)

        # s values should be in [0, 2π)
        @test all(cls.annular_data[1].s .>= 0.0)
        @test all(cls.annular_data[1].s .< 2π + 1e-10)
    end

    @testset "annular_width matches the built domain" begin
        starfish(s) = ((1 + 0.3cos(5s)) * cos(s), (1 + 0.3cos(5s)) * sin(s))
        curve = fourier_boundary_curve(starfish, 256)
        for side in (INTERIOR_SIDE, EXTERIOR_SIDE)
            w = annular_width(curve; R_factor=0.5, side=side)
            dom = AnnularDomain(curve, LegendreGaussBasis(10); R_factor=0.5, side=side)
            @test (w.R, w.Rmax) == (dom.R, dom.Rmax)
            @test w.R == 0.5 * w.Rmax
            # A user Rmax is an upper bound on the curvature limit
            @test annular_width(curve; Rmax=1e-3, side=side).Rmax == 1e-3
        end
        circle = fourier_boundary_curve(s -> (cos(s), sin(s)), 64)
        @test_throws ErrorException annular_width(circle; side=EXTERIOR_SIDE)
        @test annular_width(circle; Rmax=0.5, side=EXTERIOR_SIDE).R ≈ 0.5 * 2/3

        # build_composite_grid uses the same width (R_factor is forwarded)
        cg = build_composite_grid(4.0, 4.0, 64, 64, [curve], [INTERIOR_SIDE]; R_factor=0.5)
        @test cg.annular_grids[1].domain.R == annular_width(curve; R_factor=0.5).R
    end
end
