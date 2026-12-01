using Test
using ApodizedPDEs

@testset "DomainMasks" begin

    # ---------------------------------------------------------------
    # Setup: single circle with interior side
    # ---------------------------------------------------------------
    a = 1.0
    N = 128
    curve = fourier_boundary_curve(s -> (a*cos(s), a*sin(s)), N)
    basis = LegendreGaussBasis(8)
    domain = AnnularDomain(curve, basis; side=INTERIOR_SIDE)
    ag = AnnularGrid(domain)
    cart = CartesianSpec(100, 100, 4.0, 4.0)
    cg = build_composite_grid(cart, [ag])
    h = SmoothHeaviside(; nw=8.0)
    masks = build_masks(cg, h)
    cls = cg.classification

    # ---------------------------------------------------------------
    # Size checks
    # ---------------------------------------------------------------
    @testset "sizes" begin
        @test size(masks.H_cartesian) == (100, 100)
        @test size(masks.active_cartesian) == (100, 100)
        @test length(masks.H_annular) == 1
        @test length(masks.G_annular) == 1
        Ntheta = domain.Ntheta
        M = basis.M
        @test size(masks.H_annular[1]) == (Ntheta, M)
        @test size(masks.G_annular[1]) == (Ntheta, M)
    end

    # ---------------------------------------------------------------
    # H_cartesian values by category
    # ---------------------------------------------------------------
    @testset "H_cartesian by category" begin
        for jy in 1:100, ix in 1:100
            cat = cls.category[ix, jy]
            if cat == FAITHFUL
                @test masks.H_cartesian[ix, jy] == 1.0
            elseif cat == EXTERIOR || cat == ANNULAR_BOUNDARY
                @test masks.H_cartesian[ix, jy] == 0.0
            elseif cat == ANNULAR_INTERFACE
                @test 0.0 <= masks.H_cartesian[ix, jy] <= 1.0
            end
        end
    end

    # ---------------------------------------------------------------
    # active_cartesian matches FAITHFUL ∪ ANNULAR_INTERFACE
    # ---------------------------------------------------------------
    @testset "active_cartesian" begin
        for jy in 1:100, ix in 1:100
            cat = cls.category[ix, jy]
            expected = (cat == FAITHFUL || cat == ANNULAR_INTERFACE)
            @test masks.active_cartesian[ix, jy] == expected
        end
    end

    # ---------------------------------------------------------------
    # Partition of unity: H + G ≈ 1 on annular grid
    # ---------------------------------------------------------------
    @testset "partition of unity on annular grid" begin
        H_ann = masks.H_annular[1]
        G_ann = masks.G_annular[1]
        # Note: H_cartesian + G_annular ≈ 1 (G is the complement of H_cart on annular grid)
        # This holds exactly by construction since G = 1 - H_cart_val
        # Test a few columns explicitly
        R = domain.R
        Ntheta = domain.Ntheta
        M = basis.M
        for j in 1:M
            nd = abs(ag.r_nodes[j]) / R
            h_cart_val = nd >= 0.5 ? h(4.0 * nd - 3.0) : 0.0
            expected_g = 1.0 - h_cart_val
            for i in 1:Ntheta
                @test G_ann[i, j] ≈ expected_g atol=1e-14
            end
        end
    end

    # ---------------------------------------------------------------
    # H_annular boundary values
    # ---------------------------------------------------------------
    @testset "H_annular boundary/interface values" begin
        R = domain.R
        M = basis.M
        for j in 1:M
            nd = abs(ag.r_nodes[j]) / R
            val = masks.H_annular[1][1, j]  # same for all azimuthal indices
            if nd < 0.01
                @test val < 0.01  # near boundary → near 0
            elseif nd > 0.99
                @test val > 0.99  # near interface → near 1
            end
            @test 0.0 - 1e-14 <= val <= 1.0 + 1e-14
        end
    end

    # ---------------------------------------------------------------
    # Azimuthal uniformity: annular masks constant across rows
    # ---------------------------------------------------------------
    @testset "azimuthal uniformity" begin
        Ntheta = domain.Ntheta
        M = basis.M
        for j in 1:M
            h_ref = masks.H_annular[1][1, j]
            g_ref = masks.G_annular[1][1, j]
            for i in 2:Ntheta
                @test masks.H_annular[1][i, j] == h_ref
                @test masks.G_annular[1][i, j] == g_ref
            end
        end
    end

    # ---------------------------------------------------------------
    # Two-boundary test
    # ---------------------------------------------------------------
    @testset "two boundaries" begin
        N2 = 64
        basis2 = LegendreGaussBasis(6)

        c1 = fourier_boundary_curve(s -> (-1.5 + 0.5cos(s), 0.5sin(s)), N2)
        d1 = AnnularDomain(c1, basis2; Rmax=0.5, side=EXTERIOR_SIDE)
        g1 = AnnularGrid(d1)

        c2 = fourier_boundary_curve(s -> (1.5 + 0.5cos(s), 0.5sin(s)), N2)
        d2 = AnnularDomain(c2, basis2; Rmax=0.5, side=EXTERIOR_SIDE)
        g2 = AnnularGrid(d2)

        cart2 = CartesianSpec(80, 80, 6.0, 4.0)
        cg2 = build_composite_grid(cart2, [g1, g2])
        masks2 = build_masks(cg2, h)

        @test length(masks2.H_annular) == 2
        @test length(masks2.G_annular) == 2
        @test size(masks2.H_annular[1]) == (d1.Ntheta, basis2.M)
        @test size(masks2.H_annular[2]) == (d2.Ntheta, basis2.M)
    end

end
