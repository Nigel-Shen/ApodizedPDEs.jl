using Test
using ApodizedPDEs

@testset "DPSS Smooth Heaviside" begin

    # ---- dpss_taper tests ----
    @testset "dpss_taper" begin
        N = 384
        nw = 20.0
        u = dpss_taper(N, nw)

        @test length(u) < N                          # tails were trimmed
        @test length(u) > N ÷ 2                      # not excessively trimmed
        @test all(abs.(u) .> 1e-12)                  # no near-zero entries remain
        @test u ≈ reverse(u) atol=1e-12              # DPSS tapers are symmetric
        @test eltype(u) == Float64

        # Different bandwidth still produces a valid taper
        u2 = dpss_taper(N, 8.0)
        @test length(u2) > 0
        @test length(u2) <= N

        # Type parameter
        u32 = dpss_taper(N, nw; T=Float32)
        @test eltype(u32) == Float32
    end

    # ---- SmoothHeaviside construction ----
    @testset "SmoothHeaviside construction" begin
        h = SmoothHeaviside(; nw=20.0, N=384, M=56)

        @test h isa SmoothHeaviside{Float64}
        @test length(h.cheb_coeffs) == 56
    end

    # ---- Endpoint values ----
    @testset "endpoint values" begin
        h = SmoothHeaviside(; nw=20.0, N=384, M=56)

        @test h(-1.0) ≈ 0.0 atol=1e-10
        @test h(1.0) ≈ 1.0 atol=1e-10
        @test h(0.0) ≈ 0.5 atol=1e-12                # exactly symmetric
    end

    # ---- Exact step structure at the endpoints ----
    @testset "exact endpoints and symmetry" begin
        for nw in (8.0, 11.0, 13.0, 20.0)
            h = SmoothHeaviside(; nw=nw, N=384, M=56)
            c = h.cheb_coeffs
            n = 0:(length(c) - 1)
            @test abs(h(-1.0)) < 1e-14
            @test abs(h(1.0) - 1) < 1e-14
            @test abs(sum(n .^ 2 .* c)) < 1e-12                    # h'(1)
            @test abs(sum((-1.0) .^ (n .+ 1) .* n .^ 2 .* c)) < 1e-12   # h'(-1)
            @test h(0.0) == 0.5
            for x in (0.1, 0.37, 0.8, 0.99)
                @test h(x) + h(-x) ≈ 1 atol=1e-14
            end

            # Opt-out keeps the raw DPSS projection; the correction is tiny
            h_raw = SmoothHeaviside(; nw=nw, N=384, M=56, exact_endpoints=false)
            @test h_raw.cheb_coeffs != c
            @test maximum(abs.(h_raw.cheb_coeffs .- c)) < 1e-9
        end
    end

    # ---- Monotonicity ----
    @testset "monotonicity" begin
        h = SmoothHeaviside(; nw=20.0, N=384, M=56)
        xs = range(-1.0, 1.0, length=200)
        vals = [h(x) for x in xs]

        for i in 2:length(vals)
            @test vals[i] >= vals[i-1] - 1e-14       # monotonically increasing
        end
    end

    # ---- Spectral decay ----
    @testset "spectral decay" begin
        h = SmoothHeaviside(; nw=20.0, N=384, M=56)

        # Last few Chebyshev coefficients should be small
        @test abs(h.cheb_coeffs[end]) < 1e-6
        @test abs(h.cheb_coeffs[end-1]) < 1e-6
    end

    # ---- Clamping outside [-1,1] ----
    @testset "clamping" begin
        h = SmoothHeaviside(; nw=20.0, N=384, M=56)

        @test h(-2.0) ≈ h(-1.0)                     # clamped at left
        @test h(2.0) ≈ h(1.0)                        # clamped at right
    end

    # ---- Different parameters ----
    @testset "different bandwidths" begin
        h8 = SmoothHeaviside(; nw=8.0, N=384, M=56)
        h20 = SmoothHeaviside(; nw=20.0, N=384, M=56)

        # Both should still be valid step functions
        @test h8(-1.0) ≈ 0.0 atol=1e-8
        @test h8(1.0) ≈ 1.0 atol=1e-8
        @test h20(-1.0) ≈ 0.0 atol=1e-10
        @test h20(1.0) ≈ 1.0 atol=1e-10
    end

end
