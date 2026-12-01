# --------------------------------------------------------------------------
# Publication-quality visualization for ApodizedPDEs.jl (package extension)
#
# Loaded automatically by `using CairoMakie` alongside `using ApodizedPDEs`.
# Adds methods to: publication_theme, plot_field, plot_field!, plot_grid,
#                  plot_grid!, plot_state  (stubs declared in src/visualization.jl)
# --------------------------------------------------------------------------

module ApodizedPDEsMakieExt

using ApodizedPDEs
import ApodizedPDEs: publication_theme, plot_field, plot_field!, plot_grid,
                     plot_grid!, plot_state
using CairoMakie
using CairoMakie.Makie.LaTeXStrings: LaTeXString, @L_str

# ======================================================================
#  Section 1: Publication Theme
# ======================================================================

const _SERIF_FALLBACK = ["Times New Roman", "Computer Modern", "CMU Serif",
                         "DejaVu Serif", "serif"]

function _find_serif_font()
    for f in _SERIF_FALLBACK
        try
            return f
        catch
            continue
        end
    end
    return "serif"
end

"""
    publication_theme(; fontsize=10, font="CMU Serif", size=(504, 360), kwargs...)

Return a CairoMakie `Theme` configured for publication-quality figures with
serif fonts, inward ticks, no grid lines, and LaTeX-compatible math rendering.

# Example
```julia
set_theme!(publication_theme())
fig = plot_field(grid, data)
save("figure.pdf", fig)
```
"""
function publication_theme(;
    fontsize::Int = 10,
    font::String = _find_serif_font(),
    size::Tuple{Int,Int} = (504, 360),
    figure_padding::Int = 8,
    kwargs...
)
    return Theme(;
        fontsize = fontsize,
        fonts = (;
            regular = font,
            bold    = font,
            italic  = font,
        ),
        figure_padding = figure_padding,
        size = size,
        Axis = (;
            xgridvisible      = false,
            ygridvisible      = false,
            topspinevisible    = true,
            rightspinevisible  = true,
            xtickalign         = 1.0,
            ytickalign         = 1.0,
            xlabelsize         = fontsize,
            ylabelsize         = fontsize,
            titlesize          = fontsize + 2,
            xticksize          = 4,
            yticksize          = 4,
        ),
        Colorbar = (;
            labelsize     = fontsize,
            ticklabelsize = fontsize - 1,
            ticksize      = 3,
            tickalign     = 1.0,
        ),
        kwargs...
    )
end

# ======================================================================
#  Section 2: Internal Helpers
# ======================================================================

"""Mask EXTERIOR points in a Cartesian data matrix with NaN."""
function _mask_exterior(data::AbstractMatrix{T}, cls) where T
    masked = copy(data)
    Nx, Ny = size(masked)
    @inbounds for j in 1:Ny, i in 1:Nx
        if cls.category[i, j] == EXTERIOR
            masked[i, j] = T(NaN)
        end
    end
    return masked
end

"""Compute auto color range from Cartesian and annular data."""
function _auto_colorrange(cart_data::AbstractMatrix{T},
                          annular_datas::Vector{<:AbstractMatrix};
                          symmetric::Bool = true) where T
    vals = filter(!isnan, vec(cart_data))
    for ad in annular_datas
        append!(vals, filter(!isnan, vec(ad)))
    end
    isempty(vals) && return (T(-1), T(1))
    vmin, vmax = extrema(vals)
    if symmetric
        cmax = max(abs(vmin), abs(vmax))
        # Makie backends cannot color-interpolate a degenerate range such as
        # (0, 0). Constant fields still need a small visible color interval.
        iszero(cmax) && return (T(-1), T(1))
        return (T(-cmax), T(cmax))
    end
    vmin == vmax && return (T(vmin - one(T)), T(vmax + one(T)))
    return (T(vmin), T(vmax))
end

function _auto_colorrange(cart_data::AbstractMatrix{T}; symmetric::Bool = true) where T
    return _auto_colorrange(cart_data, AbstractMatrix[]; symmetric = symmetric)
end

"""
Draw annular field as a vertex-colored triangular mesh via `mesh!()`.
Per-vertex colors are bilinearly interpolated across each quad (split into 2
triangles), which avoids the flat-shading artifacts of the poly! approach and
matches the visual quality of matplotlib's pcolormesh.
Returns the mesh plot object.
"""
function _draw_annular_field!(ax, ag::AnnularGrid, field::AbstractMatrix;
                               colormap, colorrange, colorscale)
    X, Y = ag.metric.X, ag.metric.Y   # Ntheta × M
    Ntheta, M_rad = size(X)
    GB = Makie.GeometryBasics

    # Vertices (column-major: j outer, i inner → k = (j-1)*Ntheta + i)
    n_verts = Ntheta * M_rad
    points        = Vector{Point2f}(undef, n_verts)
    vertex_colors = Vector{Float32}(undef, n_verts)
    @inbounds for j in 1:M_rad, i in 1:Ntheta
        k = (j - 1) * Ntheta + i
        points[k]        = Point2f(X[i, j], Y[i, j])
        vertex_colors[k] = Float32(field[i, j])
    end

    # Two triangles per quad; azimuthal direction wraps via mod1
    n_tris = 2 * Ntheta * (M_rad - 1)
    faces = Vector{GB.TriangleFace{Int32}}(undef, n_tris)
    fi = 0
    @inbounds for j in 1:(M_rad - 1)
        for i in 1:Ntheta
            i_next = mod1(i + 1, Ntheta)
            v1 = Int32((j - 1) * Ntheta + i)
            v2 = Int32((j - 1) * Ntheta + i_next)
            v3 = Int32(j * Ntheta + i_next)
            v4 = Int32(j * Ntheta + i)
            fi += 1; faces[fi] = GB.TriangleFace{Int32}(v1, v2, v4)
            fi += 1; faces[fi] = GB.TriangleFace{Int32}(v2, v3, v4)
        end
    end

    return mesh!(ax, GB.Mesh(points, faces);
                 color = vertex_colors, colormap = colormap,
                 colorrange = colorrange, colorscale = colorscale,
                 shading = NoShading,
                 rasterize = true)
end

"""Draw a closed boundary curve."""
function _draw_boundary!(ax, ag::AnnularGrid; color = :black, linewidth = 1.5)
    xc = ag.x_curve
    yc = ag.y_curve
    return lines!(ax, vcat(xc, xc[1:1]), vcat(yc, yc[1:1]);
                  color = color, linewidth = linewidth)
end

"""
Applies an Overlay blend mode between a base color channel and an effective intensity.
`eff_intensity` is the final blended intensity (ambient + blended terrain variation).
Approaches `light_c` (instead of pure white) for highlights to allow tinted lighting.
"""
function _blend_overlay(c_base::Float32, eff_intensity::Float64, light_c::Real=1.0)
    c_blend = if eff_intensity < 0.5
        2.0 * eff_intensity * c_base
    else
        light_c - 2.0 * (1.0 - eff_intensity) * (light_c - c_base)
    end
    return Float32(clamp(c_blend, 0.0, 1.0))
end

"""
Adjusts the saturation of an RGB color using standard relative luminance.
sat = 1.0 is unchanged, sat = 0.0 is pure grayscale.
"""
function _adjust_saturation(r::Float32, g::Float32, b::Float32, sat::Real)
    L = 0.299f0 * r + 0.587f0 * g + 0.114f0 * b
    r_new = L + sat * (r - L)
    g_new = L + sat * (g - L)
    b_new = L + sat * (b - L)
    return clamp(r_new, 0.0f0, 1.0f0), clamp(g_new, 0.0f0, 1.0f0), clamp(b_new, 0.0f0, 1.0f0)
end

"""Linearly interpolate a colormap vector at position t ∈ [0,1]."""
function _cmap_lookup(cmap_colors::Vector, t::Float64)
    n = length(cmap_colors)
    idx = clamp(t * (n - 1) + 1, 1.0, Float64(n))
    i_lo = floor(Int, idx)
    i_hi = min(i_lo + 1, n)
    frac = Float32(idx - i_lo)
    c1, c2 = cmap_colors[i_lo], cmap_colors[i_hi]
    return RGBAf(
        c1.r + frac * (c2.r - c1.r),
        c1.g + frac * (c2.g - c1.g),
        c1.b + frac * (c2.b - c1.b),
        c1.alpha + frac * (c2.alpha - c1.alpha),
    )
end

"""
Compute cosine-illumination hillshade for a regular Cartesian grid.
Returns `(intensity, ambient)` where `intensity` is a matrix in [0,1]
and `ambient = sin(altitude)` is the uniform base illumination of a flat surface.
"""
function _hillshade_cartesian(data::AbstractMatrix, dx, dy;
                               azimuth::Real = 315.0, altitude::Real = 45.0,
                               exag::Real = 1.0)
    az  = deg2rad(Float64(azimuth))
    alt = deg2rad(Float64(altitude))
    lx  = cos(alt) * sin(az)
    ly  = cos(alt) * cos(az)
    lz  = sin(alt)
    Nx, Ny = size(data)
    intensity = similar(data, Float64)

    @inbounds for j in 1:Ny, i in 1:Nx
        v = data[i, j]
        if isnan(v)
            intensity[i, j] = NaN
            continue
        end
        gl = i > 1  && !isnan(data[i-1, j])
        gr = i < Nx && !isnan(data[i+1, j])
        dfdx = if gl && gr
            (data[i+1, j] - data[i-1, j]) / (2dx)
        elseif gr
            (data[i+1, j] - v) / dx
        elseif gl
            (v - data[i-1, j]) / dx
        else
            0.0
        end
        gd = j > 1  && !isnan(data[i, j-1])
        gu = j < Ny && !isnan(data[i, j+1])
        dfdy = if gd && gu
            (data[i, j+1] - data[i, j-1]) / (2dy)
        elseif gu
            (data[i, j+1] - v) / dy
        elseif gd
            (v - data[i, j-1]) / dy
        else
            0.0
        end
        dfdx *= exag
        dfdy *= exag
        intensity[i, j] = clamp((-lx * dfdx - ly * dfdy + lz) /
                                 sqrt(dfdx^2 + dfdy^2 + 1), 0.0, 1.0)
    end
    return intensity, lz  # lz = sin(altitude) = ambient intensity
end

"""
Compute effective per-pixel intensity.

- `ambient_strength` controls how much of the light-angle ambient tint to apply
  (0 = no tint, 1 = full matplotlib-like tint).
- `blend` controls how much terrain relief variation to add on top.

    neutral = 0.5  (overlay identity)
    effective = neutral + ambient_strength * (ambient - neutral) + blend * (raw - ambient)
"""
@inline function _effective_intensity(raw::Float64, ambient::Float64,
                                      blend::Real, ambient_strength::Real=0.3)
    return 0.5 + ambient_strength * (ambient - 0.5) + blend * (raw - ambient)
end
"""
Render a fully shaded Cartesian image onto a 2D Axis using Overlay blending.
Includes light tinting and final saturation control.

The ambient illumination from the light angle is always applied (reproducing
matplotlib's warm color shift); `blend` controls only the terrain relief.
"""
function _shade_overlay!(ax, cart, data::AbstractMatrix, intensity::AbstractMatrix;
                         colormap, colorrange, blend::Real = 0.5,
                         light_color::Tuple = (1.0, 1.0, 0.9), saturation::Real = 0.95,
                         ambient::Real = sin(deg2rad(45.0)))
    Nx, Ny = size(data)
    cmap_colors = Makie.to_colormap(colormap)
    cr1, cr2 = Float64(colorrange[1]), Float64(colorrange[2])
    cr_span = max(cr2 - cr1, 1e-15)
    ambient_f = Float64(ambient)

    overlay = Matrix{RGBAf}(undef, Nx, Ny)
    @inbounds for j in 1:Ny, i in 1:Nx
        v = data[i, j]
        shade_i = intensity[i, j]

        if isnan(v) || isnan(shade_i)
            overlay[i, j] = RGBAf(0, 0, 0, 0)
        else
            t = clamp((v - cr1) / cr_span, 0.0, 1.0)
            base = _cmap_lookup(cmap_colors, t)

            # Blend terrain variation onto ambient; ambient overlay is always present
            eff = _effective_intensity(shade_i, ambient_f, blend)

            r = _blend_overlay(base.r, eff, light_color[1])
            g = _blend_overlay(base.g, eff, light_color[2])
            b = _blend_overlay(base.b, eff, light_color[3])

            r, g, b = _adjust_saturation(r, g, b, saturation)

            overlay[i, j] = RGBAf(r, g, b, base.alpha)
        end
    end

    return image!(ax, cart.x[1] .. cart.x[end], cart.y[1] .. cart.y[end], overlay)
end

"""
Draw annular field as a shaded triangular mesh via `mesh!()`.
Ambient overlay is always applied; `blend` controls terrain relief strength.
"""
function _draw_annular_field_shaded!(ax, ag::AnnularGrid, field::AbstractMatrix;
                                      colormap, colorrange,
                                      azimuth::Real = 315.0, altitude::Real = 45.0,
                                      exag::Real = 1.0, blend::Real = 0.5,
                                      light_color::Tuple = (1.0, 1.0, 0.9),
                                      saturation::Real = 0.95)
    cmap_colors = Makie.to_colormap(colormap)
    X, Y = ag.metric.X, ag.metric.Y
    Ntheta, M_rad = size(X)
    GB = Makie.GeometryBasics

    cr1, cr2 = Float64(colorrange[1]), Float64(colorrange[2])
    cr_span = max(cr2 - cr1, 1e-15)

    az  = deg2rad(Float64(azimuth))
    alt = deg2rad(Float64(altitude))
    lx  = cos(alt) * sin(az)
    ly  = cos(alt) * cos(az)
    lz  = sin(alt)

    # Ambient intensity = illumination of a perfectly flat surface
    ambient_f = Float64(lz)

    n_verts = Ntheta * M_rad
    points        = Vector{Point2f}(undef, n_verts)
    vertex_colors = Vector{RGBAf}(undef, n_verts)

    @inbounds for j in 1:M_rad
        jm = max(1, j - 1)
        jp = min(M_rad, j + 1)

        for i in 1:Ntheta
            im = i == 1 ? Ntheta : i - 1
            ip = i == Ntheta ? 1 : i + 1

            k = (j - 1) * Ntheta + i
            points[k] = Point2f(X[i, j], Y[i, j])

            dx_t = X[ip, j] - X[im, j]
            dy_t = Y[ip, j] - Y[im, j]
            dz_t = (field[ip, j] - field[im, j]) * exag

            dx_r = X[i, jp] - X[i, jm]
            dy_r = Y[i, jp] - Y[i, jm]
            dz_r = (field[i, jp] - field[i, jm]) * exag

            nx = dy_t * dz_r - dz_t * dy_r
            ny = dz_t * dx_r - dx_t * dz_r
            nz = dx_t * dy_r - dy_t * dx_r

            if nz < 0
                nx, ny, nz = -nx, -ny, -nz
            end

            nmag = sqrt(nx^2 + ny^2 + nz^2)
            raw_shade = nmag > 1e-15 ? clamp((lx * nx + ly * ny + lz * nz) / nmag, 0.0, 1.0) : lz

            # Ambient always applied; blend controls terrain variation only
            eff = _effective_intensity(raw_shade, ambient_f, blend)

            f_val = field[i, j]
            t = clamp((f_val - cr1) / cr_span, 0.0, 1.0)
            base = _cmap_lookup(cmap_colors, t)

            r = _blend_overlay(base.r, eff, light_color[1])
            g = _blend_overlay(base.g, eff, light_color[2])
            b = _blend_overlay(base.b, eff, light_color[3])

            r, g, b = _adjust_saturation(r, g, b, saturation)

            vertex_colors[k] = RGBAf(r, g, b, base.alpha)
        end
    end

    n_tris = 2 * Ntheta * (M_rad - 1)
    faces = Vector{GB.TriangleFace{Int32}}(undef, n_tris)
    fi = 0
    @inbounds for j in 1:(M_rad - 1)
        for i in 1:Ntheta
            i_next = mod1(i + 1, Ntheta)
            v1 = Int32((j - 1) * Ntheta + i)
            v2 = Int32((j - 1) * Ntheta + i_next)
            v3 = Int32(j * Ntheta + i_next)
            v4 = Int32(j * Ntheta + i)
            fi += 1; faces[fi] = GB.TriangleFace{Int32}(v1, v2, v4)
            fi += 1; faces[fi] = GB.TriangleFace{Int32}(v2, v3, v4)
        end
    end

    return mesh!(ax, GB.Mesh(points, faces);
                 color = vertex_colors, shading = NoShading,
                 rasterize = true)
end

"""
Resolve a contour-level spec into a vector of `Float64` levels.

- `Integer N`  → `N` strictly-interior levels evenly spaced in `cr`.
- `AbstractVector` / `AbstractRange` → used verbatim (cast to `Float64`).
"""
function _resolve_contour_levels(cr, levels)
    if levels isa Integer
        n = Int(levels)
        n <= 0 && return Float64[]
        cr1, cr2 = Float64(cr[1]), Float64(cr[2])
        return collect(range(cr1, cr2; length = n + 2))[2:end-1]
    end
    return Float64.(collect(levels))
end

"""
Draw line contours on the annular structured grid via per-cell marching squares.
Each `(i, j)` cell is the quadrilateral with corners at index combinations
`(i,j), (i+1,j), (i+1,j+1), (i,j+1)` (azimuthal index wraps via `mod1`).
Edge intersections are linearly interpolated; saddle ambiguities are resolved
by the bilinear cell-center value. Returns the `linesegments!` plot object,
or `nothing` if no segments were emitted.
"""
function _draw_annular_contours!(ax, ag::AnnularGrid, field::AbstractMatrix,
                                  levels::AbstractVector;
                                  color = (:black, 0.5),
                                  linewidth::Real = 0.6,
                                  linestyle = :solid)
    isempty(levels) && return nothing
    X, Y = ag.metric.X, ag.metric.Y
    Ntheta, M_rad = size(X)

    seg_pts = Point2f[]
    edge_x = Vector{Float64}(undef, 4)
    edge_y = Vector{Float64}(undef, 4)

    @inbounds for level in levels
        L = Float64(level)
        for j in 1:(M_rad - 1)
            for i in 1:Ntheta
                ip = i == Ntheta ? 1 : i + 1

                v1 = Float64(field[i,  j])
                v2 = Float64(field[ip, j])
                v3 = Float64(field[ip, j+1])
                v4 = Float64(field[i,  j+1])

                (isnan(v1) || isnan(v2) || isnan(v3) || isnan(v4)) && continue
                vmin = min(min(v1, v2), min(v3, v4))
                vmax = max(max(v1, v2), max(v3, v4))
                (L < vmin || L > vmax) && continue

                ec = 0
                if (v1 - L) * (v2 - L) < 0
                    t = (L - v1) / (v2 - v1)
                    ec += 1
                    edge_x[ec] = X[i,j]    + t * (X[ip,j]    - X[i,j])
                    edge_y[ec] = Y[i,j]    + t * (Y[ip,j]    - Y[i,j])
                end
                if (v2 - L) * (v3 - L) < 0
                    t = (L - v2) / (v3 - v2)
                    ec += 1
                    edge_x[ec] = X[ip,j]   + t * (X[ip,j+1]  - X[ip,j])
                    edge_y[ec] = Y[ip,j]   + t * (Y[ip,j+1]  - Y[ip,j])
                end
                if (v3 - L) * (v4 - L) < 0
                    t = (L - v3) / (v4 - v3)
                    ec += 1
                    edge_x[ec] = X[ip,j+1] + t * (X[i,j+1]   - X[ip,j+1])
                    edge_y[ec] = Y[ip,j+1] + t * (Y[i,j+1]   - Y[ip,j+1])
                end
                if (v4 - L) * (v1 - L) < 0
                    t = (L - v4) / (v1 - v4)
                    ec += 1
                    edge_x[ec] = X[i,j+1]  + t * (X[i,j]     - X[i,j+1])
                    edge_y[ec] = Y[i,j+1]  + t * (Y[i,j]     - Y[i,j+1])
                end

                if ec == 2
                    push!(seg_pts, Point2f(edge_x[1], edge_y[1]),
                                   Point2f(edge_x[2], edge_y[2]))
                elseif ec == 4
                    # Saddle: bilinear-center disambiguation
                    vc = 0.25 * (v1 + v2 + v3 + v4)
                    if (vc - L) * (v1 - L) > 0
                        # corners 1,3 isolated → pair (e1,e4) and (e2,e3)
                        push!(seg_pts, Point2f(edge_x[1], edge_y[1]),
                                       Point2f(edge_x[4], edge_y[4]),
                                       Point2f(edge_x[2], edge_y[2]),
                                       Point2f(edge_x[3], edge_y[3]))
                    else
                        # corners 2,4 isolated → pair (e1,e2) and (e3,e4)
                        push!(seg_pts, Point2f(edge_x[1], edge_y[1]),
                                       Point2f(edge_x[2], edge_y[2]),
                                       Point2f(edge_x[3], edge_y[3]),
                                       Point2f(edge_x[4], edge_y[4]))
                    end
                end
            end
        end
    end

    isempty(seg_pts) && return nothing
    return linesegments!(ax, seg_pts;
                         color = color, linewidth = linewidth, linestyle = linestyle)
end

"""Convert common PDE field name symbols to LaTeX strings."""
function _symbol_to_latex(s::Symbol)
    mapping = Dict(
        :u   => L"u",
        :v   => L"v",
        :w   => L"w",
        :p   => L"p",
        :phi => L"\phi",
        :Vx  => L"V_x",
        :Vy  => L"V_y",
        :Vz  => L"V_z",
        :rho => L"\rho",
        :T   => L"T",
    )
    return get(mapping, s, LaTeXString(string(s)))
end

# ======================================================================
#  Section 3: plot_field! and plot_field
# ======================================================================

"""
    plot_field!(ax, grid::CompositeGrid, data::AbstractMatrix; kwargs...) -> NamedTuple

Plot a scalar field into an existing `Axis` (2D) or `LScene` (3D shaded).

When `shade=false` (default), renders into a 2D `Axis`: Cartesian heatmap with
EXTERIOR points NaN-masked, annular fields as filled quadrilaterals.

When `shade=true`, renders into an `LScene` using Makie's built-in lighting:
both Cartesian and annular data are drawn as 3D `surface!` plots with consistent
shading across the entire domain.

Returns `(; heatmap, annular_polys, boundary_lines, colorrange)` for further
customization (e.g., attaching a `Colorbar` to `result.heatmap`).

# Keyword arguments
- `state=nothing`: a `PDEState` to pull annular data from
- `field_index=1`: which field in the state
- `annular_data=nothing`: manual `Vector{Matrix}` of annular fields (overrides `state`)
- `mask_exterior=true`: NaN-out EXTERIOR classified points
- `colormap=:RdBu`: colormap symbol or object
- `colorrange=nothing`: `(vmin, vmax)` tuple; auto-computed if `nothing`
- `colorscale=identity`: color transform (for example, `log10` for positive data)
- `symmetric_colorrange=true`: force symmetric range around zero
- `show_boundary=true`: draw boundary curves
- `boundary_color=:black`: boundary line color
- `boundary_linewidth=1.5`: boundary line width
- `show_annular=true`: overlay annular quad patches
- `shade=false`: enable analytical hillshade (cosine illumination)
- `shade_azimuth=315.0`: light direction in degrees (0=North, 90=East, 315=NW)
- `shade_altitude=45.0`: light elevation above horizon in degrees
- `shade_blend=0.5`: shade intensity (0=flat, 1=dramatic)
- `shade_exaggeration=1.0`: vertical exaggeration for surface relief
- `contours=false`: overlay line contours of the field
- `contour_levels=10`: integer (number of strictly-interior levels in
  `colorrange`) or vector of explicit level values
- `contour_color=(:black, 0.5)`: color (or `(color, alpha)` tuple) for
  contour lines; applies to both Cartesian and annular contours
- `contour_linewidth=0.6`: contour line width
- `contour_linestyle=:solid`: contour line style (`:solid`, `:dash`,
  `:dot`, `:dashdot`)
- `contour_labels=false`: label Cartesian contours with their numeric
  level value (annular contours are unlabeled)
"""
function plot_field!(ax, grid::CompositeGrid{T}, data::AbstractMatrix{T};
    # Annular data source
    state::Union{Nothing, PDEState{T}} = nothing,
    field_index::Int = 1,
    annular_data::Union{Nothing, Vector{<:AbstractMatrix}} = nothing,
    # Masking
    mask_exterior::Bool = true,
    # Colormap
    colormap = :RdBu,
    colorrange::Union{Nothing, Tuple} = nothing,
    colorscale = identity,
    symmetric_colorrange::Bool = true,
    # Boundary
    show_boundary::Bool = true,
    boundary_color = :black,
    boundary_linewidth::Real = 1.5,
    # Annular overlay
    show_annular::Bool = true,
    # Shading
    shade::Bool = false,
    shade_azimuth::Real = 315.0,
    shade_altitude::Real = 45.0,
    shade_blend::Real = 0.36,
    shade_exaggeration::Real = 1.5,
    # Contours
    contours::Bool = false,
    contour_levels::Union{Int, AbstractVector} = 10,
    contour_color = (:black, 0.5),
    contour_linewidth::Real = 0.6,
    contour_linestyle = :solid,
    contour_labels::Bool = false,
) where T

    cart = grid.cartesian
    cls  = grid.classification
    n_ann = length(grid.annular_grids)

    # --- Resolve annular field data ---
    ann_fields = AbstractMatrix[]
    if annular_data !== nothing
        ann_fields = annular_data
    elseif state !== nothing
        for k in 1:n_ann
            push!(ann_fields, annular_field(state, field_index, k))
        end
    end

    # --- Mask exterior ---
    cart_data = mask_exterior ? _mask_exterior(data, cls) : copy(data)

    # --- Auto color range ---
    cr = if colorrange !== nothing
        colorrange
    else
        _auto_colorrange(cart_data, ann_fields; symmetric = symmetric_colorrange)
    end

    # --- Resolve contour levels (shared by Cartesian + annular contours) ---
    cont_levels = contours ? _resolve_contour_levels(cr, contour_levels) : Float64[]

    cart_contour    = nothing
    annular_contour = []

    if shade
        # ============================================================
        # 2D heatmap + analytical hillshade (consistent across domains)
        # ============================================================
        hm = heatmap!(ax, cart.x, cart.y, cart_data;
                      colormap = colormap, colorrange = cr, colorscale = colorscale)

        # Auto-scale exaggeration so hillshade is visible by default
        data_range = cr[2] - cr[1]
        xy_range = max(cart.Lx, cart.Ly)
        auto_exag = data_range > 0 ? 0.3 * xy_range / data_range : 1.0
        eff_exag = shade_exaggeration * auto_exag

        # Cartesian hillshade overlay (dark semi-transparent image)
        dx = cart.x[2] - cart.x[1]
        dy = cart.y[2] - cart.y[1]
        hs, ambient = _hillshade_cartesian(cart_data, dx, dy;
                        azimuth = shade_azimuth, altitude = shade_altitude, exag = eff_exag)
        _shade_overlay!(ax, cart, data, hs; colormap=colormap, colorrange=cr, blend = shade_blend, ambient=ambient)

        # Cartesian contours: drawn over the shaded image but under the
        # annular overlay, so they only remain visible in the FAITHFUL zone.
        if !isempty(cont_levels)
            cart_contour = contour!(ax, cart.x, cart.y, cart_data;
                                    levels = cont_levels,
                                    color = contour_color,
                                    linewidth = contour_linewidth,
                                    linestyle = contour_linestyle,
                                    labels = contour_labels)
        end

        # Annular fields with per-quad hillshade-modulated colors
        ann_polys = []
        if show_annular && !isempty(ann_fields)
            for k in 1:n_ann
                p = _draw_annular_field_shaded!(ax, grid.annular_grids[k], ann_fields[k];
                        colormap = colormap, colorrange = cr,
                        azimuth = shade_azimuth, altitude = shade_altitude,
                        exag = eff_exag, blend = shade_blend)
                push!(ann_polys, p)
            end
        end

        # Annular contours (sit on top of the annular fields).
        if !isempty(cont_levels) && show_annular && !isempty(ann_fields)
            for k in 1:n_ann
                c = _draw_annular_contours!(ax, grid.annular_grids[k], ann_fields[k],
                                            cont_levels;
                                            color = contour_color,
                                            linewidth = contour_linewidth,
                                            linestyle = contour_linestyle)
                c !== nothing && push!(annular_contour, c)
            end
        end

        # Boundary curves on top
        bdy_lines = []
        if show_boundary
            for k in 1:n_ann
                l = _draw_boundary!(ax, grid.annular_grids[k];
                                    color = boundary_color, linewidth = boundary_linewidth)
                push!(bdy_lines, l)
            end
        end

        ax.aspect = DataAspect()
    else
        # ============================================================
        # 2D heatmap rendering (Axis)
        # ============================================================
        hm = heatmap!(ax, cart.x, cart.y, cart_data;
                      colormap = colormap, colorrange = cr, colorscale = colorscale)

        # Cartesian contours: drawn directly above the heatmap; the annular
        # overlay (added next) covers them in the annular zone, so they are
        # effectively visible only in the FAITHFUL zone.
        if !isempty(cont_levels)
            cart_contour = contour!(ax, cart.x, cart.y, cart_data;
                                    levels = cont_levels,
                                    color = contour_color,
                                    linewidth = contour_linewidth,
                                    linestyle = contour_linestyle,
                                    labels = contour_labels)
        end

        ann_polys = []
        if show_annular && !isempty(ann_fields)
            for k in 1:n_ann
                p = _draw_annular_field!(ax, grid.annular_grids[k], ann_fields[k];
                                         colormap = colormap, colorrange = cr,
                                         colorscale = colorscale)
                push!(ann_polys, p)
            end
        end

        # Annular contours (on top of the annular fields).
        if !isempty(cont_levels) && show_annular && !isempty(ann_fields)
            for k in 1:n_ann
                c = _draw_annular_contours!(ax, grid.annular_grids[k], ann_fields[k],
                                            cont_levels;
                                            color = contour_color,
                                            linewidth = contour_linewidth,
                                            linestyle = contour_linestyle)
                c !== nothing && push!(annular_contour, c)
            end
        end

        bdy_lines = []
        if show_boundary
            for k in 1:n_ann
                l = _draw_boundary!(ax, grid.annular_grids[k];
                                    color = boundary_color, linewidth = boundary_linewidth)
                push!(bdy_lines, l)
            end
        end

        ax.aspect = DataAspect()
    end

    return (; heatmap = hm, annular_polys = ann_polys, boundary_lines = bdy_lines,
              cart_contour = cart_contour, annular_contours = annular_contour,
              levels = cont_levels, colorrange = cr)
end

"""
    plot_field(grid::CompositeGrid, data::AbstractMatrix; kwargs...) -> Figure

Plot a scalar field on the composite grid. Creates a new `Figure` with optional
colorbar and zoom inset. All keyword arguments from `plot_field!` are supported,
plus:

- `colorbar=true`: show a colorbar
- `colorbar_label=""`: colorbar label (supports `L"..."` LaTeX strings)
- `title=""`: axis title
- `size=(600, 500)`: figure size in pixels
- `shade=false`: enable 3D lighting via Makie's `LScene` + `surface!`
- `shade_azimuth=315.0`: light direction in degrees (0=North, 90=East, 315=NW)
- `shade_altitude=45.0`: light elevation above horizon in degrees
- `shade_blend=0.5`: shade intensity (0=flat, 1=dramatic)
- `inset=nothing`: zoom inset (2D mode only) as a `NamedTuple` with fields:
  - `xlim`: `(xmin, xmax)` for the zoomed region
  - `ylim`: `(ymin, ymax)` for the zoomed region
  - `position`: `(left, bottom, width, height)` in relative figure coordinates
  - `border_color`: color of the zoom rectangle (default `:gray40`)
"""
function plot_field(grid::CompositeGrid{T}, data::AbstractMatrix{T};
    colorbar::Bool = true,
    colorbar_label::AbstractString = "",
    title::AbstractString = "",
    size::Tuple{Int,Int} = (600, 500),
    # Shading (consumed here; shade_exaggeration passes through to plot_field!)
    shade::Bool = false,
    shade_azimuth::Real = 315.0,
    shade_altitude::Real = 45.0,
    shade_blend::Real = 0.36,
    # Zoom inset
    inset::Union{Nothing, NamedTuple} = nothing,
    kwargs...
) where T

    fig = Figure(; size = size)
    ax = Axis(fig[1, 1]; aspect = DataAspect(), title = title)
    result = plot_field!(ax, grid, data; shade = shade,
                         shade_azimuth = shade_azimuth, shade_altitude = shade_altitude,
                         shade_blend = shade_blend, kwargs...)

    if colorbar
        Colorbar(fig[1, 2], result.heatmap; label = colorbar_label)
    end

    if inset !== nothing
        _add_inset!(fig, ax, grid, data, result.colorrange, inset;
                    shade = shade, shade_azimuth = shade_azimuth,
                    shade_altitude = shade_altitude, shade_blend = shade_blend,
                    kwargs...)
    end

    return fig
end

# ======================================================================
#  Section 4: Zoom Inset
# ======================================================================

function _add_inset!(fig, main_ax, grid, data, colorrange, inset; kwargs...)
    xlim = inset.xlim
    ylim = inset.ylim
    pos = get(inset, :position, (0.55, 0.55, 0.4, 0.4))
    border_color = get(inset, :border_color, :gray40)

    # Create inset axis using BBox in pixel coordinates
    fig_size = fig.scene.viewport[].widths
    bbox = BBox(
        pos[1] * fig_size[1], (pos[1] + pos[3]) * fig_size[1],
        pos[2] * fig_size[2], (pos[2] + pos[4]) * fig_size[2]
    )
    inset_ax = Axis(fig; bbox = bbox,
                    xticklabelsize = 7, yticklabelsize = 7,
                    xtickalign = 1.0, ytickalign = 1.0,
                    xticksize = 3, yticksize = 3,
                    xgridvisible = false, ygridvisible = false)

    # Plot field into inset (override colorrange to match main)
    plot_field!(inset_ax, grid, data;
                colorrange = colorrange, kwargs...)
    xlims!(inset_ax, xlim...)
    ylims!(inset_ax, ylim...)

    # Draw zoom rectangle on main axis
    rect_x = [xlim[1], xlim[2], xlim[2], xlim[1], xlim[1]]
    rect_y = [ylim[1], ylim[1], ylim[2], ylim[2], ylim[1]]
    lines!(main_ax, rect_x, rect_y;
           color = border_color, linewidth = 1.5, linestyle = :dash)

    return inset_ax
end

# ======================================================================
#  Section 5: plot_grid! and plot_grid
# ======================================================================

"""
    plot_grid!(ax, grid::CompositeGrid; kwargs...)

Visualize the composite grid structure into an existing `Axis`. Shows point
classification, annular grid lines (radial and azimuthal), and boundary curves.

# Keyword arguments
- `show_classification=true`: color Cartesian points by category
- `show_annular_lines=true`: draw annular grid lines
- `show_boundary=true`: draw boundary curves
- `exterior_color=:gray90`: color for EXTERIOR points
- `faithful_color=:cornflowerblue`: color for FAITHFUL points
- `annular_bdy_color=:orange`: color for ANNULAR_BOUNDARY points
- `annular_ifc_color=:green`: color for ANNULAR_INTERFACE points
- `radial_color=(:royalblue, 0.3)`: color for radial grid lines
- `azimuthal_color=(:orange, 0.3)`: color for azimuthal grid lines
- `line_width=0.5`: grid line width
- `boundary_color=:black`: boundary curve color
- `boundary_linewidth=2.0`: boundary curve width
"""
function plot_grid!(ax, grid::CompositeGrid{T};
    show_classification::Bool = true,
    show_annular_lines::Bool = true,
    show_boundary::Bool = true,
    exterior_color  = :gray90,
    faithful_color  = :cornflowerblue,
    annular_bdy_color = :orange,
    annular_ifc_color = :green,
    radial_color    = (:royalblue, 0.3),
    azimuthal_color = (:orange, 0.3),
    line_width::Real = 0.5,
    boundary_color    = :black,
    boundary_linewidth::Real = 2.0,
    kwargs...
) where T

    cart = grid.cartesian
    cls  = grid.classification

    # --- Classification scatter ---
    if show_classification
        for (cat, col) in [(EXTERIOR, exterior_color), (FAITHFUL, faithful_color),
                           (ANNULAR_BOUNDARY, annular_bdy_color),
                           (ANNULAR_INTERFACE, annular_ifc_color)]
            xs = T[]
            ys = T[]
            for j in 1:cart.Ny, i in 1:cart.Nx
                if cls.category[i, j] == cat
                    push!(xs, cart.x[i])
                    push!(ys, cart.y[j])
                end
            end
            if !isempty(xs)
                scatter!(ax, xs, ys; color = col, markersize = 2,
                         label = string(cat))
            end
        end
    end

    # --- Annular grid lines ---
    if show_annular_lines
        for ag in grid.annular_grids
            X, Y = ag.metric.X, ag.metric.Y
            Ntheta, M_rad = size(X)

            skip = max(1, Ntheta ÷ 32)
            for i in 1:skip:Ntheta
                lines!(ax, X[i, :], Y[i, :];
                       color = radial_color, linewidth = line_width)
            end

            for j in 1:M_rad
                lines!(ax, vcat(X[:, j], X[1:1, j]), vcat(Y[:, j], Y[1:1, j]);
                       color = azimuthal_color, linewidth = line_width)
            end
        end
    end

    # --- Boundary curves ---
    if show_boundary
        for ag in grid.annular_grids
            _draw_boundary!(ax, ag; color = boundary_color, linewidth = boundary_linewidth)
        end
    end

    ax.aspect = DataAspect()
    return nothing
end

"""
    plot_grid(grid::CompositeGrid; kwargs...) -> Figure

Visualize the composite grid structure. Creates a new `Figure`.
All keyword arguments from `plot_grid!` are supported, plus:

- `title="Composite Grid"`: axis title
- `size=(600, 600)`: figure size
- `legend=true`: show legend with point categories
"""
function plot_grid(grid::CompositeGrid;
    title::AbstractString = "Composite Grid",
    size::Tuple{Int,Int} = (600, 600),
    legend::Bool = true,
    exterior_color  = :gray90,
    faithful_color  = :cornflowerblue,
    annular_bdy_color = :orange,
    annular_ifc_color = :green,
    kwargs...
)
    fig = Figure(; size = size)
    ax  = Axis(fig[1, 1]; aspect = DataAspect(), title = title)
    plot_grid!(ax, grid; exterior_color = exterior_color, faithful_color = faithful_color, annular_bdy_color = annular_bdy_color, annular_ifc_color = annular_ifc_color, kwargs...)
    if legend
        Legend(fig[1, 2], 
        [PolyElement(color=exterior_color), PolyElement(color=faithful_color),
        PolyElement(color=annular_bdy_color), PolyElement(color=annular_ifc_color)],
       ["Exterior", "Faithful", "Annular (interface)", "Annular (boundary)"])
    end
    return fig
end

# ======================================================================
#  Section 6: plot_state
# ======================================================================

"""
    plot_state(grid::CompositeGrid, state::PDEState; kwargs...) -> Figure

Plot all (or selected) fields in a `PDEState` as a row of panels. Each panel
uses `plot_field!` with Cartesian heatmap + annular overlay. Field names are
auto-converted to LaTeX titles (e.g., `:phi` → `\$\\phi\$`).

# Keyword arguments
- `fields=nothing`: vector of field indices to plot (default: all)
- `titles=nothing`: custom title strings for each panel
- `panel_size=(350, 300)`: size per panel in pixels
- `colorbar=true`: show individual colorbars
- All `plot_field!` kwargs are forwarded to each panel
"""
function plot_state(grid::CompositeGrid{T}, state::PDEState{T};
    fields::Union{Nothing, Vector{Int}} = nothing,
    titles::Union{Nothing, Vector{<:AbstractString}} = nothing,
    panel_size::Tuple{Int,Int} = (350, 300),
    colorbar::Bool = true,
    kwargs...
) where T

    layout = state.layout
    field_ids = fields !== nothing ? fields : collect(1:layout.n_fields)
    n_panels = length(field_ids)

    fig_w = panel_size[1] * n_panels + (colorbar ? 60 : 0)
    fig = Figure(; size = (fig_w, panel_size[2]))

    for (col, fi) in enumerate(field_ids)
        ttl = if titles !== nothing && col <= length(titles)
            titles[col]
        elseif fi <= length(layout.field_names)
            _symbol_to_latex(layout.field_names[fi])
        else
            "Field $fi"
        end

        ax = Axis(fig[1, col]; aspect = DataAspect(), title = ttl)
        cart_data = fourier_field(state, fi)

        result = plot_field!(ax, grid, cart_data;
                             state = state, field_index = fi,
                             kwargs...)

        if colorbar
            Colorbar(fig[1, col][1, 2], result.heatmap; width = 10)
        end
    end

    return fig
end

end # module ApodizedPDEsMakieExt
