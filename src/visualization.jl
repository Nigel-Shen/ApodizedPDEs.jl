# --------------------------------------------------------------------------
# Visualization API (function stubs)
#
# The methods live in the package extension `ext/ApodizedPDEsMakieExt.jl`,
# which Julia loads automatically once CairoMakie is loaded:
#
#     using ApodizedPDEs, CairoMakie
#
# Without CairoMakie these functions have no methods, and calling them raises
# a MethodError with a hint (see `__init__` in ApodizedPDEs.jl).
# --------------------------------------------------------------------------

"""
    publication_theme(; fontsize=10, font, size=(504, 360), figure_padding=8, kwargs...)

Makie `Theme` for publication-quality figures. Requires `using CairoMakie`.
"""
function publication_theme end

"""
    plot_field!(ax, grid::CompositeGrid, data; kwargs...)

Plot a composite Fourier + annular field into an existing axis.
Requires `using CairoMakie`.
"""
function plot_field! end

"""
    plot_field(grid::CompositeGrid, data; kwargs...) -> Figure

Plot a composite Fourier + annular field in a new figure. Requires `using CairoMakie`.
"""
function plot_field end

"""
    plot_grid!(ax, grid::CompositeGrid; kwargs...)

Draw the Cartesian and annular grid structure into an existing axis.
Requires `using CairoMakie`.
"""
function plot_grid! end

"""
    plot_grid(grid::CompositeGrid; kwargs...) -> Figure

Draw the Cartesian and annular grid structure in a new figure.
Requires `using CairoMakie`.
"""
function plot_grid end

"""
    plot_state(grid::CompositeGrid, state::PDEState; kwargs...) -> Figure

Plot every field of a PDE state. Requires `using CairoMakie`.
"""
function plot_state end

const _PLOTTING_FUNCTIONS = (publication_theme, plot_field!, plot_field,
                             plot_grid!, plot_grid, plot_state)

function _plotting_error_hint(io, exc, argtypes, kwargs)
    if exc.f in _PLOTTING_FUNCTIONS &&
       isnothing(Base.get_extension(@__MODULE__, :ApodizedPDEsMakieExt))
        print(io, "\nPlotting functions need CairoMakie: run `using CairoMakie` first.")
    end
end
