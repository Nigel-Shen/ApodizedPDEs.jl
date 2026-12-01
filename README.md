# ApodizedPDEs.jl

Spectrally accurate solvers for time-dependent PDEs on irregular 2D domains, using the apodized spectral method.

ApodizedPDEs.jl places a uniform periodic Cartesian grid over the domain and fits a thin annular grid to each boundary curve. Fourier methods handle the Cartesian grid, Legendre–Fourier methods handle the annuli, and smooth Heaviside masks plus NUFFT interpolation couple the two. Boundary and interface conditions are enforced weakly.

<p align="center">
  <img src="docs/images/wave-lens.png" alt="Eight snapshots, from t = 0 to t = 2, of a wave pulse spreading, refracting and reflecting inside an ellipse" width="800">
</p>

<p align="center"><em>A Gaussian pulse in the ellipse (x/1.2)² + y² = 1 with a Dirichlet boundary.<br>
The wave speed c² = 1 + 2e<sup>−3(x² + y²)</sup> forms a fast lens at the centre. From <code>examples/wave_demo.ipynb</code>.</em></p>

## Features

- **Geometry**: any smooth closed curve given as a parametric function, with constant-speed reparameterization. Multiple curves, interior and exterior annuli, and multi-domain interface problems.
- **Automatic grid generation**: curve → annular domain → composite grid, with point classification on the Cartesian grid.
- **Solvers**:
  - linear advection (skew-symmetric form, upwind SAT);
  - first-order wave equation with Riemann-invariant SATs, interface problems, and spatially varying wave speed;
  - Klein–Gordon and sine-Gordon equations;
  - perfectly matched layers (PML) for open-boundary problems.
- **Time stepping**: allocation-free classical RK4 with stage-consistent boundary data.
- **Diagnostics**: quadrature-weighted error norms and energy tracking.
- **Performance**: batched NUFFT plans across all annuli, automatic FFTW/FINUFFT thread tuning, and optional GPU NUFFT through cuFINUFFT.
- **Visualization**: plots of composite fields, grids, and multi-field states with CairoMakie.

## Installation

ApodizedPDEs.jl is not in the General registry. Install it from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/Nigel-Shen/ApodizedPDEs.jl")
```

Requires Julia 1.11 or later. The core package depends on FFTW, FINUFFT and a few small libraries. Optional features become available when you load their trigger package:

| Feature | Load | Extension |
|---|---|---|
| Plotting (`plot_field`, `plot_grid`, `plot_state`, `publication_theme`) | `using CairoMakie` | `ApodizedPDEsMakieExt` |
| GPU NUFFT (`use_gpu_nufft=true`) | `using CUDA` | `ApodizedPDEsCUDAExt` |

## Quick start

Linear advection on a starfish-shaped domain:

```julia
using ApodizedPDEs
using CairoMakie

# Boundary curve: a five-armed starfish
starfish(s) = ((1.0 + 0.15cos(5s)) * cos(s),
               (1.0 + 0.15cos(5s)) * sin(s))
curve = fourier_boundary_curve(starfish, 256)

# Composite grid on [-2, 2]²; annulus resolution is chosen automatically
Lx, Ly, N = 4.0, 4.0, 128
grid = build_composite_grid(Lx, Ly, N, N, [curve], [INTERIOR_SIDE])

# Solver cache: masks, NUFFT plans, quadrature weights
cache = build_problem_cache(grid)

# One-field state
n_ann  = length(grid.annular_grids)
layout = PDEStateLayout(1, n_ann, [:u])
state  = PDEState(layout, grid)

# Initial condition
u0(x, y) = sinpi(x) * cospi(y)
u_F  = fourier_field(state, 1)
cart = grid.cartesian
for jy in 1:cart.Ny, ix in 1:cart.Nx
    u_F[ix, jy] = u0(cart.x[ix], cart.y[jy]) * cache.masks.active_cartesian[ix, jy]
end

# Time-step with RK4
ws   = RHSWorkspace(cache, 1)
rk4  = RK4Cache(state)
rhs! = (ds, s, t) -> advection_rhs!(ds, s, cache, ws, t; velocity=(1.0, 0.0))

dt = 1e-3
for _ in 1:100
    rk4_step!(state, rhs!, rk4, 0.0, dt)
end

# Plot
set_theme!(publication_theme())
fig = plot_field(grid, fourier_field(state, 1);
    state          = state,
    field_index    = 1,
    colorbar_label = L"u(x,y)",
    title          = "Advection on a starfish domain")
```

## Examples

The [`examples/`](examples) folder has Jupyter notebooks with their own environment. Instantiate it once:

```bash
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
```

| Notebook | Topic |
|---|---|
| `grid_demo.ipynb` | Boundary curves, annular grids, point classification |
| `operators_demo.ipynb` | Fourier and annular differentiation, interpolation |
| `heaviside_demo.ipynb` | Smooth step functions and domain masks |
| `visualization_demo.ipynb` | Plotting helpers |
| `advection_demo.ipynb` | Linear advection, interior and exterior problems |
| `wave_demo.ipynb` | Wave equation |
| `wave_interface_demo.ipynb` | Wave equation across a material interface |
| `wave_gyroid_domain_demo.ipynb` | Wave equation on a domain with a staggered lattice of pill-shaped boundaries |
| `wave_scaling_demo.ipynb` | Cost of `wave_rhs!` versus Cartesian resolution |
| `gordon_demo.ipynb` | Klein–Gordon and sine-Gordon equations |
| `sine_gordon_interface_demo.ipynb` | Sine-Gordon across a transparent interface |

Each notebook writes its figures and data to `output/<notebook name>/`.

## Documentation

[`docs/API.md`](docs/API.md) lists every exported type and function. Docstrings are available in the REPL with `?name`.

## How it works

The solver is built in layers. Each layer depends only on the layers below it.

```
Grid          parametric curve → FourierBoundaryCurve → AnnularDomain → AnnularGrid
              + CartesianSpec → CompositeGrid
Operators     Fourier and annular differentiation, NUFFT interpolation, SAT penalties
Heaviside     DPSS smooth step → domain masks
Time stepping PDEState + RK4
Solvers       ProblemCache → advection_rhs! / wave_rhs! / gordon_rhs!
```

**Annular grids** use an Nθ × M layout (azimuthal × radial). Reference coordinates are ξ ∈ [-1, 1] (radial, Legendre–Gauss) and η ∈ [0, 2π) (azimuthal, Fourier). The physical position is X(ξ, η) = X_curve(η) + r(ξ) n(η). An `INTERIOR_SIDE` annulus lies inside its curve, with the boundary at ξ = +1. An `EXTERIOR_SIDE` annulus lies outside, with the boundary at ξ = -1.

**Point classification.** Each Cartesian point is labelled

- `EXTERIOR`: outside the domain, not computed;
- `FAITHFUL`: inside the domain and away from boundaries, handled by the Fourier discretization;
- `ANNULAR_BOUNDARY` / `ANNULAR_INTERFACE`: inside an annulus, on its boundary or interface side.

Classification screens points with winding numbers on shifted polygons, then finds accurate (s, r) coordinates by batched Newton iteration seeded from a spatial hash.

### Performance defaults

Three setup choices are on by default. Each can be turned off with a keyword.

| Default | Where | Opt out |
|---|---|---|
| Legendre basis matrices, metrics, face metrics and quadrature weights are assembled in `Double64` and rounded to `Float64`. This removes the O(M²·eps) roundoff of `Float64` Legendre operators. | `build_composite_grid`, `LegendreGaussBasis`, `AnnularGrid`, `compute_metric` | `setup_precision=Float64` |
| FFTW and FINUFFT thread counts are timed on a warmed transfer cycle over `(1, 2, 4, 8)`, capped by the CPU budget. The fewest threads within 5% of the fastest are kept. | `build_problem_cache` (`cache.thread_tuning`) | `threads=1`, `threads=8` or `threads=(fftw=1, nufft=4)` |
| NUFFT oversampling `σ = auto_upsampfac(tol, Nx, Ny)`: 1.6 for `tol < 1e-9` with at least 256 points per direction, 1.25 for `tol ≥ 1e-9`. FINUFFT's internal FFT uses `FFTW.MEASURE`. | `build_problem_cache`, `build_batched_interpolation` | `upsampfac=nothing` |

Julia and BLAS thread counts are left to you. The global FFTW planner setting is not changed.

## Development

Run the test suite:

```bash
julia --project -e 'using Pkg; Pkg.test()'
```

Benchmarks live in [`benchmarks/`](benchmarks) with their own environment:

```bash
julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
```

Notebooks are committed without outputs. To strip outputs automatically, enable the clean filter once per clone (use `python` if that is your interpreter's name):

```bash
git config filter.strip-notebook-outputs.clean "python3 scripts/strip_notebook_outputs.py"
```

## License

ApodizedPDEs.jl is released under the [MIT License](LICENSE).
