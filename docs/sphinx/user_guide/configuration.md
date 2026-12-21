# Configuration reference

% Written from the code that reads each key (dimswe/, run_model.py, plot_model.py) and the commented
% example cfgs in the repository root. When adding or changing a cfg key, update this page too.

Every simulation is described by one YAML file (a *cfg*), passed to `run_model.py` and `plot_model.py`.
The file is a set of top-level **blocks**, each a mapping of keys:

```yaml
model:
 type: metriplectic
 poisson_bracket: cf
 hamiltonian: mtswe
 forcing_terms: []
 tracer_names: []
 dg_tracer_names: []

mesh:
 type: rectangle-periodic
 nx: 32
 ny: 32
```

The example cfgs in the repository root (see {doc}`../getting_started`) are good starting points; their
comments list the common alternatives.

In the tables below:

- **Default** is the value used when the key is absent. *required* means the code reads the key without a
  default whenever that code path runs, so leaving it out raises a `KeyError`.
- Lengths and times are in the units of the chosen initial condition or problem (for example metres and
  seconds for the 5000 km double vortex).

Workflow specs (parameter sweeps, batch runs, comparisons, optimization jobs) are separate YAML files with
their own blocks (`runs`, `fixed`, `parameters`, `optimizer`, `truth`, …); they are documented in
{doc}`workflows`.

## Which blocks a model uses

| Block | Shallow-water models (`advdens-cf-h1`, `metriplectic`) | Advection (`advection`) | Elliptic models (`elliptic`, `elliptic-eigen`) |
| --- | --- | --- | --- |
| {ref}`cfg-model` | yes | yes ({ref}`cfg-advection`) | yes (only `type`) |
| {ref}`cfg-mesh` | yes | yes | yes |
| {ref}`cfg-spatial-discretization` | yes | yes | yes |
| {ref}`cfg-timestepping` | yes | yes | no |
| {ref}`cfg-output` | yes | yes | yes |
| {ref}`cfg-plot` | `plot_model.py` only | `plot_model.py` only | no |
| {ref}`cfg-initial-conditions` | yes | yes ({ref}`cfg-advection-ics`) | no |
| {ref}`cfg-hyperviscosity`, {ref}`cfg-threewayphysics`, {ref}`cfg-neuralthreewayphysics` | when listed in `model.forcing_terms` | no | no |
| {ref}`cfg-neural-hamiltonian` | with `model.hamiltonian` `tswe-nn` or `mtswe-nn` | no | no |
| {ref}`cfg-elliptic` | no | no | yes |
| {ref}`cfg-elliptic-problem` | no | no | yes (optional) |

(cfg-model)=
## `model`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `type` | string | *required* | `advdens-cf-h1`: H1 curl-form formulation (CG velocity). `metriplectic`: CF or LP formulation, chosen by `poisson_bracket`. `advection`: linear advection of differential forms by a prescribed velocity ({ref}`cfg-advection`). `elliptic`: Hodge Laplacian problem. `elliptic-eigen`: Hodge Laplacian eigenproblem. |
| `hamiltonian` | string | *required* (time-dependent) | `tswe` (thermal shallow water) or `mtswe` (moist thermal shallow water). `tswe-nn` and `mtswe-nn` (`metriplectic` only, Firedrake main): the same with a learned potential or internal energy, configured by {ref}`cfg-neural-hamiltonian`. |
| `poisson_bracket` | string | *required* (`metriplectic`) | `cf` (curl form, $H(\mathrm{div})$ velocity) or `lp` (Lie–Poisson, DG momentum). Ignored by `advdens-cf-h1`. |
| `forcing_terms` | list of strings | *required* (time-dependent) | Terms outside the geometric-mechanics framework, in any combination: `hyperviscosity`, `threewayphysics` (moist physics, `mtswe` only), `neuralthreewayphysics` (moist physics with learned rates, `mtswe` only, Firedrake main), `dg1limiter` (upwind DG transport of the DG densities and tracers; H1 formulation). Each needs its block below. |
| `tracer_names` | list of strings | *required* (time-dependent) | Names of additional advected tracers (for example `[T1, T2]`). Each needs an entry in `initial-conditions.tracer_init_conds`. |
| `dg_tracer_names` | list of strings | *required* (time-dependent) | Names of additional DG tracers (H1 formulation; use `[]` otherwise), with entries in `initial-conditions.dg_tracer_init_conds`. |
| `tracer_degrees` | mapping | `{}` | CF/LP only. Form degree `k` (0 to the dimension) of tracers in `tracer_names`; tracers not listed are densities (degree = dimension, DG). Other degrees live in the conforming space of `k`-forms: CG for 0-forms, H(div) or H(curl) for 2D 1-forms, H(curl)/H(div) for 3D 1-/2-forms. 0-forms are transported by centred Galerkin advection (no upwinding). Non-density tracers get an `l2norm_<name>` statistic instead of `total_<name>` and positivity. Rejected by `advdens-cf-h1`. |
| `tracer_complexes` | mapping | `{}` | CF/LP only, 2D 1-form tracers only: `curl-div` (default, H(div)) or `grad-curl` (H(curl)). |
| `boundary_conditions` | mapping | `{}` | CF/LP only, non-periodic meshes: one entry per mesh face (`left`, `right`, `bottom`, `top`, `back`, `front`; `inner`/`outer` on radial meshes) with `natural` or `essential`. Every face needs one; fully periodic meshes take none. `natural` faces get weak inflow/outflow terms with data from the initial condition (no normal velocity in the data = wall). `essential` is rejected for LP (its variables have no trace); for CF it is a wall ($v\cdot n = F\cdot n = 0$), and the initial condition must have no normal velocity there (open essential faces raise `NotImplementedError`). Rejected by `advdens-cf-h1`. See {ref}`metri-boundaries`. |
| `boundary_data` | string | `initial-condition` | Data of the natural faces: `initial-condition` (the initial condition at the current time) or `homogeneous` (the interior state: extrapolation). |

(cfg-advection)=
### `model` keys of the advection model

`model.type: advection` ({doc}`../theory/advection`) ignores the shallow-water keys above
(`hamiltonian`, `poisson_bracket`, `tracer_*`) and reads:

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `quantities` | list | *required* | One mapping per advected form: `name` (an identifier, not `u`, `velocity`, `div_velocity` or `t`), `degree` (0 to the dimension; default the dimension, a density), `complex` (2D 1-forms: `curl-div` = H(div), default, or `grad-curl` = H(curl)), `index_set` (the directions of the constant form $dx^I$ that shapes a `0 < k < dim` form; default the first `k`), `bundle` (`S`, default, or `CV` for a covector-valued top form in DGV; `VV` is not implemented) and `direction` (the constant covector of a `CV` form; default $e_x$). A bare string is a density. |
| `velocity_space` | string | `hdiv` | `hdiv` (H(div)) or `dgv` (vector DG). |
| `velocity_mode` | string | `auto` | `fixed` (one projection at $t_0$, steady velocities only), `aux` (an auxiliary variable: the velocity at every stage time) or `auto` (`fixed` if the velocity is steady). |
| `forcing_terms` | list | `[]` | Must be empty. |
| `boundary_conditions` | mapping | `{}` | Non-periodic meshes: every face `natural` (inflow data from the initial condition at the current time, outflow the interior value); `essential` is rejected. |
| `boundary_data` | string | `initial-condition` | `initial-condition` or `homogeneous` (the interior values). |

(cfg-mesh)=
## `mesh`

`type` selects the mesh. The size of a box mesh is **not** set here: it comes from the initial condition
(time-dependent models, see {ref}`cfg-initial-conditions`) or from `elliptic-problem.Lx`,
`Ly`, `Lz` (elliptic models). The `unit-*` types always use the unit box.

| `type` | Dim | Notes |
| --- | --- | --- |
| `line`, `rectangle`, `box` | 1, 2, 3 | Bounded boxes. Bounded lines and rectangles are centred on the domain centre; boxes and anything periodic start at the origin. |
| `line-periodic`, `rectangle-periodic`, `box-periodic` | 1, 2, 3 | Periodic in every direction (override with `periodic_directions`). |
| `unit-interval`, `unit-square`, `unit-cube`, `periodic-unit-interval`, `periodic-unit-square`, `periodic-unit-cube` | 1, 2, 3 | Unit boxes (Firedrake's convenience meshes). |
| `square`, `periodic-square`, `cube` | 2, 3 | Aliases of the box types. |
| `tensor-rectangle`, `tensor-box` | 2, 3 | Graded boxes from explicit coordinates `x_coords`, `y_coords`, `z_coords` (each ≥ 2 strictly increasing values). |
| `unit-disk`, `unit-ball` | 2, 3 | Simplicial only (`simplicial_cells: true`); face `outer`. |
| `annulus` | 2 | Faces `inner`, `outer`. |
| `icosahedral-sphere`, `octahedral-sphere` | 2 (in 3D) | Immersed surfaces; simplicial only. |
| `cubed-sphere` | 2 (in 3D) | Immersed surface; quadrilateral only. |
| `torus`, `cylinder-surface` | 2 (in 3D) | Immersed surfaces; the cylinder has faces `bottom`, `top`. |
| `file` | from file | Reads `meshfile`. |

Disks, annuli, balls, surfaces and file meshes are mainly used by the elliptic models.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `type` | string | *required* | See the table above. |
| `nx`, `ny`, `nz` | int | *required* (box types, by dimension) | Cells per direction. With `refinement_levels`, the coarsest level. |
| `periodic_directions` | list or string | from `type` | Box meshes only. Overrides the periodicity of `type`: a list such as `[x]`, a single name, `all`/`both`, or `none`/`[]`. Partial periodicity is not available in 1D. |
| `simplicial_cells` | bool | `false` | Triangles/tetrahedra instead of quadrilaterals/hexahedra. Must match the FEEC family (`P-`, `P+` need `true`; `Q`, `S` need `false`). 3D `Q` meshes are extruded hexahedra. |
| `diagonal` | string | Firedrake's default | Diagonal direction of simplicial box meshes, passed to Firedrake (for example `crossed`). |
| `refinement_levels` | int | `0` | Builds a mesh hierarchy with this many uniform refinements (needed by the elliptic solver `riesz-gmg`). Curved and surface meshes snap refined vertices to the exact geometry. Not for `tensor-*` or `file`. |
| `x_coords`, `y_coords`, `z_coords` | list of floats | *required* (`tensor-*`) | Vertex coordinates per direction. |
| `refinement` | int | `3` (disk, spheres), `2` (ball) | Firedrake refinement level of disks, balls and spheres. |
| `radius` | float | `1.0` | Sphere and cylinder radius. |
| `degree` | int | `1` | Coordinate degree of sphere meshes. |
| `inner_radius`, `outer_radius` | float | `0.5`, `1.0` | Annulus radii. |
| `nr`, `nt` | int | `nx` or 4, `4 * nr` | Annulus: radial and angular cells. |
| `R`, `r`, `nR`, `nr` | float, float, int, int | `2.0`, `0.5`, `16`, `8` | Torus: major and minor radius, cells around each. |
| `nr`, `nl`, `height` | int, int, float | `16`, `4`, `1.0` | Cylinder surface: angular cells, layers, height. |
| `meshfile` | path | *required* (`file`) | Mesh file read by Firedrake's `Mesh`. |
| `scale_center_meshfile_coords` | bool | `false` | Currently has no effect. |

`mesh.dim` is set by the code from the mesh type; do not set it in the cfg.

(cfg-spatial-discretization)=
## `spatial-discretization`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `order` | int | *required* | Polynomial order $r$ of the finite element spaces. |
| `family` | string | *required* | FEEC family: `Q` (tensor product), `P-` / `P+` (simplicial trimmed / full polynomials), `S` (serendipity, 2D, $r\ge2$). `S-` is defined but rejected. See [the discrete spaces](../theory/hodge_laplacian.md#discrete-spaces) for the elements. |
| `lump_mass` | bool | `false` | Lumped (Gauss–Lobatto–Legendre) mass matrices; `Q` family only, and not for elliptic models. |
| `quadrature_degree` | int | $3r$ | Without `lump_mass`: the one quadrature degree of every cell and facet integral of the model (brackets, functional-derivative projections, mass matrices, energy). A single rule for all forms keeps the brackets' energy conservation exact; the default is exact for the cubic polynomial terms. Ignored with `lump_mass: true` (the GLL rule is used). |
| `alpha_s` | float | *required* (CF, LP, `dg1limiter`) | Upwinding weight of the facet terms in the transport operators: `1` is full upwinding, `0` central fluxes. |
| `upwind_switch` | string | `tanh` | CF/LP: the switch $s$ of the upwind weight $\alpha_s\, s(v\cdot n)$: `tanh` ($\tanh(x/\delta)$), `algebraic` ($x/\sqrt{x^2+\delta^2}$), or `sign` (classical, non-differentiable upwinding). The smooth switches make the adjoints and Hessian-vector products exact also where $v\cdot n$ vanishes. See {ref}`metri-upwind-switch`. (`dg1limiter` always uses `sign`.) |
| `upwind_width` | float | `0.01` | The fixed velocity scale $\delta > 0$ of the smooth switches, in the model's velocity units. Ignored for `sign`. |
| `upwind_v` | bool | *required* (CF) | `true`: the vorticity term uses the upwinded velocity on facets. `false`: the potential vorticity `q` is an auxiliary variable (2D and 3D), with a state-dependent left-hand side whose solves are reassembled every time (slower). |
| `boundary_quadrature_degree` | int | `2 * order + 2` | CF/LP with `model.boundary_conditions`: quadrature degree of the natural-face integrals. It is fixed (not estimated) so that every boundary term, inside the bracket or in the `boundary_flux_<dens>` statistics, uses the same rule; the statistics then equal the bracket's mass rate to round-off. |
| `well_balanced_init` | bool | `true` (CF, LP) | CF/LP with `tswe` or `mtswe`: initialize $h$ from the analytic free surface minus the discrete (CG-interpolated) topography, $h + B - b$, and rescale $S$, `Qv`, `Qc` and `Qr` with the new depth, so a lake at rest is discretely steady to round-off (to the solver tolerance with iterative auxiliary solves). It changes $h$ by $P(B - b)$ and nothing without topography. `false` projects the analytic fields as before. Rejected for `advdens-cf-h1`. See {ref}`tswe-well-balanced`. |
| `use_split_form` | mapping | *required* (`advdens-cf-h1`) | One bool per advected density of the H1 formulation (`h`, `S`, tracers, DG tracers): `true` uses the split (skew-symmetric) form of its advection terms. |

(cfg-timestepping)=
## `timestepping`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `method` | string | *required* | An explicit Runge–Kutta method — classical `Euler`, `RK4`; SSP `SSPRK22`, `SSPRK33`, `SSPRK43`, `SSPRK53`, `SSPRK63`, `SSPRK93`, `SSPRK54`, `SSPRK104`; Kinnmark–Gray `KG32`, `KG52`, `KG53`, `KG64`; SSP Kinnmark–Gray `SSPKG32`, `SSPKG32P`, `SSPKG52`, `SSPKG52P`, `SSPKG53`, `SSPKG53P`, `SSPKG64`, `SSPKG64P` (stability and SSP limits: {ref}`ts-stability`) — or `LieSplit` (composition, configured by the three lists below). `SSPRK3` was renamed `SSPRK33`; the old name is an error. |
| `dt_type` | string | *required* | `direct`: use `dt`. `cfl` computes `dt = cfl_const * spacing / max wave speed` once, from the initial condition (see {ref}`cfg-cfl`). |
| `dt` | float | *required* | Time step (also used by `threewayphysics` as its relaxation time). |
| `num_steps` | int | *required* | Number of time steps. |
| `cfl_const` | float | *required* (`cfl`) | CFL number (of the cells for `advection`, of the nodes for the shallow-water models; see {ref}`cfg-cfl`). |
| `timestepper_list` | list of strings | *required* (`LieSplit`) | One Runge–Kutta method per split stage (any `method` name except `LieSplit`). |
| `termlist` | list | *required* (`LieSplit`) | The terms each stage advances: `model` (the Hamiltonian dynamics) or forcing-term names, one name or a list per stage. |
| `subcycle_list` | list of ints | *required* (`LieSplit`) | Substeps per stage within one step. |
| `reuse_stages` | bool | `true` | `LieSplit`: keep stage values for the adjoint and second-order sweeps instead of solving them again. |

Example (from `mtswe-h1.cfg`): dynamics with two RK4 substeps, then hyperviscosity, then DG1 transport with
two SSPRK43 substeps.

```yaml
timestepping:
 method: LieSplit
 dt_type: direct
 dt: 400
 num_steps: 1000
 termlist: [[model,], [hyperviscosity,], [dg1limiter,]]
 timestepper_list: [RK4, Euler, SSPRK43]
 subcycle_list: [2, 1, 2]
```

(cfg-cfl)=
### CFL time step

With `dt_type: cfl`, `run_model.py` sets `dt = cfl_const * spacing / max wave speed` once, before the
time loop, from the initial condition at $t_0$ (the step is fixed for the whole run, so leave room for
faster flow later). The cell spacing is the uniform spacing of a periodic box mesh, or the smallest cell
diameter otherwise. The models choose the spacing and the speed:

| Model | Spacing | Maximum wave speed |
| --- | --- | --- |
| `advection` | cell spacing | $\max\lvert u\rvert$ of the prescribed velocity (sampled over its period) |
| `advdens-cf-h1`, `metriplectic` (`tswe`, `mtswe`) | node spacing: cell spacing / `order` (as for `hyperviscosity`) | $\max(\lvert v\rvert + \sqrt{S})$, the fastest characteristic speed of thermal shallow water |

For the shallow-water models, $S = hs$ is the depth-weighted buoyancy, so $\sqrt{S} = \sqrt{s h}$ is the
gravity-wave speed (see {py:mod}`dimswe.wavespeeds`). The speeds are sampled at the equispaced nodes (including the vertices) of
a DG space of the model's order and reduced over all MPI ranks. The computed `dt` also replaces `dt` as the
relaxation time of `threewayphysics`. For example, the double vortex of `mtswe-h1.cfg` (50 × 50 cells of
100 km, order 3, $\max\lvert v\rvert \approx 19$ m/s, $\max\sqrt{S} \approx 87$ m/s, together
$\approx 103$ m/s) with `cfl_const: 0.5` gets `dt` ≈ 160 s. (Its `dt: 400` with two RK4 substeps for the
dynamics is a node CFL number of about 0.62 per substep.) Note that `dt` is the step of the whole
`LieSplit` composition, so with `subcycle_list` the substeps are smaller than `dt`.

(cfg-output)=
## `output`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `outfile_name` | path | *required* | Output path without extension, relative to the working directory: writes `<outfile_name>.h5` (checkpoint, read by `plot_model.py` and the workflows) and `<outfile_name>.pvd` (VTK). |
| `output_freq` | int | *required* (time-dependent) | Write fields every this many steps. |
| `stat_freq` | int | *required* (time-dependent) | Compute statistics (energy, mass, …) every this many steps. |
| `output_aux_vars` | bool | *required* | Also write (and plot) the auxiliary variables. |
| `loglevel` | int | *required* | `0` prints setup and progress messages, `1` or more also prints every time step. |

(cfg-plot)=
## `plot`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `static_plots` | bool | *required* (time-dependent, `plot_model.py`) | Also write a PNG of every field at every output step (movies are always written). |

(cfg-initial-conditions)=
## `initial-conditions`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | string | *required* | The initial condition, which also fixes the domain size (table below). |
| `ox`, `oy` | float | *required* (`doublevortex`) | Vortex offsets of the double vortex (also read, with defaults, by `isolatedvortices` and `vortexovertopography`). |
| `subsaturation` | float | `0.0` | Thermal shallow-water cases: initial vapour `Qv = (1 - subsaturation) h qsat`, so the initial relative humidity is `1 - subsaturation`. Must be in [0, 1); above 0.1 a warning says it is no longer slightly subsaturated. Use at least 0.001 for a cloud-free start: at 0 the projected vapour slightly exceeds saturation and the first physics step condenses ({ref}`tswe-saturation`). Default bounds [0, 1] for the `ic-params` target. |
| `q0` | float | per case | Thermal shallow-water cases: reference saturation humidity of `qsat` (0.002 for most cases, 0.007 for `TC2`/`TC5`). Default bounds [0, inf) for the `ic-params` target. |
| `beta` | float | `0.0` | The five cases of {py:mod}`dimswe.tswe_initial_conditions`: β-plane Coriolis parameter `f = f0 + beta (y - y_mid)` (m⁻¹ s⁻¹), with `y_mid` the middle of the domain. Needs walls in `y` (`mesh.periodic_directions: [x]`); `geostrophicturbulence` and the `gravitywave` plane wave refuse it. See {ref}`tswe-beta-plane`. |
| other keys | | | `isolatedvortices`, `galewsky`, `gravitywave`, `geostrophicturbulence` and `vortexovertopography` take their own keys ({ref}`cfg-tswe-ics`). |
| `tracer_init_conds` | list of strings | *required* (with tracers) | One entry per `model.tracer_names`: `block` or `gaussian`. |
| `dg_tracer_init_conds` | list of strings | *required* (with DG tracers) | One entry per `model.dg_tracer_names`: `block` or `gaussian`. |
| `tracer_index_sets` | mapping | `{}` | For tracers of degree `0 < k < dim` (`model.tracer_degrees`): the directions of the constant form $dx^I$ that multiplies the profile, for example `{T1: [y]}`; defaults to the first `k` directions. 0-form tracers are the profile itself (not multiplied by `h`). |

| `name` | Dim | Domain |
| --- | --- | --- |
| `doublevortex`, `isolatedvortices`, `geostrophicturbulence`, `gravitywave`, `vortexovertopography` | 2 | 5000 km × 5000 km |
| `TC2`, `TC5` | 2 | $2\pi a$ × $2\pi a$ (planar analogues of the Williamson test cases, $a$ = Earth radius) |
| `densitywave` | 2 | unit square |
| `galewsky` | 2 | `Lx` × `Ly` from `initial-conditions` (default: the 45° latitude circle, 28 306 km, × half of it) |
| `gaussian`, `RP1`, `RP2`, `RP3` | 1 | unit interval |

(cfg-tswe-ics)=
### Thermal shallow-water initial conditions

The five cases of {py:mod}`dimswe.tswe_initial_conditions` read the keys below from `initial-conditions`,
besides `subsaturation`, `q0` and `beta`. Every key is optional; `null` means the default. Positions, offsets and
sizes are fractions of the domain unless a unit is given, so a case works on the periodic box and on a
channel (`mesh.periodic_directions: [x]`). Every numeric key can be swept and optimized with the
`ic-params` target, except the integer and list settings marked *(not optimizable)*. The formulas and the
balance they satisfy are on the theory page, {ref}`tswe-cases`.

**`isolatedvortices`**: one or two vortices in gradient-wind balance ({ref}`tswe-vortex`).

| Key | Default | Description |
| --- | --- | --- |
| `n_vortices` | `2` | 1 (at the centre plus the offset) or 2 (at the centre minus and plus the offset) *(not optimizable)*. |
| `ox`, `oy` | `0.25`, `0.0` | Offsets, as for `doublevortex` (the default pair is 2500 km apart). |
| `signs` | `[1, -1]` | `+1` cyclone, `-1` anticyclone, per vortex *(not optimizable)*. |
| `Ro` | `0.3` | Rossby number $V_0/(f R)$ (9.2 m/s at the defaults). |
| `radius` | `0.1` | $R / L_x$ (500 km). |
| `lambda` | `0.9` | Depth/buoyancy split: 1 = depth anomaly only, 0 = buoyancy anomaly only. |
| `mode_n`, `mode_amplitude` | `3`, `0.0` | Azimuthal mode $\Phi\,(r/R)^n \cos n\theta$ added to each depth anomaly, relative amplitude, to seed the instability (`mode_n` not optimizable). |

**`galewsky`**: balanced Bickley jets with Galewsky's bump; two opposite jets on a periodic box, one in a
channel.

| Key | Default | Description |
| --- | --- | --- |
| `Lx`, `Ly` | 28 306 km, `Lx/2` | Domain (`Lx` = the 45° latitude circle; must be numbers). |
| `H0`, `f0` | `1.0e4`, `1.0312e-4` | Mean depth (m) and Coriolis parameter ($f$ at 45°). |
| `u0` | `80` | Jet maximum (m/s). |
| `jet_width` | `657e3` | Bickley width $L_j$ (m); a warning appears below $L_y/L_j = 10$, where the two jets are no longer periodic. |
| `c` | `0.05` | Buoyancy amplitude of the `TC2` construction; 0 gives a uniform buoyancy. |
| `perturbation_height` | `120` | Depth bump (m), unbalanced, as in Galewsky. |
| `perturbation_buoyancy` | `0.0` | Relative buoyancy bump (warning above 0.05). |
| `perturbation_x` | `0.5` | Bump centre on the first jet, as a fraction of `Lx`. |
| `perturbation_width_x`, `perturbation_width_y` | `1502e3`, `425e3` | Bump half-widths (m). |

**`gravitywave`**: a pulse released from rest, or an exact linear plane wave.

| Key | Default | Description |
| --- | --- | --- |
| `mode` | `pulse` | `pulse` or `plane-wave` *(not optimizable)*. |
| `height_amplitude` | `0.1` | Pulse: depth amplitude relative to $H_0$. |
| `buoyancy_amplitude` | `0.0` | Pulse: buoyancy amplitude relative to $g$ (warning above 0.05). |
| `width`, `aspect` | `0.05`, `1.0` | Pulse: Gaussian width $\sigma / L_x$ and x/y aspect ratio. |
| `wave_numbers` | `[1, 0]` | Plane wave: integer wave numbers $(n_x, n_y)$, not both 0 *(not optimizable)*. |
| `amplitude` | `1e-3` | Plane wave: $A / H_0$. Keep it small for convergence studies (the error has an $O(A^2)$ nonlinear floor). |
| `f0` | `6.147e-5` | Coriolis parameter (0 allowed). |

**`geostrophicturbulence`**: a seeded, balanced random field. Needs a doubly periodic mesh.

| Key | Default | Description |
| --- | --- | --- |
| `seed` | `0` | Random seed *(not optimizable)*. |
| `U_rms` | `5.0` | RMS geostrophic speed of the depth field (m/s). |
| `k_min`, `k0`, `k_max` | `2`, `3`, `6` | Shell of integer wave vectors and the spectral peak (52 modes) *(not optimizable)*. |
| `max_modes` | `64` | Cap on the number of modes; above it the shell is thinned at random (seeded) *(not optimizable)*. |
| `buoyancy` | `balanced` | `uniform` ($s = g$), `balanced` (the `TC2` construction) or `random` (an independent field) *(not optimizable)*. |
| `c` | `0.05` | `balanced`: buoyancy amplitude. |
| `buoyancy_amplitude` | `0.02` | `random`: maximum of $|s/g - 1|$. |

**`vortexovertopography`**: a vortex next to a seamount or ridge, over a lake at rest.

| Key | Default | Description |
| --- | --- | --- |
| `topography` | `seamount` | `seamount` or `ridge` (a diagonal ridge; needs `Lx = Ly`) *(not optimizable)*. |
| `topography_height` | `0.1` | $B_0 / H_0$, in [0, 1). |
| `topography_width` | `0.05` | Gaussian width $\sigma / L_x$ (250 km). |
| `topography_x`, `topography_y` | `0.5`, `0.5` | Topography centre. |
| `ox`, `oy` | `0.1`, `0.0` | Vortex offset from the topography centre (500 km). |
| `Ro`, `radius` | `0.3`, `0.05` | Vortex Rossby number and $R / L_x$ (250 km); `Ro: 0` gives a lake at rest. |
| `lambda`, `sign` | `1.0`, `1` | Depth/buoyancy split (1 is balanced at any offset); `+1` cyclone, `-1` anticyclone (`sign` not optimizable). |
| `balance` | `gradient-wind` | `gradient-wind`, or `geostrophic` (exact thermo-geostrophic balance for any `lambda`, without the curvature term) *(not optimizable)*. |

Example cfgs at the repository root: `tswe-isolatedvortices.cfg`, `tswe-galewsky.cfg`,
`tswe-galewsky-channel.cfg`, `tswe-gravitywave.cfg`, `tswe-gravitywave-planewave.cfg`,
`tswe-geostrophicturbulence.cfg`, `mtswe-vortexovertopography-physics.cfg` (moist, `subsaturation: 0.01`)
and `tswe-isolatedvortices-betachannel.cfg` (one cyclone in a CF channel on a β-plane).

(cfg-advection-ics)=
### Advection initial conditions

The advection model (`model.type: advection`) has its own initial conditions
({py:mod}`dimswe.advection_initial_conditions`, {ref}`adv-ics`). The domain is $[0, L_x]\times[0, L_y]\times[0, L_z]$
for box meshes (centred at the origin for the disk, annulus and ball).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | string | *required* | `advection-translation`, `advection-rotation`, `advection-affine`, `advection-deformation` or `advection-compression`. |
| `Lx`, `Ly`, `Lz` | float | `1` | Domain lengths. |
| `profiles` | mapping | `gaussian` | Per quantity: `gaussian`, `cosine-bell`, `slotted-cylinder` or `constant`. |
| `centers` | mapping | off-centre by $L_x/4$ (2D/3D) | Per quantity: the profile centre. |
| `cx`, `cy`, `cz` | float | `0` | An offset added to every centre (IC-parameter optimization). |
| `width` | float | `0.125` | Profile width relative to the smallest length. |
| `amplitude_value`, `background` | float | `1`; `0` (`1` for densities and CV forms) | Profile peak and background. |
| `u0`, `direction` | float, list | `1`, $e_x$ | Translation speed and direction; `u0` also scales the deformation and compression flows. |
| `period` | float | `1` | Rotation period, deformation period, or the time scale of the amplitude. |
| `axis` | list | `[1, 1, 1]` | 3D rotation axis. |
| `amplitude` | string | `constant` | `constant`, `cosine` (reversing) or `ramp`: the time dependence of the rotation and affine flows. |
| `translation_velocity` | list | none | A moving centre $c(t) = c_0 + v t$ (rotation and affine flows). |
| `flow`, `lambdas`, `gamma` | string, list, float | `shear`, `[1, -1, 0]`, `1` | `advection-affine`: strain rates or shear rate. |

(cfg-hyperviscosity)=
## `hyperviscosity`

Needed when `model.forcing_terms` contains `hyperviscosity` (required for stability of the H1 formulation).
It is a biharmonic (fourth-order) term with coefficient $c_0\,h^{s}$, where
$h = \max(\Delta x, \Delta y)/r$.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `c0` | float | *required* | Coefficient $c_0$. |
| `s` | float | *required* | Exponent $s$. |
| `treat_as_coeffs` | bool | *required* | `true` makes `c0` and `s` model coefficients (optimization parameters); the values above are then their initial values. |

(cfg-threewayphysics)=
## `threewayphysics`

Needed when `model.forcing_terms` contains `threewayphysics` (moist physics for `mtswe`: vapour, cloud and
rain exchange).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `gamma_r` | float | *required* | Rain conversion rate. |
| `qprecip` | float | *required* | Cloud-water threshold above which rain forms. |
| `L` | float | *required* | Latent-heat parameter ($\beta_2 = gL$). |
| `treat_as_coeffs` | bool | *required* | `true` makes `gamma_r`, `qprecip` and `L` model coefficients; the values above are then their initial values. |
| `quadrature_degree` | int | $2r+2$ | Quadrature degree shared by all physics source terms, so total water is conserved. Ignored with `lump_mass: true`. |

(cfg-neuralthreewayphysics)=
## `neuralthreewayphysics`

Needed when `model.forcing_terms` contains `neuralthreewayphysics`: the moist physics of
{ref}`cfg-threewayphysics` with learned condensation, evaporation and autoconversion rates (see
{ref}`metri-learned-physics`). List it in place of `threewayphysics` (also in `timestepping.termlist`). Learned
components need Firedrake main with JAX ({doc}`../install_firedrake_main`). Unknown keys are rejected.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `mode` | string | `residual` | `residual`: the analytic rates times $\exp(\mathrm{NN}_\theta)$, starting exactly at `threewayphysics`. `rates`: the network gives the rates, `rate_scale` $\cdot$ softplus. |
| `gamma_r`, `qprecip` | float | *required* (`residual`) | As in `threewayphysics`; not used in `rates` mode. |
| `L` | float | *required* | Latent-heat parameter ($\beta_2 = gL$). |
| `treat_as_coeffs` | bool | `true` | The mode's scalar values (`gamma_r`, `qprecip`, `L`, or only `L` in `rates` mode) are model coefficients. The network weights are always trainable parameters. |
| `hidden` | list of ints | `[32, 32]` | Hidden-layer widths. |
| `activation` | string | `tanh` | Activation (`tanh`, `softplus`, `swish`, `sigmoid`). |
| `seed` | int | `0` | Seed of the weight initialization. |
| `weights_file` | string | none | `.npz` weights saved by `save_params` (or the term's `save_weights`); must match the network configuration. |
| `rate_scale` | float | $q_0/\Delta t$ | Scale of the learned rates in `rates` mode. |
| `quadrature_degree` | int | $2r+2$ | Quadrature degree of all physics sources. Ignored with `lump_mass: true` (the GLL rule is used). |

(cfg-neural-hamiltonian)=
## `neural_hamiltonian`

Needed when `model.hamiltonian` is `tswe-nn` or `mtswe-nn` (a learned potential or internal energy, see
{ref}`metri-learned-hamiltonians`). Learned components need Firedrake main with JAX
({doc}`../install_firedrake_main`); other installs raise `IncompatibleFiredrakeError` when the model is
built. Unknown keys are rejected: the network only sees $h$ and $S$ (and $b$ for `potential`).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `energy_part` | string | `internal` | `internal`: learn $\tfrac12 hS$ (keeps $S b$ analytic). `potential`: learn $\tfrac12 hS + S b$, with $b$ as an input. |
| `architecture` | string | `residual` | `residual`: analytic term $+ \varepsilon\,\mathrm{NN}_\theta$, starting exactly at the analytic model. `mlp`: the whole learned term is an MLP. `icnn`: an input-convex network, convex in $(h, S)$. |
| `hidden` | list of ints | `[32, 32]` | Hidden-layer widths. |
| `activation` | string | `tanh` | MLP activation (`tanh`, `softplus`, `swish`, `sigmoid`); the ICNN uses softplus. |
| `seed` | int | `0` | Seed of the weight initialization. |
| `residual_scale` | float | `0.01` | $\varepsilon$ of the residual architecture. |
| `treat_as_coeffs` | bool | `true` | With `residual`, `residual_scale` is a model coefficient (the value above is its initial value). The network weights are always trainable parameters. |
| `weights_file` | string | none | `.npz` weights saved by `save_params` (or the Hamiltonian's `save_weights`); must match the network configuration. |
| `quadrature_degree` | int | $2r+2$ | Degree of the quadrature points the network is evaluated at. Ignored with `lump_mass: true` (the GLL points are used). |
| `reference_depth`, `reference_buoyancy` | float | the initial condition's `H0`, `g` | Scales $H_0$, $g$ of the features ($h/H_0$, $S/(g h)$; the ICNN uses $S/(g H_0)$, $b/H_0$) and of the energy ($g H_0^2$). Needed when the initial condition does not define them. |
| `feature_scale` | float | `0.1` | Spread of the normalized features around 1. |

(cfg-elliptic)=
## `elliptic`

Configures the Hodge Laplacian problems ({doc}`../theory/hodge_laplacian`). All values are validated when
the model is built.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `form_degree` | int | *required* | Form degree $k$, $0 \le k \le n$. |
| `complex` | string | *required* (2D) | `grad-curl` or `curl-div`; ignored in 1D and 3D. |
| `boundary_conditions` | mapping | `{}` | One entry per bounded face, `essential` or `natural`. Faces: `left`/`right` ($x$), `bottom`/`top` ($y$), `back`/`front` ($z$); `inner`/`outer` on disks, annuli and balls; `bottom`/`top` on the cylinder surface. Every bounded face needs a type; periodic faces must not have one. |
| `boundary_data` | string | `exact` | `exact` (from the exact solution), `problem` (the problem's own boundary data) or `homogeneous` (zero). |
| `harmonic_forms` | string | `auto` | `auto` (Künneth rule on box meshes, computed numerically elsewhere), `none` or `numerical`. |
| `harmonic_constraint` | string | `lagrange` | `lagrange` (multipliers) or `nullspace` (PETSc nullspace). |
| `solver` | string | `elliptic-direct` | Direct: `elliptic-direct`, `elliptic-direct-singular`, `elliptic-minres`. Iterative: `riesz-amg`, `riesz-gmg` (needs `mesh.refinement_levels` ≥ 1), `riesz-pmg` (needs order ≥ 2), `schur-mass` (needs $k = n$). With `harmonic_constraint: lagrange` and harmonic forms, use `elliptic-direct` (or switch to `nullspace`). |
| `block_solvers` | mapping | `{}` | Iterative solvers: variant per space type. `H1`: `auto`, `hypre`, `gamg`, `lu`; `Hcurl`, `Hdiv`: `auto`, `lu`; `L2`: `auto`, `bjacobi`, `lu`. |
| `ksp_rtol`, `ksp_max_it` | float, int | `1e-10`, `2000` | Tolerance and iteration limit of the iterative solvers. |
| `solver_options` | mapping | `{}` | Extra PETSc options merged on top of the selected solver. |
| `quadrature_degree` | int | $2r+2$ | Quadrature degree of all forms. |
| `error_quadrature_degree` | int | $2r+4$ | Quadrature degree of the error norms. |
| `lagrange_regularization` | float | `1.0` | $\varepsilon > 0$ of the regularized preconditioner $a + \varepsilon(u, v)$. |
| `harmonic_method` | string | `eigen` | Numerical harmonic forms: `eigen` or `kernel`. |
| `harmonic_forms_count` | int | computed | Known number of harmonic forms (otherwise the Betti number is computed). |
| `harmonic_zero_tolerance` | float | `1e-8` | Relative threshold for zero eigenvalues, in $(0, 1)$. |
| `coefficients` | mapping | $\mu=\kappa=1$, $c=0$ | Variable coefficients, see below. |
| `eigen` | mapping | see below | Eigenproblem options (`elliptic-eigen` only). |

### `elliptic.coefficients`

The weighted problem is $\dd(\mu^{-1}\cod u)+\cod(\kappa\,\dd u)+c\,u=f$. Each of `mu`, `kappa`, `c` is an
optional mapping. `mu` does not exist for $k=0$, and `kappa` does not exist for $k=n$.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `kind` | string | `constant` | `constant` (from `value`), `problem` (an expression supplied by the problem data) or `field` (a Function in `space`). |
| `rank` | string | `scalar` | `scalar` or `tensor` (SPD, on vector-proxy forms). |
| `value` | number or matrix | `1.0` (`mu`, `kappa`), `0.0` (`c`) | Constant value, or a dim × dim list for tensors. $\mu,\kappa > 0$, $c \ge 0$. |
| `space` | string | `DG0` | Function space of `field` coefficients. |
| `init` | string | `value` | `field` initialization: `value` or `problem`. |
| `treat_as_coeff` | bool | `false` | Make it a model coefficient (optimization parameter); scalars only, not for `problem`. |
| `log_parametrization` | bool | `false` | Optimize $\theta$ with coefficient $e^\theta$ (stays positive). |
| `bounds` | list | none | Optimizer bounds in coefficient units. |
| `scaling` | float | `1.0` | Optimizer scaling factor. |

```yaml
elliptic:
 coefficients:
  kappa: {kind: constant, value: 1.0, treat_as_coeff: true, bounds: [0.1, 10.0]}
  mu: {kind: field, space: DG0, init: problem, treat_as_coeff: true, log_parametrization: true}
```

### `elliptic.eigen`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `nev` | int | `20` | Number of eigenpairs to report. |
| `ncv` | int | automatic | Krylov subspace size. |
| `target` | float | `-1.0` | Shift-and-invert target (just below the non-negative spectrum, so zero eigenvalues are found too). |
| `tolerance` | float | `1e-10` | SLEPc convergence tolerance. |
| `max_it` | int | SLEPc default | SLEPc iteration limit. |
| `deflate_harmonic` | bool | `false` | Deflate the known harmonic forms instead of computing them. |
| `zero_tolerance` | float | `1e-6` | $\lvert\lambda\rvert$ below this counts as zero. |
| `bc_shift` | float | `1e8` | Eigenvalue given to essential-BC rows when the problem is not restricted to the free dofs. |
| `inner_solver` | string | `direct` | `direct` or `iterative` solve inside shift-and-invert. |
| `inner_rtol`, `inner_max_it` | float, int | `1e-12`, `1000` | Tolerance and iteration limit of the iterative inner solve. |

(cfg-elliptic-problem)=
## `elliptic-problem`

The problem data (exact solution, source and boundary data) and the box size of elliptic models. The whole
block is optional.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | string | `sine` | See the table below. |
| `Lx`, `Ly`, `Lz` | float | `1.0` | Box lengths. |
| `xc`, `yc`, `zc` | float | half the length | Box centre (used by bounded lines and rectangles). |

| `name` | Description | Extra keys |
| --- | --- | --- |
| `sine` | Manufactured trigonometric solution, valid for every dimension, form degree, complex and BC set. | `modes` (one per direction, default `[1, 1, 1]`) |
| `polynomial` | Low-degree polynomial solution for exactness tests on bounded meshes. | `degree` (`2`) |
| `incompatible-source` | `sine` with a harmonic component added to $f$, so the multiplier $p$ is non-zero. | `modes`, `amplitude` (`1.0`) |
| `variable-coefficient-sine` | `sine` with smooth, non-constant (anisotropic for tensors) coefficients, for `kind: problem`. | `modes` |
| `two-material-sine` | `sine` with a piecewise-constant coefficient: 1 on the left half, `contrast` on the right. | `modes`, `contrast` (`1000.0`) |
| `gaussian-source` | Gaussian bump source, homogeneous BCs, no exact solution. | `center` (domain centre), `width` (`0.1`) |
| `boundary-driven` | $f = 0$ with non-zero data on one face only; no exact solution. | `face` (`left`), `amplitude` (`1.0`) |
| `radial` | Manufactured solution for disks, annuli and balls. | `mode` (`2.0`) |
| `spherical-harmonic` | Exact solutions on a sphere. | `radius` (`mesh.radius`) |

(cfg-limitations)=
## Known limitations

These values are recognized by the code but do not currently work, or are ignored. The full list of known
problems, including ones not tied to a cfg key, is in {doc}`../known_bugs`.

- **Model types.** `model.type: maxwell` is not available: `maxwell.cfg` is not accepted by `get_model`.
  The `ce` Hamiltonian is not implemented by the CF and LP brackets. `model.type: advection` supports
  natural faces only, and no vector-valued forms (see {ref}`adv-output` and its limitations).
- **Initial conditions.** The 1D Riemann problems (`RP1`–`RP3`, `ModifiedSod`, `ToroTest3`, `ToroTest4`,
  `StationaryContact`, `SlowShock`, `PeakProblem`, `LeBlanc`, `StreamCollision`, `RCVCR`,
  `VaccumExpansionLeft`, `VaccumExpansionRight`) are compressible-Euler states and need the `ce`
  Hamiltonian.
- **Ignored keys.** `mesh.scale_center_meshfile_coords` has no effect yet. Some example cfgs contain keys
  that no code reads: `model.metric_bracket`, `model.thermo`, `model.class`, `timestepping.avf_solver`,
  `timestepping.num_avf_quad`, `timestepping.kgrk2_name`.
