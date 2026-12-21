# JAX Neural-Network Components Plan

Goal: let DIMSWE operators contain neural networks written in JAX, embedded in the UFL forms
through Firedrake's `MLOperator` / `JaxOperator` external operators, and trained with DIMSWE's
own adjoint (and HVP) optimization stack. Two operators show it off:

- **A. A data-driven thermal shallow-water Hamiltonian**: the kinetic energy is always the exact
  analytic one. Only the potential energy or the internal energy is learned, as a density that
  depends on the densities (`h`, `S`, and `b` for the potential energy), never on the velocity
  or momentum. Both the CF and LP formulations are covered.
- **B. A data-driven `ThreeWayPhysics`**: learned vapour/cloud/rain conversion rates, inside a
  structure that conserves water exactly and keeps the positivity caps.

In both cases the network weights `θ` are ordinary DIMSWE model coefficients, so
`workflows/optimize_params.py` with target `coeffs` trains them against truth runs with no new
optimizer path.

## 0. What the existing code imposes (checked against the sources)

**Target versions: Firedrake `main` and UFL `main`.** The learned components rely on code
that is only on the main branches: Firedrake `main` (version `2026.11.0.dev0`, commit `7cc2249`,
2026-12-01) and the UFL it pins, `fenics-ufl @ git+https://github.com/FEniCS/ufl.git@main`
(version `2026.3.0.dev0`, commit `8661509`, 2026-11-26). No code is written for older releases.
When a Firedrake release includes this code, nothing in DIMSWE has to change.

- **Why not the current release.** Firedrake 2026.10.0, the latest release, pins
  `fenics-ufl==2026.2`. There UFL differentiates external operators *at the form level*:
  `dF/du = ∂F/∂u + Σ Action(∂F/∂N, dN/du)` (the `pending_operations` / `BaseFormOperatorDerivativeRecorder`
  machinery in `apply_derivatives`). That path needs trial-function (`Argument`) directions and
  assembles `dN/du` as an operator. It fails for DIMSWE's tangent and second-order steps, which
  use `Function` directions (`replace_derivative_nodes` calls `.number()` on the direction). It
  also fails for RK stage expressions as operands. The spike confirmed this on 2026.10.0
  (section 1).
- **Gate.** `dimswe/ml/compat.py` checks the installed Firedrake, UFL and JAX by feature, not by
  version. It requires `ufl.algorithms.restructure_base_form` without UFL 2026.2's
  `BaseFormOperatorDerivativeRecorder`, Firedrake's `firedrake.assemble.restructure_base_form`,
  JAX, and `firedrake.ml.jax`. Every learned component calls `check_learned_components_support()`
  before it builds anything. On an unsupported install this raises `IncompatibleFiredrakeError`,
  with the installed versions, every problem found, and the advice to remove the learned
  components or install Firedrake `main`. The analytic models never import `dimswe.ml`, so they
  are unaffected and keep working on releases (a unit test checks the import).
- **DIMSWE itself must run on Firedrake `main`**, since the learned components share the install
  with the analytic ones. `main` uses pyop3 instead of PyOP2. DIMSWE's data access goes through
  `dimswe/numpy_helpers.py` (`component_dats`, `write_owned_values`), which works on both. Other
  per-component `dat.data` / `vec` uses exist (elliptic, harmonic, bernstein, positivity). They
  only touch plain Functions and are expected to work, but the full test suite on `main` is the
  check.
  - First full run on `main` (2026-12-03): 530 failures, from six causes, all fixed portably.
    `dimswe/firedrake_compat.py` collects the helpers.
    1. Boundary markers: `mesh.exterior_facets.unique_markers` / `.subset()` are gone
       (`facet_markers` replaces them). On extruded meshes `exterior_facets` raises, and the
       extruded topology has its own plex. `boundary_conditions` now reads the DMPlex "Face Sets"
       label directly, on the base plex for extruded meshes, counting owned exterior facets
       (support size 1). That is the same on both versions. This caused almost all of the
       elliptic, harmonic, mesh-type and boundary failures.
    2. `space.dof_dset.field_ises` became `space.field_ises` (`field_index_sets`), in the mass
       solver's field-by-field inverse and the eigen fieldsplit.
    3. **Silent:** pyop3 `Dat.zero()` / `Dat.assign()` are lazy by default (they return an
       unexecuted `Assignment`). DIMSWE's `dat.zero()` calls did nothing on `main`, including
       the AffineSolver unknown before each stage solve. Fixed with `Function/Cofunction.zero()`
       (`zero_function`), which is eager on both. Never use `Dat`-level assignment methods.
    4. `cell_node_map()` became a property holding an `op3.Map` (`cell_node_array`, test only).
    5. A mixed `dat[i]` indexes axis labels on pyop3; use `subfunctions[i]` (test only).
    6. A regression from the `numpy_helpers` change: `test_affine_solver`'s `FakeFunction`
       had no `subfunctions`.
  - Environment only, not code: SLEPc and matplotlib were missing from the `main` venv. They
    caused 7 failures, 1 failure and 3 uncollectable modules.
- **CI** (`.github/workflows/auto-test.yml`) runs every job twice:
  - against the release (`firedrakeproject/firedrake:latest`), where the learned-component tests
    skip with the gate's message;
  - against Firedrake `main`, using Firedrake's developer image
    `firedrakeproject/firedrake-vanilla-default:dev-main`. Firedrake rebuilds it on every push to
    its `main` (PETSc `main` with SLEPc, Firedrake/UFL/FIAT/pyadjoint `main`). CI never builds
    PETSc or Firedrake, so there is no build to cache.

  The `main` jobs log the Firedrake commit they tested and fail early if the gate rejects the
  image (so the learned-component tests cannot silently skip there). Kernel caches are kept
  separately per version.

Firedrake (`firedrake/external_operators/ml_operator.py`, `firedrake/ml/jax/ml_operator.py`):

- `MLOperator` registers assembly methods only up to first derivatives: forward evaluation
  `(0, (0,))`, assembled Jacobian `(1, (0, 1))`, assembled adjoint `(1, (1, 0))`, JVP action
  `(1, (0, None))` and VJP action `(1, (None, 0))`. `AbstractExternalOperator.assemble` rejects
  anything with derivatives above 2.
- `JaxOperator._pre_forward_callback` calls `to_jax(op)` on every operand, so **operands must be
  `Function`s** (it reads `op.dat`), and it concatenates all operands into one vector.
  `_jvp` / `_vjp` push the direction through the same callback, so derivatives with respect to
  *one* of several operands (a derivative multi-index like `(0, 1, 0)`) have the wrong shape.
- `_jac` calls `jax.jacobian` on the whole dof vector and stores it as a **dense** PETSc matrix.
- `inputs_format` (`0` global, `1` pointwise) is only stored. The model itself has to handle
  batching (for example with `jax.vmap`).
- UFL `main` (`ufl/algorithms/apply_derivatives.py`, the `ExternalOperator` handler of the
  Gateaux derivative ruleset) differentiates `N(O(u))` by the chain rule. For each operand `i` it
  adds `N._ufl_expr_reconstruct_(*operands, derivatives=…, argument_slots=slots + (DO_i(u)[v],))`,
  so the result is `N` with a raised derivative index and an **argument slot holding the
  expression `DO(u)[v]`**, which is not a bare `Function` or `Argument`. Because it goes through
  `_ufl_expr_reconstruct_`, a subclass can intercept it (section 2).
- Firedrake `main`'s `get_assembler` sends any form with base-form operands to
  `BaseFormAssembler`, which evaluates the external operators on every assembly.
  `PersistentAssembler`'s first candidate (`get_assembler(form).assemble(tensor=...)`) therefore
  goes through the same path as a plain `assemble`.
- Firedrake has a `jax` optional extra (`pip install firedrake[jax]`).
- Firedrake (release and `main`, `firedrake/ufl_expr.py`) rejects an `Argument` on a
  vector-valued Real space ("Argument on a vector-valued Real space is not supported"). So
  network weights stored as one `VectorFunctionSpace(mesh, 'R', 0, dim=nθ)` Function can be an
  operand and take `Function` tangent directions, but UFL cannot build their gradient with a trial
  function. The weights get their own gradient path (section 3).

DIMSWE:

- `GeneralRK.build_stage_substitutions` (`dimswe/timestepping.py`) `replace()`s every `xk_split`
  component with the stage expression `xk + dt Σ_j A_ij F_j`. So after substitution **every
  operand is a UFL expression**, never a bare `Function`.
- The adjoint builds `action(adjoint(derivative(rhs, F_i / xk / coeff, trial)), mu)`. The tangent
  and second-order adjoint use `directional_derivative` on those forms. For a Hamiltonian, whose
  `dH/dx` is already a first derivative of the network, the forward step needs `e'`, the
  tangent and adjoint need `e''`, and HVPs need `e'''`.
- Residuals are assembled through `PersistentAssembler` / `AffineSolver` (`dimswe/assembly.py`,
  `get_assembler(form).assemble(tensor=...)`), which are checked against a plain `assemble`.
- Coefficients are collected **only from forcing terms** (`MetriplecticDynamics.__init__`,
  `Dynamics.set_coeffs / get_coeff_bounds / get_coeff_scaling_factors`, with a comment saying
  Hamiltonian parameters are an easy extension).
- `dH/dx` are auxiliary variables, L²-projected with mass matrices
  (`compute_dfdx_expressions` → `[mass, rhs]` pairs).

**Consequence:** the stock `JaxOperator` derivative path cannot be used as is. Its operands and
directions are UFL expressions, and its Jacobians are dense. It has no second or third
derivatives, and both the adjoint step and the HVPs need them. The core of this plan is a small
`JaxOperator` subclass that keeps Firedrake's evaluation and assembly machinery. It represents
every derivative symbolically, as another (Jacobian) `JaxOperator` contracted in UFL with the
direction. After that, `derivative`, `adjoint`, `action`, `replace` and assembled matrices are all
plain UFL again.

## 1. Spike: check the load-bearing assumptions (do this first, small script + test)

Run this on Firedrake `main` with `jax` installed. On other installs the spike module skips with
the gate's message.

1. A `JaxOperator` subclass whose
   `_ufl_expr_reconstruct_` returns an ordinary UFL expression when asked for nonzero
   `derivatives` is accepted by `apply_derivatives` (the `ExternalOperator` rule builds
   `dN += N._ufl_expr_reconstruct_(..., derivatives=..., argument_slots=...)`). Check that
   `derivative`, `expand_derivatives`, `adjoint(derivative(...))`, `action` and `replace` all give
   the expected forms on a 1-element mesh.
2. A form containing the operator assembles correctly through
   `get_assembler(form).assemble(tensor=...)` and picks up changed operand values on every call.
   This is the `PersistentAssembler` "get_assembler" candidate. If not, check that its validation
   drops cleanly to the next candidate, then measure the cost.
3. Interpolating an expression into a `Quadrature` element space and integrating it with the
   matching `dx(scheme, degree)` reproduces `∫ expr dx` to round-off, for both the default
   measure and the lumped-mass GLL rule from `dimswe/meshes.py`.
4. The weight gradient can be computed outside UFL. Replace the operator by a `Function` of its
   values, assemble the cotangent `dJ/dN` on the point space, and pull it back through the model
   with `jax.vjp`. This needs no `Argument` on the vector Real space and no `npoints × nθ`
   Jacobian.

**Implementation:** `tests/unit/test_jax_operator_spike.py` (marker `jax`). It contains a minimal
prototype of the operator (`SpikePointwiseJaxOperator`, to be moved to `dimswe/ml/` in section 2)
and tests for items 1–4. Every test compares the operator with the same model written in UFL, on
triangles and quadrilaterals. Run it with `pytest tests/unit/test_jax_operator_spike.py -v -rfEs`
on Firedrake `main` with `jax` installed. The gate is `dimswe/ml/compat.py`, tested by
`tests/unit/test_learned_components_compat.py` (pure Python, with fake modules).

**Status:**

- *Firedrake 2026.10.0 / UFL 2026.2.0 (first run, before the gate):*
  - Passed: forward evaluation in forms (scalar and vector models), `PersistentAssembler` on the
    residual (item 2), quadrature consistency for the default rule on triangles and quads
    (item 3), and the GLL checks up to the derivative. A `KMV` quadrature space matches DIMSWE's
    `gauss_lobatto_legendre_cube_rule` measure and `dx(scheme="KMV", degree=order)`.
  - Failed: every derivative, from the form-level chain rule described in section 0. That is
    `Action right argument must be either Coefficient or BaseForm` for trial directions, and
    `'CoordinatelessFunction' object has no attribute 'number'` for `Function` directions.
    `derivative(F, θ)` with a trial function also failed on the vector Real space. That one
    depends on Firedrake, not the version, and led to item 4.
  - Decision: target `main` only, behind the gate.
- *Firedrake `main` / UFL `main`, first run (2026-12-03):* the gate passed and the module ran, but
  every test stopped in the test helper `values()` at `tensor.dat.split`. Firedrake `main`
  replaced PyOP2 with pyop3: a mixed `Dat` is one flat buffer with no `.split`, `.data` is no
  longer a tuple of component arrays, and `data_wo` on a non-contiguous view returns a
  write-only `ArrayReference`. The operator itself was not reached.
  - Fixed, portable to both data layers: `dimswe/numpy_helpers.py` now goes through
    `func.subfunctions` (`component_dats`, `write_owned_values`). This affects the flatten/unflatten
    helpers, `copy_function_values` and `assembly._set_flat_values`, which used `Dat.split` or a
    mixed `dat.data` loop, and `tests/unit/test_mass_inverse.py`. The spike writes through the same
    helpers.
- *Firedrake `main`, second run (2026-12-03):* the spike and the gate tests pass. The design
  holds.
- The spike is promoted (section 2). Its prototype became `dimswe/ml/pointwise_operator.py`, and
  its tests moved to `tests/unit/test_ml_pointwise_operator.py` (items 1, 2 and 4) and
  `tests/unit/test_ml_point_spaces.py` (item 3). `tests/unit/test_jax_operator_spike.py` is removed.

If (1) fails on `main`, the fallback is to register explicit assembly methods for derivative
indices up to 3 (JVP-of-VJP etc.) on the subclass. That route is more code and keeps the
dense-Jacobian and argument-slot problems for matrices, so it is decided here, before anything
else is built.

## 2. Common infrastructure: `dimswe/ml/` subpackage

**Status: implemented (2026-12-03); the tests pass on Firedrake `main`.** The pure-JAX parts
(`kernels`, `networks`) and the gate were first run in the agent environment.

New, optional subpackage. The analytic models never import it.

| module | needs | contents |
|---|---|---|
| `__init__.py` | — | docstring only, so `dimswe.ml.compat` is cheap to import |
| `compat.py` | — | the gate (section 0): `learned_components_problems`, `check_learned_components_support`, `IncompatibleFiredrakeError` |
| `jax_setup.py` | — | `import_jax()`: imports JAX with float64 enabled, or raises `IncompatibleFiredrakeError` |
| `networks.py` | JAX | `PointwiseNetwork` base (fixed input shift/scale, output scale, flat parameters through `ravel_pytree`, `init_params(seed)`, `config()`), `MLP` (smooth activations only, `zero_last_layer` for residual modes), `ICNN` (partially input-convex: convex in the first `n_convex` inputs, other inputs as conditioning, positive weights through softplus, no zero init), `network_from_config`, `save_params` / `load_params` (`.npz` with the configuration, checked on load) |
| `kernels.py` | JAX | `PointwiseKernels`: a pointwise `f(z, *vectors)` with cached derived kernels (`feature_derivative(i)` as one JVP, `vector_jvp(k)` with the direction as an extra vector, `vector_jacobian(k, dim)`) and cached `jit(vmap)` batches per `in_axes`, so rebuilding forms does not recompile |
| `point_spaces.py` | Firedrake | `PointSpace` (Quadrature-element spaces of any value shape plus the matching `measure`), `point_space(mesh, degree, scheme)` (shared per mesh), `get_point_space(spaces, lump_mass, degree=None)`: default rule of degree `2*order+2`, or for lumped mass the `KMV` scheme of the CG degree, which is DIMSWE's GLL rule |
| `weights.py` | Firedrake | weights as a vector Real-space Function: `weights_function`, `get_weights` (`dat.global_data`, on every rank), `set_weights` (written where owned), `is_real_function` |
| `pointwise_operator.py` | Firedrake/UFL `main`, JAX | gate at import; `PointwiseJaxOperator(JaxOperator)`; `operator_factory`, `pointwise_operator(f, point_space, n_features, out_shape)`, `network_operator(network, point_space)` (checks features and weights size); `parameter_gradient(form, weights)` |

`PointwiseJaxOperator`:

- **Operands** are `(*features, *vectors)`. The features are scalar UFL expressions, interpolated
  into the point space through Functions cached per operator. The vectors are rank 1. A Real
  Function (the weights) is read once and shared by all points (`in_axes None`, no
  `npoints × nθ` copy). Any other vector expression is evaluated per point.
- **Derivatives** use `_ufl_expr_reconstruct_` (spike item 1):
  - feature `i`: `D_i(operands) * direction`.
  - vector `k` along an argument-free direction (a weight tangent): a **JVP operator**, with the
    direction as an extra vector operand. The Jacobian is never formed; this was section 10's
    memory item.
  - vector `k` along a direction with an `Argument`: `dot(J_k, direction)`.
- **`parameter_gradient(form, weights)`** handles a 0-form, which may contain any operators,
  including derivative operators. It replaces each operator by its values, assembles the
  cotangent on its point space, pulls it back with `jax.vjp`, and sums over operators and ranks.
  It raises if the weights appear outside the operators. This is the weight-gradient building
  block of section 3.
- Output and Real-space writes go through `write_owned_values` / `set_weights` (pyop3-safe).

Also done: the `jax` extra in `pyproject.toml`, the `jax` pytest marker, and `jax` in CI (where
the learned-component tests skip on the release image).

Not done (moved to later sections or section 10): persistent interpolators for features (a
`Function.interpolate` per feature per evaluation for now), caching forward values per state
version, and extruded meshes for point spaces (untested).

## 3. Parameter plumbing: DIMSWE coefficients and network weights

Two kinds of trainable parameters:

- **Scalar coefficients** (`L`, `gamma_r`, `qprecip`, `residual_scale`, ...) stay ordinary
  DIMSWE coefficients: scalar R components of the mixed `coeff` space, with gradients through the
  existing `action(adjoint(derivative(rhs, coeff, trial)), mu)` path. The spike's
  `test_scalar_coefficients_in_mixed_space` checks them inside operator features.
  - In `MetriplecticDynamics.__init__` and `AdvDensCF_H1_Dynamics.__init__`, collect
    `hamiltonian.get_coeff()` (when `hamiltonian.has_coeff()`) together with the forcing terms.
    Do the same in `Dynamics.set_coeffs`, `get_coeff_bounds` and `get_coeff_scaling_factors`,
    with the Hamiltonian's parameters under its own name (`parameters['neural_hamiltonian']`).
    Keep the coefficient order deterministic: Hamiltonian first, then forcing terms in config
    order.
  - Pass `coeff` through to `compute_dfdx_expressions` / `compute_total_energy`. The signatures
    already take `coeff`, but `statistics.py` calls `compute_total_energy(xn)` without it, so add
    an optional `coeff=None`.
- **Network weights** `θ` (one `VectorFunctionSpace(mesh, 'R', 0, dim=nθ)` Function per network)
  cannot be `coeff` components. Firedrake has no `Argument` on a vector Real space, and one
  scalar R component per weight is impractical beyond a few dozen weights. They get their own
  path:
  - A **weights block** next to `coeff` in the optimizer vector. `Dynamics` collects the
    networks' weight Functions (`get_network_weights()`), and `optimize.py` packs `[coeff, ic,
    weights]` with their own scaling, bounds (`-inf, inf`) and `free_mask` entries. Add a unit
    test with `nθ ≈ 10³` through `ReducedProblem`.
  - **Gradient:** where `take_adjoint_step` accumulates `derivT_Fi_theta` / `derivT_Wi_theta` for
    `coeff`, it also accumulates the weight gradient by VJP (spike item 4). For each network
    operator `N` in the stage residuals, take the cotangent `d(mu · rhs)/dN` on the point space
    (assembled with `N` replaced by its values), then pull it back with `jax.vjp`. This means a
    small hook in `GeneralRK` (the weight contributions use the same stage adjoints `mu_i`), not
    a new adjoint.
  - **Tangent and HVP:** a weight direction `dθ` is a `Function`, so tangent steps and the
    `θ`-direction parts of the second-order adjoint differentiate through UFL as usual
    (`test_theta_tangent`). The mixed second-derivative terms of the HVP *returned* in the
    weights (state–weight and weight–weight) are VJPs of JVPs of the model: the same pullback
    applied to the operators' directional derivatives. Second-order support for weights comes
    after first-order training works (section 6), in section 8.
  - `save_params` / `load_params` keep the weights in `.npz` files (section 2). `result.yaml`
    records only the file path, not the weights.

**Status: first-order plumbing implemented; second order in section 8.**

- *Owners.* `Dynamics._collect_parameters(owners)` gathers the Hamiltonian, then the forcing
  terms (and the entropy for metriplectic dynamics). It builds `coefflist` (duplicate names
  raise), the network weights and their names (`'owner.weights'`). `set_coeffs`, the bounds and
  the scaling factors go through these owners, so a Hamiltonian's coefficients come first and
  are read from `parameters[hamiltonian.name]`. `OperatorBase.get_network_weights()` returns `[]`
  by default. `Hamiltonian_Base.total_energy_form(state, coeff, dx)` passes `coeff` through, and
  statistics use it.
- *Parameter vector.* It is `[scalar coefficients, network weights]` (the model's
  `get_parameter_size`, `get_parameter_bounds` and `get_parameter_scaling_factors`). The weights
  are unbounded with scale 1. `opt_type='coeffs'` optimizes this vector; with `'coeffs+ics'` the
  ICs follow it. `TimeStepper.set_numpy_parameters` splits the vector: LieSplit sets the
  coefficients per sub-integrator and the weights once through the model.
- *Gradient.* `GeneralRK` also builds `Σ_i action(rhs_Fi, μ_i) + action(rhs_Wi, μaux_i)`. Each
  adjoint step adds its weight gradient by `ParameterGradient` (JAX VJP) after the UFL
  coefficient gradient, and LieSplit sums the increments as before.
- *Not yet, done in section 8.* Weight directions for tangent steps and HVPs: `set_numpy_parameters_direction`
  rejects a nonzero weight direction, `_setup_hvp` raises, and `reduced_problem` has no `hessp`
  when the model has weights, so use L-BFGS-B. In `workflows/opt_helpers.coefficient_paths`,
  models with network weights raise (they get workflow support in section 6).
- *Tests.* `tests/unit/test_parameter_plumbing.py` uses the test-only components of
  `tests/learned_components.py`:
  - `ScaledPotentialHamiltonianCF`, an analytic Hamiltonian coefficient. Its tests (ordering,
    bounds, Taylor test) run on any Firedrake.
  - `LearnedRelaxation`, an MLP plus a rate on the S equation. Its tests need Firedrake main:
    about 10³ weights through `ReducedProblem`, Taylor tests in `[coefficients, weights]` and in
    the weights alone, a nonzero weight gradient, and no HVP.

## 4. A. Data-driven thermal shallow-water Hamiltonian

Module `dimswe/neural_hamiltonians.py`, with classes `NeuralThermalShallowWater_Hamiltonian_CF` and
`_LP`. They subclass the existing CF and LP Hamiltonians, so the variable sets, `initialize`
(topography), aux-variable lists and spaces are reused unchanged.

**Only potential or internal energy is learned. The kinetic energy is never learned.** The
analytic TSWE energy density in `hamiltonians.py` splits into three parts:

| part | CF | LP | learned? |
|---|---|---|---|
| kinetic `K` | `h|v|²/2` | `|m|²/(2h)` | never: always the analytic expression |
| internal (self-potential of the layer) `I` | `hS/2` | `hS/2` | with `energy_part: internal` |
| external (topographic) potential `Φ` | `S b` | `S b` | with `energy_part: potential` (together with `I`) |

- **Energy**, with a config switch `neural_hamiltonian.energy_part`:
  - `internal`: `H = ∫ K dx + ∫ e_θ(h, S) dx_P + ∫ S b dx`. The network replaces `hS/2`, and the
    topographic term stays analytic.
  - `potential`: `H = ∫ K dx + ∫ U_θ(h, S; b) dx_P`. The network replaces the whole potential
    energy `hS/2 + S b`. The topography `b` is a fixed input feature, not a state variable, so it
    is never differentiated.
- **No velocity or momentum dependence, by construction.** The network models take only the
  density features (`h`, `S`, and `b` for `potential`). The config parser rejects any other
  feature, and `_LP`/`_CF` never pass `v` or `m` to the operator. So `δH/δv = h v` (CF) and
  `δH/δm = m/h` (LP) stay exactly analytic. The mass flux `F` (CF) and velocity `u` (LP), the
  Poisson-bracket structure and the advection of `h` and `S` are unchanged. Only the density
  potentials `B_h` and `B_S` get learned parts.
- **Functional derivatives** (`compute_raw_dfdx_expressions`): one pointwise operator `G_θ`, whose
  model is `jax.grad` of the learned density with respect to `(h, S)` only, gives
  - CF: `F = h v`, `B_h = |v|²/2 + G_θ[0]`, `B_S = G_θ[1] (+ b for internal)`
  - LP: `u = m/h`, `B_h = -|m|²/(2h²) + G_θ[0]`, `B_S = G_θ[1] (+ b for internal)`

  The kinetic parts are the existing analytic expressions. The existing
  `compute_dfdx_expressions` projections stay as they are. The `G_θ` terms are integrated with
  `dx_P` (the projection right-hand side is split into the analytic part on `spaces.dx` plus the
  network part on `dx_P`), so that `B` is the exact discrete variational derivative of the
  discrete `H`. This is what keeps the energy-conservation property of the bracket.
- **Energy operator** `E_θ` (the learned density itself) for `compute_total_energy`.
  `AdvDensStatistics_*` must integrate the network part with `dx_P`, so the Hamiltonian gets a
  `total_energy_form(state, coeff)` returning the whole 0-form (analytic kinetic part on `dx` plus
  the learned part on `dx_P`). Statistics uses it in preference to `compute_total_energy(...)*dx`.
  Also add the learned potential/internal energy as its own statistic, next to total energy, so
  energy exchange can be checked.
- **Features and normalization:** `h/H0`, `S/(h g)` (the buoyancy) and, for `potential`, `b/H0`.
  The normalization is fixed and not trained.
- **Architectures** (`neural_hamiltonian.architecture`):
  - `residual` (default): analytic density plus `ε · NN_θ(features)`, that is `hS/2 + ε·NN` for
    `internal` and `hS/2 + S b + ε·NN` for `potential`. The last layer is initialized to zero, so
    training starts exactly at the analytic model. This is the configuration for twin
    experiments.
  - `mlp`: the full learned density.
  - `icnn`: convex in `(h, S)` (with `b` as a non-convex conditioning input for `potential`), for a
    positive-definite `∂²/∂(h,S)²`, which keeps the linearized system hyperbolic. This is the
    recommended choice when training from scratch.
- **Max wavespeed / CFL:** `diagnostics` and `get_max_wavespeed` use analytic gravity-wave speeds.
  These depend only on the potential/internal part, so estimate them from the Hessian of the
  learned density (the Hessian `PointwiseJaxOperator` is free), or use the analytic speed times a
  configurable safety factor. Log it.
- **Config:** `model.hamiltonian: tswe-nn` (and `mtswe-nn`, whose moist variables reuse the same
  Hamiltonian), plus a block:

  ```yaml
  neural_hamiltonian:
   energy_part: internal    # internal (replaces hS/2) | potential (replaces hS/2 + S b)
   architecture: residual   # residual | mlp | icnn
   hidden: [32, 32]
   activation: tanh
   seed: 0
   residual_scale: 1.0e-2
   weights_file: null       # .npz from pretraining or a previous optimization
   treat_as_coeffs: true
   quadrature_degree: null  # default as ThreeWayPhysics
  ```

  Wire it into `MetriplecticModel.__init__` and `AdvDensH1Model.__init__` next to the `tswe` and
  `mtswe` branches.

**Status: implemented for the metriplectic (CF and LP) models.**

- *Modules.* `dimswe/neural_hamiltonians.py` holds the config parsing (no JAX: bad blocks fail on
  any Firedrake, unknown keys are rejected) and `NeuralThermalShallowWater_Hamiltonian_CF`/`_LP`,
  a mixin over the analytic classes. `dimswe/ml/energies.py` holds `LearnedEnergyDensity`
  e(h, S[, b]) and `energy_network`.
- *One kernel set.* The energy, `B_h` and `B_S` operators come from one `PointwiseKernels`:
  `B` are its `feature_derivative(0/1)`. So the chain rule through the energy reproduces exactly
  the `B` operators, and the adjoint's second derivatives are its feature derivatives as well.
  Scalar operators avoid indexing a vector operator.
- *Energy scale and features.*
  - The density is `g H0² · NN`; `residual_scale` multiplies it outside the operator, so its
    gradient is plain UFL.
  - MLP features are `(h/H0, S/(g h)[, b/H0])`; ICNN features are `(h/H0, S/(g H0)[, b/H0])`,
    affine in (h, S), so the energy is convex in (h, S).
  - Both are normalized as `(x − 1)/feature_scale`.
  - `reference_depth` and `reference_buoyancy` default to the initial condition's `H0` and `g`.
- *Not available in the H1 model (`advdens-cf-h1`).* It differentiates the raw `B` expressions
  (`grad(Bdens)`), and point-space operators cannot be differentiated, so `AdvDensH1Model`
  rejects `-nn` Hamiltonians with a ValueError pointing to `metriplectic`.
- *Statistics.* `Hamiltonian_Base.energy_statistic_names/forms` (empty by default) add
  `internal_energy` or `potential_energy`: the modelled part, including the analytic term kept
  by `residual`.
- *Topography fix.* `MetriplecticDynamics.initialize` now calls `hamiltonian.initialize`, so
  the Hamiltonian's `b` is set (it was always 0 before; see docs/known_bugs). The H1 dynamics
  did not set it either; `main` fixed that, merged 2026-12-11 (see Open questions).
- *Wavespeed.* When written there was no TSWE wavespeed estimate to adapt (`get_max_wavespeed`
  was a Maxwell placeholder). `main` added one (`AdvDensModel.get_max_wavespeed`, analytic
  `|v| + sqrt(S)`), merged 2026-12-11; learned energies use it unchanged (see Open questions).
- *`compute_total_energy`* raises: the energy lives on two measures, so use
  `total_energy_form`. *`compute_raw_dfdx_expressions`* gives only the analytic flux (CF `F`) or
  velocity (LP `u`), which main's natural boundary conditions (`dimswe/metriplectic_bcs.py`) read;
  the learned `B_h`, `B_S` exist only as projections (changed in the merge of `main`, below).
- *Tests.* `tests/unit/test_neural_hamiltonian.py`:
  - On any Firedrake: config errors and defaults, name handling, the H1 rejection, and an
    analytic metriplectic CF/LP initial-state gradient Taylor test. That last one is the
    baseline: the metriplectic adjoint had no gradient test before.
  - On main:
    - the residual model reproduces the analytic trajectory;
    - the projection right-hand sides equal the derivatives of the discrete energy (4
      bracket/part/architecture combinations), with no network in the flux;
    - the energy statistics;
    - `mtswe-nn` builds and steps;
    - weights files;
    - Taylor tests in `[residual_scale, weights]` (CF internal, LP potential, and the weights
      alone).
  - JAX only: the ICNN energy's (h, S) Hessian is positive semidefinite.

## 5. B. Data-driven `ThreeWayPhysics`

Module `dimswe/neural_physics.py`, class `NeuralThreeWayPhysics(ThreeWayPhysics)`, with forcing
term name `neuralthreewayphysics` (registered in `get_forcing_terms`) and its own config block.
It reuses `qsat`, the topography, `get_physics_measure`, `tau_v`, `tau_r` and `dt` from the parent.

- **Structure kept exactly** (the network only supplies rates):
  - A pointwise operator `R_θ` gives three **nonnegative** rates (softplus outputs):
    condensation `C`, evaporation `E` and autoconversion `A`. Its features are `qv, qc, qr`,
    `s = S/h`, `h`, the analytic `q_sat` (computed in UFL and passed in as a feature, so the
    network learns a correction, not thermodynamics), and `b`. All are normalized by `q0`, `H0`
    and `g`.
  - The same positivity caps as `rhs`, applied in UFL *outside* the network:
    `E ← min(E, qc/dt)` and `A ← min(A, max(0, qc/dt − E))`. This keeps the one-step `qc ≥ 0`
    argument in the existing comment valid.
  - The same antisymmetric assembly: `Sv = E − C`, `Sc = C − E − A`, `Sr = A`, `Sb = E − C`,
    `S` source `h β² Sb`. It stays one integrand on the single `physics_dx` measure, so
    `Sv + Sc + Sr = 0` pointwise and total water is conserved discretely. The point space comes
    from `get_point_space` with exactly `physics_dx`'s rule.
- **Modes** (`neuralthreewayphysics.mode`):
  - `residual` (default): the analytic `Dqv, Dqc, Dqr` times `exp(NN_θ)` (a multiplicative
    correction, so positivity holds by construction and it starts at the analytic model with a
    zero last layer).
  - `rates`: the network gives the rates directly.
- **Latent heat `L` and the other scalar coefficients** (`gamma_r`, `qprecip` in residual mode)
  can stay learnable next to `θ`, through the existing `treat_as_coeffs` path. `get_coeff`
  returns the parent's `[name, R-space]` list. The weights `θ` are returned by
  `get_network_weights()` (section 3).
- **Smoothness:** the `max/min` kinks of the parent stay, and the network must be smooth (section
  2). Gradient Taylor tests must avoid states sitting on a kink, as the existing physics tests do.
- **Config:**

  ```yaml
  neuralthreewayphysics:
   mode: residual        # residual | rates
   hidden: [32, 32]
   activation: tanh
   seed: 0
   weights_file: null
   treat_as_coeffs: true  # also gamma_r, qprecip, L as in threewayphysics
   gamma_r: .001
   qprecip: .0001
   L: 10.
  ```

  `timestepping.termlist` uses `neuralthreewayphysics` in place of `threewayphysics` (LieSplit
  substep, Euler).

**Status: implemented.**

- *Modules.* `dimswe/neural_physics.py` holds the config parsing (no JAX; unknown keys rejected)
  and `NeuralThreeWayPhysics`. `dimswe/ml/rates.py` holds `PhysicsRate` (one rate per kernel)
  and `physics_network`.
- *Three scalar operators on one weights vector.* Each rate is its own operator, evaluating
  output k of the shared MLP. This keeps every operator scalar (no indexing of a vector
  operator); the cost is three evaluations of a small network per point.
  `ParameterGradient` sums the three VJPs into the shared weights.
- *Measure.* The whole integrand uses the point space's measure, the same rule as
  `get_physics_measure`: `dx(degree=2r+2)` by default, or the GLL rule (FInAT `KMV`) with
  `lump_mass`.
- *Rates mode.* `rate_scale` defaults to `q0/dt`. `gamma_r` and `qprecip` are not used, so
  `L` is the only coefficient.
- *Extra cap* `C ≤ max(0, qv/dt)` (not in the original plan). Learned condensation could
  otherwise drive `qv` negative in one step. The analytic condensation `γ_v (qv − q_sat)/dt`,
  with `0 < γ_v ≤ 1`, is always strictly below the cap, so the residual mode still starts
  exactly at `ThreeWayPhysics`.
- *Tests.* `tests/unit/test_neural_physics.py`:
  - On any Firedrake: config errors and modes.
  - On main:
    - the zero-initialized residual equals `ThreeWayPhysics` on a state that switches every
      branch (CF, LP);
    - water conservation with random weights in both modes;
    - one capped Euler step keeps `Qv` and `Qc` ≥ 0;
    - the parameter vector per mode, and weights files;
    - Taylor tests in `[coefficients, weights]` from a state away from the kinks
      (supersaturated vapour, `qc` well above `qprecip`), through the new `prepare` hook of
      `tests/gradient_helpers.setup_problem`.

## 6. Training workflow

- **Twin experiments as the reference demonstration:**
  - Hamiltonian: truth runs with the analytic `tswe`, or with a modified analytic internal or
    potential energy (for example a nonlinear `hS/2 + c h²S`, or a modified topographic term),
    added as a test-only Hamiltonian so there is something to learn. The kinetic energy is the
    same in truth and model. Then learn the `residual` network for the matching `energy_part`,
    from the analytic start or a perturbed one.
  - Physics: truth from `ThreeWayPhysics` with different `gamma_r` / `L` or a modified `qsat`
    exponent. Learn the `residual` network.

  Both use `workflows/run_batch.py` → `optimize_params.py` (target `coeffs`, L-BFGS-B first) →
  `validate.py` → `plot_validation.py` (the existing `run_pipeline.sh` chain).
- **Optional offline pretraining** (`workflows/pretrain_nn.py` plus a `.sh` wrapper). It reads
  states from truth `sim.h5`, evaluates the features at the point-space points, and fits by
  regression in pure JAX (`jax.value_and_grad` with `scipy.optimize.minimize` L-BFGS, so no new
  dependency): the learned internal or potential energy density against a target density (never
  the kinetic energy), or `R_θ` against analytic rates. It writes
  `weights_file`. This gives a cheap warm start before the PDE-constrained optimization.
- **Regularization:** an optional `optimizer.weight_decay` (`λ/2 ||θ − θ0||²`), added in the
  workflow loss (`workflows/losses.py`) and its gradient/HVP terms in `ReducedProblem` or the
  full-space objective. Keep it off by default.
- **Second-order methods:** Newton-CG works unchanged, because the HVP forms are just
  `directional_derivative`s of UFL that now contain higher Jacobian operators. Add a
  `compare_optimizers.py` run of L-BFGS-B against Newton-CG on the twin problem. Cost grows with
  `nθ` (section 10).
- Example cfgs: `workflows/examples/optimize_nn_hamiltonian.cfg` and
  `workflows/examples/optimize_nn_physics.cfg`, plus truth/model cfgs at the repository root
  (`tswe-nn.cfg`, `mtswe-cf-nnphysics.cfg`) and small test copies under `tests/`.

**Status: implemented. First-order only when written; section 8 removed that restriction.**

- *Spec.* `workflows/learned.py` (pure Python, plus lazy model-side helpers):
  - `model_changes` (`overrides` and whole `blocks`) turn the truth cfg into the trained model.
    They are recorded in result.yaml and re-applied by `validate.py`; the spec's existing
    `overrides` stay optimization-only.
  - `networks.<block>: {fixed, scale}`: by default every active network is trained (coeffs
    target) or fixed (ic targets).
  - Coefficient sections include `neural_hamiltonian` with a `-nn` Hamiltonian.
  - `optimizer.weight_decay` (default 0) wraps the ReducedProblem's full-space objective,
    gradient and HVP.
  - A learned spec may have no free coefficient if a network is trained.
- *optimize_params.*
  - The coeffs problem is `[named coefficients, weights]`: weights unbounded, with their own
    scales and free mask.
  - `History` records `<block>.weights_norm` and `.weights_change` columns.
  - The initial-gradient report gives per-network gradient norms.
  - Weights are written to `weights/{initial,optimal}__<block>.npz`, and the cfgs'
    `weights_file` points to them.
  - Parameters missing from the truth cfg get no true value.
  - `coefficient_paths` no longer rejects models with weights.
- *Second-order methods.* Not "unchanged" as planned: section 3 left HVPs with network weights
  unimplemented, so learned specs reject HVP methods (Newton-CG with `use_hessp: false` is
  allowed). The `compare_optimizers.py` L-BFGS-B vs Newton-CG run waits for HVPs in the weights
  (section 8). *Done in section 8: every method works, and the rejection is gone.*
- *Twin experiments.*
  - Hamiltonian: the truth is the learned model with teacher weights
    (`make_teacher_weights.py`: the block's network with a random last layer, via
    `MLP.with_random_output_layer`). The truth is realizable, and no test-only analytic
    Hamiltonian is needed.
  - Physics: the analytic `threewayphysics` L-sweep (`truth_coeff_sweep.cfg`), fitted by residual
    `neuralthreewayphysics` with `L` trained next to the network.
  - Both go through the existing `run_pipeline.sh`.
- *Pretraining.* `pretrain_nn.py` (+ `.sh`, example `pretrain_nn_hamiltonian.cfg`):
  - fits `mlp`/`icnn` energies to the analytic `hS/2` (`+ S b`) and their h and S derivatives
    (Sobolev-type, `derivative_weight`), or `rates`-mode physics to the analytic rates;
  - points from every rank are gathered, the fit is the same on every rank, and rank 0 writes.
- *Environment.* All shell wrappers honour `DIMSWE_VENV` (default `~/venv-firedrake`), so they
  can run in the Firedrake-main environment.
- *Fixed on the way.* Unresolved merge-conflict markers in workflows/README.md (from main,
  commit 86a5b42) were resolved to the newer side.
- *Tests.*
  - `tests/unit/test_learned_workflow.py` (pure Python): specs, model changes, networks, the
    second-order rejection, weight decay, history, validation cfgs, pretraining specs,
    examples, wrappers.
  - `tests/integration/test_learned_workflow_end_to_end.py` (main): a teacher twin through
    optimize_params (with gradient check and weight decay), validate, and pretrain_nn.
  - `test_neural_hamiltonian.py` gains a weights-only (no coefficients) gradient Taylor test.

## 7. Tests (AGENTS.md: unit for isolated logic, integration for workflows; deterministic seeds)

Only `py_compile` is possible in the agent environment, so the user runs these. The
learned-component tests need Firedrake `main` and skip elsewhere with the gate's message. CI
runs them on the Firedrake `main` developer image (section 0). The release jobs keep checking
that the analytic models work there.

- `test_learned_components_compat.py` (done): gate detection for `main` and release layouts and
  for missing JAX (fake modules), the error message, and that importing the analytic models does
  not import `dimswe.ml`. Add, once components exist: building a learned component on an
  unsupported install raises `IncompatibleFiredrakeError` before any JAX import.

Unit (`tests/unit/`, `jax` marker):

- `test_ml_point_spaces.py` (done): quadrature consistency (spike item 3), default and lumped
  rules, vector and tensor spaces, `get_point_space` defaults and errors, quads and simplices.
- `test_ml_kernels.py` (done, pure JAX): derived kernels against JAX's own derivatives, up to
  third order and mixed, caching, and batches with shared and per-point vectors.
- `test_ml_networks.py` (done, pure JAX): replaces the planned `test_networks.py` below.
- `test_ml_pointwise_operator.py` (done): the spike's item 1, 2 and 4 tests on the real operator,
  plus the weight-tangent JVP structure, kernel caching across rebuilt forms, the weight gradient
  of a derivative form, gradient errors, the weights round trip, `network_operator` (against
  direct evaluation and a finite difference) and the lumped-mass measure. This replaces the
  planned `test_jax_pointwise_operator.py` below.
- `test_jax_pointwise_operator.py`:
  - forward against a direct `jax.vmap` evaluation at the points;
  - expression operands, including after `replace()` with RK stage-style expressions;
  - `action(derivative(...))` against `jax.jvp`, and `action(adjoint(derivative(...)), mu)` against
    `jax.vjp`;
  - second and third derivatives by Taylor tests;
  - the derivative with respect to `θ`;
  - an assembled Jacobian matrix against a dense JAX Jacobian on a tiny mesh;
  - `PersistentAssembler` / `AffineSolver` agreeing with a plain `assemble` over changing operand
    values.
- `test_networks.py`: flat-parameter round trip, seeded init repeatability, ICNN convexity
  check, save/load.
- `test_neural_hamiltonian.py`: for both `energy_part`s, a "JAX-analytic" model (`hS/2` for
  `internal`, `hS/2 + S b` for `potential`) written in JAX gives the same `B_h`, `B_S`, `F`/`u`
  and total energy as `ThermalShallowWater_Hamiltonian_CF`/`_LP` (to round-off). `F`/`u` and the
  kinetic part of `B_h` do not depend on `θ` (the `θ`-derivative of the `F`/`u` forms is zero),
  and a config that asks for a velocity or momentum feature is rejected. The `residual` architecture at init equals the analytic model. A short RK4 run
  conserves energy as well as the analytic run.
- `test_neural_physics.py`: a JAX copy of the analytic rates gives the same assembled `rhs` as
  `ThreeWayPhysics`. `residual` at init equals the analytic model. Water conservation and
  positivity mirror `test_physics_water_conservation.py` and `test_physics_positivity.py`.
- `test_hamiltonian_coeffs.py`: Hamiltonian coefficients are collected, ordered, bounded and
  scaled, and mixed with forcing-term coefficients.
- Gradient and HVP Taylor tests for target `coeffs` with neural operators, reusing
  `tests/gradient_helpers.py` and following `test_optimize_gradients.py` /
  `test_optimize_hvp.py`, plus repeatability as in `test_optimize_hvp_repeatability.py`.

Integration (`tests/integration/`):

- `test_neural_workflows.py`: tiny twin optimization (6×6 mesh, 2 steps) where the loss decreases
  and `result.yaml` / `history.csv` contain the weights. Pretraining writes a loadable
  `weights_file`. Configs are validated (unknown architecture or mode, missing jax → clear error).
- One `mpi`-marked smoke test: a 2-rank forward step with a neural Hamiltonian matches serial.

**Status: done.** What section 7 asked for, and where it is (the items marked done above
are not repeated):

- *Gate on components.* `test_learned_components_compat.py::test_building_learned_component_on_unsupported_install_raises_before_jax`
  builds a model with `tswe-nn` and one with `neuralthreewayphysics` in a fresh interpreter,
  with the gate faked to report an unsupported stack. It checks for
  `IncompatibleFiredrakeError` with the explanation, that nothing but `dimswe.ml.compat` was
  imported, and that no JAX was. It runs on any install, the release included.
- *`test_jax_pointwise_operator.py` items.* All are in `test_ml_pointwise_operator.py`:
  forward, `replace` with RK stage expressions, JVP and VJP actions, second and third
  derivatives, the θ derivative, the Jacobian matrix, and `PersistentAssembler`. `AffineSolver`
  is exercised by every timestepping test with a learned component (the mass solves of
  steps 3–6).
- *`test_networks.py`.* Covered by `test_ml_networks.py`; `MLP.with_random_output_layer` is
  checked by the end-to-end twin (the teacher differs from the analytic start).
- *Hamiltonian* (`test_neural_hamiltonian.py`):
  - **JAX-analytic.** `LearnedEnergyDensity.__call__` is patched to hS/2 (+ S b) before the
    model is built, so the operators, their feature derivatives, the forms and the
    timestepper all run on it unchanged. Then `F`/`u`, `B_h`, `B_S` and the total energy equal
    the analytic Hamiltonian's to round-off (CF, LP × internal, potential, with nonzero
    topography), and the RK4 trajectory equals the analytic one.
  - **θ-independence of the kinetic part.** The flux form contains no external operator.
  - **Velocity features rejected.** Unknown keys are rejected, with a message that the kinetic
    energy is never learned.
  - **Residual at init.** It equals the analytic model.
  - **Energy conservation.** The semi-discrete system conserves a learned energy exactly, for any
    network: testing the `B_h` projection with `q = ∂h/∂t` gives `⟨B_h, ∂h/∂t⟩ = d/dt ∫_P e dx_P`,
    and the same for `S`. So the learned energy is conserved wherever the analytic one is. The test
    uses the production setting (full upwinding) and checks that the drift of a short RK4 run
    shrinks when dt is halved (ratio ≤ 0.25, dt 800 → 400), for a teacher energy and for the
    analytic model.
  - **Bug found and fixed (analytic discretization).** With full upwinding and no lumped mass,
    the analytic drift over 4800 s did not shrink with dt (1.05e-8, 5.30e-9, 5.56e-9 at dt 800,
    400, 200).
    - *Not the upwinding.* Tested with (F, B), the upwinded terms cancel pointwise for any
      `alpha_s`.
    - *The quadrature.* The cancelling integrands are rational and sit in different blocks of
      the mixed form, which Firedrake assembles block by block. With plain `dx`/`dS`, each block
      got its own estimated degree.
    - *Evidence.* `tests/unit/test_energy_conservation.py` computes `dH/dt = H'(x0)[f(x0)]` from
      one Euler step. Relative to its contributions it was 1e-2 (CF) and 2e-8 (LP) with the
      default quadrature, and 1e-11 with lumped mass (one GLL rule), for the analytic and the
      learned energies alike.
    - *Fix.* `DeRhamComplex._build_measures` gives `dx`, `dS` and `ds` one fixed degree without
      lumped mass: `spatial-discretization.quadrature_degree`, default `3 × order`
      (`dimswe.meshes.quadrature_degree`). This changes the results of every non-lumped run (H1
      included).
- *Physics* (`test_neural_physics.py`):
  - **JAX copy of the analytic rates.** `PhysicsRate.__call__` is patched before the build;
    the rates-mode operators then give the `ThreeWayPhysics` sources (CF, LP, branch-switching
    state) and the same LieSplit trajectory.
  - **Residual at init.** It equals the analytic physics.
  - **Water conservation and positivity.** Both are tested.
- *Hamiltonian coefficients.* In `test_parameter_plumbing.py` (ordering, bounds, scaling, mixing
  with forcing terms, Taylor test).
- *Gradient Taylor tests.* For every component, in coefficients and weights, weights alone, and
  weights without any coefficient, with `assert_repeatable`. HVP tests came with section 8.
- *Integration.* `test_learned_workflow_end_to_end.py`: a teacher twin through optimize_params
  (the loss decreases; `result.yaml` and `history.csv` record the networks), validate, pretrain
  (a loadable `weights_file`), and a weights-only job. Config validation is in the unit tests.
- *MPI.* `test_learned_components_mpi.py` (`mpiexec -n 2 pytest -m mpi`, CI's mpi job on main). A
  serial reference cannot be computed inside an mpiexec run, so it checks partition-independent
  statements instead of "matches serial", as the existing elliptic MPI test does:
  - the JAX-analytic energy and the JAX-analytic rates integrate like the analytic models on 2
    ranks;
  - the weight gradient passes a Taylor test on 2 ranks. The weights are replicated and their
    gradient is a sum over the ranks, so a missing or doubled reduction would fail it.

## 8. Second-order support for network weights

Sections 3 and 6 stopped at first order: a model with network weights has no Hessian-vector
products. `set_numpy_parameters_direction` rejects a nonzero weight direction, `_setup_hvp`
raises, `reduced_problem` passes no `hessp`, and the workflow rejects second-order methods for
learned specs. This step adds the weights to the existing forward-over-adjoint HVP, so Newton-CG
and trust-constr can train learned components.

The existing machinery covers most of it. `GeneralRK._setup_second_order` builds the tangent
and second-order adjoint forms as `directional_derivative`s of the stage, adjoint and
gradient residuals over (variable, direction) pairs, and coefficient directions are one of those
pairs. A weight direction is a vector Real `Function` like the weights. A UFL derivative of a
network operator in a weight direction is already a JVP operator
(`test_weight_tangent_is_a_jvp_operator`), and `ParameterGradient` already differentiates forms
that contain derivative operators (`test_gradient_of_a_derivative_form`). The kernels go to the
third order the HVP of a learned Hamiltonian needs (`e'''`, `test_higher_derivatives`).

- **Directions.**
  - One weight-direction `Function` per network (`weights_dir`, a vector Real space like the
    weights), owned by the timestepper next to `coeff_dir`.
  - `set_numpy_parameters_direction` splits `[coefficients, weights]` and writes the weight part,
    instead of rejecting it.
  - LieSplit sets it once, as for the weights.
- **Tangent steps.** Add the (weights, `weights_dir`) pairs to `_forward_pairs`, so the tangent
  stage and auxiliary forms pick up the weight directions as JVP operators. No new solver: the
  tangent systems keep their matrices; only the right-hand sides gain terms.
- **Second-order adjoint.**
  - The adjoint pairs already include the first-order and second-order adjoints. With the
    weight pairs in `all_pairs`, the coefficient HVP increment (`residual_grad`'s directional
    derivative) gains its coefficient–weight terms automatically.
  - The HVP returned in the weights is the weight gradient of the directional derivative of
    the adjoint-weighted residual. Build `weights_functional_dot =
    directional_derivative(weights_functional, all_pairs)` once (step 3's `weights_functional`
    holds `Σ_i action(rhs_Fi, μ_i) + action(rhs_Wi, μaux_i)`), and take
    `ParameterGradient(weights_functional_dot, weights)` in `take_second_order_adjoint_step`.
    That gives the state–weight terms (through `ẋ` and `μ̇`) and the weight–weight terms
    (through `θ̇`) in one VJP sweep per operator.
  - It returns next to the coefficient increment, and LieSplit sums it with `accumulate` as for
    the gradient.
- **Optimizer.**
  - `_setup_hvp` no longer raises for weights.
  - `_hvp_sweep` and `hessp` split the direction like the gradient and assemble `[coefficients,
    weights]` HVPs.
  - `reduced_problem` passes `full_hessp` again for models with weights. The weight-decay
    wrapper already adds `λ v` on the weights.
- **Workflow.**
  - Drop the second-order rejection in `workflows/learned.check_learned_optimizer`, and its
    tests (they become acceptance tests).
  - Update the README's learned-components section and limitations ("first-order only").
  - Point the examples' comments at the new options.
- **Tests.**
  - HVP Taylor tests (gradient differences against `hessp`, as `test_optimize_hvp.py`) in
    weights alone, in `[coefficients, weights]` and in weights without coefficients. They cover
    the learned Hamiltonian (CF and LP, residual and ICNN), the learned physics (both modes,
    from the kink-free state of section 5) and the step 3 test relaxation term.
  - Symmetry, `⟨v, H w⟩ = ⟨w, H v⟩`, in mixed coefficient and weight directions.
  - Repeatability, as `test_optimize_hvp_repeatability.py`.
  - A LieSplit model with weights in only one sub-integrator.
  - A 2-rank HVP Taylor test in the weights, added to `test_learned_components_mpi.py`.
  - The JAX-analytic models of section 7 give the analytic models' HVPs in coefficient
    directions.
- **Comparison.** A `compare_optimizers.py` run of L-BFGS-B against Newton-CG (and
  trust-constr) on the Hamiltonian twin. It reports loss against wall time and evaluations per
  iteration, which feeds the cost-versus-`nθ` profiling of section 10.

**Status: implemented.**

- *Directions.* `Dynamics.get_network_weight_directions()` creates, on first use, one direction
  `Function` per weights `Function`, shared by all integrators like the weights.
  `set_numpy_weight_directions` (None zeroes them) is called by
  `TimeStepper.set_numpy_parameters_direction`, which no longer rejects weight directions.
- *Forms.*
  - `GeneralRK._forward_pairs` adds the (weights, direction) pairs.
  - `directional_derivative` now also finds Functions that appear only as operands of external
    operators (`_coefficient_ids`, through UFL's `extract_base_form_operators`), which the
    weights do. Analytic forms are unaffected.
  - `_build_second_order_solvers` builds `weights_functional_dot`, the directional derivative
    of step 3's `weights_functional` over all pairs. `_weights_hvp_increment` takes its weight
    gradient with a `ParameterGradient`.
- *Returns.* `take_second_order_adjoint_step` returns its gradient and HVP increments in
  parameter-vector order (`_parameter_increment`), as `take_adjoint_step` does. Results for
  coefficient-only models are unchanged. LieSplit sums them as before.
- *Optimizer.*
  - `_setup_hvp` no longer raises.
  - The HVP buffers are `get_parameter_size()` long.
  - `_set_coeff_direction` uses `set_numpy_parameters_direction`.
  - `full_hessp('coeffs+ics')` splits at the parameter size.
  - `reduced_problem` always passes `full_hessp`.
- *Workflow.* `check_learned_optimizer` only checks weight decay. The README states that every
  method works. Two second-order twin examples: `optimize_nn_hamiltonian_newton_cg.cfg`
  (`use_bounds: false`) and `optimize_nn_hamiltonian_trust_constr.cfg`. Each differs from the
  L-BFGS-B example only in the name and optimizer section, for `compare_optimizers.sh`.
- *Tests* (all HVP Taylor tests compare gradient differences, from eps 2.5e-3, run twice):
  - `test_parameter_plumbing.py`, with the relaxation term in the first LieSplit sub-integrator
    only:
    - HVP Taylor tests in `[coefficients, weights]` and in weights alone, with a nonzero weight
      block;
    - symmetry in mixed directions;
    - the HVP sweep's gradient against `jac`;
    - the reduced problem's `hessp` with scaling and a fixed coefficient.
  - `test_neural_hamiltonian.py`:
    - HVP Taylor and symmetry for CF internal and LP potential in `[residual_scale, weights]`,
      for weights alone, and for a model without coefficients;
    - initial-state HVPs of the JAX-analytic energy equal the analytic model's (CF, LP). This
      exercises the operators' second and third feature derivatives.
  - `test_neural_physics.py`: HVP Taylor and symmetry, residual (CF) and rates (LP) modes, from
    the kink-free state. The weights are in the second LieSplit sub-integrator only.
  - `test_learned_workflow.py`: second-order methods are accepted for learned specs, and the
    new examples are checked.
  - `test_learned_workflow_end_to_end.py`: a Newton-CG job uses HVPs (`nhvp > 0`) and trains
    the weights.
  - `test_learned_components_mpi.py`: a 2-rank HVP Taylor test in the weights, with the same
    HVP on every rank.
- *Deviations from the list above.*
  - The JAX-analytic HVP check uses initial-state directions: the JAX-analytic models have no
    coefficients, and these directions go through the operators' second and third derivatives
    as well.
  - ICNN energies have no time-stepping HVP test. A fully learned random ICNN changes the
    dynamics too much for a 3-step test. Their derivatives go through the same generic kernels,
    tested to third order in `test_ml_kernels.py`.
  - The L-BFGS-B vs Newton-CG/trust-constr comparison is set up (examples and command) but not
    run here.

## 9. Documentation

**Status: done.**

- `docs/sphinx/theory/neural_operators.md` (in the Theory toctree, linked from the metriplectic
  learned sections, `getting_started.md` and the API index): structure first, point spaces,
  evaluation, symbolic linearization, weight gradients and HVPs, why energy and water are
  conserved, the architectures, training and verification, limitations.
- `docs/hessian_vector_products.md` section 29: network weights in the gradient and HVP sweeps.
- API autosummary: a "Learned components" group with the nine `dimswe.ml` modules, and
  `workflows.learned`, `workflows.pretrain_nn`, `workflows.make_teacher_weights`. `conf.py`
  mocks `jax` when it is not installed, and disables the feature gate for the docs build only
  (`_disable_learned_components_gate`: the gate's checks are meaningless under mocks, and
  `dimswe.ml.pointwise_operator` runs it at import). The docs CI job installs `jax` for the
  real-import build. Docstrings with `*args`-like or `||x||` text are now in literals (reST
  emphasis and substitution errors under `-W`).
- `README.md`: a learned-components bullet group with the `jax` extra and Firedrake `main`;
  `getting_started.md`: the `jax` extra and `DIMSWE_VENV`.

Asked for:

- `docs/sphinx/theory/neural_operators.md`: the pointwise-operator design (symbolic
  linearization, point spaces), why energy and water conservation are kept, and the
  architectures.
- `docs/sphinx/user_guide/configuration.md`: the `neural_hamiltonian` and
  `neuralthreewayphysics` blocks and `model.hamiltonian: tswe-nn`. `workflows.md` and
  `workflows/README.md`: pretraining, NN training examples, weights files.
- `README.md`: the optional `jax` extra. API autosummary for `dimswe.ml`.

## 10. Performance follow-ups (after correctness)

**Status: three passes implemented and profiled (steady hessp 102.7 → 9.9 s on 4 ranks); fourth pass (shared and cached compilation) implemented and profiled (first-call setup 92 → 62 s, 59 s with a warm disk cache); learned physics profiled. Done.**

- *Operator cache* (`dimswe/ml/operator_cache.py`). Each point space has an `OperatorCache` with
  two levels. Features are interpolated once per tuple of feature expressions, shared by every
  operator of those features: the two `B` projections, all higher derivatives, and the three
  rates. Operator values are cached per `(kernels, operands)`. Both are recomputed only when a
  Function or Constant they read (or the mesh coordinates) has a new `dat.dat_version`. pyop3
  increments it on every write access, kernel write and Vec context. The decision is collective
  (an allreduce of "stale"). Recomputing interpolates, which can communicate. Real-space
  Functions are written only on the owning rank (`set_weights`), so only that rank sees the new
  version. `DIMSWE_JAX_OPERATOR_CACHE=0` disables the cache. Each level holds at most 4096
  entries (LRU).
- *Equal operators hash equal.* `operator_factory` shares one `operator_data` dict per
  `(kernels, point space)`. Firedrake hashes external operators by `id(operator_data)`, so equal
  operators used to hash differently. Now an operator that appears twice in a form is evaluated
  once.
- *Canonical mixed partials* (`PointwiseKernels.feature_derivative`). `∂0∂1 f` and `∂1∂0 f` are
  one kernels object, so one operator. With 2 features this means 3 second derivatives instead
  of 4, and 4 third derivatives instead of 8.
- *Jitted VJP* (`PointwiseKernels.batched_vjp`). The weight-gradient pullback is jitted once per
  `(k, in_axes)`. Before, `jax.vjp` re-linearized the batch on every call.
- *Persistent cotangent assembly.* `ParameterGradient` assembles its cotangent 1-forms with
  `PersistentAssembler`, not a plain `assemble` on every step. It also sorts its operators by
  count, so all ranks evaluate them in the same order.
- *Profiling.* New regions: "jax operator inputs" (feature interpolation, cache misses only),
  "jax operator evaluation" (the JAX batch, misses only) and "jax operator vjp".
  `workflows/profile_hvp.py` reports them per evaluation type ("learned operators", nested in
  the work regions). "weights gradient increments" and "weights hessian increments" are now work
  regions.
- *Threads.* Measured with JAX 0.12.1: neither `OMP_NUM_THREADS` nor
  `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1` limits XLA's CPU
  threads (1.6 CPU s per wall s on 2 cores either way). CPU affinity does (`taskset -c 0`: one
  core). `getting_started.md` therefore recommends binding MPI ranks to cores.
- *Profiled* (2026-12-10, `optimize_nn_hamiltonian_newton_cg.cfg`, 4 ranks, steady state):
  obj 7.6 s, jac 37.0 s, hessp 102.7 s. The learned-operator regions were 33% / 17% / 14% of
  that, mostly feature interpolation (about 14 ms per call against 0.75-1.4 ms for the network).
  The cache worked: one feature interpolation per stage, shared by the two derivative operators.
  Most of the time was the self time of the stage and increment regions (SOA stage pass 5.4
  forward passes, against 1.5-1.6 for analytic models; λ̇ increment 0.82 s per call). That points
  at Firedrake's external-operator assembly, which repeats symbolic work on every call.
- *Second pass* (after that profile):
  - `PersistentAssembler` replaces learned operators once by value Functions
    (`FormOperatorValues`, `dimswe.assembly.replace_learned_operators`). The derivatives are
    expanded first, so the chain-rule operators are replaced too. Each `ValueFunction` is shared
    per `(kernels, operands)` and rewritten only when the cached values are a new array. Forms
    with other external operators, or operators with Arguments in their operands, keep
    Firedrake's path.
  - The features of one tuple are interpolated as one `as_vector` into a vector point space, by a
    `PersistentAssembler` (one kernel, no per-call setup), instead of one `interpolate()` per
    feature.
  - Re-profiled (same job): steady obj 7.61 → 1.51 s, jac 37.0 → 5.56 s, hessp 102.7 → 17.65 s;
    first-call setup 197 → 110 s in all. SOA stage self time 35.6 → 2.6 s, λ̇ increment
    32.1 → 1.1 s; feature interpolation about 14 → 0.8 ms per call. Remaining in hessp: network
    evaluations 4.8 s (3360 calls), weight VJPs 2.6 s (1120 calls), and 2.7 s of weight-increment
    bookkeeping (about 28 cotangent assemblies per step).
- *Third pass*:
  - `FusedEvaluation`: the operators of a form (and of a `ParameterGradient`) are checked with one
    collective and evaluated in one jitted function, one `vmap` per operator, compiled once per
    operator list. Any stale operator recomputes all of them. XLA can share the network's forward
    pass between the outputs.
  - `ParameterGradient`: the operator values are the components of one mixed Function, so the
    cotangents are one 1-form and one `PersistentAssembler` call. The pullback to all weights is
    one jitted `jax.grad` of the cotangent-weighted sum.
  - `get_weights` remembers the gathered values with the Function's data version, so the
    collective gather runs once per write instead of once per evaluation.
  - Re-profiled (same job, 2026-12-10): steady obj 1.51 → 1.53 s (unchanged), jac 5.56 →
    4.47 s, hessp 17.65 → 9.89 s; first-call setup 110 → 92 s in all (hessp 67 s, of which
    4.6 s is form and solver construction and the rest mostly compilation). In hessp, network
    evaluations 4.8 s in 3360 calls → 2.56 s in 360 calls; weight VJPs 2.6 s in 1120 calls →
    0.66 s in 40 calls; "weights hessian increments" 1.50 s in all. Stage passes are now close to
    the analytic models: tangent 1.79 and SOA 2.12 forward passes. Ratios against the cost model:
    jac/obj 2.93 (model 2), hessp/jac 2.21 (model 1).
  - What is left in steady hessp (9.9 s): SOA stages 2.36 s, tangent stages 2.00 s, λ̇ increment
    solve 1.98 s, weight increments 1.50 s, Hessian increments 0.80 s. The fused network
    evaluations are 26% of it, and they cost much more per call in the second-order regions
    (λ̇ increment about 20 ms, Hessian increment about 10 ms, SOA stage about 6 ms) than in the
    forward pass (about 1.1 ms), because they evaluate nested `jax.grad` derivatives up to third
    order.
- *Fourth pass*:
  - **Derivatives from one forward pass: tried, not adopted.** In a benchmark (JAX 0.12.1, CPU,
    MLP 2-32-32-1, 4000 points), the value and all 9 partials up to third order took 3.07 ms as
    separate nested-JVP functions in one jit, 3.39 ms from derivative tensors (nested `jacfwd`
    restricted to the differentiated features, primal shared), 2.89 ms with
    `grad`/`hessian`/`jacfwd(hessian)`, and 4.80 ms with `jax.experimental.jet` along 4
    directions. XLA already shares the common work of the separately traced partials, so no
    variant gains more than about 6%. The second-order evaluations cost what their arithmetic
    costs: a λ̇-like set (4 third partials, 3 second partials, 3 weight-JVPs of second partials)
    is about 7-9 forward passes.
  - **Compilation shared within a run** (`pointwise_operator.shared_jit`). Every
    `FusedEvaluation` and `ParameterGradient` built its own jitted closure, so the same form at
    every RK stage was traced and compiled again (0.1-0.5 s per program in the benchmark). Their
    jitted functions are now shared by signature: per operator its `PointwiseKernels` (canonical,
    compared by identity), vmap `in_axes` and feature group (or weight uses), so they compile once
    per signature and input shape.
    They are kept on the first operator's kernels, and a network's kernels on the network itself
    (2026-12-17): module-level registries kept every model's compiled programs alive for the whole
    process, so pytest-xdist workers building hundreds of learned models ran out of memory (CI's
    main-image unit job was SIGKILLed after 51 minutes; a local worker crashed in
    `test_hessp_with_network_weights`, which passes on its own).
  - **Persistent compilation cache** (`dimswe/ml/jax_setup.py`). On by default in
    `~/.cache/dimswe/jax` (`$XDG_CACHE_HOME`), `DIMSWE_JAX_COMPILATION_CACHE=<dir>` or `=0`; a
    directory already given to JAX wins. The minimum compile time to cache drops from JAX's 1 s
    to 0 (unless `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS` is set), since DIMSWE's programs
    compile in less. In the benchmark, a first call went from 0.79 s to 0.20 s in the second run.
    Entries are per rank-local shape, so a different mesh or rank count compiles again. Without
    `JAX_COMPILATION_CACHE_MAX_SIZE` (and `filelock`) JAX does not lock the directory; a rank that
    reads an entry being written warns and recompiles.
  - Re-profiled (same Hamiltonian job, 2026-12-10, first run with the new code, so the disk
    cache started empty): first-call setup obj 5.9 → 5.5 s, jac 18.7 → 13.5 s, hessp 67.1 →
    42.9 s, 91.7 → 61.9 s in all, from compiling each shared function once per run. Steady state
    unchanged within noise (obj 1.41, jac 4.55, hessp 10.17 s). Most of the remaining setup is
    TSFC form compilation, plus 4.8 s of form and solver construction.
  - Second run (JAX programs loaded from the disk cache): setup obj 5.6, jac 12.7, hessp
    40.4 s, 58.7 s in all (−3.1 s). JAX's first-call overhead (first-call minus steady time of
    the "jax operator" regions) went from about 0.6 s in jac and 5.0 s in hessp to 0.6 s and
    2.8 s. What remains is tracing (not cached) and loading. So JAX is now about 3.5 s of the 59 s
    setup; the rest is Firedrake's first assembly of each form (stage and increment self times
    7-10 s above steady in each sweep, `setup second order` 4.7 s, observation sources 2 s),
    even with warm TSFC caches. Reducing it further is a Firedrake/UFL-side question (form
    preprocessing and kernel loading per process), not a learned-component one.
- *Physics profiled* (2026-12-10, `optimize_nn_physics.cfg`, job `l-9`, 4 ranks, H1 model with
  the LieSplit RK4(model) / Euler(hyperviscosity) / SSPRK43(dg1limiter) /
  Euler(neuralthreewayphysics), 20 steps, MLP 7-16-16-3, shared and cached compilation in place):
  - Steady state: obj 1.84 s, jac 7.33 s, hessp 10.6 s (hessp/jac 1.45, model 1). The learned
    substep is 10% of obj, 14% of jac and 28% of hessp (3.0 s, of which the λ̇ increment is
    1.7 s). JAX evaluations are 11% of hessp, VJPs 2%. The learned substep's tangent pass costs
    3.5 forward passes, its λ̇ evaluations about 23 times its forward evaluation (about 80
    operators: 3 rates × 21 second partials in the 6 state-dependent features, plus weight-JVPs of
    the first partials).
  - Joint derivatives checked again for this case (benchmark, 4000 points): the λ̇-like set of 81
    operators takes 9.4 ms separately and 9.6 ms as joint tensors of the 3-output network. XLA
    shares the network across the three rate operators too, so the per-rate scalar operators cost
    nothing extra.
  - First calls dominate: setup obj 58 s, jac 193 s, hessp 531 s (13 min, against 20 s of steady
    work). It is not JAX: the analytic substeps' first stage passes take most of it (obj: RK4
    model forward stages 20 s, SSPRK43 dg1limiter 22 s; hessp: their SOA stages 70 s and 104 s).
    The learned substep's own first calls are large as well (hessp: λ̇ increment 57 s, weight
    Hessian increments 54 s, from compiling the cotangent form of about 80 operators, one mixed
    block each).
  - Second run of the same profile: setup obj 58 → 11.2 s, jac 193 → 18.7 s, hessp 531 → 61.0 s
    (782 → 91 s in all), steady state unchanged (1.78 / 6.47 / 10.48 s). So the 13 minutes were
    cold compilation caches: the adjoint and second-order forms of this model had never been
    compiled. With warm caches the learned substep is 22 s of hessp's first call (λ̇ increment
    9.6 s, weight Hessian increments 8.6 s; JAX's part about 2.6 s above steady), the analytic
    substeps most of the rest (RK4 λ̇ increment 9.9 s, SSPRK43 SOA stages 9.0 s).
- Conclusion of section 10: the learned components now cost about what their arithmetic costs. In
  steady state the network evaluations are 10-26% of an HVP, the stage passes are close to the
  analytic models', and the first-call setup is dominated by Firedrake's per-process form
  handling (and, on a cold cache, by kernel compilation), which applies to the analytic models
  equally. No further learned-component performance work is planned.

Asked for:

- Cache each operator's forward output per operand-state version. The same `G_θ` appears in
  several forms per stage.
- `θ`-tangent memory: a weight direction `dθ` contracts with `J_θ` (`npoints × nout × nθ`). Since
  `dθ` is always a `Function` (no `Argument`), return a JVP operator `D_θ f(z, θ)[dθ]` (`dθ` as an
  extra operand, `jax.jvp` in the model) instead of `dot(J_θ, dθ)`. The weight *gradient* is
  already a VJP (section 3) and never forms `J_θ`.
- `jax.jit` once per operator signature. Control the threads: XLA CPU threads against MPI ranks
  (`XLA_FLAGS`, documented in `getting_started.md`).
- Profile with `workflows/profile_hvp.py`. The new region is "jax operator evaluation", added in
  `dimswe/profiling.py`.

## Design constraints

- Subclass Firedrake's `JaxOperator` (via `MLOperator`). Do not reimplement external-operator
  assembly. Only override operand handling and how derivatives are represented.
- Do not add a second optimizer or adjoint path. Scalar parameters are DIMSWE coefficients. The
  network weights are an extra block in the same optimizer vector, with a VJP hook in the
  existing adjoint step. The state derivatives need no timestepper changes.
- Firedrake `main` / UFL `main` only, behind the feature gate in `dimswe/ml/compat.py`. Learned
  components fail early with `IncompatibleFiredrakeError` elsewhere, and analytic components
  never touch the gate.
- Structure first: the networks only replace the internal or potential energy density or the
  conversion rates. Brackets, the kinetic energy (never learned, never an input), the antisymmetric source structure and the positivity caps stay
  analytic. The `residual` modes start exactly at the analytic model, which is the main
  correctness anchor for tests.
- Use smooth activations, float64 and explicit seeds.
- JAX stays an optional dependency. Analytic runs must not import it.

## Open questions

- ~~Whether the spike (section 1) passes on Firedrake `main`.~~ Resolved: it passes, and the
  learned-component tests pass on `main`, so the section 1 fallback is not needed.
- When a Firedrake release includes UFL's expression-level chain rule, the gate passes there by
  feature, with no code changes. Then switch CI to run the learned-component tests on the release
  image.
- **Merged `main` (2026-12-11)**, 34 commits including the differential-forms infrastructure,
  natural and essential boundary conditions, the advection model, the TSWE CFL wavespeed
  (ec4527a) and the topography fix (a52b7a1). 11 files conflicted; resolutions:
  - `meshes.py`: main's extruded facet measures (`dS_h + dS_v`, `ds_v + ds_t + ds_b`) with this
    branch's fixed quadrature degree on every part.
  - `dynamics.py`: main's unconditional `hamiltonian.initialize` (its `initialize` defaults b
    to 0), so the H1 dynamics now set the topography too.
  - `timestepping.py`: main's adjoint of the full aux residual `R_W = lhs_W - rhs_W` (signs
    flipped, operator `d lhs_W / dW`); the weight functional's aux term follows it,
    `-<nu_i, R_W^i>` instead of `<nu_i, rhs_W^i>` (the same when `lhs_W` has no weights). Main's
    essential-BC `_affine_solver(..., bcs=)` kept alongside `weights_functional_dot`.
  - `models.py`: the network-weight methods stay on `Model`; main's `AdvDensModel` (CFL
    wavespeed) is the base of both shallow-water models; the CF/LP construction uses main's
    tracer forms and boundary data with the learned-Hamiltonian factory; the H1 model keeps both
    its own and main's rejections.
  - tests: `build_model(cfg, mesh=None, parameters=None)`, `setup_problem(..., prepare=None,
    parameters=None)`; both new mesh tests kept.
  - docs: main's `known_bugs.md` (both H1 entries fixed); the learned-Hamiltonian note in
    `advdens_h1.md` and the learned section in `metriplectic.md` kept; main's 4-column block
    table with the learned blocks added.
  - Follow-ups found in the merge: the learned Hamiltonian's raw derivatives now return the
    analytic flux / velocity, which main's boundary data needs (it raised before; new test
    `test_raw_derivatives_give_the_analytic_flux_only`); `NeuralThreeWayPhysics.set_timestep`
    documents that the rates-mode `rate_scale` stays fixed when `dt_type: cfl` changes dt;
    `workflows/advection_convergence.sh` honours `DIMSWE_VENV`.
  - Then `main` moved again (7 commits, PR #19: the Firedrake `main` / pyop3 port taken from
    this branch, and CI on Node 24 actions), merged the same day. Conflicts: `firedrake_compat.py`
    (the same helpers; this branch's docstring kept), `numpy_helpers.py` and `timestepping.py`
    (this branch's global coefficient arrays kept: PR #19 did not take them, so on `main` the
    scalar coefficients are still rank-local arrays, which breaks parallel optimization on
    Firedrake `main`, as seen here with shapes (338,) and (337,)), and `auto-test.yml` (this
    branch's JAX install and gate check kept, main's action versions taken, main's duplicate
    version-report step dropped). main's portable `zero_bc_rows` / `bc_row_mask` came in
    unchanged.
  - To check on Firedrake `main`: the full unit and MPI suites. With learned Hamiltonians,
    `dt_type: cfl` uses the analytic speed `|v| + sqrt(S)`: right for the `residual`
    architecture near its start; `mlp` and `icnn` energies would need a speed from the learned
    density's Hessian (section 4, "Max wavespeed / CFL"), or a smaller `cfl_const`. Learned
    components on non-periodic meshes (walls) are untested.
- **Not run yet:** the L-BFGS-B vs Newton-CG / trust-constr comparison on the Hamiltonian twin
  (section 8). Point spaces on extruded meshes are untested (section 2).
