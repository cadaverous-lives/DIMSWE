# Plan: optimization backends for DIMSWE (SciPy, TAO, PyROL, optax)

Status: Phase 0 done (2026-12-10). The TAO, PyROL and optax spikes ran outside Firedrake, and the
Firedrake shared, TAO and PyROL spikes ran in the Firedrake `main` environment on 1 and 2 ranks.
Results and the plan changes they caused are in `spikes/optimization_backends/RESULTS.md` (§9).
`jax_physics` merged into main (PR #21), and the plan was refreshed against main @ `406cec6`
(2026-12-18). Phase 1 (rename and extract) is PR #28; Phase 2 (shared pieces) is PR #29, with the
two-slot memo of §3.3 moved to Phase 3b. Phase 3a (TAO, `dimswe/optimize_tao.py`) is PR #30, and
Phase 3c (optax, `dimswe/optimize_optax.py`, with its dedicated CI job) is PR #31, Phase 3b (PyROL,
`dimswe/optimize_pyrol.py`, with its CI job) is PR #32, and Phase 3d (Shampoo and SOAP in the optax
backend, §7.6) is PR #33. Phase 4 (workflows and config, §8 without §8.1-8.4) is PR #34, and
Phases 4b-4e are PRs #35-#38; all are merged. Phase 5 (the L2 inner product, §3.7) is PR #39, with `inner_product: diagonal` added in PR #40. Phase 6 is split in two: the MPI tests and CI (§10, PR #42) and the docs (§11, the PR after it). Each Phase 3 backend brings its own CI job with it where it needs
one (PyROL, optax), rather than waiting for Phase 6, so its tests run from the start. Shampoo comes
from Google Research's `scalable_shampoo/optax`, vendored with a float64 patch (§7.6). Drafted 2026-12-09. This plan replaces
[`docs/plans/tao-backend-plan.md`](docs/plans/tao-backend-plan.md) and [`docs/plans/pyrol-backend-plan.md`](docs/plans/pyrol-backend-plan.md) (kept for the record). The optax backend is new here;
there was no earlier plan for it.

**Baseline.** `AMDIS-SNL/DIMSWE` main @ `406cec6`, which has the JAX NN work (`jax_physics`,
PR #21, `plans/jax-nn-plan.md` §0–10) and also the time integrators (PR #18) and the thermal
shallow-water initial conditions (PR #23). The plan was drafted against `jax_physics` @ `c2e6191`
and refreshed on 2026-12-18; all line references are to main @ `406cec6`.

**What was asked**
- One plan covering TAO, rol-python (PyROL) and optax backends.
- Backend-agnostic code in `dimswe/optimize_common.py`, plus one `dimswe/optimize_<backend>.py`
  per backend: SciPy, TAO, PyROL and optax.
- Support optimizing (1) initial conditions, (2) model coefficients and (3) NN parameters.
- TAO and PyROL run in parallel. SciPy and optax can stay serial.

**Decisions so far** (from the two earlier plans and from review)
- Flat module names, as asked. PyROL's proposed package `dimswe/optimize/` is dropped (it was
  PyROL open question 1).
- PyROL uses Sandia's `rol-python` package (module `pyrol`), not the legacy `pyroltrilinos`.
- No `dimswe/optimize.py` compatibility shim (decided in review).
- Each backend accepts only its own native method names, with no SciPy aliases (decided in review).
- On TAO, PyROL and optax, a bounded problem with an unbounded method raises an error rather than
  switching to a bounded variant (`strict_bounds`, decided in review).
- Inner product: `l2` everywhere in the first version, then L2 on field segments in Phase 5
  (§3.7, decided in review).
- TAO and PyROL stop on their own gradient and step tests; `ftol` is not emulated for them (decided
  in review).
- The default backend stays `scipy` (decided in review).
- Multi-stage runs (for example optax Adam, then TAO `bntr`) are a workflow feature (§8.1, decided
  in review).
- `rol-python` and `optax` are installed only in dedicated CI jobs (§10, decided in review).
- The `ic-field` target gets bounds on IC components, for example h ≥ 0 (§8.2, decided in review).
- optax defaults to `adam` (decided in review).
- optax also offers Shampoo (Google Research's distributed Shampoo, vendored) and SOAP
  (`SOAP_JAX`) for the network weights, as optional, experimental methods (§7.6, requested in
  review).
- A new workflow target, `coeffs+ic-field`, trains an IC field together with model coefficients and
  NN weights (§8.3, decided in review).
- The steady Tikhonov term uses an L2 norm on DG0 field coefficients (§8.4, decided in review).
- TAO and PyROL share one reduced-vector layout on a PETSc `Vec` (§3). PyROL therefore needs
  neither a Firedrake-`Function`-backed vector class nor `PartitionedVector` (a change from the
  PyROL plan, explained in §5.1).
- **What "serial" means for SciPy and optax.** Neither backend supports *distributed* controls on
  more than one rank. Both keep working on N ranks when every control is replicated: model
  coefficients, NN weights, IC parameters and steady R constants. In that case every rank runs
  the same optimizer redundantly while the PDE solves stay domain-decomposed, which is exactly
  what SciPy does today.

---

## 0. Summary

```
dimswe/optimize_common.py   new: everything backend-neutral (moved out of optimize.py), plus the shared pieces of §3
dimswe/optimize_scipy.py    git mv of optimize.py, trimmed to the SciPy layer
dimswe/optimize_tao.py      new: PETSc TAO              (parallel; no new dependency)
dimswe/optimize_pyrol.py    new: rol-python / PyROL     (parallel; optional extra `pyrol`)
dimswe/optimize_optax.py    new: optax                  (serial; optional extra `optax`, needs JAX)
```

- **Most of `optimize.py` is not SciPy code.** Of its 1,645 lines, the SciPy-specific parts are the
  method tables and `resolve_hessp_use` through `scipy_options` (`:694-795`), `run_scipy_minimize`
  (`:851-919`) and `ReducedProblem.scipy_bounds` (`:364-371`). Everything else is the
  backend-neutral adjoint layer: trajectories, objectives, `ReducedProblem`,
  `ParametricInitialCondition`, `taylor_test` (`:797`), the checkpoint logic (`:826-849`), and the
  time-dependent and steady drivers.
- **Which controls each backend can run on N > 1 ranks:**

| control | storage after the JAX NN work | layout | SciPy | optax | TAO | PyROL |
|---|---|---|---|---|---|---|
| (2) model coefficients (`coeffs`) | scalar R components of the mixed `coeff` space | replicated | yes | yes | yes | yes |
| (3) NN weights (`coeffs`, network blocks) | one `VectorFunctionSpace(mesh,'R',0,dim=nθ)` Function per network (`dimswe/ml/weights.py`) | replicated; gradient summed over ranks by `ParameterGradient` | yes | yes | yes | yes |
| (1a) IC parameters (`ic-params`) | R-space Functions (`ParametricInitialCondition`) | replicated | yes | yes | yes | yes |
| (1b) IC field (`ic-field` / `ics`) | `(nblocks, local_x_size)` rank-local arrays | **distributed** | serial only | serial only | **yes** | **yes** |
| steady R constants | R | replicated | yes | yes | yes | yes |
| steady DG0 fields | DG0 Function | **distributed** | serial only | serial only | **yes** | **yes** |
| combinations, e.g. `coeffs+ics` | concatenated | mixed | serial only | serial only | **yes** | **yes** |

  The parallel speed-up is in the PDE solves, which use about 0.85, 2.1 and 2.8 s per forward,
  adjoint and HVP call (`TODO-hvp.md:63`); optimizer linear algebra is negligible. What TAO and
  PyROL add is that jobs with field controls, including an IC field trained together with NN
  weights, can use those parallel solves at all.
- **What each new backend brings:**
  - **TAO:** no new dependency (PETSc ships with Firedrake). Bounded Newton methods that use HVPs
    (BNLS, BNTR, BNTL); in SciPy only trust-constr combines bounds with HVPs.
  - **PyROL:** Lin-More (bounds plus HVPs), L-Secant-B, Newton-Krylov, and later a mass-weighted
    inner product (§3.7).
  - **optax:** the standard first-order NN training methods (Adam, AdamW, RMSProp, SGD with
    momentum), learning-rate schedules, gradient clipping, and different optimizers per
    parameter group (for example Adam on the weights and a smaller rate on the scalar
    coefficients), plus an L-BFGS with a zoom line search. Optionally it also brings the
    Kronecker-factored preconditioned methods Shampoo (Google Research's, vendored) and SOAP
    (`SOAP_JAX`) for the network weights (§7.6).
- **HVPs everywhere they are consumed.** Since `plans/jax-nn-plan.md` §8, `reduced_problem` always passes
  `full_hessp`, network weights included (`optimize.py:1029-1034`). TAO's and PyROL's Newton methods
  can therefore train network weights. optax uses no HVPs, Shampoo and SOAP included.
- **Not verified here.** Firedrake isn't installed in this workspace, so nothing has been run. I
  read the sources on `jax_physics` and the APIs from these references:
  - petsc4py 3.26 (TAO);
  - the `rol-python` `2026.11.9.dev1945` wheel (checked when the PyROL plan was drafted);
  - the optax documentation (latest);
  - Google Research's `scalable_shampoo` sources (commit `cd1487a`) and the `SOAP_JAX` README.

  Every runtime assumption is collected in the Phase 0 spikes (§9).

## 1. Baseline: the optimizer after the JAX NN work

```
driver.optimize(...)                    _ODEConstrainedOptimization.optimize :1036-1066
                                        SteadyStateConstrainedOptimization.optimize :1667-1681
  └─ run_scipy_minimize(problem, ...)   :851-919
       ├─ problem.scipy_bounds()                      :364-371
       ├─ resolve_hessp_use(method, ...)              :715, using HESSP_METHODS etc. :695-702
       ├─ report() closure: cached_fun/cached_jac → callback(it, x_full, f, gnorm)   :870-889
       ├─ scipy_options(method, ...)                  :764
       ├─ sp.optimize.minimize(problem.fun, z0, jac=, hessp=, bounds=, callback=)
       └─ res.problem_nfev/njev/nhvp, res.hessp_used; prints (every rank); problem.to_full(res.x)
```

**Reduced problem.** `ReducedProblem` (`:258-371`) maps the optimizer vector to the full vector,
z = x[free]/scale[free], with the reduced Hessian `S Pᵀ H P S`. Its `fun`/`jac` memo compares
points with `np.array_equal` (`:307,316,354,360`). That check is **per rank**, which can deadlock
once controls are distributed (§3.3).

**`reduced_problem(opt_type=...)`** (`:990-1034`):
- `coeffs`: the parameter vector `[scalar coefficients, network weights]`
  (`model.get_coeff_size()`, then `get_network_weights()` / `get_network_weight_names()`,
  `dynamics.py:460-570`). The weights are unbounded with scale 1. Since main @ `50f18c0` the
  scalar coefficients are gathered into one global array on every rank
  (`numpy_helpers.create_global_numpy_arr_from_mixed_function`), because on Firedrake main an
  R value lives on one rank only. So the `coeffs` part of z is already replicated, as §3.2 wants.
- `ics`: all blocks' initial states.
- `coeffs+ics`: both.
- `ic-params`: through `ic_map`. Since the thermal shallow-water work (main @ `d2c3015`), it can
  be bounded: an initial condition may declare `PARAMETER_BOUNDS` (subsaturation in [0, 1],
  `q0` ≥ 0), read by `ParametricInitialCondition.default_bounds` (`:493`).

**Steady state** (`:1528-1681`): elliptic coefficients, as R constants or DG0 fields. The steady
memo is at `:1621-1622`.

**Workflow** (`workflows/optimize_params.py`):

| what | where |
|---|---|
| `DEFAULT_OPTIMIZER` (includes `weight_decay`) | `:60-` |
| mirror tables | `:104-117` |
| `target_has_bounds` (coeffs, and ic-params with spec or default bounds) | `:169` |
| `bounded_method_message`, `merge_ic_bounds`, `check_initial_in_bounds` | `:209-282` |
| `validate_optimizer_spec` | `:285` |
| `Job.append_network_weights` | `:709` |
| `Job.ic_params_bounds` (repeats the method-against-bounds check with the defaults) | `:737` |
| `initial_gradient_report` (per-network norms) | `:793` |
| `optimizer_gtol`: relative = `gtol * grad_max` | `:835` |
| `optimizer_summary` | `:867` |
| `run_job` | `:891`; ic-field serial guard `:895-899` |
| `write_network_weights` | `:1031` |

- Steady: `workflows/steady_state.py`, with the serial guard at `:272-276`.
- `workflows/learned.check_learned_optimizer` (`:149`) now only checks `weight_decay`. The
  weight-decay wrapper sits around the full-space functions of the `ReducedProblem`, so it is
  backend-neutral.

**The three targets asked for, as the workflow exposes them today:**
1. **Initial conditions:** `ic-field` (opt_type `ics`, distributed) and `ic-params` (replicated,
   possibly bounded).
2. **Model coefficients:** `coeffs`, the named coefficients in `parameters:`.
3. **NN parameters:** also `coeffs`. The trained networks' weights follow the named coefficients,
   `networks.<block>.fixed` freezes a network through `free_mask`, and a weights-only job (no named
   coefficients) is allowed.

The plan keeps these targets and adds `coeffs+ic-field`, which trains all three together (§8.3).
It also adds bounds on IC components for the IC-field targets (§8.2). Underneath, the backend layer
now knows the parts of the vector by kind (`coeffs`, `weights:<block>`, `ic:<block>`, `ic-params`,
`steady-R`, `steady-field`), so every backend can lay them out, report on them and, for optax,
optimize them differently (§3.2).

## 2. Rename and extract (Phase 1, no behaviour change)

1. `git mv dimswe/optimize.py dimswe/optimize_scipy.py`, so history follows the SciPy layer.
2. Move everything except `:694-795`, `:851-919` and `scipy_bounds` into
   `dimswe/optimize_common.py`. Blame survives with `git blame -C -C`. `taylor_test` and the
   checkpoint helpers (`:797-849`) sit between the SciPy blocks but are neutral, so they move too.
3. `optimize_scipy.py` imports what it needs from `optimize_common`. The drivers in
   `optimize_common` reach the backends through a lazy dispatcher (§3.5), so there is no import
   cycle.
4. Update the import sites. There is **no** `optimize.py` shim (decided in review, open question 1).
   - `dimswe/__init__.py:31`: `from .optimize import *` → `from .optimize_common import *` and
     `from .optimize_scipy import *`. The other backends are never imported at package import
     time.
   - `workflows/optimize_params.py`, `workflows/steady_state.py`, `workflows/losses.py`,
     `workflows/opt_helpers.py`, `workflows/README.md`; comments and docstrings in
     `dimswe/models.py`, `dimswe/numpy_helpers.py`, `dimswe/advection_initial_conditions.py`.
   - Tests, all found by `git grep` for `dimswe.optimize` on main @ `406cec6`:
     - `tests/gradient_helpers.py`;
     - integration: `test_elliptic_coefficients_solve.py`, `test_learned_components_mpi.py`,
       `test_optimization_workflows.py`, `test_optimizer_end_to_end.py`, `test_profile_hvp.py`;
     - unit: `test_advection_velocity.py`, `test_advection_workflows.py`,
       `test_essential_walls.py`, `test_ic_map_cache.py`, `test_neural_hamiltonian.py`,
       `test_neural_physics.py`, `test_optimize_gradients.py`, `test_optimize_hvp.py`,
       `test_optimize_hvp_storage.py`, `test_optimize_without_coefficients.py`,
       `test_optimizer_methods.py`, `test_parameter_plumbing.py`, `test_persistent_assembly.py`,
       `test_persistent_projection.py`, `test_reduced_problem_hvp.py`, `test_stage_checkpoint.py`,
       `test_tswe_ic_params.py`, `test_well_balanced.py`, `test_workflow_optimizer_tables.py`.
   - The text test `tests/integration/test_optimization_workflows.py:212` reads
     `dimswe/optimize.py`. Point it at `optimize_common.py`.
   - Docs: `docs/sphinx/api/index.rst` and the path references in `docs/sphinx/theory/`
     (`optimization.md`, `hodge_laplacian.md`, `neural_operators.md`, `tswe_test_cases.md`),
     `docs/hessian_vector_products.md`, `docs/hvp_performance_plan.md`. Completed plans and
     handoffs (`HANDOFF-hvp-opt.md`, `TODO-hvp.md`, `TODO-elliptic.md`, `plans/jax-nn-plan.md`,
     ...) are records and keep their old paths.
   - Docstring and comment paths: `numpy_helpers.py`, `advection_initial_conditions.py`,
     `workflows/opt_helpers.py`, `README.md`, `docs/hessian_vector_products.md` (including §29,
     network weights), `docs/hvp_performance_plan.md`, `docs/sphinx/theory/neural_operators.md`,
     `HANDOFF-hvp-opt.md`, `TODO-*.md`.
   - `docs/sphinx/api/index.rst`: list the five modules.
   - Leave `ode_adjoint/ode_optimize.py` alone; it is a legacy copy.
5. Run the full suite on both CI images (release and Firedrake `main`). It must pass unchanged
   before any new code is written.

## 3. Shared pieces in `optimize_common.py` (Phase 2)

Each piece is used by at least two backends. The SciPy backend is re-expressed on top of them, and
its existing tests confirm nothing changed.

### 3.1 `MethodTable`
A frozen dataclass of capabilities per backend.

| field | `SCIPY_METHODS` | `TAO_METHODS` | `PYROL_METHODS` | `OPTAX_METHODS` |
|---|---|---|---|---|
| `backend` | `'scipy'` | `'tao'` | `'pyrol'` | `'optax'` |
| `normalize` | `str.upper` | `str.lower` | `str.lower` | `str.lower` |
| `known` | the 15 `minimize` methods | `lmvm, blmvm, bqnls, bqnkls, cg, bncg, nls, ntr, ntl, bnls, bntr, bntl, tron` (Phase 0: `bqnktr` dropped, `tron` works with a shell Hessian) | `lbfgs, newton-krylov, trust-region, cg` | `sgd, adam, adamw, rmsprop, lbfgs`, plus `shampoo`, `soap` when their packages import (§7.6) |
| `hessp` | `NEWTON-CG, TRUST-NCG, TRUST-KRYLOV, TRUST-CONSTR` | `nls, ntr, ntl, bnls, bntr, bntl` (`tron`) | `newton-krylov, trust-region` | none |
| `hessp_required` | `TRUST-NCG, TRUST-KRYLOV` | same as `hessp` | `newton-krylov` (`trust-region` falls back to a secant model) | none |
| `bounded` | as `:700` | `blmvm, bqnls, bqnkls, bncg, bnls, bntr, bntl, tron` | `lbfgs, trust-region` (Phase 0: bounded `newton-krylov` is 200× Lin-More's cost, or doesn't converge) | `sgd, adam, adamw, rmsprop, shampoo, soap` (by projection, §7.3) |
| `gradient_required` | as `:702` | all | all | all |
| `strict_bounds` | `False` (legacy: warn and ignore) | `True` | `True` | `True` |
| `distributed` | `False` | `True` | `True` | `False` |
| `gtol_norm` | `'max'` (L-BFGS-B's projected max-norm) | `'l2'` | `'l2'` | `'l2'` |
| `default_method(bounded)` | `L-BFGS-B` | `blmvm` / `lmvm` | `lbfgs` | `adam` (decided in review) |

- `strict_bounds`: a bounded problem with an unbounded method raises, because the solver would
  otherwise ignore the bounds silently.
- `resolve_hessp_use(method, use_hessp, use_jacobian, has_hessp, has_bounds, table=SCIPY_METHODS)`
  keeps its body, reads the sets from `table`, and adds the `strict_bounds` branch. The same
  `table=` argument goes on `method_uses_hessp` and `method_supports_bounds`.
- `optimize_scipy` keeps its module constants (`HESSP_METHODS`, `BOUNDED_METHODS`, ...), derived
  from `SCIPY_METHODS`, because tests import them.

### 3.2 Vector layout: `Segment`s and global reductions in `ReducedProblem`

- New constructor arguments:
  - `comm`, the mesh communicator (default `COMM_SELF`);
  - `segments`, a list of `Segment(name, kind, local_size, distributed)` in full-vector order.
    The default is one replicated segment, which is today's behaviour.
- `reduced_problem` (`:990-1034`) sets the segments from the model:

| opt_type | segments |
|---|---|
| `coeffs` | `coeffs` (size `get_coeff_size()`, replicated, omitted if 0), then one `weights:<name>` per network (replicated) |
| `ics` | one `ic:<b>` per block (`local_x_size`, distributed) |
| `coeffs+ics` | both, in that order |
| `ic-params` | `ic-params` (replicated; bounded when the spec or the initial condition's `PARAMETER_BOUNDS` give a finite bound) |

  Steady `reduced_problem` (`:1655`) gets one segment per coefficient block, in
  `coefficients.flatten` order: R constants replicated, DG0 fields distributed.
  - As implemented (Phase 2), a steady block's layout is read from its rank-local sizes
    (`numpy_helpers.component_layouts`), not assumed from its space: on Firedrake main an R
    constant is owned by rank 0, so its block is a distributed segment of size 1 on rank 0 and 0
    elsewhere, and is still counted once. ODE coefficients are already gathered into a global array,
    so they stay replicated.
  - Reductions over ranks use `allreduce` for sums and `allgather` for max and logical and, so
    `ReducedProblem` needs no `mpi4py` op objects and takes any object with `rank`, `size`,
    `allreduce`, `allgather` and `bcast` as `comm` (the unit tests use a fake one).
- The problem derives per-segment free counts (`free_mask` is rank-local for distributed segments).
  From them it offers:
  - `global_dot`, `global_norm` and `global_max_abs`: replicated parts are counted once,
    distributed parts are summed with `allreduce`;
  - `segment_slices(z)` and `segment_norms(g)`, which give the History and
    `initial_gradient_report` their per-network norms without index bookkeeping in the workflow.
- `reduced_bounds()` returns `(lb, ub)` in reduced variables, or None. `optimize_scipy.scipy_bounds`
  wraps it in `sp.optimize.Bounds`; TAO, PyROL and optax consume the arrays.
- `require_layout_supported(problem, table)` raises a clear error when `table.distributed` is
  False, a segment is distributed and `comm.size > 1`. This moves the workflow's serial guards into
  the library (§8).
- `check_replicated(z)` is a debug check: an `allreduce(MAX)` of the differences in the replicated
  parts. It is enabled in the MPI tests and by `DIMSWE_CHECK_REPLICATED=1`, and catches a missed
  reduction (for example a weight gradient that isn't summed).
- `taylor_test` (`:797`) uses `problem.global_dot`.

### 3.3 Collective memo
`fun`, `jac`, `cached_fun` and `cached_jac` compare points with `np.array_equal`
(`:307,316,354,360`). When any segment is distributed and `comm.size > 1`, that check is reduced
with `allreduce(LAND)`, as `_checkpoint_matches` (`:1118-1133`) already does. Otherwise ranks could
disagree on a cache hit, and some would enter a collective forward solve while others skip it,
which deadlocks. Apply the same fix to the steady memo (`:1621-1622`).

Add a two-slot variant as an option: the accepted point plus the latest trial. PyROL's
`update(type=Revert)` and TAO's line-search backtracking then avoid a repeated forward solve.
**Dropped (Phase 3b, measured):** on the quadratic test problems, every PyROL method (lbfgs, bounded
and not; newton-krylov; trust-region, bounded and not; cg) and TAO's lmvm, blmvm, nls and bntr
re-evaluated a point other than the memo's last one once in total (one objective value, in bntr).
A second slot would save almost nothing, so the one-slot collective memo stays.

### 3.4 `IterationReporter` and `finish_result`
- `IterationReporter(problem, callback)` is the `report` closure of `run_scipy_minimize`
  (`:870-889`) as a class.
  - `report(iteration, z, f=None, gnorm=None)` uses `cached_fun`/`cached_jac` when they hit, and
    otherwise the backend's own `f`/`gnorm`.
  - gnorm is `problem.global_norm(g)`.
  - It drops a repeated iteration number, so a backend that reports iteration 0 itself doesn't
    produce a duplicate row.
- `finish_result(res, problem, backend, hessp_used, verbose)`:
  - attaches `problem_nfev/njev/nhvp`, `hessp_used` and the new `backend`;
  - prints the summary block (`:908-915`) on **rank 0 only**; today it prints on every rank.
  - Guard the rank-local `verbose` prints in `jac`/`hessp` (`:1258-1267, 1479, 1500`) the same
    way, and make them print global norms.

### 3.5 `run_minimize` and the backend registry
- `BACKENDS = {'scipy': ..., 'tao': ..., 'pyrol': ..., 'optax': ...}` maps each name to a
  `(module, function, MethodTable)` triple, imported lazily. `available_backends()` reports which
  optional imports work.
- `run_minimize(problem, backend='scipy', **kwargs)` checks `require_layout_supported`, then
  dispatches.
- Both drivers' `optimize()` gain `backend='scipy'` and `backend_options=None`, and call
  `run_minimize`. `test_optimizer_methods.py`'s stand-in `self` keeps working, because only
  `self.verbose` is read.
- Every `run_<backend>_minimize` has **the same signature** and returns `(x_full, OptimizeResult)`:

  `(problem, method, use_jacobian, gtol, ftol, maxiter, callback, return_result, verbose, use_hessp, use_bounds, xtol, backend_options)`

### 3.6 `ReducedVecMap`: the reduced vector as a PETSc `Vec` (TAO and PyROL)
This was `TaoVectorMap` in the TAO plan. It lives in common because PyROL uses it too; petsc4py is
always present with Firedrake.

- The `Vec` lives on `problem.comm`. Its local part on each rank holds the free entries of the
  distributed segments, and **on rank 0 only**, the free entries of the replicated segments
  (coefficients, NN weights, IC parameters). A replicated entry then counts once in every PETSc
  dot product and norm.
  - Phase 0 (Shared 1e) confirmed that Firedrake `main` puts R values on rank 0, with owned size
    0 on the other ranks, so an R Function's `dat.vec` already has this layout and can be aliased.
    Writes still take `data_wo` on every rank.
  - Distributed `dat.data` holds owned dofs only (`numpy_helpers.py`), so the local sizes add up to
    the true global size.
- Precomputed index arrays give three operations:
  - `to_vec(z, vec)`;
  - `from_vec(vec) -> z`: distributed parts are copied locally, and the replicated parts are
    broadcast from rank 0 with `comm.Bcast`. With nθ ≈ 10³–10⁴ that is at most tens of kB per
    evaluation, negligible next to a PDE solve.
  - `bounds_vecs(lb, ub)`: ±inf become `±PETSc.INFINITY`.
- Serial runs, and runs with replicated segments only, use the same code: rank 0 holds the whole
  `Vec`.
- Every TAO and PyROL callback is collective, so all ranks enter `fun`/`jac`/`hessp` together.

### 3.7 `RieszMap` (Phase 5, optional)
An inner product per segment, on the reduced `Vec`:
- l2 (identity) for replicated segments, which are scalars and network weights;
- optionally L2 (the mass matrix) for distributed field segments that have no free mask and a
  uniform scale. `ic-field` has neither, by validation. The inverse reuses
  `assembly.shared_mass_solver` (`MassSolver`).

PyROL uses it in `dot`/`dual()`. TAO uses it through `setGradientNorm` and `setLMVMH0`. The first
version uses `l2` everywhere, which matches SciPy; L2 on field segments comes in Phase 5 (decided in
review, open question 4).

**As implemented (Phase 5).** The L2 inner product is a change of variables, not a Riesz map
inside TAO and PyROL: `lumped_l2_scaling` gives per-dof factors `sqrt(|Omega| / m_i)` from the
lumped mass `m_i`, and the workflow's `optimizer.inner_product: auto` multiplies them into the
scaling factors of the field variables (the `ic-field` / `coeffs+ic-field` state, steady field
parameters). With `z = x / S`, `z^T z` is the lumped L2 norm, so the gradient in `z` is the L2 Riesz
representative and every gradient-norm test is the L2 dual norm. Reasons for the deviation:
- it works for every backend, SciPy and optax included, and bounds stay boxes (a diagonal scaling);
- Phase 3a found that TAO's `lmvm` exposes no LMVM matrix (`getLMVMMat` fails, `setLMVMH0` had no
  effect), so `setLMVMH0(M)` could not be relied on;
- `ReducedVecMap` and the backends stay unchanged.
It is the lumped mass, not the consistent one: exact for DG0, spectrally equivalent for P1/Q1 and
Gauss-Lobatto-Legendre elements (the model's `lump_mass` spaces); a space with nonpositive row
sums is rejected. Scalars and network weights stay l2 (the factor of an R block is 1). The value is
job-level (not per stage), since it changes the problem's variables. Checks: on a DG0 misfit over
graded meshes L-BFGS (SciPy, TAO) needs 1-2 iterations with `auto` on every mesh and 70-110 with
`l2` (`tests/unit/test_l2_inner_product.py`), and the ic-field twin's TAO `lmvm` iteration count
at 4 x 4 and 8 x 8 cells (`slow`, `tests/integration/test_optimizer_backends_workflow.py`).

**Follow-up: `inner_product: diagonal`.** The lumped mass does not exist for H(div)/H(curl) spaces:
for a Piola-mapped basis the row sum `int phi_i . (1, ..., 1)` is not a mass, and its sign follows
the mesh's orientations (on the reference quadrilateral half of the RTCF1-3 basis functions give
negative values), so `auto` failed on the CF velocity at every order. `auto` now rejects
Piola-mapped spaces outright, and `optimizer.inner_product: diagonal` (`diagonal_l2_scaling`) uses
the diagonal of the consistent mass, `M_ii > 0` for any basis and spectrally equivalent to `M` on
shape-regular meshes with mesh-independent constants. It equals `auto` where the mass is diagonal
(DG0, DG on Gauss-Legendre points: the LP state at orders 1-3 on affine quadrilaterals) and also
covers higher-order Lagrange on simplices. Checks: `tests/unit/test_l2_inner_product_models.py`
(LP and CF states at orders 1-3), a consistent-P2-mass misfit on graded meshes in
`tests/unit/test_l2_inner_product.py` (L-BFGS needs at most 10 iterations with `diagonal` on every
mesh), and ic-field on the LP and CF models at orders 1 and 2 (`slow`,
`tests/integration/test_optimizer_backends_workflow.py`).

### 3.8 Stopping helpers
- `ftol_reached(f_prev, f, ftol)` is L-BFGS-B's rule, (f_prev − f)/max(|f_prev|, |f|, 1) ≤ ftol.
  Only optax uses it (`lbfgs`, through `stalled` with patience 1). TAO and PyROL don't emulate
  `ftol`; they stop on their own gradient and step tests (decided in review, open question 5).
- `stalled(history, ftol, patience)` is for non-monotone methods (optax's first-order methods): it
  stops when the best f hasn't improved by relative `ftol` for `patience` iterations.
- `projected_gradient_norm(z, g, lb, ub)` = `‖z − P(z − g)‖`, used where the backend doesn't report
  one (optax).

## 4. TAO backend (`optimize_tao.py`, Phase 3a; parallel)

### 4.1 Callbacks
- `tao.setObjective(obj)` and `tao.setObjectiveGradient(objgrad)`, where `objgrad(tao, x, g)` =
  `z = vmap.from_vec(x)`; `f = problem.fun(z)`; `to_vec(problem.jac(z), g)`; `return f`.
- **Hessian:** a shell Mat, `PETSc.Mat().createPython(((nloc, N), (nloc, N)), ReducedHessian(problem, vmap), comm)`.
  - `setHessian` stores the current z; `mult(mat, p, y)` = `to_vec(problem.hessp(z, from_vec(p)), y)`.
  - It is set only when `resolve_hessp_use(..., table=TAO_METHODS)` returns True. Each Krylov
    iteration costs one HVP, so `nhvp` keeps its meaning.
  - The Newton KSP gets no matrix-based PC. TAO's default LMVM preconditioner for the BNK family
    needs no matrix entries (Phase 0).
- **Bounds:** `tao.setVariableBounds(vmap.bounds_vecs(*problem.reduced_bounds()))` when `use_bounds`.
- **Initial point:** `tao.setSolution(to_vec(problem.z0))`.

### 4.2 Options
- `tao.setType(method)`, then DIMSWE's defaults: `setTolerances(gatol=gtol, grtol=0, gttol=0)` and
  `setMaximumIterations(maxiter)`.
- Then `backend_options['options']`: a nested dict flattened with
  `assembly.flatten_solver_parameters`, inserted under a unique prefix `dimswe_tao_<n>_` and read
  with `setFromOptions()`, so user options override the defaults. This is how to set things like
  `tao_bnk_ksp_type`, `tao_ls_type` or `tao_lmvm_mat_lmvm_num_vecs`.
  - Remove the inserted options after the solve, as `MassSolver` does with its prefixes.
- With `verbose`, add `tao_monitor`. PETSc prints on rank 0 only.

### 4.3 Monitor, stopping and result
- `tao.setMonitor(monitor)`: read `its, f, gnorm, cnorm, xdiff, reason = tao.getSolutionStatus()`,
  then call `reporter.report(its, from_vec(tao.getSolution()), f, gnorm)`.
  - Phase 0 confirmed that TAO calls the monitor at `its = 0`, so no pre-report is needed.
- **ftol:** not used. TAO stops on its own gradient and step tests only, so the monitor only
  reports and never sets a converged reason. A non-default `ftol` gets a rank-0 warning (§8).
- **xtol:** TAO's own step tolerance, the option `tao_steptol` (Phase 0), set through the options
  prefix; it stops with `CONVERGED_STEPTOL` and is accepted for every type.
- **gtol:** `gatol` tests the 2-norm of the (projected) gradient (`gtol_norm = 'l2'`, §8).
- **Result:** `OptimizeResult(x, fun, nit, success=reason>0, status=int(reason), message=<ConvergedReason name>)`,
  plus `tao_type`, `tao_reason` and the final gradient norm, then `finish_result(..., backend='tao')`.
  Phase 0: with a `gatol` tighter than the line search can resolve, `lmvm`/`blmvm` reach the
  minimizer but stop with `DIVERGED_LS_FAILURE` (SciPy does the same), so the final gradient norm
  is what tells such a run apart from a real failure.
- **LMVM defaults (Phase 3a, from CI).** On an `ics` problem in physical units (loss about 1e16 at
  a 1% perturbation) `lmvm` stopped after two evaluations with `DIVERGED_LS_FAILURE`. TAO's LMVM
  starts from the identity, so its first trial point is a unit step along the raw gradient; the
  model returns inf there, and the More-Thuente line search gives up on an infinite value instead
  of backtracking. Reproduced with serial PETSc 3.26.2 on a quadratic in physical units, then:
  - `lmvm` scales its first step to min(1, 2|f0|/‖g0‖²), TAO's own estimate for its CG and BQN
    types;
  - `lmvm` and `blmvm` use scalar J0 rescaling (`mat_lmvm_scale_type: scalar`, sᵀy/yᵀy as in
    SciPy's L-BFGS-B) instead of TAO's diagonal rescaling, which corrects only along the last
    step and overshot on the next one. On well-scaled quadratics it also took 1.1 evaluations per
    iteration instead of 1.7, with no failures (diagonal: 2 of 12 bounded runs).
  - Rejected: the Armijo line search backtracks from inf, but took 7.7 evaluations per iteration
    on well-scaled quadratics and stalled `blmvm` on bounded ones.
  - `blmvm`'s first step can't be scaled: it resets the initial step to 1 before every line
    search, and TAO clamps the LMVM's initial inverse-Hessian scale to [1e-7, 100]. Badly scaled
    bounded problems therefore need parameter scales (`parameters.<name>.scale`); a strict
    `xfail` test records the limitation.
  - TAO gives `lmvm`'s matrix the bare options prefix `tao_lmvm_`, so its options are set
    unprefixed for the solve and removed afterwards.
- Destroy the Tao, the Vecs and the shell Mat at the end.

### 4.4 Methods

| TAO type | bounds | HVPs | closest SciPy method |
|---|---|---|---|
| `lmvm` | no | no | BFGS / L-BFGS-B without bounds |
| `blmvm` | yes | no | L-BFGS-B (**default when bounded**) |
| `bqnls`, `bqnkls` | yes | no (LMVM model) | — (`bqnktr` dropped: hit the iteration limit in Phase 0) |
| `cg` / `bncg` | no / yes | no | CG |
| `nls` | no | required | Newton-CG |
| `ntr`, `ntl` | no | required | trust-ncg / trust-krylov |
| `bnls`, `bntr`, `bntl` | yes | required | trust-constr (but bounds-native) |
| `tron` | yes | required | — (works with a shell Hessian, Phase 0) |

Left out: derivative-free and least-squares types (`nm`, `pounders`, `brgn`), constrained types
(`almm`, `ipm`, `pdipm`), `gpcg` and `owlqn`.

## 5. PyROL backend (`optimize_pyrol.py`, Phase 3b; parallel)

### 5.1 Vector: `ReducedPetscVector(pyrol.Vector)` on the shared `ReducedVecMap`
The PyROL plan wrapped Firedrake `Function`s, with a `PartitionedVector` for composite controls. It
never said how free masks and scaling apply: the free subset of an R space isn't a `Function`.
Building PyROL on the same reduced `Vec` as TAO avoids that, removes `PartitionedVector`, and leaves
one parallel layout to test.

| method | implementation | communication |
|---|---|---|
| `plus`, `axpy`, `scale`, `set`, `zero`, `setScalar` | PETSc Vec operations | none |
| `clone` | `vec.duplicate()` | none |
| `dot`, `norm` | `VecDot` / `VecNorm` (l2), or through the `RieszMap` (§3.7) | allreduce |
| `dual()` | self (l2), or the cached Riesz image | none |
| `dimension`, `basis` | global size; `setValue` on the owning rank | collective |
| `applyUnary`, `applyBinary` | numpy on `getArray()` | none |
| `reduce` | numpy on the local part, then `allreduce` with the matching op | allreduce |
| `randomize` | seeded per rank | none |

- **`ReducedVecBounds(pyrol.Bounds)`** overrides `project`, `projectInterior`, both
  `prune{Upper,Lower}Active` overloads and `isFeasible`, with numpy on the local arrays.
  `Elementwise::Min/Max` are not bound to Python, so stock `Bounds` would fall back to a per-entry
  Python loop.

### 5.2 Objective adapter
`PyROLObjective(pyrol.Objective)` wraps `ReducedProblem`:
- `value`, `gradient` and `hessVec` go through `vmap.from_vec` / `to_vec`;
- `update(x, type, iter)` drives the two-slot memo (§3.3);
- `tol` is ignored, since derivatives are exact.

### 5.3 Methods and `ParameterList`

| DIMSWE name | without bounds | with bounds | HVPs |
|---|---|---|---|
| `lbfgs` (default) | line search + LBFGS secant | L-Secant-B (or projected quasi-Newton) | no |
| `newton-krylov` | line-search Newton-Krylov (CG) | — (error; Phase 0: ROL's Line-Search Projected Newton hit the iteration limit in one environment and needed about 200× Lin-More's evaluations in the other, so use `trust-region`) | required |
| `trust-region` | truncated CG | Lin-More | yes, or a secant model when `use_hessp: false` |
| `cg` | nonlinear CG | — (error) | no |

How the existing options map:
- `maxiter` → `Status Test/Iteration Limit`
- `gtol` → `Gradient Tolerance`. Relative tolerances are pre-multiplied by `grad_norm` in the
  workflow, as for TAO (§8), so `Use Relative Tolerances` stays false and the two parallel
  backends mean the same thing by `gtol`.
- `xtol` → `Step Tolerance`
- `ftol` → not used; ROL stops on its gradient and step tests (warning as for TAO, §8)
- L-BFGS memory → `General/Secant/Maximum Storage: 10`
- anything else → `backend_options['parameters']` (a nested dict) or `parameter_file` (YAML),
  merged on top

Phase 0: the key paths take effect, and ROL picks Lin-More or L-Secant-B by itself when a bound
constraint is present. The nested settings are built with `ParameterList.set` (assigning a dict
raises). `ParameterList.unused` reports every top-level sublist as unused even after it was used,
so it can't validate user keys: check them against DIMSWE's own list, or not at all.

### 5.4 Run, callback and result
1. Build a `pyrol.Problem`, with `ReducedVecBounds` when bounded. Optionally run `problem.check`
   (collective; rank 0 prints).
2. A `CallbackStatusTest(pyrol.StatusTest)` calls `reporter.report` before each iteration and
   defers to ROL's own status test for stopping.
3. `solve(getCout(), status, True)` on rank 0, and the stream-less overload on the other ranks.
4. Build an `OptimizeResult` from `getAlgorithmState()`, add `backend='pyrol'` and the counters,
   then call `finish_result`.

- **As implemented (Phase 3b):**
  - Without `xtol` the step tolerance is 0, so a stop on ROL's step test means a zero step (a
    failed line search) and is reported as `success: False`; with `xtol` it is convergence.
  - Badly scaled problems: ROL 2's line search starts every iteration from a unit step, and its
    quasi-Newton and CG directions start from the raw gradient; it has no first-iteration step
    scaling (ROL 1's `Normalize Initial Step Size` is gone). On the TAO test's physical-units
    problem `trust-region`, `newton-krylov` and bounded `lbfgs` converge, while unbounded `lbfgs`
    and `cg` cannot take a first step (strict `xfail` tests); such problems need parameter scales.
  - CI: a dedicated `tests main (pyrol)` job installs the pinned `rol-python` and runs the
    `pyrol`-marked tests, serially and under `mpiexec -n 2`.

ROL runs SPMD: every reduction goes through the vector's global `dot`/`norm`/`reduce`, so every
rank sees identical scalars and takes the same branch. Results are reproducible at a fixed rank
count; serial and N-rank runs agree only to round-off.

## 6. Where NN weights need care (all backends)

- **Size and layout.** nθ is about 10³ (the plumbing tests) and grows with `hidden`. The weights are
  replicated (`get_weights` reads `dat.global_data` on every rank), and `ParameterGradient` sums the
  gradient over ranks. So they are just one more replicated segment per network: on rank 0 in the
  TAO/PyROL `Vec`, and identical on every rank for SciPy and optax. `check_replicated` (§3.2) guards
  that invariant in the MPI tests.
- **Scaling.** The weights have scale 1 and no bounds. They are in the same reduced vector as
  coefficients, which have per-coefficient scales, so quasi-Newton methods see one vector with
  mixed scaling. optax can treat the two groups separately (§7.2). For the others, the existing
  `parameters.<name>.scale` is the knob.
- **Weight decay.** `optimizer.weight_decay` (λ/2 ‖θ − θ0‖², `workflows/learned.py`) wraps the
  full-space functions, so it works unchanged on every backend. optax's `adamw` decoupled decay is
  a different regularizer: it pulls towards 0 in scaled variables, not towards θ0. Validation
  rejects `adamw` with a nonzero `optimizer.weight_decay`, and the docs explain the difference.
- **HVPs.** Available for weights since `plans/jax-nn-plan.md` §8, so TAO `bnls/bntr/nls/ntr` and PyROL
  `newton-krylov/trust-region` train networks. Cost grows with nθ (`plans/jax-nn-plan.md` §10).
- **Outputs.** History's `<block>.weights_norm` / `.weights_change` columns, the per-network
  initial-gradient norms and `write_network_weights` all read `x_full` from the callback and the
  result. They don't depend on the backend, and they can use `segment_norms` in place of
  hand-computed slices.
- **JAX threads.** XLA's CPU threads against MPI ranks (`XLA_FLAGS`, `getting_started.md`). This
  matters most for TAO/PyROL runs on many ranks, and for optax, which uses JAX in the optimizer
  itself.

## 7. optax backend (`optimize_optax.py`, Phase 3c; serial)

### 7.1 Imports and precision
- optax is imported lazily. The import enables `jax_enable_x64`, as `dimswe.ml.jax_setup.import_jax`
  does; x64 is process-global and is already on whenever learned components are loaded.
- Use a separate import check with its own message naming the `optax` extra. Don't reuse
  `import_jax`: its error is about Firedrake `main` and the learned-component gate, which the optax
  backend doesn't need. It runs on analytic models on the Firedrake release too.
- `require_layout_supported` refuses distributed segments on more than one rank.

### 7.2 Parameters as a pytree
- z is presented to optax as a dict keyed by segment name: `{'coeffs': ..., 'weights:<block>': ...,
  'ic:<b>': ..., 'ic-params': ...}`, built from the segment layout (one `jnp.asarray` slice per
  segment; float64).
- With `backend_options['partition']` set, the optimizer is
  `optax.partition({label: transform, ...}, param_labels)`, where each segment's label is its kind
  (`coeffs`, `weights`, `ic`, `ic-params`) or its name. For example: Adam with `1e-3` on the
  weights, and Adam with `1e-4` on the scalar coefficients. Fixed entries are already removed by
  `free_mask`, so nothing needs to be frozen inside optax.
- Optional chain pieces: `clip_by_global_norm(clip_norm)` before the method, and a learning-rate
  schedule from `optax.schedules` (`{name, kwargs}`).

### 7.3 Loop
```
z ← z0 (projected onto the bounds if bounded); state ← opt.init(tree(z))
for k = 0 … maxiter:
    f, g = problem.fun(z), problem.jac(z)         # memoized; one forward + one adjoint
    reporter.report(k, z, f, ‖g‖)
    stop if projected_gradient_norm ≤ gtol, or stalled(…, ftol, patience), or step norm ≤ xtol (k > 0)
    updates, state = opt.update(tree(g), state, tree(z), **extra)
    z ← apply_updates(z, updates); if bounded: z ← projection_box(z, lb, ub)
```
- **Bounds:** `sgd/adam/adamw/rmsprop` use `optax.projections.projection_box` after every step
  (projected gradient methods). `lbfgs` with bounds raises (`strict_bounds`); use SciPy L-BFGS-B or
  TAO `blmvm`. Like Newton-CG today, the `coeffs` target therefore needs `use_bounds: false` with
  optax `lbfgs`.
- **Stopping:** `gtol` on the (projected) gradient 2-norm. `ftol` through `stalled` with
  `patience` (default 20 for first-order methods, 1 for `lbfgs`, where it reduces to
  `ftol_reached`), because Adam and SGD aren't monotone. `ftol <= 0` turns the test off
  (Phase 3c): with ftol 0, `stalled` would stop an oscillating Adam or RMSprop run whenever
  `patience` iterations pass without a new best value, well before it converges. The `xtol` step test skips zero steps
  at the start: SOAP's first update is exactly zero (Phase 0), so a step test there would stop the
  run at once.
- **Result:** first-order methods return the **best** iterate seen (lowest f), and the last iterate
  is recorded as `x_last`. `lbfgs` returns the last. The result gets `nit`, `success`, a
  stop-reason `message` and `optax_method`, then `finish_result(..., backend='optax',
  hessp_used=False)`.

### 7.4 `lbfgs`: the objective as a JAX function
optax's `lbfgs` and `scale_by_zoom_linesearch` need `value`, `grad` and `value_fn` in
`update(...)`. `optax.value_and_grad_from_state` expects `value_fn` to be differentiable with
`jax.value_and_grad`. The Firedrake objective isn't, so wrap it:
- `jax_objective(problem)` is a `jax.custom_vjp` function. Its primal is
  `jax.pure_callback(problem.fun, ShapeDtypeStruct((), float64), z)`, and its backward pass is
  `pure_callback(problem.jac)` times the cotangent.
- The memo makes repeated calls at the same point free, which matters because `pure_callback`
  may be called more than once per point. The objective is deterministic in z, so it qualifies as
  "pure".
- Reuse the value and gradient from the line-search state with `value_and_grad_from_state`.
- Phase 0 checks that this works eagerly and inside the line search's loop, and counts
  forward/adjoint evaluations per iteration against SciPy L-BFGS-B on the quadratic problem. If it
  doesn't work, drop `lbfgs` from the optax table; SciPy and TAO already cover L-BFGS.

### 7.5 Methods

| name | optax | bounds | notes |
|---|---|---|---|
| `adam` (default) | `optax.adam(lr, b1, b2, eps)` | projection | standard NN training |
| `adamw` | `optax.adamw(lr, ..., weight_decay)` | projection | not with `optimizer.weight_decay` (§6) |
| `rmsprop` | `optax.rmsprop(lr, ...)` | projection | |
| `sgd` | `optax.sgd(lr, momentum, nesterov)` | projection | |
| `lbfgs` | `optax.lbfgs(memory_size=10)` with the zoom line search | no | needs §7.4 |
| `shampoo` | `distributed_shampoo` from the vendored Google Research copy, on the weights | projection | optional, §7.6 |
| `soap` | `soap_jax.soap`, on the weights | projection | optional, §7.6 |

Method keyword arguments come from `backend_options['kwargs']`. The learning rate is in **reduced,
scaled variables** (z = x/scale); the docs and the examples say so.

### 7.6 Shampoo and SOAP (optional, for network weights)
Both keep running statistics of the gradient as Kronecker factors, one pair per weight matrix, and
precondition with them. SOAP runs Adam in the eigenbasis of Shampoo's preconditioner. They are
"second order" only in that loose sense: they use no Hessian and no HVPs, so `hessp` stays empty for
optax, and they cost one forward and one adjoint per iteration, like Adam.

- **Packages.** Both are lazy, optional imports behind a new extra, separate from `optax`:
  - **Shampoo:** Google Research's distributed Shampoo, `scalable_shampoo/optax/distributed_shampoo.py`
    in `google-research/google-research` (Apache-2.0). It isn't on PyPI, so it is vendored as
    `dimswe/third_party/scalable_shampoo/`: `distributed_shampoo.py`, `quantization_utils.py`, the
    license, and an `UPSTREAM.txt` with the commit and the patch. Phase 0 tested commit `cd1487a`
    (7 December 2026).
    - Not `optax-shampoo` 0.0.6, a 2022 repackaging of the same code, which doesn't run on current
      JAX (Phase 0). Not `scalable_shampoo/jax/shampoo.py` either: it is built on `flax.optim`,
      which Flax removed.
    - **Float64 patch.** Upstream hardcodes `jnp.float32` for its statistics, preconditioners and
      momentum, and as its "not quantized" sentinel, while it computes inverse roots in float64
      under x64. So under DIMSWE's x64 the first update fails. The patch replaces every
      `jnp.float32` with `_state_dtype()`, which returns float64 under x64 (float32 otherwise, so
      it is upstream unchanged with x64 off). The vendored copy is produced by
      `dimswe/third_party/patch_shampoo.py` (adapted in Phase 3d from the spike's copy, which stays as the record;
      `--fetch` downloads the pinned upstream commit),
      so a later upstream commit is re-vendored by rerunning it. Vendoring also turns upstream's
      absolute `scalable_shampoo.optax.quantization_utils` import into a relative one.
    - It needs `flax` (only `flax.struct`) and `chex`, which go into the extra. It is imported
      lazily, so DIMSWE without the extra is unaffected.
  - **SOAP:** `SOAP_JAX` (MIT), an unofficial port of the PyTorch reference implementation. It is not
    on PyPI, so it is installed from git, pinned to commit `a7c92f1` (`soap-jax` 0.2.2, July 2026).
    That commit is after the 2026-01-09 fix to stale EMA updates and also fixes float64 parameters.
  - Phase 0 confirmed the import names and signatures; both return an optax `GradientTransformation`.
  - `pyproject.toml`: `optax-precond = ["flax", "chex", "soap-jax @ git+https://github.com/haydn-jones/SOAP_JAX@a7c92f1"]`.
    A direct git reference can't go into a package published on PyPI. If DIMSWE is published, SOAP
    is vendored the same way as Shampoo.
  - If `soap_jax`, or Shampoo's `flax`/`chex`, doesn't import, running that method raises an
    `ImportError` that names the `optax-precond` extra.
    - **Deviation (Phase 3d):** `shampoo` and `soap` are always in `OPTAX_METHODS.known`, rather
      than only when their packages import. The method tables are read for validation without
      importing optional packages (`get_method_table` doesn't require them), so a static table
      keeps validation cheap and the same on every installation. An error naming the extra is also
      clearer than "unknown method" for a documented method.
  - `pyproject.toml` and the optax CI job pin the full commit hash `a7c92f174c49…`, not the short
    one, so pip never has to resolve an abbreviation.
- **Weights in their layer shapes.** Kronecker factors need the weight *matrices*. On a flat 1-D
  vector, Shampoo reduces to a diagonal method, and SOAP (with `precondition_1d: false`) to plain
  Adam. So for these two methods, each `weights:<block>` segment of the pytree (§7.2) is unflattened
  into the network's own parameter pytree (layer matrices and biases). That needs two small additions
  to the JAX NN code:
  - a public `PointwiseNetwork.unravel` (today the private `_unravel`, `dimswe/ml/networks.py:105`);
  - `Dynamics.get_networks()`, in the same order as `get_network_weights()`.

  This works because a network segment is all-or-nothing in `free_mask` (`networks.<block>.fixed`)
  and has scale 1, so the free reduced entries are θ itself. A partially fixed network is rejected
  for these methods.
- **Other segments.** Coefficients, IC parameters and IC fields have no matrix structure, and a dense
  Kronecker factor of an IC field would be n² in size. By default, these two methods therefore apply
  only to `weights` labels, through `optax.partition`, and every other segment gets `adam` with the
  same learning rate. `backend_options['partition']` overrides that as usual. A job with no trained
  network is rejected for `shampoo`/`soap`.
- **Defaults and options.**
  - SOAP's `weight_decay` defaults to **0** in DIMSWE (as in `soap-jax` 0.2.2; its README example
    uses 0.01). A nonzero value
    is decoupled decay towards 0, with the same rule as `adamw`: it can't be combined with
    `optimizer.weight_decay` (§6).
  - **Shampoo defaults are DIMSWE's own, not upstream's** (Phase 0, on a Kronecker-structured
    two-layer problem):
    - `best_effort_shape_interpretation: false`: a Kronecker factor per weight dimension. Upstream
      merges small dimensions (up to 4096), so a 4×8 weight becomes one 32-vector with a single
      full-matrix statistic and no Kronecker structure.
    - `exponent_override: 2`: inverse square roots of the factors, not upstream's fourth roots.
    - `graft_type: ADAGRAD`: upstream's default SGD grafting gives each layer plain SGD's step
      length, so it needs lr < 2/λmax and diverged at every rate tried.
    - `beta2: 0.99`, `start_preconditioning_step: 1`, `preconditioning_compute_steps: 1` (the
      factors are at most a few 32×32 matrices), `block_size: 128`, `weight_decay: 0`.

    With these, Shampoo reached 5e-11 of the initial loss in 1,000 iterations, against 1.5e-4 for
    SOAP, 7.5e-2 for Adam, and 5.7e-2 for Shampoo with upstream's defaults (RMSprop grafting). The
    comparison run below re-checks them on DIMSWE's losses.
  - Other Shampoo settings go through `backend_options['kwargs']` (`graft_type` by name), along
    with SOAP's `precondition_frequency` and `precondition_1d`.
  - Float64 (Phase 0): SOAP at `a7c92f1` runs in float64 as is. Shampoo runs in float64 after the
    patch. In float32 its statistic lost positive semidefiniteness on the test problem (smallest
    eigenvalue −176 against a largest of 1.7e10), which float64 avoids.
- **Stopping and result.** As for the other first-order optax methods: projected-gradient `gtol`,
  `stalled` with patience, the best iterate returned.
- **Compiled step (Phase 3d).** The first-order loop compiles the transformation's `update` and
  `apply_updates` into one `jax.jit` step, for every first-order method. Op by op, Shampoo's update
  took about 0.75 s per iteration on the 4×8/8×2 test problem (about 70 times slower than
  compiled), and SOAP's about the same. Results are unchanged; Phase 0's spike already compiled it.
- **Tests (Phase 3d, `tests/unit/test_optimize_optax_precond.py`).** Phase 0's Kronecker problem,
  through the backend, with two coefficients in front of the weights. Measured over 1,000
  iterations at learning rate 0.01 (relative network loss): Adam 8.5e-2, SOAP 3.4e-4, Shampoo
  5.4e-11, as in Phase 0. The thresholds are 3e-3 for SOAP and 1e-8 for Shampoo (10× and about
  200× of margin for platform differences in eigendecompositions and matrix roots), and Adam must
  stay above 1e-2 so the problem still separates the methods. The tests also check that the
  coefficients follow Adam's iterates exactly (or the user's partition), the layer shapes and
  float64 state, the defaults, bounds, the layout errors and the missing-package errors.
- **Comparison run deferred to Phase 4.** The `compare_optimizers` run on the NN Hamiltonian twin
  needs the workflow and config support of §8, so it is part of Phase 4.
- **Cost.** The networks are small (for example `hidden: [32, 32]`), so the factors are at most a few
  32×32 matrices per layer. Optimizer cost stays negligible next to a PDE solve.
- **Expectations.** Both methods were tuned for stochastic mini-batch training of large models.
  DIMSWE's losses are deterministic and full-batch, and their benefit there is unknown. They are
  added as experimental methods and judged by a `compare_optimizers.py` run on the NN Hamiltonian twin
  against `adam`, L-BFGS-B and TAO `bntr`.
- **Fallback.** If a later JAX/optax/flax breaks the vendored Shampoo, re-vendor a newer upstream
  commit with the patch script. If that fails too, drop `shampoo` from `known` and keep `soap`.

## 8. Workflows and config (Phase 4)

- **`DEFAULT_OPTIMIZER`** (`optimize_params.py:60`) gains:

  ```yaml
  backend: scipy            # scipy | tao | pyrol | optax
  method: null              # resolved per backend by default_method, then written to optimize.cfg/result.yaml
  inner_product: l2         # l2 | auto | diagonal (L2 on field segments, Phase 5)
  tao:   {options: {}}
  pyrol: {parameters: {}, parameter_file: null, check: false}
  optax: {learning_rate: 1.0e-3, schedule: null, clip_norm: null, kwargs: {}, partition: null, patience: null}
  ```
  Existing configs that name no backend still record `L-BFGS-B`.
- **Mirror tables** (`:104-117`): restructure into `METHOD_TABLES = {"scipy": ..., "tao": ...,
  "pyrol": ..., "optax": ...}`, including `distributed` and `gtol_norm`. They still can't import
  `dimswe` without Firedrake, so they stay a mirror. `tests/unit/test_workflow_optimizer_tables.py`
  checks all four against the runtime tables (skipping the ones whose import fails).
- **`validate_optimizer_spec`** (`:285`):
  - checks `backend`;
  - validates `method`, `use_hessp`, bounds and `xtol` against that backend's table, with strict
    bounds for the new backends;
  - warns (rank 0) when `ftol` differs from the default under `tao` or `pyrol`, which stop on their
    gradient and step tests only, and records `ftol: null` in `result.yaml` for them;
  - rejects a non-empty section for a backend other than the selected one, `adamw` with
    `weight_decay`, `optax.partition` labels that match no segment, and unknown schedule names.
  - The agreement tests (`test_workflow_validation_agrees_with_runtime_checks` and, for bounded
    `ic-params`, `test_workflow_ic_params_bounds_agree_with_runtime_checks`) loop over every
    backend.
- **Bounded `ic-params`.** Main already decides whether the target is bounded
  (`target_has_bounds`, with spec bounds at validation time and the initial condition's defaults in
  `Job.ic_params_bounds`) and rejects SciPy's second-order methods that would ignore the bounds
  (`bounded_method_message`). Both checks become backend-aware: `Job.ic_params_bounds` and
  `validate_optimizer_spec` ask the selected backend's table (`bounded`, `strict_bounds`) instead of
  SciPy's `HESSP_METHODS`/`BOUNDED_METHODS`, and `bounded_method_message` names that backend's
  bounded methods (TAO `blmvm`/`bntr`, PyROL `lbfgs`/`trust-region`, optax by projection). With
  `method: null`, `default_method(bounded)` uses the same decision, so a bounded `ic-params` job gets
  `blmvm` under TAO. `check_initial_in_bounds` and `merge_ic_bounds` stay as they are.
- **`optimizer_gtol`** (`:835`) becomes backend-aware. With `tolerance: relative`, it multiplies
  `gtol` by `grad_max` when `gtol_norm == 'max'` (SciPy, as today) and by `grad_norm` (the global
  2-norm) otherwise. `initial_gradient_report` (`:793`) computes both through
  `problem.global_norm` / `global_max_abs`, and the per-network norms through `segment_norms`.
- **Serial guards:** `run_job :895-899` and `steady_state.py:272-276` become
  `if not METHOD_TABLES[backend]["distributed"] and ...`, with a message naming `tao`/`pyrol`. The
  library check (§3.2) backs them up. Also:
  - update the text test `test_ic_field_target_is_guarded_to_serial`;
  - `run_taylor_test` (`:775`) drops its "ic-field only runs in serial" note;
  - `SteadyStateJob.summarize_values` (`steady_state.py:250`) reports global min/mean/max;
  - check that `optimal_ic.h5` and `optimal_coefficients.h5` are written collectively.
- **Pass-through:** `run_job` and `run_steady_job` pass `backend` and `backend_options`.
  `result.yaml` records `backend` and the resolved method.
- **`compare_optimizers.py`:** a `backend` column; labels `<optimization>/<backend>:<method>`.
- **New examples** in `workflows/examples/`, one per target and backend family:

| target | file | backend / method |
|---|---|---|
| coefficients | `optimize_coeff_tao.cfg` | tao `blmvm` |
| coefficients | `optimize_coeff_pyrol_linmore.cfg` | pyrol `trust-region` (Lin-More) |
| IC field (parallel) | `optimize_ic_field_tao.cfg`, `optimize_ic_field_pyrol.cfg` | `lmvm` / `lbfgs`, run with `bash workflows/optimize_params.sh 4 ...` |
| NN weights | `optimize_nn_hamiltonian_optax_adam.cfg` | optax `adam`, partitioned rates for weights vs `residual_scale` |
| NN weights | `optimize_nn_hamiltonian_tao_bntr.cfg` | tao `bntr` (bounded Newton with HVPs in the weights) |
| steady | `optimize_elliptic_tao_bntr.cfg` | tao `bntr` |

  The NN examples differ from `optimize_nn_hamiltonian.cfg` only in name and optimizer section, so
  `compare_optimizers.sh` can run all of them.
- **`pyproject.toml`:** `pyrol = ["rol-python==<tested dev version>"]`,
  `optax = ["jax", "optax>=<tested>"]` and `optax-precond` (§7.6). TAO needs nothing.
- **Example:** `optimize_nn_hamiltonian_optax_soap.cfg` (SOAP on the weights, Adam on
  `residual_scale`), for the `compare_optimizers.sh` run of §7.6.

**As implemented (Phase 4).** Deviations from the bullets above, with the reasons:

- **Backend sections.** Only the selected backend's section is merged with its defaults
  (`BACKEND_SECTION_DEFAULTS`); the sections are not in `DEFAULT_OPTIMIZER`. Putting every
  section there would make "a non-empty section for another backend is an error" fire on the
  defaults (optax's has a learning rate). `optax.learning_rate` goes into `kwargs` (and is left
  out for optax `lbfgs`, whose line search sets the step), so `kwargs.learning_rate` is an error.
- **`method: null`** is resolved when the spec is loaded if the backend's default does not depend
  on the bounds (SciPy `L-BFGS-B`, PyROL `lbfgs`, optax `adam`), so specs without a backend still
  record `L-BFGS-B`; for TAO (`lmvm`/`blmvm`) it is resolved by the job from the problem's bounds,
  as `run_minimize` does.
- **`inner_product`** came with Phase 5, which implements it (`l2 | auto`, §3.7); `diagonal` followed.
- **`pyrol.check`** is not added: `checkVector` runs in the PyROL unit tests, and a workflow switch
  for it has no user yet.
- **Steady specs** are now validated by `validate_optimizer_spec` (target `steady`): before, the
  steady path did not validate the optimizer section at all, so a steady spec with, for example,
  `xtol` and `L-BFGS-B` is now rejected, as it is for time-dependent specs.
- `ftol: null` is accepted for TAO and PyROL (they ignore it); a non-default `ftol` is reported as
  unused there, and `result.yaml` records `ftol: null`. `result.yaml` also gets
  `optimizer.backend_result` (TAO reason, optax best iteration, ...), and `validate.py`'s summary
  rows a `backend` column.
- **optax partition labels** are checked in two places: the workflow checks the label's segment
  kind against the target (`PARTITION_KINDS`), and `dimswe.optimize_optax` rejects a label that
  matches no segment name or kind of the problem (it was silently ignored).
- `optimizer.pyrol.parameter_file` is resolved against the spec's directory and must exist.
- **Integration matrix** (`tests/integration/test_optimizer_backends_workflow.py`, through
  `optimize_params.main`): the serial rows of §10's table; the MPI rows stay with Phase 6.
  `tests/workflow_runs.py` holds the truth-run helpers that this file shares with the learned and
  steady workflow tests.

### 8.1 Multi-stage runs (Phase 4b)
A job can chain optimizers on the same problem, for example an optax Adam warm-up on the network
weights followed by TAO `bntr` to polish (decided in review, open question 11).

```yaml
optimizer:
  gtol: 1.0e-6              # top-level keys are the defaults for every stage
  tolerance: relative
  stages:
    - {backend: optax, method: adam, maxiter: 200, optax: {learning_rate: 1.0e-3}}
    - {backend: tao, method: bntr, maxiter: 50}
```

- **Semantics.** Each stage is a full optimizer spec: the top-level `optimizer` keys merged with the
  stage's own. Stages run in order on **one** `ReducedProblem`, and each starts where the previous
  one stopped. Without `stages`, a job is a single stage, exactly as today.
- **Library.** `run_minimize_stages(problem, stages, callback, ...)` in `optimize_common` loops over
  `run_minimize`. Between stages it calls `problem.restart(z)`, which sets `z0` and keeps the memo,
  so the first evaluation of the next stage is free. It returns `(x_full, OptimizeResult)`, where
  the result describes the last stage and adds `stages`: one entry per stage with backend, method,
  `nit`, success, message, wall time, and the stage's increments of `nfev/njev/nhvp`.
  `problem_nfev/njev/nhvp` are the totals.
- **Callback and History.** Iteration numbers continue across stages, so History has one row
  sequence plus a `stage` column. Each stage's iteration 0 is the previous stage's last point, and
  is not repeated (the `IterationReporter` drops it).
- **Tolerances.** A relative `gtol` refers to the job's initial gradient (`initial_gradient_report`),
  converted per stage with that stage's `gtol_norm`. So "relative to the start" means the same thing
  in every stage. Every stage runs even if an earlier one converged; a converged later stage stops
  after one memoized evaluation.
- **Validation.** Each merged stage goes through `validate_optimizer_spec` for its own backend.
  Rejected:
  - an empty `stages` list, nested `stages`, or unknown keys in a stage;
  - a stage whose backend can't take the problem's layout (for example an optax stage in an
    `ic-field` job on more than one rank). This is checked for every stage before the job starts,
    so a run never fails halfway.
- **Outputs.** `result.yaml` gets a `stages` list. Network weights are also written after each stage
  (`weights/stage<k>__<block>.npz`), next to the initial and optimal files.
  `compare_optimizers.py` labels chained runs `<optimization>/<backend>:<method>+<backend>:<method>`.
- **Example:** `optimize_nn_hamiltonian_adam_then_bntr.cfg` (optax `adam`, then TAO `bntr`), next to
  the single-stage NN examples, so `compare_optimizers.sh` compares chained and single-optimizer runs.

**As implemented (Phase 4b).**
- A stage may set `STAGE_KEYS` (`backend`, `method`, `gtol`, `ftol`, `maxiter`, `tolerance`,
  `use_hessp`, `use_bounds`, `xtol` and backend sections); `check_gradient`, `checkpoint`,
  `mass_inverse` and `weight_decay` change the job's problem, not its optimizer, so they are
  top-level only. A top-level backend section is the default for the stages of that backend; one
  that no stage uses is an error, as is a stage section for another backend than the stage's.
- `run_minimize_stages` checks every stage's backend (dependencies and layout) before the first
  runs, and its stage entries carry `x_full` (the stage's result), which the workflow uses for
  the per-stage weights files and leaves out of `result.yaml`.
- `result.yaml`'s optimizer section for a chain: `backend`/`method` joined with `+`, `nstages`,
  total `nit`/`nfev`/`njev`/`nhvp`, `hessp_used` if any stage used HVPs; per-stage settings and
  outcomes (with `gtol_used`) are in `stages`.
- One runner (`run_optimizer`) serves single- and multi-stage jobs, steady jobs included.

### 8.2 Bounds on initial-condition components (Phase 4c)
Bounded solves now run in parallel (TAO, PyROL), so the IC-field targets get bounds per state
component, for example a nonnegative depth or nonnegative moisture (decided in review, open
question 8).

```yaml
target: ic-field            # or coeffs+ic-field (§8.3)
ic_bounds:
  h:  [0.0, null]           # [lower, upper] per state variable; null = unbounded
  Qv: [0.0, null]
```

- **Building the bounds.** A helper `ic_component_slices(model)` in `optimize_common` gives each state
  variable's dof range in the flattened rank-local IC array, in the order
  `create_flattened_numpy_arr_from_mixed_function` uses (the `subfunctions` order). The workflow turns
  `ic_bounds` into full-length `(lb, ub)` arrays, repeated for every data block, and passes them to
  `reduced_problem(..., opt_type='ics' | 'coeffs+ics', bounds=...)`. Components that aren't listed
  are unbounded.
- **What a dof bound guarantees.** The bounds act on dofs. That bounds the field pointwise only where
  the basis is positive: P0, P1/Q1 Lagrange, and Bernstein coefficients. For higher-order nodal
  spaces, the dofs can be nonnegative while the function dips below zero between nodes. The docs say
  so. After the optimization, the job reports the existing `<dens>_cellmin` diagnostic
  (`dimswe/positivity.py`) for each bounded density, so a violation shows up.
- **Method rules.** With `ic_bounds`, the IC-field targets count as bounded (`target_has_bounds`), so
  the usual rules apply:
  - SciPy L-BFGS-B / trust-constr, in serial;
  - TAO `blmvm`, `bnls`, `bntr`, ..., and PyROL `lbfgs` / `trust-region`, in parallel;
  - optax first-order methods, by projection;
  - unbounded methods raise (`strict_bounds`).
- **Feasible start.** A guess outside the bounds is projected onto them, with a rank-0 warning that
  gives the number of dofs moved. `result.yaml` records that number.
- **Validation:**
  - names must be state variables of the model;
  - `lower < upper`;
  - the key is only allowed with `ic-field` and `coeffs+ic-field`. `ic-params` has its own bounds
    per parameter (spec `bounds` within the initial condition's `PARAMETER_BOUNDS`, on main since
    `d2c3015`), so `ic_bounds` doesn't apply to it.
- **Example:** `optimize_ic_field_tao_bounded.cfg` (TAO `blmvm`, h ≥ 0, run on 4 ranks).

**As implemented (Phase 4c).**
- `ic_bounds` is normalized when the spec is loaded (`normalize_ic_bounds`: `[low, high]` with
  `low < high`, null for unbounded, only with `ic-field`; `coeffs+ic-field` joins in Phase 4d),
  and `validate_optimizer_spec` takes it, so the method rules are checked with `--dry-run`. The
  names are checked against the model's state variables when the job builds its problem.
- `result.yaml` gets `ic_bounds: {projected_dofs, variables: {<name>: {bounds, min, max,
  dofs_at_lower, dofs_at_upper, cellmean_min, cellmin_min}}}`. A dof counts as on a bound to a
  relative 1e-12: the optimizer's scaled variable is on the bound exactly, and scaling it back
  need not reproduce the bound to the last bit. The positivity minima come from a
  `CellPositivity` built on the model's variable set (workflow models have no statistics object).

### 8.3 `coeffs+ic-field` target: initial state, coefficients and NN weights together (Phase 4d)
A new workflow target on the existing opt_type `coeffs+ics` (decided in review, open question 10).
The reduced vector is `[coefficients, network weights, IC blocks]`, which is exactly the segment
order of §3.2. It is the main parallel use case for TAO and PyROL.

- **Spec.**
  - `parameters:` takes both kinds of entries. Coefficient paths are optimized as in `coeffs` (bounds,
    scale, fixed). `initial-conditions.*` paths only seed the IC guess, as in `ic-field` (no
    bounds/scale/fixed).
  - `networks.<block>` works as in `coeffs`: trained by default, `fixed: true` to freeze.
  - `ic_bounds` (§8.2) applies to the IC part.
  - `window.start_index` must be 0, as for the other IC targets.
  - At least one free coefficient or trained network is required; otherwise use `ic-field`.
- **Problem.** `build_problem` concatenates the `coeffs` arrays, including `append_network_weights`,
  with the `ic-field` arrays (initial values, scale, free mask, bounds). It calls
  `reduced_problem(initial, opt_type='coeffs+ics', bounds=..., scaling_factors=..., free_mask=...)`.
  The gradient and `full_hessp('coeffs+ics')` already split at `get_parameter_size()`
  (`plans/jax-nn-plan.md` §8), so the optimizer layer needs no changes beyond the segments.
- **Backends.** The vector has a distributed part, so SciPy and optax are serial only here (the
  layout check of §3.2). TAO and PyROL run it on any number of ranks. optax `partition` labels can
  give the IC field, the weights and the coefficients separate learning rates. Multi-stage runs
  (§8.1) work unchanged.
- **Outputs.**
  - the `coeffs` outputs: optimal coefficients, History columns, `weights/` files and
    `<block>.weights_file` in the cfgs;
  - the `ic-field` outputs: `optimal_ic.h5`, and the IC parameters that seeded the guess;
  - `validate.py` re-applies both: the optimal coefficients and weights, and `optimal_ic.h5` as the
    initial state.
  - `initial_gradient_report` gives the norms per segment (coefficients, each network, IC field)
    through `segment_norms`.
- **Validation.** `validate_target_and_losses`, `normalize_parameter_specs`, `check_spec_against_truth`
  and `target_has_bounds` learn the new target. The serial guard covers it like `ic-field`.
- **Example:** `optimize_nn_hamiltonian_ic_field_tao.cfg`, the NN Hamiltonian teacher twin with a
  perturbed initial state, TAO `blmvm`, run with `bash workflows/optimize_params.sh 4 ...`.

**As implemented (Phase 4d).**
- `Job.build_problem` is split into `coefficient_arrays` and `ic_field_arrays`, shared by `coeffs`,
  `ic-field` and the new target; `History` takes `state_size` (the state dofs after the
  parameters, not recorded), and `initial_gradient_report` gives `segment_gradient_norms` for every
  problem with more than one segment.
- `truth.mode: joint` stays `coeffs`-only: an initial state belongs to one truth run, so the
  example runs per truth run.
- Integration tests: the double-vortex twin with the hyperviscosity coefficient and the state
  (SciPy L-BFGS-B, TAO `blmvm`, PyROL `lbfgs`), validated with `validate.py`, and the
  learned-Hamiltonian twin with weights, `residual_scale` and the state (TAO `blmvm`). The MPI rows
  (TAO and PyROL on 2 ranks against a serial SciPy reference) are Phase 6's.

### 8.4 Steady Tikhonov term: L2 norm on DG0 fields (part of Phase 4)
Today the steady regularization is `0.5 · regularization · ‖m − m_ref‖²` over the raw dof vector
(`SteadyStateConstrainedOptimization._regularization_value`, `optimize.py:1594-1599`, with matching
gradient and HVP terms in `jac`/`hessp`). For DG0 field coefficients that weights every cell
equally whatever its size, so the term depends on the mesh. As decided in review (open question 12):

- DG0 field blocks use `0.5 · regularization · ∫ (m − m_ref)² dx`. The DG0 mass is diagonal: the
  cell volumes, assembled once as `assemble(TestFunction(V_DG0) * dx)`. The value is then a weighted
  local sum plus one `allreduce`, the gradient is `regularization · M (m − m_ref)`, and the HVP is
  `regularization · M v`.
- R-constant blocks keep the plain l2 term, so scalar-coefficient jobs don't change.
- The blocks come from the steady segments of §3.2 (R replicated, DG0 distributed), in
  `coefficients.flatten` order.
- **Behaviour change:** steady jobs with DG0 fields and nonzero `regularization` give different
  results. The docs and `workflows/README.md` say so; the affected steady tests update their
  expected values, and a new test checks that the term converges under mesh refinement.

**As implemented (Phase 4e).**
- `SteadyStateConstrainedOptimization.regularization_weights()` gives per-dof weights for the value
  and for the gradient/HVP: the lumped mass `assemble(TestFunction(V) * dx)` for field blocks (the
  cell volumes for DG0, exact; an approximation for another field space), 1 for constant blocks.
  A constant's value held on every rank (Real spaces on the Firedrake release, in parallel) is
  weighted 1/ranks, so the allreduced sum counts it once; the previous plain sum counted it once
  per rank there.
- The affected tests needed no new expected values: `test_recover_mu_field` asserts the loss
  decrease and the recovered field (both still hold), and the HVP Taylor test with
  `regularization: 1e-3` now checks the weighted term. `tests/unit/test_steady_regularization.py`
  checks the value against the integral, its convergence under refinement, the gradient and HVP
  terms against the cell volumes, a Taylor test, and the unchanged constant term.
- Docs: `docs/sphinx/theory/optimization.md` (steady-state section) and `workflows/README.md`
  (the behaviour change).

## 9. Phase 0 spikes (in the project's Firedrake `main` environment)

The spikes are in `spikes/optimization_backends/` (`bash run_spikes.sh mpi` runs them all), with
the results in `RESULTS.md` there. Done outside Firedrake: TAO 1–6, PyROL 1–6 (serial), optax 1–6.
Done in the Firedrake `main` environment, on 1 and 2 ranks: Shared 1–2 (all pass; R values are
owned by rank 0), TAO (identical to the PyPI build; the §3.6 layout passes on 2 ranks) and PyROL
(the PETSc-backed vector and Lin-More pass SPMD on 2 ranks, with output on rank 0 only). PyROL
took different iteration paths there than in the PyPI workspace, with the same conclusions, so
its tests must not assert iteration counts (§10). For optax 6, `optax-shampoo` 0.0.6 doesn't run on current JAX, so Shampoo
comes from Google Research's `scalable_shampoo/optax` with a float64 patch
(`patch_shampoo.py`); SOAP (`soap-jax` 0.2.2, commit `a7c92f1`) works in float64 as is.

**TAO**
1. The petsc4py version, and that the listed types exist.
2. A shell Hessian with `nls`, `ntr`, `bnls`, `bntr`, and whether BNK/TRON need
   `-tao_subset_type` with a shell Mat.
3. Whether the monitor is called at `its = 0`.
4. The option key for TAO's step tolerance (`steptol`), and that it stops the solve.
5. How infinite bounds are represented.
6. The ConvergedReason names.

**PyROL**
1. `checkVector` on `ReducedPetscVector` (serial and 2 ranks).
2. The overridden `Bounds` methods are called from Lin-More and L-Secant-B.
3. The ParameterList key paths.
4. The silent solve on ranks other than 0.
5. The `AlgorithmState` attributes.
6. Any per-entry elementwise hot spots that remain.

**optax**
1. Imports with x64.
2. `adam` and `lbfgs` on the quadratic `ReducedProblem` from `test_optimizer_methods.py`.
3. The `pure_callback` + `custom_vjp` objective inside the zoom line search, with evaluation counts
   (§7.4).
4. `optax.partition` on the segment dict.
5. `projection_box` with ±inf.
6. Shampoo (Google Research, patched) and `SOAP_JAX` with the project's JAX/optax: their import
   names and signatures, that each returns a `GradientTransformation`, float64 throughout, and a
   run on a two-layer MLP pytree.

**Shared**
1. R-space layout for coefficients and weights. On Firedrake `main` an R value is owned by one
   rank, with ghost copies elsewhere, and `dat.data_ro` is empty on the other ranks (`jax_physics`
   commit `d48ca99`); `dat.global_data` gives every rank the value. The spike checks that, which
   rank owns it (§3.6 puts replicated entries on rank 0, so `ReducedVecMap` copies rather than
   aliases if it isn't rank 0), and that writes take `data_wo` on every rank. **Done: rank 0 owns
   every R value (scalar, mixed, the 37-entry weights, and an assembled R cofunction), and
   `global_data` is correct on both ranks.**
2. The collective memo with a point that differs on one rank only. **Done: per-rank decisions
   disagree, and `allreduce(LAND)` makes every rank recompute.**

## 10. Testing

- **Refactor safety net (Phases 1–2):** the existing suite passes with only import-path edits, on
  both CI images.
- **Shared unit tests:**
  - `MethodTable` and `resolve_hessp_use` over all four tables, including the strict-bounds errors;
  - segments, global reductions, `segment_norms` and `check_replicated` with fake comms;
  - `ReducedVecMap` round trips for replicated, distributed and mixed segments with free masks;
  - `IterationReporter` with no duplicate rows;
  - `ftol_reached` / `stalled`.
- **Per backend, on the quadratic problem** (with and without bounds and scaling): x* to 1e-8
  (optax first-order methods: to the stopping tolerance), `hessp_used`, counters, result fields,
  callback rows from iteration 0, ftol stopping (SciPy, optax) or ftol ignored with a warning
  (TAO, PyROL), and option overrides.
  - TAO: `lmvm, blmvm, cg, bncg, nls, ntr, bnls, bntr`.
  - PyROL (`importorskip("pyrol")`): every method, `checkVector`, the bounds against a numpy
    reference. Assert the answer, the result fields and the callback rows, never iteration or
    evaluation counts: Phase 0 found that these differ between environments with the same
    `rol-python` build.
  - optax (`importorskip("optax")`): every method, partitioned learning rates, projection, best
    iterate, and `adamw` + `weight_decay` rejected.
  - Shampoo/SOAP (`importorskip("flax")` for Shampoo, `importorskip("soap_jax")` for SOAP), on a
    quadratic in a two-layer MLP parameter pytree: convergence; float64 state; layer shapes restored
    from the flat segment; non-weight segments routed to `adam`; DIMSWE's Shampoo defaults applied;
    SOAP `weight_decay` defaults to 0; rejected with no trained network or a partially fixed one; a
    missing package gives an error naming `optax-precond`.
- **Targets × backends (integration, through `optimize_params`):**

| target | SciPy | TAO | PyROL | optax |
|---|---|---|---|---|
| coefficients (`coeffs`) | existing | `blmvm` vs L-BFGS-B: same optimum | `lbfgs` | `adam` (bounded, projection) |
| NN weights (teacher twin, weights only) | existing | `lmvm` and `bntr` (`nhvp > 0`) | `trust-region` | `adam`, `soap`, `shampoo`, and `lbfgs` if Phase 0 passes |
| coefficients + weights (`residual_scale`, weights) | existing | `blmvm` | `lbfgs` | partitioned `adam` |
| `ic-params` | existing | `nls` vs Newton-CG | `newton-krylov` | `adam` |
| `ic-field` | existing | `lmvm` | `lbfgs` | `adam` |
| steady | existing | `bntr` vs trust-constr | `trust-region` | — |

  Parity is by final loss and optimum to the optimizer tolerance, not iteration by iteration: the
  stopping rules differ (2-norm vs max-norm `gtol`, no `ftol` test on TAO/PyROL).
- **Multi-stage runs (§8.1):**
  - unit, on the quadratic problem: optax `adam` then SciPy L-BFGS-B, and `adam` then TAO `lmvm`,
    reach x*; iteration numbers continue with no repeated row; the per-stage counter increments add
    up to the totals; `restart` keeps the memo (no extra evaluation at a stage boundary);
  - validation: an empty list, nested stages, unknown stage keys, and a stage whose backend can't
    take the layout are all rejected before the job starts;
  - integration: the NN teacher twin with `adam` then `bntr` (`nhvp > 0` in the second stage only),
    with `result.yaml` `stages` and per-stage weights files;
  - MPI: `adam` then `bntr` on NN weights on 2 ranks, with identical weights on every rank.
- **IC bounds (§8.2):**
  - unit: `ic_component_slices` against the mixed-space layout, with several blocks; bounds arrays
    from `ic_bounds`; projection of an infeasible guess; validation errors;
  - integration: an `ic-field` twin with a lower bound set above the truth on one component, so
    the bound is active. Every bounded dof stays within bounds, and the projected gradient is small
    (a KKT check). Run with SciPy L-BFGS-B (serial) and TAO `blmvm`;
  - MPI: the same with TAO and PyROL on 2 ranks against a serial reference.
- **`coeffs+ic-field` (§8.3):**
  - unit: spec validation for the mixed parameter kinds and the new target; array concatenation
    and the segment order;
  - integration: the NN teacher twin with a perturbed initial state. The loss decreases, and the
    coefficients, the weights and the IC field all change. Outputs as listed in §8.3, and
    `validate.py` reproduces the optimal run;
  - MPI: TAO and PyROL on 2 ranks against a serial SciPy reference (final loss rtol about 1e-6),
    and SciPy/optax on 2 ranks raise the layout error.
- **Steady Tikhonov (§8.4):** gradient and HVP Taylor tests with the L2 term on a DG0 field; the
  regularization value converges under mesh refinement; R-constant jobs are unchanged.
- **MPI** (`@pytest.mark.mpi`, `mpiexec -n 2 pytest -m mpi`, `OPENBLAS_NUM_THREADS=1`):
  - `ic-field` with TAO and with PyROL on 2 ranks against a serial reference: final loss rtol
    about 1e-6, and the field's global L2 difference;
  - NN weights with TAO and PyROL on 2 ranks (extending `test_learned_components_mpi.py`):
    identical weights and loss on every rank, and `check_replicated` passes;
  - coefficients with every backend, including SciPy and optax running redundantly: identical x on
    every rank;
  - a steady DG0 field with TAO;
  - SciPy and optax with `ic-field` on 2 ranks raise the layout error;
  - the collective-memo test with a point that differs on one rank only.
- **As implemented (Phase 6, MPI tests).** `tests/integration/test_optimizer_backends_mpi.py`
  runs the workflow on 2 ranks for every row above, on the twins of `tests/backend_twins.py`
  (shared with the serial tests), with `DIMSWE_CHECK_REPLICATED=1` throughout: `ic-field` with
  TAO and PyROL (TAO also with `inner_product: diagonal`), bounded `ic-field` and
  `coeffs+ic-field` with TAO `blmvm` and PyROL `lbfgs`, SciPy and optax refusing both distributed
  targets, coefficients with every backend (TAO against SciPy, both on 2 ranks), a steady DG0
  field with TAO, network weights with TAO `lmvm`/`bntr` and PyROL `trust-region`, and optax
  `adam` then TAO `bntr`, each checking that the optimal weights are identical on every rank. The
  collective-memo test with a point that differs on one rank only is in
  `tests/unit/test_optimize_common.py`. Deviation: the reference for the distributed targets is
  the twin's truth (loss exactly zero), not a serial run: a serial Firedrake run cannot be started
  inside an mpiexec job (the model and mesh builders take no communicator, and a second MPI
  initialization under the process manager is not portable), so the tests assert the serial
  tests' loss reductions (`ic-field` below 1e-3 of the start) instead of a 1e-6 match with a
  serial run. The truth-run helpers (`tests/workflow_runs.py`) write their files on rank 0 only.
- **CI:** TAO tests run in every job. `rol-python` and `optax` (with `optax-precond` in the optax
  job) are installed only in **dedicated**
  Firedrake-`main` jobs, one per backend, each running that backend's unit, integration and MPI
  tests (decided in review, open question 7). Every other job has neither installed and skips
  those tests through `importorskip`, which also checks that the skips work. As implemented: the
  pyrol and optax jobs each run `mpiexec -n 2 pytest -m "<backend> and mpi"` after their serial
  tests, and the mpi job (both images, `OPENBLAS_NUM_THREADS=1`, a 60-minute limit) runs the rest.

## 11. Docs
- `docs/sphinx/theory/optimization.md`: a "Backends" section covering:
  - the capability table (§0);
  - the stopping-rule differences (2-norm vs max-norm `gtol`, no `ftol` on TAO/PyROL so `gtol` and
    `maxiter` do the stopping there, best iterate for optax);
  - parallel field controls with TAO/PyROL;
  - optax learning rates in scaled variables, and partitioning;
  - a rewritten "Parallel runs" section.
- `docs/sphinx/theory/neural_operators.md` (training section): which backend to use for networks
  (optax Adam for warm starts and many weights, L-BFGS for polishing, TAO/PyROL Newton with
  weight HVPs), weight decay vs `adamw`, and chaining them with `stages` (§8.1).
- `docs/sphinx/api/index.rst`: the five modules, plus `pyrol` and `optax` in
  `autodoc_mock_imports`. Change "with ``scipy.optimize``" to name all four backends.
- `workflows/README.md`: the `coeffs+ic-field` target, `ic_bounds` (and what dof bounds guarantee),
  and the steady L2 regularization change.
- `README.md`, `workflows/README.md` (the `backend` key, `stages`, the MPI column, the new examples), and the
  path references listed in §2.

**As implemented (Phase 6, docs).**
- `docs/sphinx/theory/optimization.md`: a "Parallel runs" section (segments and their layouts,
  global reductions, the collective memo, `DIMSWE_CHECK_REPLICATED`, the layout check, threads) and
  "Optimizer backends" in place of "Optimizer methods" (the capability table, distributed controls
  with TAO/PyROL through `ReducedVecMap`, the stopping-rule differences, optax learning rates in
  scaled variables and `partition`, multi-stage runs, and SciPy's method table); the remaining
  scipy-only wording is gone.
- `docs/sphinx/theory/neural_operators.md`: which backend to use for networks, `weight_decay`
  against decoupled decay (`adamw`, `shampoo`/`soap`), `stages`, and the corrected limitation
  (initial-state fields run on several ranks with TAO and PyROL).
- `docs/sphinx/conf.py`: `pyrol` and `optax` in `autodoc_mock_imports`. `docs/sphinx/api/index.rst`
  already listed the five modules and named the four backends (Phase 4).
- `workflows/README.md` already had the backends, `stages`, `coeffs+ic-field`, `ic_bounds` and the
  steady L2 regularization (Phases 4-4e); Phase 6 corrected the bounds and parallel notes and the
  limitations, which still said `ic-field` was serial only. `README.md` now names the four backends,
  the MPI split, `stages`, `ic_bounds`, `coeffs+ic-field` and `inner_product`.

## 12. Phases and effort

| Phase | Work | Effort |
|---|---|---|
| 0. Spikes | §9, all three backends plus the shared checks | 1.5–2 d |
| 1. Rename + extract | §2; suite passes on both images | 1 d |
| 2. Shared pieces | §3.1–3.6 and 3.8; SciPy re-expressed on them | 2 d |
| 3a. TAO | §4; quadratic tests | 2 d |
| 3b. PyROL | §5 (vector on the shared map, bounds, adapter, ParameterList, status test); quadratic tests | 2–3 d |
| 3c. optax | §7.1–7.5; quadratic tests | 1.5–2 d |
| 3d. Shampoo and SOAP | §7.6: vendored, patched Shampoo; optional SOAP import; layer-shaped weights; default partition; tests (the comparison example moved to Phase 4) | 1–1.5 d |
| 4. Workflows | §8 for all backends; examples; integration matrix | 2 d |
| 4b. Multi-stage runs | §8.1: `run_minimize_stages`, `restart`, validation, History/result.yaml, example, tests | 1 d |
| 4c. IC bounds | §8.2: `ic_component_slices`, `ic_bounds`, projection, cellmin report, example, tests | 1 d |
| 4d. `coeffs+ic-field` target | §8.3: spec, problem assembly, outputs, `validate.py`, example, tests | 1.5 d |
| 4e. Steady Tikhonov L2 | §8.4, including updated steady tests | 0.5 d |
| 5. Riesz map (optional) | §3.7 for TAO and PyROL; mesh-independence check on `ic-field` | 1 d |
| 6. MPI tests, CI, docs | §10 MPI and CI, §11 | 1.5–2 d |

**Total: about 18.5–21 days** (19.5–22 with Phase 5). For comparison, the two earlier plans came to
14.5–20 days for TAO and PyROL alone, with the shared refactor counted twice and without optax,
multi-stage runs, IC bounds, the combined target, the steady L2 term or Shampoo/SOAP.

- Phases 4b–4e need Phase 4, but not each other. 4c should land before 4d, so the combined target
  gets IC bounds from the start.
- Phases 3a, 3b and 3c are independent once Phase 2 is done, and can be worked on in parallel. 3d
  follows 3c.
- **Recommended order:** TAO first. It has no new dependency, and it establishes the parallel
  layout and the MPI tests that PyROL then reuses. optax next, because it is small and
  self-contained. PyROL last, because its dependency is a dev release.

**Risks**
- *Shell-Hessian support in TAO's bounded Newton types.* Mitigated by the spike; `tron` stays
  optional.
- *PyROL.* PyPI has only `.dev` releases and the bound API is generated, so it may change (pin the
  version tested). Overriding overloaded C++ virtuals from Python is fragile. ROL prints on every
  rank unless silenced.
- *optax `lbfgs`* depends on the `pure_callback` wrapper inside the line search. It is optional:
  the table can drop it.
- *Shampoo/SOAP packages.* Shampoo is a vendored, patched copy of research code that isn't
  released on its own, so DIMSWE maintains the float64 patch; the patch is mechanical and
  scripted. `SOAP_JAX` is an unofficial git-only port whose results changed in January 2026. Both
  are pinned and optional, and either method can be dropped. Their benefit on full-batch PDE-constrained
  losses is unproven, so they stay experimental until the comparison run shows otherwise.
- *Stopping behaviour differs* between backends, so iteration counts won't match. Documented, and
  compared by final loss.
- *Deadlocks* from any rank-local check left in the problem layer. Mitigated by the collective
  memo, `check_replicated` and the MPI tests.
- *Option leakage* between TAO solves. Mitigated by unique prefixes, removed after each solve.
- *Thread oversubscription* from OpenBLAS and XLA against MPI ranks. Documented with environment
  variables, and set in CI.

## Open questions (all resolved in review)
1. ~~Keep a temporary `dimswe/optimize.py` shim that re-exports from the new modules, for scripts
   outside the repo?~~ Resolved in review: no shim.
2. ~~Native method names only, per backend, or also SciPy aliases (`L-BFGS-B` → `blmvm` / `lbfgs`,
   `Newton-CG` → `nls` / `newton-krylov`)?~~ Resolved in review: native method names only, with no
   aliases.
3. ~~A bounded problem with an unbounded method on TAO/PyROL/optax: raise an error, or switch to
   the bounded variant automatically?~~ Resolved in review: raise an error (`strict_bounds`, §3.1).
4. ~~Inner product: `l2` everywhere in the first version, with L2 on field segments in Phase 5? Or
   make `auto` the default for PyROL, as its plan proposed?~~ Resolved in review: `l2` everywhere
   at first, then L2 on field segments in Phase 5.
5. ~~Emulate `ftol` on TAO and PyROL, or rely on their gradient and step tests only?~~ Resolved in
   review: rely on their own gradient and step tests; no `ftol` emulation.
6. ~~Should the default backend stay `scipy`?~~ Resolved in review: yes.
7. ~~CI: install `rol-python` and `optax` in every Firedrake-`main` job, or only in dedicated
   jobs?~~ Resolved in review: dedicated jobs only (§10).
8. ~~Add IC bounds (for example h ≥ 0) now that bounded parallel solves are possible?~~ Resolved in
   review: yes (§8.2).
9. ~~optax default method: `adam` or `lbfgs`?~~ Resolved in review: `adam`.
10. ~~Add a workflow target that trains an IC field together with model coefficients and NN
    weights (opt_type `coeffs+ics` exists, but no workflow target uses it)?~~ Resolved in review:
    yes, the `coeffs+ic-field` target (§8.3).
11. ~~Multi-stage runs (for example optax Adam warm-up, then TAO `bntr`) as a workflow feature, or
    leave that to chaining jobs through `weights_file`?~~ Resolved in review: a workflow feature
    (§8.1).
12. ~~Move the steady Tikhonov term to an L2 norm for DG0 fields (from the PyROL plan)?~~ Resolved
    in review: yes (§8.4).
