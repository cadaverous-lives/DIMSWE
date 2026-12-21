# Plan: PyROL optimization backend for DIMSWE (parallel optimization)

Status: plan only, no code written yet. Drafted 2026-12-09 against `AMDIS-SNL/DIMSWE` main @ `dfbe6e3`.

> **Superseded** by [`TODO-optimization-backends.md`](../../TODO-optimization-backends.md), which merges this plan with the TAO plan and adds an optax backend. Kept as a record of the original PyROL design; the review decisions and Phase 0 findings are only in the merged plan.

**Decisions so far**
- Use Sandia's official `rol-python` package (module `pyrol`). Not the legacy `pyroltrilinos` / `ROL` wrapper.
- Get parallelism from Firedrake Functions, which sit on PETSc Vecs that already do the distributed reductions. ROL runs SPMD on every rank; there is no separate mpi4py layer and no optimizer that runs only on rank 0.

---

## 0. Summary and what was verified

- **The SciPy-specific code is only about 15% of `dimswe/optimize.py`.** The rest is the adjoint problem layer: trajectories, objectives, `ReducedProblem`, the initial-condition map, and the time-dependent and steady drivers. Renaming the whole file to a SciPy name would mislabel that layer. Recommendation: split it into a package `dimswe/optimize/`, with the SciPy code in `scipy_backend.py` and the new code in `pyrol_backend.py` and `pyrol_vectors.py`. A hyphenated name like `optimization-scipy.py` can't be imported in Python.
- **What parallel optimization actually unlocks.** The PDE solves already run domain-decomposed under MPI. For `coeffs` and `ic-params`, SciPy runs identically on every rank over replicated parameters, and that works today. What is blocked is every field-valued control:
  - `workflows/optimize_params.py:641-645` refuses `ic-field` on more than one rank;
  - `workflows/steady_state.py:271-277` refuses DG0 coefficient fields on more than one rank;
  - in both cases SciPy treats each rank's local array as the whole vector.

  Function-backed ROL vectors lift exactly those restrictions. For scalar targets PyROL adds algorithms, such as Lin-More with bounds plus Hessian-vector products (HVPs), but no parallel speed-up.
- **Checked against the `rol-python` wheel itself (`2026.11.9.dev1945`):**
  - PyPI has only `.dev` pre-releases, so installing needs `--pre` or a pre-release specifier.
  - The only dependency is numpy, and ROL is serial.
  - Wheels exist for CPython 3.9–3.14 on manylinux x86_64.
  - `pyrol/vectors/NumPyVector.py` is the reference vector protocol.
  - `pyrol.Bounds`, `StatusTest`, `PartitionedVector`, `Solver.getAlgorithmState()`, the stream-less `Solver.solve(status, combine)`, `Problem.check`, and the Lin-More, L-Secant-B and Newton-Krylov algorithms are all bound.
  - The concrete `Elementwise::Min/Max` classes are **not** bound to Python.
- **Not yet verified:** nothing has been run against Firedrake or imported from pyrol. That is the Phase 0 spike (§8).

## 1. How the current SciPy backend works (`dimswe/optimize.py`)

**What is optimized.** `reduced_problem(opt_type=...)` at `:967-1007` supports four types.

| `opt_type` | Control | Storage | Parallel layout |
|---|---|---|---|
| `coeffs` | forcing-term coefficients | `MixedFunctionSpace` of `R` spaces (`dynamics.py:580-620`) | replicated |
| `ics` | full discrete initial state of every block | `(nblocks, local_x_size)` rank-local arrays (`:942-945`) | **distributed** |
| `coeffs+ics` | both | concatenated | mixed |
| `ic-params` | analytic initial-condition parameters | `R`-space Functions (`:421-423`) | replicated |

Steady state (`:1485-1638`) optimizes elliptic coefficients, which are either `R` constants or DG0 fields (`elliptic_coefficients.py:63-69, 224-230`). The DG0 fields are distributed.

**How derivatives are computed.** This is a hand-written discrete adjoint on UFL/Firedrake, not pyadjoint.
- `obj` (`:1109-1129`): forward sweep, then the loss.
- `jac` (`:1141-1231`): reverse sweep using `take_adjoint_step`. Coefficient gradients are R-space cofunctions, so each rank gets the globally summed value. The initial-state gradient is the rank-local dual `M λ₀`.
- `_hvp_sweep` and `hessp` (`:1325-1438`): forward-over-adjoint sweep.
- Stage checkpoint: `_checkpoint_matches` (`:1082-1097`) decides reuse collectively with an `allreduce(LAND)`.

**Reduced problem.** `ReducedProblem` (`:257-370`) maps the optimizer vector to the full vector as z = x[free]/scale[free], with the reduced Hessian `S Pᵀ H P S`. Its `fun`/`jac` memo uses `np.array_equal` (`:306,315,353,359`). That check is **per rank**, which becomes a deadlock hazard once controls are distributed (§4.5).

**SciPy layer** (`:672-897`):
- method tables;
- `resolve_hessp_use` (`:693`), which rejects bounds combined with HVP methods;
- `scipy_options`;
- `run_scipy_minimize` (`:829-897`): callback `callback(iter, x_full, f, gnorm)`; the `minimize` call at `:875`; the result gets extra attributes `problem_nfev/njev/nhvp` and `hessp_used`.

**Configuration** (`workflows/optimize_params.py`): `DEFAULT_OPTIMIZER` (`:54-84`), mirror tables (`:93-108`), `validate_optimizer_spec` (`:171-229`), relative gtol computed as `gtol * max|g_i|` (`:586-594`), `optimizer_summary` (`:612-633`).

**Where compute time goes.** Almost all of it is in the forward, adjoint and HVP sweeps: about 0.85, 2.1 and 2.8 s per call (`TODO-hvp.md:63`). Optimizer linear algebra is negligible, so the parallel benefit is in letting field-control jobs use parallel PDE solves at all.

## 2. Rename and restructure

```
dimswe/optimize/
  __init__.py        re-exports the current public API; pyrol is loaded lazily (PEP 562 __getattr__)
  problems.py        the non-SciPy parts of optimize.py
  scipy_backend.py   tables, resolve_hessp_use, scipy_options, run_scipy_minimize, scipy_bounds
  pyrol_backend.py   run_pyrol_minimize, objective adapter, ParameterList builder, status test, result
  pyrol_vectors.py   FunctionVector, FunctionDualVector, RieszMap, FunctionBounds
  backends.py        BACKENDS = ('scipy', 'pyrol'), minimize(problem, backend=...), pyrol_available()
```

**Why a package:**
- the `dimswe.optimize` import path stays valid, so none of the roughly 25 import sites need to change;
- `from .optimize import *` in `dimswe/__init__.py:31` keeps working;
- pyrol is never imported at package import time.

**Alternative:** keep `optimize.py` as the common layer, beside `optimize_scipy.py` and `optimize_pyrol.py`.

**Sites that must change:**
- `tests/integration/test_optimization_workflows.py:209` reads `dimswe/optimize.py` as text. Point it at `problems.py`.
- `tests/unit/test_workflow_optimizer_tables.py`: add the PyROL tables.
- `tests/unit/test_optimizer_methods.py:38-47`: `optimize()` must read `getattr(self, 'backend', 'scipy')`.
- Comment and docstring paths in `numpy_helpers.py`, `optimize_params.py`, `steady_state.py`, `losses.py`, `gradient_helpers.py`, `dynamics.py`.
- Leave `ode_adjoint/ode_optimize.py` alone; it is a legacy copy.

## 3. PyROL backend design

### 3.1 Vectors (`pyrol_vectors.py`)

**`FunctionVector(pyrol.Vector)`** wraps a Firedrake `Function` (mixed or `R`) plus a shared `RieszMap`. Everything goes through `f.dat.vec` / `vec_ro` / `vec_wo`.

| Method | Implementation | Communication |
|---|---|---|
| `plus`, `axpy`, `scale`, `set`, `zero`, `setScalar` | PETSc Vec operations | none |
| `clone` | new Function on the same space | none |
| `dot` | l2: `v.dot(w)`; L2: `v.dot(M w)` | allreduce |
| `norm` | `sqrt(dot)` | same as `dot` |
| `apply(g)` | duality pairing with a Cofunction | allreduce |
| `dual()` | cached `FunctionDualVector` holding `M x` | none |
| `dimension`, `basis`, `reduce` | global size; `setValue` on the owning rank; `VecMin`/`VecMax`/`VecSum` | collective |
| `applyUnary`, `applyBinary` | per-entry fallback, profiled | none |
| `randomize` | seeded per rank | none |

**`FunctionDualVector`** holds a `Cofunction`. Its `dot` is `gᵀ M⁻¹ h`, and its `dual()` is a cached `M⁻¹ g`.

**`RieszMap`**:
- l2: identity.
- L2: the mass matrix is assembled once; its inverse reuses `assembly.shared_mass_solver` (`MassSolver`, `assembly.py:340-747`), which is diagonal, cellwise or LU depending on the mass.
- With essential walls, apply them (`bcs`).

**Recommended inner product:** L2 for field controls (mesh-independent), l2 for R-space scalars (exact parity with SciPy). The overhead is under 1% of a gradient. `optimizer.pyrol.inner_product: l2` forces l2 everywhere.

**`FunctionBounds(pyrol.Bounds)`** overrides `project`, `projectInterior`, both `prune{Upper,Lower}Active` overloads, and `isFeasible`, using PETSc pointwise min/max and owned-dof masks. Stock Bounds would hit the slow per-entry Python loop, because `Elementwise::Min/Max` aren't bound.

**Composite controls** use `pyrol.PartitionedVector`. `coeffs+ics` becomes `[R part, ics blocks…]`, and `ics` becomes one part per block.

### 3.2 How the controls map to Functions
- `coeffs`, `ic-params`, steady `R` constants: a `FunctionVector` on `VectorFunctionSpace(mesh,'R',0,dim=n_free)`. It is replicated; check R-space Vec ownership in Phase 0.
- `ics` / `ic-field`: one `Function` on `model.xspace` per block.
- Steady DG0 fields: a `Function` on the coefficient space.

### 3.3 Objective adapter
`PyROLObjective(pyrol.Objective)` wraps `ReducedProblem` and reuses `full_fun`, `full_jac` and `full_hessp` unchanged.
- `value`, `gradient` and `hessVec` copy rank-local arrays in and out, and write dual arrays into Cofunctions. Nothing is gathered.
- `update(x, type, iter)` drives caching: `Trial` and `Temp` invalidate, `Accept` promotes, `Revert` restores.
- `tol` is ignored, since derivatives are exact.
- The default `precond` (`v.dual()`) gives M⁻¹-preconditioned trust-region CG.

### 3.4 Methods and ParameterList

| Method (SciPy aliases) | Without bounds | With bounds | HVPs |
|---|---|---|---|
| `lbfgs` (L-BFGS-B, BFGS) | line search + LBFGS | projected quasi-Newton or L-Secant-B | no |
| `newton-krylov` (Newton-CG) | line search Newton-Krylov (CG) | TypeB Newton-Krylov | yes |
| `trust-region` (trust-ncg/krylov/constr) | truncated CG | Lin-More | yes, or a secant model |
| `cg` | nonlinear CG | n/a | no |

How the existing options map:
- `maxiter` → `Status Test/Iteration Limit`
- `gtol` → `Gradient Tolerance`
- `tolerance: relative` → `Use Relative Tolerances: true`, without pre-multiplying by `grad_max`
- `xtol` → `Step Tolerance`
- `ftol` → emulated in the status test with L-BFGS-B's rule
- L-BFGS memory → `Secant/Maximum Storage: 10`
- anything else → `optimizer.pyrol.parameters` (dict) or `parameter_file` (YAML)

Check the key paths in Phase 0.

### 3.5 Run, callback and result
`run_pyrol_minimize` mirrors `run_scipy_minimize`'s signature:
1. Build `Problem`, adding a bound constraint when bounded.
2. Optionally run `problem.check`. It is collective, and only rank 0 prints.
3. A `CallbackStatusTest(pyrol.StatusTest)` calls the existing callback before every iteration.
4. `solve(getCout(), status, True)` on rank 0, and the silent overload on other ranks.
5. The result is built from `getAlgorithmState()` as a `scipy.optimize.OptimizeResult`, plus `backend='pyrol'` and the counters, so `optimizer_summary`, `History` and `compare_optimizers` don't change.

## 4. Parallelism
1. ROL runs SPMD. All reductions go through PETSc `VecDot`, `VecNorm`, `VecMin` and `VecMax`, so every rank sees identical scalars and takes the same branch.
2. R-space parts are replicated, and their gradients are already summed.
3. Rank 0 handles all I/O. Guard the `verbose` prints in `jac`/`hessp`, which print rank-local norms.
4. Results are reproducible at a fixed rank count. Serial and N-rank runs agree only to round-off.
5. **Collective fixes needed** (deadlock or wrong-answer risks):
   - make the `ReducedProblem` memo collective with `allreduce(LAND)`, plus `update()`-driven caching;
   - make the same check collective in `SteadyStateConstrainedOptimization._forward_and_adjoint` (`:1577-1580`);
   - use global dot, norm and max in `taylor_test`, `initial_gradient_report` and `steady_state.summarize_values`.
6. How to run: `bash workflows/optimize_params.sh 4 workflows/examples/optimize_ic_field_pyrol.cfg`, or `mpiexec -n 2 pytest -m mpi`, with `OPENBLAS_NUM_THREADS=1`. The serial guards become `if backend == 'scipy' and ...`.

## 5. Config and API (backward compatible)
- `optimize(backend=None, **backend_options)`. The default is `scipy`.
- `DEFAULT_OPTIMIZER` gains `backend: scipy` and `pyrol: {inner_product: auto, parameters: {}, parameter_file: null}`.
- Pure-Python `PYROL_METHODS` / `PYROL_HESSP_METHODS` / `PYROL_ALIASES` tables, checked by the table test.
- `result.yaml` records the backend, and `compare_optimizers.py` gets a backend column.
- New examples: `optimize_ic_field_pyrol.cfg` and `optimize_coeff_pyrol_linmore.cfg`.
- Optional dependency in `pyproject.toml`: `pyrol = ["rol-python>=2026.8.28.dev0"]`. Pin the version tested.

## 6. Testing
- Unit tests, using `importorskip("pyrol")`:
  - vector axioms with `checkVector`, l2/L2 `dual` and `apply` consistency, `reduce`, bounds against a numpy reference;
  - the backend on the quadratic problem from `test_optimizer_methods.py`, with and without bounds;
  - `problem.check` gradient and HVP rates for `coeffs`, `ics` and `ic-params`;
  - parity with SciPy using l2, to about 1e-8;
  - the collective memo.
- Integration: one `ic-field` job and one coefficient job through `optimize_params` with `backend: pyrol`.
- MPI (`@pytest.mark.mpi`): under `mpiexec -n 2`, compare a `COMM_SELF` reference with a `COMM_WORLD` run to rtol about 1e-8, compare fields by global L2 error, and assert identical scalars on every rank.
- CI: install `rol-python` and set `OPENBLAS_NUM_THREADS=1`; optionally add a job without pyrol to prove the skips work.

## 7. Docs
- Sphinx: add `pyrol` to `autodoc_mock_imports`, and update `api/index.rst` with the new modules.
- `theory/optimization.md`: add "Backends" and "PyROL backend" sections, and rewrite "Parallel runs".
- Update `workflows/README.md` (the MPI column), `README.md`, `docs/sphinx/index.md`, and path references in `docs/hessian_vector_products.md` and `TODO-documentation.md`.

## 8. Phases

| Phase | Work | Effort |
|---|---|---|
| 0. Spike | In Firedrake: vector `dual()` round trips and `checkVector`; overridden Bounds called from Lin-More; ParameterList keys; silent solve; `AlgorithmState` attributes; R-space Vec ownership; elementwise hot spots | 1 d |
| 1. Restructure | package split, re-exports, text test, API docs; no behaviour change | 0.5–1 d |
| 2. Vectors | FunctionVector, dual vector, RieszMap, FunctionBounds, tests | 2–3 d |
| 3. Backend | adapter, methods, ParameterList, status test, result, `optimize(backend=)`, parity tests | 2–3 d |
| 4. Distributed controls | collective memo and reports, config and validation, lift serial guards, steady DG0 fields | 1.5–2 d |
| 5. MPI tests, CI, docs, examples | | 1–2 d |

**Total: about 8–12 days.**

**Risks:**
- PyPI has only dev releases and the bound API is generated, so it may change. Pin the version.
- Overriding overloaded C++ virtual methods from Python.
- Slow per-entry elementwise fallbacks.
- Stopping behaviour changes under the L2 gnorm.
- Vector clone memory, times the number of blocks.
- ROL printing on every rank.
- OpenBLAS thread oversubscription.

## Open questions
1. Package `dimswe/optimize/`, or flat `optimize_scipy.py` / `optimize_pyrol.py`?
2. Should the default backend stay `scipy`?
3. ROL-native method names plus SciPy aliases, or ROL names only?
4. Default inner product `auto` (L2 for fields, l2 for scalars)?
5. Add initial-state bounds (for example h ≥ 0) now that bounds work on fields?
6. Emulate ftol, or rely on ROL's gradient and step tests only?
7. Move the steady Tikhonov term to an L2 norm for DG0 fields?
8. Install `rol-python` in every CI job, or only in a dedicated job?
