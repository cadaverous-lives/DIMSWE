# Plan: PETSc TAO optimization backend for DIMSWE

Status: plan only, no code written yet. Drafted 2026-12-09 against `AMDIS-SNL/DIMSWE` main @ `dfbe6e3`, the same commit as `docs/plans/pyrol-backend-plan.md`.

> **Superseded** by [`TODO-optimization-backends.md`](../../TODO-optimization-backends.md), which merges this plan with the PyROL plan and adds an optax backend. Kept as a record of the original TAO design; the review decisions and Phase 0 findings are only in the merged plan.

**What was asked**
- Add a TAO backend that follows the structure of the SciPy backend.
- Rename `dimswe/optimize.py` to `dimswe/optimize_scipy.py`.
- Share as much code as possible between the two backends.

---

## 0. Summary

- **Most of `optimize.py` is not SciPy code.** About 1,400 of its 1,638 lines are the backend-neutral adjoint layer: trajectories, objectives, `ReducedProblem`, `ParametricInitialCondition`, the checkpoint logic, and the time-dependent and steady drivers. Only `:672-897` (method tables, `resolve_hessp_use`, `scipy_options`, `run_scipy_minimize`) and `ReducedProblem.scipy_bounds` (`:363-370`) are SciPy code.
  - If the whole file became `optimize_scipy.py`, the TAO backend would have to import its problem classes from a module named after SciPy.
  - So the plan does the rename as asked, then moves the neutral layer into a new `optimize_common.py`. The result is two parallel backend modules on a shared base:

```
dimswe/optimize_common.py   new: everything backend-neutral (moved out of optimize.py), plus new shared pieces (§2)
dimswe/optimize_scipy.py    git mv of optimize.py, trimmed to the SciPy layer
dimswe/optimize_tao.py      new: the TAO layer, with the same shape as optimize_scipy.py
```

- **Why TAO is a cheap second backend.**
  - TAO ships inside PETSc, and Firedrake always has PETSc and petsc4py, so there is **no new dependency**.
  - TAO works on distributed PETSc `Vec`s, so field-valued controls (`ic-field`, steady DG0 fields) can run on more than one MPI rank. Today SciPy refuses them in parallel (`workflows/optimize_params.py:641-645`, `workflows/steady_state.py:271-277`).
  - TAO also brings **bounded Newton methods that use Hessian-vector products** (BNLS, BNTR, BNTL). In SciPy, trust-constr is the only method that combines bounds with HVPs.
- **No custom vector class is needed** (unlike PyROL). The reduced optimizer vector becomes a plain PETSc `Vec`, plus a small index map that knows which parts are replicated and which are distributed (§3.1).
- **Not verified here.** Firedrake isn't installed in this workspace, so nothing has been run. The petsc4py TAO API listed below is from the petsc4py 3.26 reference. Every runtime assumption is collected in the Phase 0 spike (§7).

## 1. How the current SciPy backend is wired

```
driver.optimize(...)                   _ODEConstrainedOptimization.optimize :1009-1039
                                       SteadyStateConstrainedOptimization.optimize :1624-1638
  └─ run_scipy_minimize(problem, ...)  :829-897
       ├─ problem.scipy_bounds()                     :363-370
       ├─ resolve_hessp_use(method, ...)             :693-723, using HESSP_METHODS etc. :672-680
       ├─ report() closure: cached_fun/cached_jac → callback(it, x_full, f, gnorm)
       ├─ scipy_options(method, ...)                 :742-772
       ├─ sp.optimize.minimize(problem.fun, z0, jac=, hessp=, bounds=, callback=)
       └─ res.problem_nfev/njev/nhvp, res.hessp_used; prints; problem.to_full(res.x)
```

**Backend-neutral already:**
- `ReducedProblem`: z = x[free]/scale[free], memoized `fun`/`jac`, `hessp` = S Pᵀ H P S, counters.
- The callback contract `callback(iteration, x_full, f, gnorm)`.
- The extra result attributes that `workflows/optimize_params.py` reads (`optimizer_summary` `:612-633`, `History` `:373-400`).

**SciPy-specific:**
- the method tables;
- the bounds object;
- the options dict;
- the `minimize` call;
- the callback adapter, because trust-constr passes `(xk, state)`.

## 2. Restructure and shared code

### 2.1 Rename (Phase 1, no behaviour change)
1. `git mv dimswe/optimize.py dimswe/optimize_scipy.py`, so history follows the SciPy layer.
2. Move everything except `:672-897` and `scipy_bounds` into `dimswe/optimize_common.py`. Blame survives with `git blame -C -C`.
3. `optimize_scipy.py` imports what it needs from `optimize_common`. The drivers in `optimize_common` reach the backends through a lazy dispatcher (§2.2.5), so there is no import cycle.
4. Update the import sites. There is **no** `optimize.py` shim, since the request is a rename (see open question 1).
   - `dimswe/__init__.py:31`: `from .optimize import *` → `from .optimize_common import *` and `from .optimize_scipy import *`.
   - `workflows/optimize_params.py:408` and `workflows/steady_state.py:189`: import the drivers from `dimswe.optimize_common`.
   - Tests that import from `dimswe.optimize`: `test_optimizer_methods.py`, `test_workflow_optimizer_tables.py`, `test_optimizer_end_to_end.py`, `test_profile_hvp.py`, `test_advection_workflows.py`, `test_ic_map_cache.py`, `test_optimize_hvp_storage.py`, `test_optimize_without_coefficients.py`, and any others that `grep -rn "dimswe.optimize\b\|from dimswe import optimize"` finds.
   - The text test `tests/integration/test_optimization_workflows.py:209` reads `dimswe/optimize.py`. Point it at `optimize_common.py`.
   - Docstring and comment paths: `numpy_helpers.py:4`, `models.py:233`, `advection_initial_conditions.py:142`, `workflows/opt_helpers.py`, `workflows/losses.py`, `tests/gradient_helpers.py`, `README.md:45`, `docs/hessian_vector_products.md`, `docs/hvp_performance_plan.md:325`, `HANDOFF-hvp-opt.md`, `TODO-*.md`.
   - `docs/sphinx/api/index.rst:83-91`: list the three modules.
   - Leave `ode_adjoint/ode_optimize.py` alone; it is a legacy copy.
5. Run the full test suite. It must pass unchanged before any new code is written.

### 2.2 New shared pieces in `optimize_common.py` (Phase 2)
Each piece below is used by both backends. The SciPy backend is re-expressed on top of them, and its tests confirm nothing changed.

**1. `MethodTable`:** a frozen dataclass of capability sets per backend.

| field | `SCIPY_METHODS` | `TAO_METHODS` |
|---|---|---|
| `backend` | `'scipy'` | `'tao'` |
| `normalize` | `str.upper` | `str.lower` |
| `known` | the 15 `minimize` methods | `lmvm, blmvm, bqnls, bqnkls, bqnktr, cg, bncg, nls, ntr, ntl, bnls, bntr, bntl` (+ `tron` if Phase 0 passes) |
| `hessp` | `NEWTON-CG, TRUST-NCG, TRUST-KRYLOV, TRUST-CONSTR` | `nls, ntr, ntl, bnls, bntr, bntl` (`tron`) |
| `hessp_required` | `TRUST-NCG, TRUST-KRYLOV` | same as `hessp`: TAO's Newton types can't run without a Hessian |
| `bounded` | as `:678` | `blmvm, bqnls, bqnkls, bqnktr, bncg, bnls, bntr, bntl` (`tron`) |
| `gradient_required` | as `:680` | all |
| `strict_bounds` | `False`: legacy behaviour, where SciPy warns about and ignores bounds for first-order methods | `True`: bounds with an unbounded type raise an error, since TAO would ignore them silently |
| `default_method(bounded)` | `L-BFGS-B` | `blmvm` if bounded, else `lmvm` |

- `resolve_hessp_use(method, use_hessp, use_jacobian, has_hessp, has_bounds, table=SCIPY_METHODS)` keeps its body. It reads the sets from `table` and adds the `strict_bounds` branch.
- `optimize_scipy` keeps its module constants `HESSP_METHODS`, `BOUNDED_METHODS` and so on, derived from `SCIPY_METHODS`, because tests import them. `method_uses_hessp` and `method_supports_bounds` gain the same `table=` argument.

**2. Vector layout and parallel-safe reductions in `ReducedProblem`.**
- New constructor arguments:
  - `comm`, the mesh communicator (default `COMM_SELF`);
  - `segments`, a list of `(local_full_size, distributed: bool)` in full-vector order. The default is one replicated segment, which is today's behaviour.
- `reduced_problem` (`:967-1007`) sets the segments:
  - `coeffs` → replicated;
  - `ics` → one distributed segment of `nblocks*local_x_size`;
  - `coeffs+ics` → both;
  - `ic-params` → replicated.
- Steady `reduced_problem` (`:1612-1622`): one segment per coefficient block, in `coefficients.flatten` order (`elliptic_coefficients.py:370`). R constants are replicated and DG0 fields are distributed.
- The problem derives per-segment counts of free entries (`free_mask` is rank-local for distributed segments). From those it offers `global_dot`, `global_norm` and `global_max_abs`: replicated parts are counted once, and distributed parts are summed with `allreduce`.
- **Collective memo.** `fun`, `jac`, `cached_fun` and `cached_jac` compare points with `np.array_equal` (`:306,315,353,359`). When any segment is distributed and `comm.size > 1`, that check is reduced with `allreduce(LAND)`, as `_checkpoint_matches` (`:1082-1097`) already does. Otherwise ranks could disagree on a cache hit, and some would enter a collective forward solve while others skip it, which deadlocks.
  - Apply the same fix to `SteadyStateConstrainedOptimization._forward_and_adjoint` (`:1577-1580`).
- `reduced_bounds()` returns `(lb, ub)` in reduced variables, or None. `optimize_scipy.scipy_bounds(problem)` wraps it in `sp.optimize.Bounds`, and the TAO layer copies it into `Vec`s.
- `taylor_test` (`:775-800`) uses `problem.global_dot`.

**3. `IterationReporter(problem, callback)`:** a class built from the `report` closure in `run_scipy_minimize` (`:848-867`).
- `report(iteration, z, f=None, gnorm=None)` uses `cached_fun`/`cached_jac` when they hit, and otherwise falls back to the backend's own `f`/`gnorm`.
- gnorm is `problem.global_norm(g)`.
- It drops a repeated iteration number, so a backend that reports iteration 0 itself doesn't produce a duplicate row.

**4. `finish_result(res, problem, backend, hessp_used, verbose)`:**
- attaches `problem_nfev/njev/nhvp`, `hessp_used` and the new `backend`;
- prints the summary block from `:886-893`, on **rank 0 only**. Today it prints on every rank.

**5. `run_minimize(problem, backend='scipy', **kwargs)`:**
- Dispatches to `optimize_scipy.run_scipy_minimize` or `optimize_tao.run_tao_minimize`, imported lazily.
- Both drivers' `optimize()` gain `backend='scipy'` and `backend_options=None`, and call `run_minimize` instead of `run_scipy_minimize`.
- `test_optimizer_methods.py`'s stand-in `self` keeps working, because only `self.verbose` is read.

**6. `ftol_reached(f_prev, f, ftol)`:** L-BFGS-B's rule, (f_prev − f)/max(|f_prev|, |f|, 1) ≤ ftol, as one documented helper. TAO uses it to emulate `ftol` (§3.4).

The result: `run_scipy_minimize` and `run_tao_minimize` have **the same signature**:

`(problem, method, use_jacobian, gtol, ftol, maxiter, callback, return_result, verbose, use_hessp, use_bounds, xtol, backend_options)`

Both return `(x_full, OptimizeResult)`. Each backend file then holds only its translation: tables, options, the solver call, and turning the solver's status into a result.

## 3. TAO backend (`optimize_tao.py`, Phase 3)

### 3.1 `TaoVectorMap`: the reduced vector z as a PETSc Vec
- `z` is the `ReducedProblem` array on each rank: replicated parts (identical on every rank) and distributed parts (rank-local) in segment order.
- The TAO `Vec` lives on `problem.comm`. Its local part on each rank is the distributed free entries, and **on rank 0 only**, the replicated free entries too. A replicated entry therefore appears once in every global dot product and norm.
  - `func.dat.data` for distributed parts holds owned dofs only (`numpy_helpers.py:10-26`), so local sizes add up to the true global size.
- Precomputed index arrays give three operations:
  - `to_vec(z, vec)`: copy z into the Vec;
  - `from_vec(vec) -> z`: distributed parts are copied locally, and the replicated part is broadcast with `comm.bcast` (a few numbers);
  - `bounds_vecs(lb, ub)`: ±inf become `±PETSc.INFINITY`.
- Serial, or coefficient-only targets, use the same code: rank 0 holds the whole Vec.
- The PDE solves stay domain-decomposed. TAO callbacks are collective, so every rank enters `fun`/`jac` together.

### 3.2 Callbacks
- `tao.setObjective(obj)` and `tao.setObjectiveGradient(objgrad)`, where `objgrad(tao, x, g)` = `z = from_vec(x)`; `f = problem.fun(z)`; `to_vec(problem.jac(z), g)`; `return f`.
  - The cost is the same as SciPy's separate fun and jac calls. The memo avoids repeats when a line search re-requests the same point.
- Hessian: a shell Mat, `PETSc.Mat().createPython(((nloc, N), (nloc, N)), ReducedHessian(problem, vmap), comm)`.
  - `tao.setHessian(hess, H, H)` stores the current z in the context.
  - `ReducedHessian.mult(mat, p, y)` = `to_vec(problem.hessp(z, from_vec(p)), y)`.
  - It is only set when `resolve_hessp_use(..., table=TAO_METHODS)` returns True.
  - Each Krylov iteration costs one HVP, so `nhvp` keeps its meaning.
  - The Newton KSP gets no matrix-based PC. TAO's default LMVM preconditioner for the BNK family needs no matrix entries (check in Phase 0).
- Bounds: `tao.setVariableBounds((xl, xu))` from `problem.reduced_bounds()` when `use_bounds`.
- Initial point: `tao.setSolution(to_vec(problem.z0))`.

### 3.3 Options
- `tao.setType(method)` is followed by DIMSWE's defaults:
  - `setTolerances(gatol=gtol, grtol=0, gttol=0)`;
  - `setMaximumIterations(maxiter)`.
- Then `backend_options['options']` is applied: a nested dict flattened with the existing `assembly.flatten_solver_parameters` (`assembly.py:293`), inserted under a unique prefix `dimswe_tao_<n>_` and read with `setFromOptions()`. User options therefore override the defaults. This is how to set things like `tao_bnk_ksp_type`, `tao_ls_type` or `tao_lmvm_mat_lmvm_num_vecs`.
  - Remove the inserted options after the solve, as `MassSolver` does with its own prefixes.
- With `verbose`, add `tao_monitor`. PETSc prints only on rank 0.

### 3.4 Monitor, stopping and result
- `tao.setMonitor(monitor)`: `its, f, gnorm, cnorm, xdiff, reason = tao.getSolutionStatus()`, then `reporter.report(its, from_vec(tao.getSolution()), f, gnorm)`.
  - This gives the same History rows as SciPy, starting at iteration 0. In Phase 0, check that TAO calls the monitor at `its = 0`. If it doesn't, pre-report as SciPy does.
- **ftol:** TAO has no function-value tolerance. The monitor checks `ftol_reached` against the previous iteration's f and calls `tao.setConvergedReason(CONVERGED_USER)`. `ftol: 0` turns this off.
- **xtol:** same mechanism, using TAO's reported step norm `xdiff`. In SciPy only Newton-CG and trust-constr accept `xtol`; with TAO it is accepted for every type.
- **gtol:** TAO's `gatol` tests the 2-norm of the (projected) gradient. SciPy L-BFGS-B's `gtol` tests the max-norm. Section 4 keeps the workflow's relative tolerance consistent with that.
- **Result:**
  - `scipy.optimize.OptimizeResult(x=from_vec(solution), fun, nit=tao.getIterationNumber(), success=reason>0, status=int(reason), message=<ConvergedReason name>)`;
  - plus `tao_type` and `tao_reason`;
  - then `finish_result(..., backend='tao')`.
  - `optimizer_summary`, `History` and `compare_optimizers` keep working. `status` codes are backend-specific, which is why `backend` is recorded.
- Destroy the Tao, the Vecs and the shell Mat at the end.

### 3.5 Methods (TAO names)

| TAO type | bounds | HVPs | closest SciPy method |
|---|---|---|---|
| `lmvm` | no | no | BFGS / L-BFGS-B without bounds |
| `blmvm` | yes | no | L-BFGS-B (**default when bounded**) |
| `bqnls`, `bqnkls`, `bqnktr` | yes | no (LMVM model) | — |
| `cg` / `bncg` | no / yes | no | CG |
| `nls` | no | required | Newton-CG |
| `ntr`, `ntl` | no | required | trust-ncg / trust-krylov |
| `bnls`, `bntr`, `bntl` | yes | required | trust-constr (but bounds-native) |
| `tron` | yes | required | — (only if Phase 0 shows it works with a shell Hessian) |

**Left out:** derivative-free and least-squares types (`nm`, `pounders`, `brgn`), constrained types (`almm`, `ipm`, `pdipm`), `gpcg` (quadratic problems only) and `owlqn`.

**Inner product:** l2 in the scaled variables, so results match SciPy. A mass-weighted gradient norm and LMVM H0 for field controls (`setGradientNorm`, `setLMVMH0`; cheap because DIMSWE's masses are mostly diagonal, see `MassSolver`) is a later option `backend_options['inner_product']`. It is not part of the first version.

## 4. Workflows and config (Phase 4)

- **`DEFAULT_OPTIMIZER`** (`optimize_params.py:54-84`):
  - gains `"backend": "scipy"` and `"tao": {"options": {}}`;
  - `"method"` becomes `None`, resolved per backend by `default_method` before `optimize.cfg`/`result.yaml` are written. Existing configs still record `L-BFGS-B`.
- **Mirror tables** (`:93-108`): restructure into `METHOD_TABLES = {"scipy": {...}, "tao": {...}}`. They still can't import `dimswe` without Firedrake, so they stay a mirror. `tests/unit/test_workflow_optimizer_tables.py` checks both against `SCIPY_METHODS`/`TAO_METHODS`.
- **`validate_optimizer_spec`** (`:171-229`):
  - checks `backend ∈ {scipy, tao}`;
  - validates `method`, `use_hessp`, bounds and `xtol` against that backend's table, with strict bounds for TAO;
  - rejects a non-empty `tao:` section under `backend: scipy`.
  - The agreement test (`test_workflow_validation_agrees_with_runtime_checks`) loops over both backends.
- **`optimizer_gtol`** (`:586-594`) becomes backend-aware:
  - `tolerance: relative` multiplies `gtol` by `grad_max` (max-norm) for SciPy, as today;
  - for TAO it multiplies by `grad_norm` (global 2-norm), so each stopping test is relative to its own norm.
  - `initial_gradient_report` (`:552-573`) computes both through `problem.global_norm`/`global_max_abs`.
- **Serial guards:** `:641-645` and `steady_state.py:271-277` become `if backend == "scipy" and ...`. Update the text test `test_ic_field_target_is_guarded_to_serial`. Also:
  - `SteadyStateJob.summarize_values` (`steady_state.py:250-263`) reports global min/mean/max for fields;
  - check that `optimal_ic.h5` and `optimal_coefficients.h5` are written collectively.
- **Pass-through:** `run_job` (`:678-690`) and `run_steady_job` pass `backend` and `backend_options`. `result.yaml` records `backend`.
- **`compare_optimizers.py`:** add a `backend` column; labels become `<optimization>/<backend>:<method>`.
- **New examples** in `workflows/examples/`:
  - `optimize_coeff_tao.cfg` (blmvm);
  - `optimize_ic_field_tao.cfg` (lmvm, run with `bash workflows/optimize_params.sh 4 ...`);
  - `optimize_elliptic_tao_bntr.cfg` (bounded Newton with HVPs).
- **`pyproject.toml`:** nothing to add.

## 5. Testing

- **Refactor safety net (Phases 1–2):** the existing suite passes with only import-path edits.
- **Unit tests, which need Firedrake for petsc4py:**
  - `resolve_hessp_use` parametrized over both tables, including the strict-bounds errors;
  - `run_tao_minimize` on the seeded quadratic `ReducedProblem` from `test_optimizer_methods.py`, with and without bounds and scaling, for `lmvm, blmvm, cg, bncg, nls, ntr, bnls, bntr`. Check:
    - x* to 1e-8;
    - `hessp_used`;
    - counters;
    - result fields;
    - callback rows starting at iteration 0 with no duplicates;
    - ftol stopping;
    - that user options override the defaults;
  - `TaoVectorMap` round trips for replicated, distributed and mixed segments with free masks.
- **Parity:**
  - `coeffs`: SciPy L-BFGS-B vs TAO blmvm reach the same optimum, to the optimizer tolerance (not iteration for iteration);
  - `ic-params`: Newton-CG vs nls;
  - steady: trust-constr vs bntr.
- **Integration:** `optimize_params` with `backend: tao` for `coeffs`, `ic-params` and `ic-field`; one steady job with bntr.
- **MPI** (`@pytest.mark.mpi`, `mpiexec -n 2 pytest -m mpi`):
  - `ic-field` with TAO on 2 ranks against a serial reference: final loss rtol about 1e-6, field global L2 difference;
  - `coeffs`: identical x and loss on every rank;
  - steady DG0 field;
  - a collective-memo test where only one rank's point differs.

## 6. Docs
- `docs/sphinx/theory/optimization.md`: a "Backends" section covering the method table, the stopping-rule differences (2-norm vs max-norm gtol, emulated ftol/xtol) and parallel field controls with TAO.
- `docs/sphinx/api/index.rst`: the three modules; "with ``scipy.optimize``" becomes "with ``scipy.optimize`` or PETSc TAO".
- `README.md:33,45`, `workflows/README.md` (backend key, MPI column) and the path references listed in §2.1.

## 7. Phases

| Phase | Work | Effort |
|---|---|---|
| 0. Spike | In the project's Firedrake: (1) petsc4py version and the TAO types listed; (2) shell Hessian with nls, ntr, bnls, bntr, and whether BNK/TRON need `-tao_subset_type` with a shell Mat; (3) the monitor is called at `its = 0`; (4) `setConvergedReason` from a monitor stops the solve; (5) how infinite bounds are represented; (6) R-space `dat.data` is replicated on every rank; (7) ConvergedReason names | 0.5–1 d |
| 1. Rename + extract | `git mv`, `optimize_common.py`, import sites, text tests, API docs; suite passes | 1 d |
| 2. Shared pieces | MethodTable, segments and global reductions, collective memos, IterationReporter, finish_result, run_minimize / `backend=`; SciPy re-expressed on them | 1–1.5 d |
| 3. TAO backend | TaoVectorMap, callbacks, shell Hessian, bounds, options prefix, ftol/xtol, result; quadratic tests | 2 d |
| 4. Workflows | config, validation, mirror tables, gtol norm, serial guards, steady segments, examples, compare_optimizers | 1–1.5 d |
| 5. MPI tests, docs | | 1 d |

**Total: about 6.5–8 days.** That is less than the PyROL estimate of 8–12 days, because there is no new dependency and no vector class to write.

**Risks:**
- Shell-Hessian support in the bounded Newton types: mitigated by the Phase 0 spike, and `tron` stays optional.
- Stopping behaviour differs from SciPy (2-norm `gatol`, emulated `ftol`), so iteration counts won't match. Documented, and compared by final loss.
- Option leakage between solves: unique prefixes, removed after each solve.
- Any rank-local check left over in the problem layer can deadlock. Mitigated by the collective memo and the MPI tests.

## 8. Relation to the PyROL plan
`docs/plans/pyrol-backend-plan.md` proposes a package `dimswe/optimize/` with `scipy_backend.py`. This plan uses the flat names that were asked for. Everything in §2.2 (method tables per backend, segments and global reductions, the collective memo, reporter, result and dispatcher) is what PyROL needs too. If both backends go ahead, do this refactor first and drop PyROL's §2 and its collective fixes (§4, item 5) in favour of it. PyROL would then add `optimize_pyrol.py` next to `optimize_tao.py`.

## Open questions
1. Keep a temporary `dimswe/optimize.py` shim that re-exports from the new modules, for scripts outside the repo? The plan assumes no.
2. TAO method names only (as planned), or also accept SciPy names as aliases (`L-BFGS-B` → `blmvm`, `Newton-CG` → `nls`)?
3. An unbounded TAO type with bounds: raise an error (as planned), or switch to the bounded variant automatically?
4. Add the mass-weighted inner product for field controls in the first version, or later (as planned)?
5. Emulate `ftol` for TAO (as planned), or rely on TAO's gradient tests only?
6. Should the default backend stay `scipy`?
