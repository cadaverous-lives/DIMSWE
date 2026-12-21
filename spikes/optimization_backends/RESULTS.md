# Phase 0 results (TODO-optimization-backends.md, section 9)

Status: the TAO, PyROL and optax spikes ran on 2026-12-09 in a workspace **without Firedrake or
MPI**: serial PETSc/petsc4py 3.26.2 built from PyPI, `rol-python` 2026.11.09.dev1945, JAX 0.12.1,
optax 0.2.9, `soap-jax` 0.2.2 (commit `a7c92f1`), Python 3.13. Shampoo was re-run on 2026-12-10
with Google Research's optax Shampoo (commit `cd1487a`, flax 0.12.12, chex 0.1.92), replacing
`optax-shampoo` 0.0.6. In the Firedrake `main` environment, `spike_firedrake_shared.py`,
`spike_tao.py` and `spike_pyrol.py` were then run serially and on 2 ranks. Their output is quoted
below. **Every Phase 0 check has now been run.** The raw `results/*.json` files are local output
and not committed.

The test problem throughout is a 20-variable diagonal quadratic with condition number 100 (and a
bounded variant with about a third of the bounds active), standing in for `ReducedProblem`. It
checks the APIs and the plumbing; it says little about performance on PDE-constrained problems.

## Summary

| area | outcome | plan change |
|---|---|---|
| TAO types and shell Hessian | all 14 types exist; every Newton type works with a Python shell Hessian; 13 of 14 converge | drop `bqnktr` |
| TAO stopping | monitor from iteration 0; `tao_steptol` is the step tolerance; a too-tight `gatol` ends in `DIVERGED_LS_FAILURE` at the optimum | `xtol` → `tao_steptol`; report the final gradient norm with the reason |
| TAO options | prefixed options override the defaults and are removed after the solve | none |
| PyROL vector and bounds | vectorized vector passes `checkVector`; Python `Bounds` overrides are called; no per-entry fallbacks used; PETSc-backed vector works (serial and 2 ranks) | none |
| PyROL methods | `lbfgs`, `trust-region`, `cg` and unbounded `newton-krylov` work; **bounded `newton-krylov` doesn't converge here, and in the Firedrake environment costs 200× Lin-More's evaluations** | bounded `newton-krylov` → not offered (raise) |
| PyROL across environments | same wheel version, same problem, but different iteration paths in the Firedrake environment; each environment reproduces itself | tests must not assert PyROL iteration counts |
| PyROL settings | key paths take effect; `ParameterList.unused` is no use for validation | validate keys ourselves |
| optax | float64, projected Adam, `partition`, `projection_box`, schedules all work; `lbfgs` works through the `pure_callback` wrapper | none |
| SOAP | runs in float64, about 500× lower loss than Adam on a Kronecker-structured problem; first step is zero; `weight_decay` defaults to 0 | fix the plan's default; `xtol` must ignore the zero first step |
| Shampoo (`optax-shampoo`) | broken on current JAX, and not a small patch | replaced by Google Research's code |
| Shampoo (Google Research `scalable_shampoo/optax`) | fails under float64 as is; works after a mechanical patch (float32 state → `_state_dtype()`); with Kronecker factors and inverse square roots, more than 1e6× lower loss than SOAP | vendor the patched copy; DIMSWE's own Shampoo defaults |
| Firedrake shared (R spaces, fields, memo) | all pass on 2 ranks; **R values are owned by rank 0** | none: section 3.6 holds, and `ReducedVecMap` can alias R values |
| TAO and PyROL in the Firedrake environment | TAO identical to the PyPI build; section 3.6 layout passes on 2 ranks with TAO and with PyROL (Lin-More SPMD); PyROL prints on rank 0 only | none |

## TAO (`spike_tao.py`)

- **Item 1.** petsc4py/PETSc 3.26.2 has every type in the plan's table, including `tron`.
- **Item 2: the shell Hessian works.** `nls`, `ntr`, `ntl`, `bnls`, `bntr`, `bntl` and `tron` all
  converge with `PETSc.Mat().createPython(...)` as the Hessian and no matrix-based preconditioner,
  in 2–3 iterations and 37–44 HVPs. No `-tao_subset_type` was needed. `tron` can therefore stay
  in the table.
- **Quasi-Newton and CG types,** with `gatol` = 1e-8 × the initial gradient norm: `lmvm` (32
  iterations), `blmvm` (32 unbounded / 38 bounded), `bqnls` (31), `bqnkls` (89), `cg` (25) and
  `bncg` (19) converge. **`bqnktr` hits the 500-iteration limit** with an error of 5.7e-6, so it
  should be dropped from the table.
- **Item 3.** The monitor is called at iteration 0 and then once per iteration, so History rows
  start at 0 with no pre-report.
- **Item 4.** The step tolerance is the option `tao_steptol` (set through the solver's options
  prefix): with a huge value TAO stops with `CONVERGED_STEPTOL` after one iteration.
  `tao_step_tolerance` and `tao_ls_stepmin` have no such effect. Plan section 4.3 should name
  `tao_steptol`.
- **Item 5.** `numpy.inf` and `PETSc.INFINITY` (4.494e307) both work as "no bound" in
  `setVariableBounds`, with identical results.
- **Item 6.** ConvergedReason names: `CONVERGED_GATOL`=3, `GRTOL`=4, `GTTOL`=5, `STEPTOL`=6,
  `MINF`=7, `USER`=8; `DIVERGED_MAXITS`=−2, `NAN`=−4, `MAXFCN`=−5, `LS_FAILURE`=−6,
  `TR_REDUCTION`=−7, `USER`=−8.
- **Section 4.2.** Options inserted under a unique prefix override DIMSWE's defaults
  (`tao_max_it=3` gave exactly 3 iterations), and deleting them after `setFromOptions` leaves
  nothing in the options database.
- **Tight tolerances.** With `gatol` = 1e-12 (initial gradient norm about 1e2), `lmvm` and `blmvm`
  reach the minimizer (error 1–3e-10, final gradient norm 2–3e-9) but stop with
  `DIVERGED_LS_FAILURE`. SciPy does the same (`ABNORMAL_TERMINATION_IN_LNSRCH`). The result
  should therefore carry the final gradient norm next to `success`/`reason`, so a run stopped at
  the attainable precision can be told apart from a real failure. This is a reason to keep the
  workflow's relative `gtol`.

## PyROL (`spike_pyrol.py`)

- **Item 1.** A vector class with vectorized numpy operations passes ROL's `checkVector` (13
  consistency checks, worst error 8.5e-16). A PETSc-backed version (the plan's
  `ReducedPetscVector`, section 5.1) on the section 3.6 layout also passes (4.8e-16) and solves a
  bounded problem with Lin-More (error 5.2e-14). On 2 ranks in the Firedrake environment it also
  passes (below).
- **Item 2: the Python `Bounds` overrides are called.** Lin-More called `project` 12 times and
  `pruneUpperActive`/`pruneLowerActive` 76 times each. L-Secant-B called `project` 349 times, the
  prune methods 523 times each and `isFeasible` 79 times. `projectInterior` was never called.
  `np.inf` bounds work.
- **Item 3.** `Status Test/Iteration Limit` and `Status Test/Step Tolerance` take effect (3
  iterations; stop at iteration 1 with `EXITSTATUS_STEPTOL`). `ParameterList.unused` reports every
  top-level sublist (`General`, `Status Test`, `Step`) as unused after a solve even though they
  were used, so it **cannot validate keys**. The backend should check user keys against its own
  list, or not at all. Settings are built with `ParameterList.set`; assigning a dict raises.
- **Item 4.** `solve()` and `solve(status, True)` without a stream print nothing, so ranks other
  than 0 can use them.
- **Item 5.** `getAlgorithmState()` gives `iter`, `value`, `gnorm`, `snorm`, `nfval`, `ngrad`,
  `statusFlag` (an `EExitStatus`) and `iterateVec`, enough for the `OptimizeResult`.
- **Item 6.** No algorithm called `applyUnary` or `applyBinary`. Bounded runs call `reduce` once.
  So the per-entry Python fallbacks are not a hot spot once `Bounds` is overridden.
- **Section 5.4.** A user `StatusTest` is called at iteration 0 and then every iteration, so the
  callback can produce History rows from 0.
- **Section 5.3 method table:**

| DIMSWE name | without bounds | with bounds |
|---|---|---|
| `lbfgs` | Quasi-Newton (L-BFGS), 70 iterations, 87 evaluations | L-Secant-B, 69 iterations, 104 evaluations |
| `newton-krylov` | Newton-Krylov (CG), 5 iterations, 68 HVPs | Line-Search Projected Newton: **300 iterations (limit), 3,069 evaluations** |
| `trust-region` | truncated CG, 5 iterations, 58 HVPs | Lin-More, 2 iterations, 24 HVPs |
| `cg` | Oren-Luenberger nonlinear CG, 72 iterations | — |

  ROL picks the bounded algorithm itself when a bound constraint is present: the same settings
  give Lin-More or L-Secant-B. Bounded `newton-krylov` reaches the answer (error 1.2e-8) but
  never meets the stopping test, at about 10 evaluations per iteration. **Plan change:** take
  `newton-krylov` out of PyROL's `bounded` set, so a bounded problem with it raises, as for the
  other unbounded methods. Bounded Newton users have `trust-region` (Lin-More).

## optax (`spike_optax.py`)

- **Item 1.** With `jax_enable_x64`, Adam's state and updates are float64.
- **Item 2.** The plan's loop (section 7.3) with Adam and `projection_box` converges on the
  unbounded and bounded problems (441 and 429 iterations, error about 3e-10), at one
  forward/adjoint pair per iteration.
- **Item 3: `lbfgs` works through the wrapper.** With the objective wrapped as a `jax.custom_vjp`
  around `jax.pure_callback` (section 7.4), `optax.lbfgs` with its zoom line search converges
  eagerly (100 iterations, error 1.4e-11) and inside `jax.jit` (104 iterations), at **1.09
  forward/adjoint pairs per iteration**. SciPy L-BFGS-B uses 1.16 on the same problem. A plain
  numpy `value_fn` fails with `TracerArrayConversionError`, so the wrapper is required, as the
  plan said.
- **Item 4.** `optax.partition` on a dict keyed `coeffs`, `weights:<block>`, `ic:<b>`, labelled by
  kind, applies a separate learning rate to each (1e-4, 1e-2, 1.0 checked exactly).
  (`optax.transforms.partition` and the older `multi_transform` also exist.)
- **Item 5.** `projection_box` with ±inf bounds clips only the finite sides and makes no NaN.
- **Section 7.2.** The schedule names the config would accept are all in `optax.schedules`.

## Shampoo and SOAP (`spike_optax_precond.py`)

- **SOAP** (`soap-jax` 0.2.2, commit `a7c92f1`, July 2026) imports, returns an optax
  `GradientTransformationExtraArgs`, and keeps its state in float64. That commit includes a fix
  for float64 parameters (`jax_enable_x64`), so pin at least this commit.
- **SOAP's `weight_decay` defaults to 0.0** in this version, not 0.01 as plan section 7.6 says.
  The plan's rule (default 0, reject with `optimizer.weight_decay`) is unchanged; only the remark
  about the package default is wrong.
- **SOAP on a Kronecker-structured problem.** On a two-layer-MLP-shaped pytree with loss
  Σ ½‖A W B − T‖² (Hessian condition number about 8e5), optimized through a flat vector and
  `ravel_pytree`'s `unravel` as section 7.6 plans, SOAP reaches 1.5e-4 of the initial loss in
  1,000 iterations at its best learning rate, against 7.5e-2 for Adam at its best. That is the
  kind of problem these methods target. The benefit on DIMSWE's losses is still the comparison
  run of section 7.6.
- **SOAP on a flat 1-D vector is Adam, one step late.** SOAP's first update is exactly zero (it
  only initializes the preconditioner), and afterwards it follows Adam to 2e-8. This confirms the
  plan's reason for unflattening the weights. It also means the optax loop's `xtol` step test
  must not fire on a zero first step: skip the step test at iteration 0, or for the first
  `precondition_frequency` steps.
- **`optax-shampoo` 0.0.6 is broken on current JAX** (first run, spike commit `31d54b4`). It calls
  `jax.tree_map`, which JAX 0.12 has removed. With `jax.tree_map` and friends shimmed back, it
  fails inside its matrix inverse-root `while_loop` with a bool/float64 carry mismatch under x64.
- **Google Research's Shampoo replaces it.** The source is `scalable_shampoo/optax/
  distributed_shampoo.py` in `google-research/google-research` (Apache-2.0), tested at commit
  `cd1487a` (7 December 2026). It is an optax `GradientTransformation` and needs only `flax.struct`,
  `chex` and `optax`, plus its sibling `quantization_utils.py`. The neighbouring
  `scalable_shampoo/jax/shampoo.py` is built on `flax.optim`, which Flax removed, so it is not
  usable. Upstream imports as `scalable_shampoo.optax...` and isn't published on PyPI, so it has to
  be vendored.
- **Upstream fails under float64.** It hardcodes `jnp.float32` for its statistics,
  preconditioners and momentum, and uses `jnp.float32` as its "not quantized" sentinel, while it
  computes the inverse p-th root in float64 when `jax_enable_x64` is on. The first update then
  fails in a `lax.cond` ("float32[8,8] vs float64[8,8]"). `patch_shampoo.py` fetches the pinned
  commit and replaces all 48 `jnp.float32` (45 + 3) in the two files with `_state_dtype()`, which
  returns float64 under x64 and float32 otherwise. The patched code runs with float64 state. With
  x64 off it is upstream unchanged. With x64 on it follows upstream's float32 path to 1.7e-5
  relative over the first 3 steps (1.2e-4 over 10, while the loss transiently rises to about 1e3).
- **Float64 matters for Shampoo.** After 20 steps with upstream's shape handling, the 32×32
  statistic's eigenvalues span 8e-7 to 1.7e10 in float64; in float32 the smallest is −176. A
  float32 statistic stops being positive semidefinite, which makes inverse roots unreliable.
- **Settings matter more than for SOAP.** On the same Kronecker problem and learning-rate sweep,
  1,000 iterations:

  | settings | best loss/f0 |
  |---|---|
  | upstream defaults (SGD grafting) | diverges at every swept rate: SGD grafting gives each layer plain SGD's step length, so it needs lr < 2/λmax ≈ 2.5e-6 here |
  | upstream defaults, RMSprop grafting | 5.7e-2 (no better than Adam's 7.5e-2) |
  | Kronecker factors, inverse square roots, Adagrad grafting, `beta2` 0.99 | **5.4e-11** (below 5e-8 for every rate from 0.1 to 0.01) |
  | for comparison: SOAP / Adam | 1.5e-4 / 7.5e-2 |

  Two settings make the difference. Upstream merges small dimensions into one vector up to
  `merge_small_dims_block_size=4096`. So the (4, 8) weight became a 32-vector with one 32×32
  full-matrix statistic, and no Kronecker factors were used. `best_effort_shape_interpretation=False`
  keeps a 4×4 and an 8×8 factor. `exponent_override=2` then applies inverse square roots of the
  factors in place of the default fourth roots. With the defaults' exponent and Kronecker factors,
  RMSprop grafting reached 1.3e-3. This is one small problem; DIMSWE's defaults should be checked
  again in the section 7.6 comparison run.

## Firedrake shared checks (`spike_firedrake_shared.py`)

Run by the project in the Firedrake `main` environment, serial and with `mpiexec -n 2`
(`dimswe.ml.weights` was available). Everything passes on 2 ranks:

- **1a. Scalar and mixed R Functions.** On 2 ranks, rank 0 owns each value (owned size 1) and
  rank 1 owns none (owned size 0). `dat.global_data` gives the value on both ranks, for a scalar R
  Function and for each component of a mixed R×3 Function.
- **1b. Vector R (the weights).** A 37-entry weights Function is owned entirely by rank 0: owned
  size and `dat.vec` local size are 37 on rank 0 and 0 on rank 1, and `global_data` has all 37 on
  both. The `dimswe.ml.weights` round trip is exact on both ranks.
- **1c. Assembled R cofunction (a gradient).** Rank 0 owns the value, rank 1 none, and
  `global_data` gives the domain area 1.0 once on both ranks, not once per rank.
- **1d. Field owned sizes.** CG1: 24 + 57 = 81 owned of 81; DG0: 64 + 64 = 128 of 128; `dat.vec`
  local sizes match.
- **1e. Owner rank.** R values are owned by **rank 0**, which is what section 3.6 assumes. So
  `ReducedVecMap` can put the replicated entries on rank 0 and alias `dat.vec` for R Functions as
  it does for fields. Writes still go through `data_wo` on every rank, as in `jax_physics`
  `d48ca99`.
- **2. Collective memo.** With a point that differs by 1e-12 on rank 1, per-rank memo decisions
  disagree (`[True, False]`, the deadlock hazard), and `allreduce(LAND)` makes them agree
  (`[False, False]`: every rank recomputes). The plan's collective memo works.

## TAO and PyROL in the Firedrake environment

Run by the project in the Firedrake `main` environment (petsc4py/PETSc 3.26.2, `rol-python`
2026.11.09.dev1945, mpi4py available), serially and with `mpiexec -n 2`.

- **TAO, serial: identical to the PyPI build.** Every type gives the same reason, iteration count
  and error as above (`lmvm` 32 iterations, `bqnktr` the same failure at 500 iterations with error
  5.7e-6, every Newton type including `tron` converging in 2–3 iterations). Monitor from
  iteration 0, `tao_steptol`, infinite bounds and the options prefix behave the same. The tight
  `gatol` case again ends in `DIVERGED_LS_FAILURE` at the answer.
- **TAO 6** failed at first because Firedrake's petsc4py also exposes a method on the
  `ConvergedReason` class, which the spike tried to sort with the codes. The spike now keeps only
  the integer attributes. The codes are the ones listed above, plus `CONTINUE_ITERATING` =
  `CONVERGED_ITERATING` = `ITERATING` = 0.
- **TAO 3.6 on 2 ranks passes**: the replicated-on-rank-0 layout with distributed entries, with
  `blmvm` and `bntr`.
- **PyROL 1/4 on 2 ranks passes**: the PETSc-backed vector on the section 3.6 layout passes
  `checkVector` (4.5e-16), and Lin-More converges (error 5.4e-13) with the same iteration count and
  objective on both ranks. Rank 0 printed 6 lines and rank 1 none, so the silent `solve()` on
  ranks other than 0 works under MPI.
- **PyROL, serial: same conclusions, different iteration paths.** Every check passes, but the
  algorithms take different paths than in the PyPI workspace, on the same problem (the final
  objective agrees to 14 digits) and the same `rol-python` version. The PyPI workspace
  reproduces its own numbers exactly on a re-run, so the difference comes from the environment
  (wheel build, numpy or BLAS), not from randomness:

  | method | PyPI workspace | Firedrake environment |
  |---|---|---|
  | `lbfgs`, no bounds | 70 iterations, 87 evaluations | 68, 87 |
  | `lbfgs`, bounds (L-Secant-B) | 69, 104 | 79, 206 |
  | `newton-krylov`, no bounds | 5 iterations, 20 evaluations, 68 HVPs | 5, 6, 70 |
  | `newton-krylov`, bounds (Projected Newton) | 300 (limit), 3,069 evaluations: FAIL | 224, 2,071 evaluations, 550 HVPs: converges |
  | `trust-region`, no bounds | 5 iterations, 58 HVPs | 11, 67 |
  | `trust-region`, bounds (Lin-More) | 2 iterations, 3 evaluations, 24 HVPs | 9, 10, 83 |
  | `cg` | 72 iterations, 227 evaluations | 75, 239 |

  Two consequences. First, bounded `newton-krylov` stays out of PyROL's `bounded` set. It converges
  in the Firedrake environment, but with about 200× Lin-More's evaluations, and not at all in the
  other environment. Second, PyROL tests in Phase 3b must check the answer, the result fields and
  the callbacks, not iteration or evaluation counts.
