# DIMSWE

<!-- docs-overview-start: included in the Sphinx docs (docs/sphinx/overview.md) -->
# Description
- DIMSWE (Data-Integrated Moist thermal Shallow Water) is a Firedrake based code for simulation and PDE-constrained optimization of neutral and charged viscous fluids with learnable neural network components.
- It can mimic the spatial and temporal numerics used in the HOMME dycore when the H1 formulation and appropriate forcings and LieSplit time integration is used

# Design
- It is designed around geometric mechanics formulations, specifically Hamiltonian formulations for inviscid fluids and metriplectic formulations for viscous fluids.
- The key objects that define a model are Poisson brackets, metric brackets, Hamiltonians and entropies.

- There are currently three formulations implemented:
  - CF: Curl form Hamiltonian formulation for arbitrary advected quantities, discretized with H(div) for the velocity and the appropriate finite element spaces for the advected quantities (currently only advected densities)
  - LP: Lie-Poisson Hamiltonian formulation for arbitrary advected quantities, discretized with DG for the momentum and the appropriate finite element spaces for the advected quantities (currently only advected densities)
  - H1: Curl form Hamiltonian formulation for advected densities, discretized with H^1 (CG) for the velocity and a choice of either H^1 or DG for the densities
- There are currently two Hamiltonians implemented:
  - Thermal shallow water
  - Moist thermal shallow water

- Forcing terms that fall outside of the geometric mechanics framework can be added, currently there are three forcings:
  - Three way physics for moist thermal shallow water (CF, LP and H1 formulations)
  - DG1 transport for the DG densities in the H1 formulation
  - Hyperviscosity for the H1 formulation

- Time stepping is done using either a general RK scheme, or a composed LieSplit scheme
  - Currently only explicit RK method are implemented
  - In the LieSplit integrator, the dynamics and the forcings can be composed using an arbitrary choice of general RK schemes and substepping
  - The time stepping schemes can take both forward and adjoint steps, where the latter leverages the built-in derivative capabilities of UFL
  - The explicit RK and LieSplit schemes can also take tangent-linear and second-order adjoint steps, whose forms are UFL directional derivatives of the forward and adjoint step forms

- PDE-constrained optimization combines the adjoint time stepping capabilities with one of four optimizer backends, chosen with `optimizer.backend` in the optimization workflow (`workflows/README.md`, "Optimizer backends"):
  - `scipy` (`scipy.optimize.minimize`, the default), `tao` (PETSc TAO, which comes with Firedrake), `pyrol` (Sandia's ROL, `pip install 'dimswe[pyrol]'`) and `optax` (JAX first-order methods, L-BFGS, Shampoo and SOAP, `pip install 'dimswe[optax]'`)
  - TAO and PyROL also run controls distributed over MPI ranks (initial-state fields, steady DG0 fields, and those together with coefficients and network weights); SciPy and optax run coefficients, network weights and initial-condition parameters on any number of ranks, and fields on one
  - `optimizer.stages` chains backends in one job (for example optax Adam, then TAO's bounded Newton trust region), `ic_bounds` bounds the optimized initial state, the `coeffs+ic-field` target optimizes coefficients, network weights and the initial state together, and `optimizer.inner_product: auto | diagonal` measures field controls in the L2 inner product, so iteration counts do not grow with the mesh
  - The code is in `dimswe/optimize_common.py` (backend-neutral: objectives, adjoints, `ReducedProblem`) and `dimswe/optimize_scipy.py`, `optimize_tao.py`, `optimize_pyrol.py` and `optimize_optax.py`
- Gradients (Jacobians) are computed with the discrete adjoint, so any first-order method (for example L-BFGS-B) can be used
- Hessian-vector products are computed with a forward-over-adjoint scheme, following equation 2.11 of `petsc-opt.pdf`: a tangent-linear forward sweep, then a combined first- and second-order adjoint backward sweep. This enables the second-order methods: SciPy's Newton-CG, trust-ncg, trust-krylov and trust-constr (only trust-constr also handles bounds), TAO's Newton line-search and trust-region methods (`bnls`, `bntr`, ... with bounds) and PyROL's `newton-krylov` and `trust-region`
- Hessian-vector products are available for coefficients, initial states, both together, and analytic initial-condition parameters, with the explicit RK and LieSplit time steppers. The full Hessian matrix is never formed, so methods that need it (dogleg, trust-exact) are not supported
- See `docs/hessian_vector_products.md` for the derivation and design, and `workflows/README.md` for how to choose a method in the optimization workflow and compare methods

- Learned (JAX neural-network) components can replace parts of the thermal shallow water models (see the [neural operator notes](https://amdis-snl.github.io/DIMSWE/theory/neural_operators.html)):
  - A learned internal or potential energy in the Hamiltonian (`tswe-nn`, `mtswe-nn`, CF and LP): energy is still conserved, since the brackets are unchanged
  - Learned condensation, evaporation and autoconversion rates (`neuralthreewayphysics`): water is still conserved, since the rates only move water between species
  - The networks are evaluated at the quadrature points through Firedrake's `JaxOperator`. Their weights are model coefficients with adjoint gradients and Hessian-vector products, so they are trained with the same optimization workflow (`workflows/README.md`, "Learned components")
  - They need JAX and Firedrake and UFL from their `main` branches; in that environment install DIMSWE with `pip install --no-deps -e .` (plus `pip install matplotlib pyyaml`), since resolving its `firedrake` dependency can replace them by releases ([install notes](https://amdis-snl.github.io/DIMSWE/install_firedrake_main.html)); the analytic models need neither


- Linear advection `d a/dt + L_u a = 0` of differential forms of every implemented degree (0-forms, Hcurl/Hdiv k-forms, densities and covector-valued top forms) by a prescribed, possibly time-dependent velocity can be run with `model.type: advection` (see `advection.cfg` and the [advection notes](https://amdis-snl.github.io/DIMSWE/theory/advection.html))
  - The same weak Lie derivatives as the CF and LP models, with exact solutions (translation; 2D/3D rotation, strain and shear, with time-dependent amplitudes and moving centres) for testing them
  - Statistics: energy norm, totals and min/max of scalars and densities, L2 errors, boundary fluxes; convergence sweeps with `workflows/advection_convergence.py`
- Elliptic Hodge Laplacian problems `(d delta + delta d) u = f` for k-forms in 1D/2D/3D can be solved with `model.type: elliptic` (see `elliptic.cfg` and the [Hodge Laplacian notes](https://amdis-snl.github.io/DIMSWE/theory/hodge_laplacian.html))
  - Mixed FEEC formulation with essential, natural, periodic or mixed per-face boundary conditions and harmonic forms (Lagrange multipliers or a PETSc nullspace)
  - FEEC families `Q` (tensor product), `P-`/`P+` (simplicial) and `S` (serendipity, 2D) via `spatial-discretization.family` (`S-` is defined but rejected: the installed FIAT cannot assemble trimmed serendipity elements)
  - Run with `python run_model.py elliptic.cfg`; convergence sweeps with `workflows/elliptic_convergence.py`
  - Variable (scalar or SPD tensor) coefficients `mu`, `kappa`, `c` via `elliptic.coefficients`, optionally as model coefficients with adjoint gradients and steady-state optimization (`optimize.SteadyStateConstrainedOptimization`)
  - Box meshes (with partial periodicity), Firedrake's unit/graded box meshes, disks, annuli, balls and immersed surfaces (spheres, torus, cylinder surface), with numerical harmonic forms on non-box domains
  - Direct or scalable iterative solvers (`riesz-amg`, `riesz-gmg` on a mesh hierarchy, `riesz-pmg`, `schur-mass`; MINRES with Arnold–Falk–Winther Riesz-map preconditioners), see `dimswe/elliptic_solvers.py`
  - Hodge Laplacian eigenproblems with `model.type: elliptic-eigen` (SLEPc shift-and-invert; see `elliptic-eigen.cfg`), compared against exact box spectra
<!-- docs-overview-end -->

# Running the tests
<!-- docs-tests-start: included in the Sphinx docs (docs/sphinx/getting_started.md) -->
- `pytest` runs everything; `pytest -m "not slow"` skips the 3D convergence/eigen cases.
- The suite is large (parametrized convergence, eigenvalue and FEEC-family matrices) and parallelizes well with
  [pytest-xdist](https://pypi.org/project/pytest-xdist/): `pip install pytest-xdist`, then `pytest -n auto`
  (one serial Firedrake process per worker; every test writes only to its own temporary directory).
- The first run after a Firedrake update or cache clear is much slower: Firedrake compiles and caches a kernel for
  every distinct form. Later runs reuse the cache.
- CI (`.github/workflows/auto-test.yml`) runs these jobs at the same time, each against the Firedrake release and
  Firedrake main: `unit-1` ... `unit-4` (`tests/unit`, split by file), `integration-1` and `integration-2`
  (`tests/integration`; both directories `not slow and not mpi`), `slow` (the 3D and other `slow`-marked tests) and
  `mpi` (`mpiexec -n 2 pytest -m mpi`). All but `mpi` use `pytest -n logical --dist loadgroup --spread-files-over=450`,
  and every job keeps Firedrake's compiled-kernel cache between runs with `actions/cache`, compiling kernels for
  `x86-64-v3` so the cache fits every runner.
- `--file-group=I/N` runs only the test files assigned to group I of N, balanced by the per-file times in
  `tests/test_durations.json`; `--file-durations=PATH` records those times; with `--dist loadgroup`,
  `--spread-files-over=SECONDS` spreads the test functions of files recorded as longer than SECONDS over the
  pytest-xdist workers (see `tests/file_groups.py`).
- The `mpi` tests (`tests/integration/test_parallel_features.py`, `test_learned_components_mpi.py`, `test_optimizer_backends_mpi.py` and an elliptic smoke test) check what only goes wrong in parallel: coefficient and network-weight gradients and Hessian-vector products (Taylor tests, and the same values on every rank), the global coefficient arrays of the optimizer, loading the truth runs of one batch together, and every optimizer backend run through the optimization workflow on 2 ranks (TAO and PyROL on the distributed initial-state targets, every backend on coefficients and network weights). The PyROL and optax MPI tests run in those backends' CI jobs. Shared helpers are in `tests/mpi_helpers.py`. In parallel, compare rank-local arrays of two runs only if they share one mesh.
