# Getting started

## Installation

DIMSWE is built on [Firedrake](https://www.firedrakeproject.org/), which cannot be installed from PyPI on
its own. Follow the [Firedrake installation instructions](https://www.firedrakeproject.org/install.html)
first and activate the resulting environment. The shell wrappers in the repository (`run_model.sh`,
`plot_model.sh`, `workflows/*.sh`) assume it lives in `~/venv-firedrake`.

The scripts run directly from the repository root, so installing DIMSWE itself is optional. To make the
`dimswe` package importable from anywhere, install it in editable mode inside the Firedrake environment:

```bash
pip install -e .
```

This also installs the remaining runtime dependencies (NumPy, SciPy, Matplotlib, h5py and PyYAML). To
build this documentation, add the `docs` extra (`pip install -e ".[docs]"`) and run `make -C docs html`;
the result is in `docs/_build/html`.

The learned (JAX neural-network) components need Firedrake `main` instead of a release; the
analytic models run on both. {doc}`install_firedrake_main` installs a non-editable Firedrake
`main` with SLEPc, JAX and VTK in a second environment, `~/venv-firedrake-main`. There, install
DIMSWE with `pip install --no-deps -e .` (and `pip install matplotlib pyyaml`): with its
dependencies, pip can replace Firedrake and UFL `main` by their releases. JAX comes with that
Firedrake install (its `jax` extra). The shell wrappers use another environment when `DIMSWE_VENV`
names it (for example `DIMSWE_VENV=~/venv-firedrake-main bash run_model.sh ...`).
Without a learned block in the cfg, DIMSWE imports neither JAX nor `dimswe.ml`. How the learned
components work is described in {doc}`theory/neural_operators`.

JAX evaluates the networks on a CPU thread pool of its own, which `OMP_NUM_THREADS` does not limit.
The often-quoted `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"`
did not limit it either with JAX 0.12: a jitted, vmapped two-layer network used 1.6 CPU seconds
per wall second on a 2-core machine with and without it. What does limit it is the CPU affinity of
the process: with `taskset -c 0` the same run used one core. So with several MPI ranks, bind each
rank to its own cores (Open MPI `mpiexec --bind-to core`, checked with `--report-bindings`; MPICH
`mpiexec -bind-to core`), so the ranks' JAX threads do not compete for the same cores.

Compiling the networks' fused evaluations and weight gradients takes 0.1-0.5 s per program, a
large part of the first gradient and Hessian-vector product of a run. DIMSWE therefore turns on
JAX's persistent compilation cache: compiled programs are kept in `~/.cache/dimswe/jax` (under
`$XDG_CACHE_HOME` if set), and later runs with the same networks, meshes and number of ranks load
them instead. `DIMSWE_JAX_COMPILATION_CACHE=<directory>` moves the cache, and
`DIMSWE_JAX_COMPILATION_CACHE=0` turns it off. A directory already given to JAX
(`JAX_COMPILATION_CACHE_DIR`) is used as is. The cache is never pruned; delete the directory to
clear it, or bound it with JAX's `JAX_COMPILATION_CACHE_MAX_SIZE` (bytes, needs the `filelock`
package, which also locks the cache between MPI ranks). Without that lock, a rank that reads an
entry another rank is still writing gets a warning and compiles the program itself.

## Running a model

Every run is described by a YAML configuration file (cfg); every block and key is listed in
{doc}`user_guide/configuration`. Run one from the repository root with:

```bash
python run_model.py mtswe-cf.cfg
```

or in parallel with MPI:

```bash
mpiexec -n 4 python run_model.py mtswe-cf.cfg
```

The repository root contains example cfgs:

| cfg | Model |
| --- | --- |
| `mtswe-cf.cfg`, `mtswe-cf-physics.cfg` | Moist thermal shallow water, CF formulation, without / with three-way physics |
| `mtswe-lp.cfg`, `mtswe-lp-physics.cfg` | Moist thermal shallow water, LP formulation, without / with three-way physics |
| `mtswe-h1.cfg`, `mtswe-h1-physics.cfg` | Moist thermal shallow water, H1 formulation, without / with three-way physics |
| `advection.cfg` | Advection of differential forms by a prescribed velocity (the deformation flow) |
| `advection-rotation-3d.cfg`, `advection-reversing.cfg` | Advection: 3D rotation of every form degree; a reversing shear flow (exact solutions) |
| `elliptic.cfg` | Hodge Laplacian problem for a k-form |
| `elliptic-eigen.cfg` | Hodge Laplacian eigenproblem |

Output is written to the current directory, named by `output.outfile_name` in the cfg: a checkpoint file
`<outfile_name>.h5` and a VTK series `<outfile_name>.pvd`, which can be opened in
[ParaView](https://www.paraview.org/). `output.output_freq` and `output.stat_freq` set how often fields and
statistics are written.

`run_model.sh <cfg> <nprocs>` does the same in parallel with PETSc's `-log_view` profiling and turns the
result into `flamegraph.svg`.

## Plotting results

After a run, plot it with the same cfg:

```bash
python plot_model.py mtswe-cf.cfg
```

The plots (PNG images and WEBP movies) are written to the current directory. `plot_model.py` also accepts
the `summary.yaml` of an elliptic or advection convergence sweep (`workflows/elliptic_convergence.py`,
`workflows/advection_convergence.py`) and plots the observed convergence rates. Sweeps, batch runs, comparison plots and parameter optimization are covered in
{doc}`user_guide/workflows`.

## Running the tests

% The rest of this section is the "Running the tests" section of the repository README, included from
% its docs-tests-start marker to the end of the file. Edit the README, not this file.

```{include} ../../README.md
:start-after: <!-- docs-tests-start: included in the Sphinx docs (docs/sphinx/getting_started.md) -->
```

## Next steps

- {doc}`overview`: the formulations, forcings, time integrators and optimization methods.
- {doc}`user_guide/configuration`: every cfg block and key, with defaults and allowed values.
- {doc}`user_guide/workflows`: parameter sweeps, batch runs, comparisons and optimization.
- {doc}`theory/hessian_vector_products`: how gradients and Hessian-vector products are computed.
- {doc}`api/index`: the full API reference.
