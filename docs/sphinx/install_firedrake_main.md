# Installing Firedrake main (for learned components)

DIMSWE's learned (JAX neural-network) components need Firedrake and UFL from their `main`
branches (see `plans/jax-nn-plan.md`, section 0). The analytic models run on releases too. This page
installs a **non-editable** Firedrake `main` with **SLEPc**, **JAX** and **VTK**, alongside an
existing release install, in a separate environment `~/venv-firedrake-main`.

The steps follow Firedrake `main`'s own developer install and the install action of its CI
(`.github/actions/install/action.yml`). Three things differ from the release instructions:

- PETSc comes from its default (`main`) branch, not the version that `firedrake-configure --show-petsc-version`
  prints. SLEPc is downloaded by PETSc's `configure` with no commit pin, so it matches PETSc `main`.
- petsc4py is built from that PETSc, and Firedrake is installed with `--no-build-isolation`, so
  that pip does not replace it with a PyPI petsc4py.
- On `main`, Firedrake's `slepc` extra is disabled (its `pyproject.toml` comments it out until
  the next release). slepc4py is installed by hand from the SLEPc source that PETSc downloaded.

JAX and VTK are ordinary extras (`firedrake[jax,vtk]`). Non-editable means Firedrake is copied
into the environment: the Firedrake clone can be deleted afterwards. The PETSc build cannot be
deleted, because petsc4py and Firedrake link against it.

These instructions are for Ubuntu. On macOS replace `sudo apt install` by `brew install`.

## 1. Workspace and Firedrake `main`

All builds live in one directory. `firedrake-configure --show-env` assumes PETSc is cloned into
`petsc/` under the current directory, so run every step from here.

```bash
mkdir -p ~/firedrake-main && cd ~/firedrake-main
git clone --depth 1 https://github.com/firedrakeproject/firedrake.git firedrake-repo
```

Use the `firedrake-configure` from this clone, which is the `main` version, throughout.

## 2. System packages

```bash
sudo apt install $(python3 firedrake-repo/scripts/firedrake-configure --show-system-packages)
```

## 3. PETSc `main` with SLEPc

```bash
git clone --depth 1 https://gitlab.com/petsc/petsc.git
cd petsc
python3 ../firedrake-repo/scripts/firedrake-configure --show-petsc-configure-options | \
    xargs -L1 ./configure --download-slepc
make
make check   # optional; also checks SLEPc
cd ..
```

`--download-slepc` builds SLEPc into `petsc/arch-firedrake-default`. Do not add
`--download-slepc-commit=v3.26.0`: that pin is for the PETSc release only.

## 4. Environment variables

```bash
export $(python3 firedrake-repo/scripts/firedrake-configure --show-env)
export SLEPC_DIR=$PETSC_DIR/$PETSC_ARCH
```

This sets `PETSC_DIR`, `PETSC_ARCH` and `HDF5_MPI=ON` (needed for `--no-binary h5py`), plus
`SLEPC_DIR` for slepc4py. They are needed only to build, not to run.

## 5. Virtual environment

Check the Python version first. VTK publishes wheels some time after a new Python release, so
use a Python version that VTK supports (for example 3.12 or 3.13, not a brand-new 3.14).

```bash
python3 --version
python3 -m venv ~/venv-firedrake-main
. ~/venv-firedrake-main/bin/activate
pip cache purge   # cached wheels may be linked against another PETSc/MPI
```

## 6. Build dependencies, petsc4py and slepc4py

```bash
pip install "$PETSC_DIR"/src/binding/petsc4py
pip install -r firedrake-repo/requirements-build.txt
pip install --no-build-isolation --no-deps \
    "$PETSC_DIR"/"$PETSC_ARCH"/externalpackages/git.slepc/src/binding/slepc4py
```

## 7. Firedrake (non-editable), with JAX and VTK

```bash
pip install --no-build-isolation --no-binary h5py './firedrake-repo[check,jax,vtk]'
firedrake-clean
```

There is no `--editable` (`-e`), so this is a normal install. Firedrake's `main` dependencies on
FIAT and UFL `main` (`firedrake-fiat @ git+...@main`, `fenics-ufl @ git+...@main`) are installed
from their git repositories automatically. `firedrake-clean` empties Firedrake's kernel caches.

## 8. Check the installation

```bash
firedrake-check
python -c "import slepc4py, jax, vtk; from slepc4py import SLEPc; print('SLEPc', SLEPc.Sys.getVersion(), 'JAX', jax.__version__, 'VTK', vtk.vtkVersion.GetVTKVersion())"
python -c "from firedrake.ml.jax import ml_operator; print('JaxOperator OK')"
```

## 9. DIMSWE in this environment

From the DIMSWE repository, with `~/venv-firedrake-main` active:

```bash
pip install --no-deps -e .
pip install matplotlib pyyaml   # the only dependencies the Firedrake install does not bring
python -c "from dimswe.ml.compat import check_learned_components_support; check_learned_components_support(); print('learned components supported')"
pytest tests/unit/test_ml_*.py tests/unit/test_learned_components_compat.py -rfEs
```

Install DIMSWE with `--no-deps` here. A plain `pip install -e '.[jax]'` resolves DIMSWE's
`firedrake` dependency again, and pip can satisfy it with the Firedrake *release* from PyPI,
which brings the released UFL, FIAT and their dependencies in place of `main` (and may replace the
MPI build of h5py). SciPy, NumPy, h5py and JAX already come with step 7 (`[jax]`), so only
matplotlib and PyYAML are added.

The last command must not report skipped modules. A skip reason of "learned components
unsupported here" means this environment is not the one with Firedrake `main`.

The shell wrappers (`run_model.sh`, `plot_model.sh`, `workflows/*.sh`) activate
`~/venv-firedrake` (the release) by default. Set `DIMSWE_VENV` to use this environment instead,
for example `export DIMSWE_VENV=~/venv-firedrake-main`, or run the Python scripts directly
(`python run_model.py <cfg>`).

## Updating

Firedrake `main` moves together with PETSc `main`, FIAT `main` and UFL `main`. To update, start
over in a fresh directory and environment: clone both repositories again, rebuild PETSc, and
repeat steps 4–9. Mixing an updated Firedrake with an older PETSc build is not supported.

## Troubleshooting

- **petsc4py or h5py build errors** usually mean `PETSC_DIR` / `PETSC_ARCH` are unset or wrong.
  Repeat step 4 from `~/firedrake-main`, and check that
  `$PETSC_DIR/$PETSC_ARCH/lib/petsc/conf/petscvariables` exists.
- **`Unable to import SLEPc`** at run time: slepc4py is missing from this environment (step 6),
  or PETSc was configured without `--download-slepc` (step 3).
- **No `vtk` wheel** for this Python: create the environment with an older Python (step 5).
- **Later pip installs** (for example `pip install -e .` of another package) must not replace
  petsc4py or slepc4py by PyPI versions. If `pip` wants to, pass `--no-build-isolation` or
  `--no-deps`.
- **`InvalidEnvironmentException: PETSC_DIR and/or PETSC_ARCH are set but do not match`** when
  running: the shell still has the build variables of step 4, and the Python that runs belongs to
  another environment (its petsc4py was built against another PETSc). They are needed only to
  build, so `unset PETSC_DIR PETSC_ARCH SLEPC_DIR HDF5_MPI` (or use a new shell). If the traceback
  shows `venv-firedrake/` instead of `venv-firedrake-main/`, a shell wrapper activated the release
  environment: `export DIMSWE_VENV=~/venv-firedrake-main` first.
- **The learned components are reported unsupported after installing DIMSWE** (the check in
  step 9 fails, or `pip list` shows release versions of `fenics-ufl` or `firedrake`): DIMSWE was
  installed with its dependencies, and pip replaced Firedrake `main` and UFL `main` by releases.
  Repeat step 7, which reinstalls them from their git `main` branches, check with
  `firedrake-check`, and install DIMSWE again as in step 9, with `--no-deps`.
