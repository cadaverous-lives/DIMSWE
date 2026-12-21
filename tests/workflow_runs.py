"""Shared helpers for workflow end-to-end tests: small truth runs and optimize_params runs.

- make_tswe_truth_run: a short thermal shallow-water (double vortex) truth run from
  tests/tswe_small.cfg, for the coeffs, ic-params and ic-field targets;
- make_learned_truth_run: a tswe-nn truth run with "teacher" network weights, for twin
  experiments with learned components (needs Firedrake main and JAX);
- make_elliptic_truth_run: an elliptic truth run with constant kappa, for steady optimizations;
- run_workflow_main and run_optimization: run a workflow module's main, and write and run an
  optimization spec, returning each job's result.yaml.

Each truth run is a run directory (run.cfg + sim.h5), as run_batch.py writes them. Every helper
also works under mpiexec (the MPI tests): files are written by rank 0 only (on_root), and the run
directory must then be one that every rank sees (tests/mpi_helpers.shared_tmp).
"""

import sys

import numpy as np
import yaml

from workflows.common import dump_yaml


def on_root(write, *args):
    """Call write(*args) on MPI rank 0 only, then wait for it on every rank; return None.

    For files the ranks would otherwise write at the same time (cfg files, weights): with every
    rank writing, one rank can read a file while another truncates it. An exception on rank 0 is
    raised on every rank (not only on rank 0, which would leave the others waiting forever). In
    serial this is just write(*args).
    """
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    error = None
    if comm.rank == 0:
        try:
            write(*args)
        except Exception as exc:  # re-raised on every rank below
            error = f"{type(exc).__name__}: {exc}"
            if comm.size == 1:
                raise
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f"writing on rank 0 failed: {error}")


def make_tswe_truth_run(run_dir, num_steps, base="tests/tswe_small.cfg", mesh_cells=None, order=None):
    """A double-vortex truth run of num_steps steps, saving every step; returns its parameters.

    Built from tests/tswe_small.cfg (ox = oy = 0.1, hyperviscosity c0 = 0.07 as a coefficient, an
    8 x 8 mesh) or another base cfg (e.g. tests/mtswe-lp.cfg, tests/mtswe-cf.cfg); mesh_cells, if
    given, sets the cells per direction instead, and order the spatial order.
    """
    from dimswe.parameters import get_parameters
    from run_model import run_model

    with open(base) as handle:
        parameters = yaml.safe_load(handle)
    # tests/tswe_small.cfg is made for in-process tests and has no output or plot sections, which
    # run_model needs; they come from tests/mtswe-cf.cfg (log level, no plots), as for the learned run
    with open("tests/mtswe-cf.cfg") as handle:
        full = yaml.safe_load(handle)
    for section in ("output", "plot"):
        parameters.setdefault(section, dict(full[section]))
    parameters["timestepping"]["num_steps"] = num_steps
    if mesh_cells is not None:
        parameters["mesh"].update({"nx": mesh_cells, "ny": mesh_cells})
    if order is not None:
        parameters["spatial-discretization"]["order"] = order
    parameters["output"].update({"outfile_name": str(run_dir / "sim"), "output_freq": 1, "stat_freq": 1})
    on_root(dump_yaml, parameters, run_dir / "run.cfg")
    run_model(get_parameters(str(run_dir / "run.cfg")))
    return parameters


def make_learned_truth_run(root, num_steps, hidden=(4,), seed=11):
    """A tswe-nn truth run with teacher weights under root/truth; returns (run directory, parameters).

    The truth is the metriplectic CF model (tests/mtswe-cf.cfg) with a learned internal energy:
    the residual network with a random last layer (make_teacher_weights), so it differs from the
    analytic start (the zero last layer) that the trained model begins with.
    """
    from dimswe.ml.networks import save_params
    from dimswe.parameters import get_parameters
    from run_model import run_model
    from workflows.make_teacher_weights import teacher_weights

    with open("tests/mtswe-cf.cfg") as handle:
        parameters = yaml.safe_load(handle)
    parameters["model"]["hamiltonian"] = "tswe-nn"
    parameters["neural_hamiltonian"] = {"energy_part": "internal", "architecture": "residual", "hidden": list(hidden),
                                        "seed": 0, "residual_scale": 1.0e-3, "treat_as_coeffs": False,
                                        "weights_file": None}
    network, theta = teacher_weights(parameters, "neural_hamiltonian", seed=seed, scale=1.0)
    assert np.any(theta != network.init_params(0)), "the teacher must differ from the analytic start"
    teacher = root / "teacher.npz"
    # teacher_weights is deterministic (seeded), so every rank has the same theta; rank 0 saves it
    on_root(save_params, str(teacher), network, theta)

    run_dir = root / "truth"
    parameters["neural_hamiltonian"]["weights_file"] = str(teacher)
    parameters["timestepping"]["num_steps"] = num_steps
    parameters["output"].update({"outfile_name": str(run_dir / "sim"), "output_freq": 1, "stat_freq": 1})
    on_root(dump_yaml, parameters, run_dir / "run.cfg")
    run_model(get_parameters(str(run_dir / "run.cfg")))
    return run_dir, parameters


def make_elliptic_truth_run(run_dir, kappa, k=1):
    """An elliptic truth run directory (run.cfg + sim.h5) with constant kappa; returns its parameters.

    k = 1 (grad-curl) has both sigma and u, so sigma-based losses are meaningful.
    """
    from dimswe.parameters import get_parameters
    from run_model import run_model
    from tests.conftest import make_elliptic_parameters

    parameters = make_elliptic_parameters(2, 'grad-curl', k, 'essential', n=6, order=2, problem='sine')
    parameters['elliptic']['coefficients'] = {'kappa': {'value': kappa}}
    parameters['output'].update({'outfile_name': str(run_dir / 'sim'), 'output_aux_vars': False,
                                 'output_freq': 1, 'stat_freq': 1})
    on_root(dump_yaml, parameters, run_dir / 'run.cfg')
    run_model(get_parameters(run_dir / 'run.cfg'))
    return parameters


def run_workflow_main(monkeypatch, module, *argv):
    """Run a workflow module's main with command-line arguments."""
    monkeypatch.setattr(sys, "argv", [module.__name__, *[str(arg) for arg in argv]])
    module.main()


def run_optimization(monkeypatch, directory, spec, *argv):
    """Write spec to directory/optimize.cfg, run optimize_params on it, and return {job name: result.yaml}.

    The spec's output_root defaults to directory/opt.
    """
    from workflows import optimize_params

    spec = {"output_root": str(directory / "opt"), **spec}
    spec_path = directory / "optimize.cfg"
    on_root(dump_yaml, spec, spec_path)
    run_workflow_main(monkeypatch, optimize_params, spec_path, *argv)
    root = directory / "opt" / spec["optimization_name"]
    return {path.parent.name: yaml.safe_load(path.read_text()) for path in sorted(root.glob("*/result.yaml"))}
