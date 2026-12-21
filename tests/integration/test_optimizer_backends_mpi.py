"""The optimizer backends on 2 MPI ranks, through optimize_params (TODO-optimization-backends.md section 10, Phase 6).

Run with ``mpiexec -n 2 pytest -m mpi`` (the mpi CI job; the pyrol- and optax-marked tests in the
pyrol and optax jobs, where those packages are installed). Every optimization runs the whole
workflow path on the twin problems of tests/backend_twins.py (as the serial tests do), with
DIMSWE_CHECK_REPLICATED=1, so every ReducedProblem checks that its replicated entries
(coefficients, network weights) agree on all ranks at every point and gradient.

- ic-field, bounded ic-field and coeffs+ic-field: the initial state is distributed, so they run
  with the parallel backends, TAO and PyROL; SciPy and optax refuse them before the job starts.
- coeffs and network weights: replicated, so every backend runs them, SciPy and optax
  redundantly on every rank.
- a steady DG0 field with TAO.

The plan's reference for the distributed targets was a serial run of the same problem. A serial
Firedrake run cannot be started from inside an mpiexec job (no communicator option in the model
or mesh builders, and a second MPI initialization under the process manager), so the reference
is the twin's truth instead, whose loss is exactly zero: the same loss reductions as the serial
tests are asserted, and TAO and PyROL each reach them.
"""

import re

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import COMM_WORLD  # noqa: E402

from tests.backend_twins import (COEFFS, COMBINED, IC_BOUNDS, IC_FIELD, NN_SPEC, NN_STEPS, NN_WEIGHTS_ONLY,  # noqa: E402
                                 NUM_STEPS, STEADY_LOSSES, TRAJECTORY, WINDOW, check_backend_result, check_ic_bounds,
                                 check_network_trained, loss_ratio, needs_learned_components)
from tests.mpi_helpers import assert_same_on_every_rank, shared_tmp  # noqa: E402
from tests.workflow_runs import (make_elliptic_truth_run, make_learned_truth_run, make_tswe_truth_run,  # noqa: E402
                                 run_optimization)

pytestmark = [
    pytest.mark.mpi,
    # skipped before any fixture runs, so a serial `pytest -m mpi` builds no truth runs
    pytest.mark.skipif(COMM_WORLD.size < 2, reason="run with mpiexec -n 2 pytest -m mpi"),
]


@pytest.fixture(autouse=True)
def check_replicated_values(monkeypatch):
    """Make every ReducedProblem check that its replicated entries agree on all ranks (section 3.2)."""
    monkeypatch.setenv("DIMSWE_CHECK_REPLICATED", "1")


@pytest.fixture(scope="module")
def tswe_truth(tmp_path_factory):
    """The 3-step double-vortex truth run, in a directory every rank sees."""
    run_dir = shared_tmp(tmp_path_factory.mktemp("tswe-truth")) / "truth"
    make_tswe_truth_run(run_dir, NUM_STEPS)
    return run_dir


@pytest.fixture(scope="module")
def elliptic_truth(tmp_path_factory):
    """The elliptic truth run with kappa = 2."""
    run_dir = shared_tmp(tmp_path_factory.mktemp("elliptic-truth")) / "truth"
    make_elliptic_truth_run(run_dir, 2.0)
    return run_dir


@pytest.fixture(scope="module")
def learned_truth(tmp_path_factory):
    """The learned-Hamiltonian truth run (teacher weights); Firedrake main and JAX."""
    run_dir, _ = make_learned_truth_run(shared_tmp(tmp_path_factory.mktemp("learned-truth")), NN_STEPS)
    return run_dir


def optimize(monkeypatch, tmp_path, truth, target, parameters, optimizer, losses=TRAJECTORY, **spec):
    """Run one optimization on 2 ranks and return its single job's result.yaml (read on every rank).

    Besides the result, checks what every parallel run must satisfy: the job ran on 2 ranks, and
    the result every rank reads is the same (rank 0 writes it after the collective run).
    """
    directory = shared_tmp(tmp_path)
    spec = {"optimization_name": "opt", "truth": {"runs": [str(truth)]}, "target": target, "parameters": parameters,
            "window": WINDOW, "losses": losses, "optimizer": optimizer, **spec}
    results = run_optimization(monkeypatch, directory, spec)
    assert len(results) == 1, list(results)
    result, = results.values()
    if "mpi_world_size" in result:
        assert result["mpi_world_size"] == COMM_WORLD.size
    assert_same_on_every_rank(np.array([result["initial_loss"], result["final_loss"]]), "the losses")
    if COMM_WORLD.rank == 0:
        print(target, optimizer, "initial loss", result["initial_loss"], "final loss", result["final_loss"],
              "nit", result["optimizer"].get("nit"), flush=True)
    return result


PARALLEL_BACKENDS = [pytest.param("tao", "lmvm", id="tao"),
                     pytest.param("pyrol", "lbfgs", id="pyrol", marks=pytest.mark.pyrol)]
BOUNDED_PARALLEL_BACKENDS = [pytest.param("tao", "blmvm", id="tao"),
                             pytest.param("pyrol", "lbfgs", id="pyrol", marks=pytest.mark.pyrol)]


def require_backend(backend):
    """Skip if the backend's optional package is missing (TAO comes with Firedrake)."""
    if backend in ("pyrol", "optax"):
        pytest.importorskip(backend)


# --- distributed targets: the parallel backends -------------------------------------------------


@pytest.mark.parametrize("inner_product", ["l2", "diagonal"])
@pytest.mark.parametrize("backend, method", PARALLEL_BACKENDS)
def test_ic_field_on_two_ranks(tswe_truth, tmp_path, monkeypatch, backend, method, inner_product):
    """The distributed initial state; the same loss reduction as in serial (1e-3, see the module docstring).

    inner_product: diagonal checks the L2 factors in parallel: each rank's factors come from its
    owned dofs, and |Omega| is a global integral.
    """
    require_backend(backend)
    result = optimize(monkeypatch, tmp_path, tswe_truth, "ic-field", IC_FIELD,
                      {"backend": backend, "gtol": 1.0e-8, "maxiter": 40, "inner_product": inner_product})
    check_backend_result(result, backend, method, hessp=False)
    assert result["optimizer"]["inner_product"] == inner_product
    assert loss_ratio(result) < 1.0e-3, loss_ratio(result)


@pytest.mark.parametrize("backend, method", BOUNDED_PARALLEL_BACKENDS)
def test_bounded_ic_field_on_two_ranks(tswe_truth, tmp_path, monkeypatch, backend, method):
    """ic_bounds on 2 ranks: the projection, the feasibility and the active-bound counts are global."""
    require_backend(backend)
    result = optimize(monkeypatch, tmp_path, tswe_truth, "ic-field", IC_FIELD,
                      {"backend": backend, "gtol": 1.0e-8, "maxiter": 40}, ic_bounds=IC_BOUNDS)
    check_backend_result(result, backend, method, hessp=False)
    check_ic_bounds(result)
    assert loss_ratio(result) < 1.0, loss_ratio(result)


@pytest.mark.parametrize("backend, method", BOUNDED_PARALLEL_BACKENDS)
def test_combined_target_on_two_ranks(tswe_truth, tmp_path, monkeypatch, backend, method):
    """coeffs+ic-field: a replicated coefficient and a distributed state in one vector."""
    require_backend(backend)
    result = optimize(monkeypatch, tmp_path, tswe_truth, "coeffs+ic-field", COMBINED,
                      {"backend": backend, "gtol": 1.0e-8, "maxiter": 40})
    check_backend_result(result, backend, method, hessp=False)
    assert loss_ratio(result) < 1.0, loss_ratio(result)
    c0 = result["parameters"]["hyperviscosity.c0"]
    assert c0["optimal"] != c0["initial"]
    norms = result["initial_gradient"]["segment_gradient_norms"]
    assert set(norms) == {"coeffs", "ic:0"} and norms["coeffs"] > 0 and norms["ic:0"] > 0


@pytest.mark.parametrize("target, parameters", [("ic-field", IC_FIELD), ("coeffs+ic-field", COMBINED)])
@pytest.mark.parametrize("backend", ["scipy", "optax"])
def test_serial_backends_refuse_distributed_targets_on_two_ranks(tswe_truth, tmp_path, monkeypatch, backend, target,
                                                                 parameters):
    """SciPy and optax would treat the rank-local state as the whole vector: the job stops first.

    The check uses the workflow's method tables, so it needs no optax install.
    """
    # re.escape: the target name coeffs+ic-field contains a regex metacharacter
    with pytest.raises(RuntimeError, match=re.escape(f"{target} target with optimizer.backend {backend} is serial only")):
        optimize(monkeypatch, tmp_path, tswe_truth, target, parameters, {"backend": backend, "maxiter": 2})


# --- replicated parameters: every backend -------------------------------------------------------


def test_coeffs_tao_matches_scipy_on_two_ranks(tswe_truth, tmp_path, monkeypatch):
    """The bounded coefficient on 2 ranks: TAO blmvm and SciPy (redundant on every rank) agree."""
    scipy = optimize(monkeypatch, tmp_path / "scipy", tswe_truth, "coeffs", COEFFS,
                     {"gtol": 1.0e-8, "ftol": 1.0e-15, "maxiter": 40})
    tao = optimize(monkeypatch, tmp_path / "tao", tswe_truth, "coeffs", COEFFS,
                   {"backend": "tao", "gtol": 1.0e-8, "maxiter": 40})
    check_backend_result(tao, "tao", "blmvm", hessp=False)
    c0 = {name: result["parameters"]["hyperviscosity.c0"]["optimal"] for name, result in (("scipy", scipy),
                                                                                             ("tao", tao))}
    assert c0["tao"] == pytest.approx(c0["scipy"], rel=1.0e-4), c0
    assert loss_ratio(tao) < 1.0e-6 and loss_ratio(scipy) < 1.0e-6, (loss_ratio(scipy), loss_ratio(tao))


@pytest.mark.pyrol
def test_coeffs_pyrol_on_two_ranks(tswe_truth, tmp_path, monkeypatch):
    require_backend("pyrol")
    result = optimize(monkeypatch, tmp_path, tswe_truth, "coeffs", COEFFS,
                      {"backend": "pyrol", "gtol": 1.0e-8, "maxiter": 40})
    check_backend_result(result, "pyrol", "lbfgs", hessp=False)
    assert loss_ratio(result) < 1.0e-6, loss_ratio(result)


@pytest.mark.optax
def test_coeffs_optax_on_two_ranks(tswe_truth, tmp_path, monkeypatch):
    """Projected Adam, redundant on every rank: it ends exactly on the active bound, as in serial."""
    require_backend("optax")
    bounded = {**COEFFS, "hyperviscosity.c0": {"initial": 0.08, "bounds": [0.075, 0.2]}}
    result = optimize(monkeypatch, tmp_path, tswe_truth, "coeffs", bounded,
                      {"backend": "optax", "gtol": 1.0e-8, "ftol": 0.0, "maxiter": 40,
                       "optax": {"learning_rate": 1.0e-2}})
    check_backend_result(result, "optax", "adam", hessp=False)
    assert result["parameters"]["hyperviscosity.c0"]["optimal"] == pytest.approx(0.075, rel=1.0e-12)
    assert result["final_loss"] < result["initial_loss"]


def test_steady_dg0_field_tao_on_two_ranks(elliptic_truth, tmp_path, monkeypatch):
    """A distributed DG0 kappa field with TAO blmvm and the L2 inner product: the misfit drops, as in serial."""
    parameters = {"elliptic.coefficients.kappa": {"initial": 1.0, "bounds": [0.1, 10.0], "log": True, "field": "DG0"}}
    result = optimize(monkeypatch, tmp_path, elliptic_truth, "coeffs", parameters,
                      {"backend": "tao", "gtol": 1.0e-6, "maxiter": 30, "inner_product": "auto"},
                      losses=STEADY_LOSSES)
    check_backend_result(result, "tao", "blmvm", hessp=False)
    assert loss_ratio(result) < 0.1, loss_ratio(result)


# --- network weights (learned-Hamiltonian twin; Firedrake main and JAX) -------------------------


def optimize_nn(monkeypatch, tmp_path, truth, optimizer):
    """Train the twin's network weights on 2 ranks; returns result.yaml."""
    return optimize(monkeypatch, tmp_path, truth, "coeffs", NN_WEIGHTS_ONLY, optimizer,
                    window={"start_index": 0, "num_steps": NN_STEPS}, **NN_SPEC)


def check_weights_identical_on_every_rank(result):
    """The optimal weights file, read on every rank, is the same everywhere (and finite)."""
    theta = np.load(result["networks"]["neural_hamiltonian"]["optimal_weights_file"])["theta"]
    assert np.all(np.isfinite(theta))
    assert_same_on_every_rank(theta, "the optimal weights")


@pytest.mark.jax
@needs_learned_components
@pytest.mark.parametrize("backend, method, hessp", [
    pytest.param("tao", "lmvm", False, id="tao-lmvm"),
    pytest.param("tao", "bntr", True, id="tao-bntr"),
    pytest.param("pyrol", "trust-region", True, id="pyrol-trust-region", marks=pytest.mark.pyrol)])
def test_nn_weights_on_two_ranks(learned_truth, tmp_path, monkeypatch, backend, method, hessp):
    """Replicated weights with weight HVPs on 2 ranks: check_replicated holds at every evaluation."""
    require_backend(backend)
    optimizer = {"backend": backend, "method": method, "gtol": 1.0e-10, "maxiter": 5}
    if method == "lmvm":
        optimizer["use_bounds"] = False
    result = optimize_nn(monkeypatch, tmp_path, learned_truth, optimizer)
    check_backend_result(result, backend, method, hessp=hessp)
    check_network_trained(result)
    check_weights_identical_on_every_rank(result)


@pytest.mark.jax
@pytest.mark.optax
@needs_learned_components
def test_nn_weights_adam_then_bntr_on_two_ranks(learned_truth, tmp_path, monkeypatch):
    """The chained optimizers (section 8.1) on 2 ranks: redundant Adam, then TAO bntr."""
    require_backend("optax")
    result = optimize_nn(monkeypatch, tmp_path, learned_truth,
                         {"gtol": 1.0e-10, "stages": [
                             {"backend": "optax", "method": "adam", "maxiter": 5, "ftol": 0.0,
                              "optax": {"learning_rate": 1.0e-3}},
                             {"backend": "tao", "method": "bntr", "maxiter": 3}]})
    stages = result["stages"]
    assert [(stage["backend"], stage["method"]) for stage in stages] == [("optax", "adam"), ("tao", "bntr")]
    assert stages[0]["nhvp"] == 0 and stages[1]["nhvp"] > 0
    check_network_trained(result)
    check_weights_identical_on_every_rank(result)
