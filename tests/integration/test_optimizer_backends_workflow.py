"""Targets x optimizer backends through optimize_params (TODO-optimization-backends.md sections 8 and 10).

Each test runs workflows/optimize_params.main on a small twin problem, so the whole path is
covered: spec validation with optimizer.backend, method resolution, backend_options, the backend
run, and result.yaml. The problems:

- a 3-step double-vortex truth run (tests/tswe_small.cfg: ox = oy = 0.1, hyperviscosity c0 = 0.07)
  for the coeffs, ic-params and ic-field targets;
- an elliptic truth run with kappa = 2, for the steady target;
- a learned-Hamiltonian twin (teacher network weights) for network weights, alone and with the
  coefficient residual_scale (Firedrake main and JAX only).

Parity with SciPy is checked by the final loss and the optimum, never iteration by iteration:
the backends stop differently (2-norm against max-norm gtol, no ftol test in TAO and PyROL). TAO
comes with Firedrake; PyROL and optax tests are marked pyrol / optax and run in their CI jobs
(elsewhere they skip). These tests are serial; the parallel ones are Phase 6's.
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from tests.backend_twins import (COEFFS, COMBINED, IC_BOUNDS, IC_FIELD, IC_PARAMS, NN_SPEC, NN_STEPS,  # noqa: E402
                                 NN_WEIGHTS_ONLY, NN_WITH_COEFFICIENT, NUM_STEPS, STEADY_LOSSES, STEADY_PARAMETERS,
                                 TRAJECTORY, WINDOW, check_backend_result, check_ic_bounds, check_network_trained,
                                 loss_ratio, needs_learned_components)
from tests.workflow_runs import (make_elliptic_truth_run, make_learned_truth_run, make_tswe_truth_run,  # noqa: E402
                                 run_optimization)
from workflows.common import load_yaml  # noqa: E402

pytestmark = pytest.mark.integration

@pytest.fixture(scope="module")
def tswe_truth(tmp_path_factory):
    """The double-vortex truth run directory."""
    run_dir = tmp_path_factory.mktemp("tswe-truth") / "truth"
    make_tswe_truth_run(run_dir, NUM_STEPS)
    return run_dir


def optimize(monkeypatch, tmp_path, truth, target, parameters, optimizer, losses=TRAJECTORY, **spec):
    """Run one optimization on the truth run and return its single job's result.yaml."""
    spec = {"optimization_name": "opt", "truth": {"runs": [str(truth)]}, "target": target, "parameters": parameters,
            "window": WINDOW, "losses": losses, "optimizer": optimizer, **spec}
    results = run_optimization(monkeypatch, tmp_path, spec)
    assert len(results) == 1, list(results)
    result, = results.values()
    print(target, optimizer, "initial loss", result["initial_loss"], "final loss", result["final_loss"],
          "optimizer", {key: result["optimizer"].get(key) for key in ("backend", "method", "nit", "nfev", "njev", "nhvp",
                                                                       "message")})
    return result


def relative_errors(result):
    """{parameter: rel_error} of the free parameters with a known truth."""
    return {name: entry["rel_error"] for name, entry in result["parameters"].items() if entry["free"] and "true" in entry}


# --- ic-params: second-order parity (TAO nls / PyROL newton-krylov against SciPy Newton-CG) ----


def test_ic_params_tao_nls_matches_scipy_newton_cg(tswe_truth, tmp_path, monkeypatch):
    scipy = optimize(monkeypatch, tmp_path / "scipy", tswe_truth, "ic-params", IC_PARAMS,
                     {"method": "Newton-CG", "xtol": 1.0e-8, "maxiter": 15})
    tao = optimize(monkeypatch, tmp_path / "tao", tswe_truth, "ic-params", IC_PARAMS,
                   {"backend": "tao", "method": "nls", "gtol": 1.0e-8, "maxiter": 15})
    check_backend_result(tao, "tao", "nls", hessp=True)
    assert tao["optimizer"]["backend_result"]["tao_type"] == "nls"
    # both recover the truth (the twin's optimum) to the optimizer tolerance
    for result in (scipy, tao):
        assert max(relative_errors(result).values()) < 1.0e-4, relative_errors(result)
        assert loss_ratio(result) < 1.0e-8, loss_ratio(result)


@pytest.mark.pyrol
def test_ic_params_pyrol_newton_krylov(tswe_truth, tmp_path, monkeypatch):
    pytest.importorskip("pyrol")
    result = optimize(monkeypatch, tmp_path, tswe_truth, "ic-params", IC_PARAMS,
                      {"backend": "pyrol", "method": "newton-krylov", "gtol": 1.0e-8, "maxiter": 15})
    check_backend_result(result, "pyrol", "newton-krylov", hessp=True)
    assert max(relative_errors(result).values()) < 1.0e-4, relative_errors(result)


@pytest.mark.optax
def test_ic_params_optax_adam(tswe_truth, tmp_path, monkeypatch):
    pytest.importorskip("optax")
    result = optimize(monkeypatch, tmp_path, tswe_truth, "ic-params", IC_PARAMS,
                      {"backend": "optax", "method": "adam", "gtol": 1.0e-8, "ftol": 0.0, "maxiter": 60,
                       "optax": {"learning_rate": 3.0e-3}})
    check_backend_result(result, "optax", "adam", hessp=False)
    assert result["optimizer"]["backend_result"]["optax_method"] == "adam"
    # first order with a fixed learning rate: progress, not convergence, is what is checked
    assert loss_ratio(result) < 0.1, loss_ratio(result)


def test_ic_params_scipy_then_tao_stages(tswe_truth, tmp_path, monkeypatch):
    """Two stages on one problem (section 8.1): three L-BFGS-B iterations, then TAO nls polishes."""
    from workflows.common import read_csv

    result = optimize(monkeypatch, tmp_path, tswe_truth, "ic-params", IC_PARAMS,
                      {"gtol": 1.0e-8, "ftol": 0.0,
                       "stages": [{"method": "L-BFGS-B", "maxiter": 3},
                                  {"backend": "tao", "method": "nls", "maxiter": 15}]})
    optimizer, stages = result["optimizer"], result["stages"]
    assert (optimizer["backend"], optimizer["method"], optimizer["nstages"]) == ("scipy+tao", "L-BFGS-B+nls", 2)
    assert [(stage["backend"], stage["method"]) for stage in stages] == [("scipy", "L-BFGS-B"), ("tao", "nls")]
    # the first stage stops at its maxiter at the latest; L-BFGS-B may stop sooner (on CI it took 2
    # of its 3 iterations), and the second stage still has work: it uses HVPs and iterates
    assert 0 < stages[0]["nit"] <= 3, stages[0]["message"]
    assert stages[1]["nit"] > 0 and stages[1]["nhvp"] > 0 and stages[0]["nhvp"] == 0
    # the stages' own counts add up to the totals, apart from the initial gradient report, which
    # evaluates the start (one objective and one gradient) before the first stage
    before = {"nfev": 1, "njev": 1, "nhvp": 0}
    for counter in ("nfev", "njev", "nhvp"):
        assert sum(stage[counter] for stage in stages) == optimizer[counter] - before[counter], counter
    assert optimizer["nit"] == stages[0]["nit"] + stages[1]["nit"]
    # one relative gtol in each stage's norm: the max-norm for scipy, the 2-norm for TAO
    report = result["initial_gradient"]
    assert stages[0]["gtol_used"] == pytest.approx(1.0e-8 * report["grad_max"])
    assert stages[1]["gtol_used"] == pytest.approx(1.0e-8 * report["grad_norm"])
    assert stages[1]["fun"] <= stages[0]["fun"]
    assert max(relative_errors(result).values()) < 1.0e-4, relative_errors(result)
    # history: one iteration sequence, with the stage of each row
    rows = read_csv(tmp_path / "opt" / "opt" / "truth__trajectory-1" / "history.csv")
    assert [int(row["iteration"]) for row in rows] == list(range(len(rows)))
    assert [int(row["stage"]) for row in rows] == sorted(int(row["stage"]) for row in rows)
    assert {int(row["stage"]) for row in rows} == {0, 1}


# --- coeffs (bounded): TAO blmvm against SciPy L-BFGS-B; PyROL lbfgs; optax adam (projection) ---


def test_coeffs_tao_blmvm_matches_scipy_lbfgsb(tswe_truth, tmp_path, monkeypatch):
    scipy = optimize(monkeypatch, tmp_path / "scipy", tswe_truth, "coeffs", COEFFS,
                     {"gtol": 1.0e-8, "ftol": 1.0e-15, "maxiter": 40})
    # method: null resolves to TAO's bounded default for the bounded coeffs target
    tao = optimize(monkeypatch, tmp_path / "tao", tswe_truth, "coeffs", COEFFS,
                   {"backend": "tao", "gtol": 1.0e-8, "maxiter": 40})
    check_backend_result(tao, "tao", "blmvm", hessp=False)
    c0 = {name: result["parameters"]["hyperviscosity.c0"]["optimal"] for name, result in (("scipy", scipy),
                                                                                             ("tao", tao))}
    assert c0["tao"] == pytest.approx(c0["scipy"], rel=1.0e-4), c0
    assert loss_ratio(tao) < 1.0e-6, (loss_ratio(scipy), loss_ratio(tao))


@pytest.mark.pyrol
def test_coeffs_pyrol_lbfgs(tswe_truth, tmp_path, monkeypatch):
    pytest.importorskip("pyrol")
    result = optimize(monkeypatch, tmp_path, tswe_truth, "coeffs", COEFFS,
                      {"backend": "pyrol", "gtol": 1.0e-8, "maxiter": 40})
    check_backend_result(result, "pyrol", "lbfgs", hessp=False)
    assert loss_ratio(result) < 1.0e-6, loss_ratio(result)


@pytest.mark.optax
def test_coeffs_optax_adam_projected(tswe_truth, tmp_path, monkeypatch):
    pytest.importorskip("optax")
    # the lower bound 0.075 lies above the truth 0.07, so the constrained optimum is on the bound:
    # projected Adam must end there exactly (about 7 steps of 1e-2 in c0 / 0.08 reach it)
    bounded = {**COEFFS, "hyperviscosity.c0": {"initial": 0.08, "bounds": [0.075, 0.2]}}
    result = optimize(monkeypatch, tmp_path, tswe_truth, "coeffs", bounded,
                      {"backend": "optax", "gtol": 1.0e-8, "ftol": 0.0, "maxiter": 40,
                       "optax": {"learning_rate": 1.0e-2}})
    check_backend_result(result, "optax", "adam", hessp=False)
    assert result["parameters"]["hyperviscosity.c0"]["optimal"] == pytest.approx(0.075, rel=1.0e-12)
    assert result["final_loss"] < result["initial_loss"]


# --- ic-field: TAO lmvm and PyROL lbfgs against SciPy L-BFGS-B; optax adam -------------------


def test_ic_field_tao_lmvm_matches_scipy_lbfgsb(tswe_truth, tmp_path, monkeypatch):
    scipy = optimize(monkeypatch, tmp_path / "scipy", tswe_truth, "ic-field", IC_FIELD,
                     {"gtol": 1.0e-8, "ftol": 1.0e-15, "maxiter": 40})
    tao = optimize(monkeypatch, tmp_path / "tao", tswe_truth, "ic-field", IC_FIELD,
                   {"backend": "tao", "gtol": 1.0e-8, "maxiter": 40})
    check_backend_result(tao, "tao", "lmvm", hessp=False)
    assert (tmp_path / "tao" / "opt" / "opt" / "truth__trajectory-1" / "optimal_ic.h5").exists()
    assert loss_ratio(tao) < 1.0e-3, (loss_ratio(scipy), loss_ratio(tao))
    assert loss_ratio(scipy) < 1.0e-3, (loss_ratio(scipy), loss_ratio(tao))


@pytest.mark.pyrol
def test_ic_field_pyrol_lbfgs(tswe_truth, tmp_path, monkeypatch):
    pytest.importorskip("pyrol")
    result = optimize(monkeypatch, tmp_path, tswe_truth, "ic-field", IC_FIELD,
                      {"backend": "pyrol", "gtol": 1.0e-8, "maxiter": 40})
    check_backend_result(result, "pyrol", "lbfgs", hessp=False)
    assert loss_ratio(result) < 1.0e-3, loss_ratio(result)


@pytest.mark.optax
def test_ic_field_optax_adam(tswe_truth, tmp_path, monkeypatch):
    pytest.importorskip("optax")
    result = optimize(monkeypatch, tmp_path, tswe_truth, "ic-field", IC_FIELD,
                      {"backend": "optax", "gtol": 1.0e-8, "ftol": 0.0, "maxiter": 40,
                       "optax": {"learning_rate": 1.0e-3}})
    check_backend_result(result, "optax", "adam", hessp=False)
    assert loss_ratio(result) < 1.0, loss_ratio(result)


# --- ic-field with ic_bounds (section 8.2): the bound is active at the optimum -----------------

def test_bounded_ic_field_tao_blmvm_and_scipy_lbfgsb(tswe_truth, tmp_path, monkeypatch):
    scipy = optimize(monkeypatch, tmp_path / "scipy", tswe_truth, "ic-field", IC_FIELD,
                     {"gtol": 1.0e-8, "ftol": 1.0e-15, "maxiter": 40}, ic_bounds=IC_BOUNDS)
    # method: null resolves to TAO's bounded default
    tao = optimize(monkeypatch, tmp_path / "tao", tswe_truth, "ic-field", IC_FIELD,
                   {"backend": "tao", "gtol": 1.0e-8, "maxiter": 40}, ic_bounds=IC_BOUNDS)
    check_backend_result(tao, "tao", "blmvm", hessp=False)
    for result in (scipy, tao):
        check_ic_bounds(result)
        assert loss_ratio(result) < 1.0, loss_ratio(result)
    # the same constrained problem; the stopping rules differ (max-norm against 2-norm gtol, no
    # ftol in TAO), so the final losses are compared to within a factor of 10
    assert 0.1 < tao["final_loss"] / scipy["final_loss"] < 10.0, (scipy["final_loss"], tao["final_loss"])


@pytest.mark.pyrol
def test_bounded_ic_field_pyrol_lbfgs(tswe_truth, tmp_path, monkeypatch):
    pytest.importorskip("pyrol")
    result = optimize(monkeypatch, tmp_path, tswe_truth, "ic-field", IC_FIELD,
                      {"backend": "pyrol", "gtol": 1.0e-8, "maxiter": 40}, ic_bounds=IC_BOUNDS)
    check_backend_result(result, "pyrol", "lbfgs", hessp=False)
    check_ic_bounds(result)
    assert loss_ratio(result) < 1.0, loss_ratio(result)


# --- coeffs+ic-field (section 8.3): the coefficient and the initial state together -------------

def test_combined_target_tao_blmvm_and_scipy_lbfgsb_then_validate(tswe_truth, tmp_path, monkeypatch):
    from tests.workflow_runs import run_workflow_main
    from workflows import validate

    scipy = optimize(monkeypatch, tmp_path / "scipy", tswe_truth, "coeffs+ic-field", COMBINED,
                     {"gtol": 1.0e-8, "ftol": 1.0e-15, "maxiter": 40})
    tao = optimize(monkeypatch, tmp_path / "tao", tswe_truth, "coeffs+ic-field", COMBINED,
                   {"backend": "tao", "gtol": 1.0e-8, "maxiter": 40})
    check_backend_result(tao, "tao", "blmvm", hessp=False)
    for result in (scipy, tao):
        assert loss_ratio(result) < 1.0, loss_ratio(result)
        # the coefficient moved, and both parts of the vector have a gradient at the start
        c0 = result["parameters"]["hyperviscosity.c0"]
        assert c0["optimal"] != c0["initial"] and set(result["parameters"]) >= {"hyperviscosity.c0"}
        norms = result["initial_gradient"]["segment_gradient_norms"]
        assert set(norms) == {"coeffs", "ic:0"} and norms["coeffs"] > 0 and norms["ic:0"] > 0
        assert result["initial_guess_parameters"] == {"initial-conditions.ox": 0.11, "initial-conditions.oy": 0.095}
    job_dir = tmp_path / "tao" / "opt" / "opt" / "truth__trajectory-1"
    for name in ("optimal_ic.h5", "initial_guess_ic.h5", "optimal.cfg", "history.csv"):
        assert (job_dir / name).exists(), name
    # validate.py reruns the optimal model (coefficient and initial state) and the initial guess;
    # the optimum is closer to the truth over the training window
    run_workflow_main(monkeypatch, validate, job_dir)
    errors = {case: load_yaml(job_dir / "validation" / case / "errors-summary.yaml")["errors"]
              for case in ("optimal", "initial-guess")}
    assert errors["optimal"]["h__rel_l2"]["final"] < errors["initial-guess"]["h__rel_l2"]["final"], errors


@pytest.mark.pyrol
def test_combined_target_pyrol_lbfgs(tswe_truth, tmp_path, monkeypatch):
    pytest.importorskip("pyrol")
    result = optimize(monkeypatch, tmp_path, tswe_truth, "coeffs+ic-field", COMBINED,
                      {"backend": "pyrol", "gtol": 1.0e-8, "maxiter": 40})
    check_backend_result(result, "pyrol", "lbfgs", hessp=False)
    assert loss_ratio(result) < 1.0, loss_ratio(result)


# --- inner_product: auto (Phase 5, section 3.7): the L2 inner product of field variables --------


@pytest.mark.slow
def test_ic_field_iterations_with_the_l2_inner_product_do_not_grow_with_the_mesh(tmp_path, monkeypatch):
    """The mesh-independence check of Phase 5: TAO lmvm on the ic-field twin at 4 x 4 and 8 x 8 cells.

    With inner_product: auto the optimizer works in the L2 geometry of the fields, so refining the
    mesh should not raise its iteration count much; the Euclidean (l2) counts are recorded in the
    assertion message for comparison.
    """
    iterations = {}
    for cells in (4, 8):
        truth = tmp_path / f"truth-{cells}" / "truth"
        make_tswe_truth_run(truth, NUM_STEPS, mesh_cells=cells)
        for inner_product in ("l2", "auto"):
            result = optimize(monkeypatch, tmp_path / f"{inner_product}-{cells}", truth, "ic-field", IC_FIELD,
                              {"backend": "tao", "method": "lmvm", "gtol": 1.0e-6, "maxiter": 200,
                               "inner_product": inner_product})
            assert result["optimizer"]["inner_product"] == inner_product
            assert result["optimizer"]["success"], result["optimizer"]["message"]
            iterations[inner_product, cells] = result["optimizer"]["nit"]
    assert iterations["auto", 8] <= 1.5 * iterations["auto", 4] + 2, iterations


@pytest.mark.slow
# orders 1 and 2 only: each run takes 2-5 minutes, and order 3 (about 4-5 minutes per model) adds
# no new code path; the factors at orders 1-3 are checked cheaply in
# tests/unit/test_l2_inner_product_models.py
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("bracket", ["lp", "cf"])
def test_metriplectic_ic_field_with_the_mass_diagonal_inner_product(bracket, order, tmp_path, monkeypatch):
    """ic-field on the metriplectic LP and CF models at orders 1 and 2 with inner_product: diagonal.

    The CF velocity is in H(div) (RTCF), which auto rejects; diagonal scales every state variable
    by its mass diagonal (for LP the same factors as auto, tests/unit/test_l2_inner_product_models.py).
    TAO lmvm on a 3-step twin on a 4 x 4 mesh: the whole workflow path runs and the misfit drops.
    """
    truth = tmp_path / "truth"
    make_tswe_truth_run(truth, NUM_STEPS, base=f"tests/mtswe-{bracket}.cfg", mesh_cells=4, order=order)
    result = optimize(monkeypatch, tmp_path / "opt", truth, "ic-field", IC_FIELD,
                      {"backend": "tao", "method": "lmvm", "gtol": 1.0e-8, "maxiter": 40,
                       "inner_product": "diagonal"})
    assert result["optimizer"]["inner_product"] == "diagonal"
    check_backend_result(result, "tao", "lmvm", hessp=False)
    assert loss_ratio(result) < 1.0e-2, loss_ratio(result)


def test_steady_dg0_field_with_the_l2_inner_product(elliptic_truth, tmp_path, monkeypatch):
    """A DG0 kappa field with inner_product: auto (cell volumes) and TAO blmvm: the misfit decreases."""
    parameters = {"elliptic.coefficients.kappa": {"initial": 1.0, "bounds": [0.1, 10.0], "log": True, "field": "DG0"}}
    result = optimize(monkeypatch, tmp_path, elliptic_truth, "coeffs", parameters,
                      {"backend": "tao", "gtol": 1.0e-6, "maxiter": 30, "inner_product": "auto"}, losses=STEADY_LOSSES)
    check_backend_result(result, "tao", "blmvm", hessp=False)
    assert loss_ratio(result) < 0.1, loss_ratio(result)


# --- steady: TAO bntr against SciPy trust-constr; PyROL trust-region ---------------------------


@pytest.fixture(scope="module")
def elliptic_truth(tmp_path_factory):
    """An elliptic truth run with kappa = 2."""
    run_dir = tmp_path_factory.mktemp("elliptic-truth") / "truth"
    make_elliptic_truth_run(run_dir, 2.0)
    return run_dir


def test_steady_tao_bntr_matches_scipy_trust_constr(elliptic_truth, tmp_path, monkeypatch):
    scipy = optimize(monkeypatch, tmp_path / "scipy", elliptic_truth, "coeffs", STEADY_PARAMETERS,
                     {"method": "trust-constr", "gtol": 1.0e-10, "maxiter": 100}, losses=STEADY_LOSSES)
    tao = optimize(monkeypatch, tmp_path / "tao", elliptic_truth, "coeffs", STEADY_PARAMETERS,
                   {"backend": "tao", "method": "bntr", "gtol": 1.0e-10, "maxiter": 100}, losses=STEADY_LOSSES)
    check_backend_result(tao, "tao", "bntr", hessp=True)
    for result in (scipy, tao):
        assert result["steady_state"]
        assert result["parameters"]["kappa"]["rel_error"] < 1.0e-3, (scipy["parameters"], tao["parameters"])


@pytest.mark.pyrol
def test_steady_pyrol_trust_region(elliptic_truth, tmp_path, monkeypatch):
    pytest.importorskip("pyrol")
    result = optimize(monkeypatch, tmp_path, elliptic_truth, "coeffs", STEADY_PARAMETERS,
                      {"backend": "pyrol", "method": "trust-region", "gtol": 1.0e-10, "maxiter": 100},
                      losses=STEADY_LOSSES)
    check_backend_result(result, "pyrol", "trust-region", hessp=True)
    assert result["parameters"]["kappa"]["rel_error"] < 1.0e-3


# --- network weights (learned-Hamiltonian twin; Firedrake main and JAX) ------------------------


@pytest.fixture(scope="module")
def learned_truth(tmp_path_factory):
    """The learned-Hamiltonian truth run directory (teacher weights)."""
    run_dir, _ = make_learned_truth_run(tmp_path_factory.mktemp("learned-truth"), NN_STEPS)
    return run_dir


def optimize_nn(monkeypatch, tmp_path, truth, parameters, optimizer):
    """Train the network (and the free coefficients) of the twin; returns result.yaml."""
    return optimize(monkeypatch, tmp_path, truth, "coeffs", parameters, optimizer,
                    window={"start_index": 0, "num_steps": NN_STEPS}, **NN_SPEC)


@pytest.mark.jax
@needs_learned_components
@pytest.mark.parametrize("method, hessp", [("lmvm", False), ("bntr", True)])
def test_nn_weights_tao(learned_truth, tmp_path, monkeypatch, method, hessp):
    optimizer = {"backend": "tao", "method": method, "gtol": 1.0e-10, "maxiter": 5}
    # lmvm is unbounded, and the coeffs target is bounded by the (fixed) coefficients' bounds
    if method == "lmvm":
        optimizer["use_bounds"] = False
    result = optimize_nn(monkeypatch, tmp_path, learned_truth, NN_WEIGHTS_ONLY, optimizer)
    check_backend_result(result, "tao", method, hessp=hessp)
    check_network_trained(result)


@pytest.mark.jax
@pytest.mark.pyrol
@needs_learned_components
def test_nn_weights_pyrol_trust_region(learned_truth, tmp_path, monkeypatch):
    pytest.importorskip("pyrol")
    result = optimize_nn(monkeypatch, tmp_path, learned_truth, NN_WEIGHTS_ONLY,
                         {"backend": "pyrol", "method": "trust-region", "gtol": 1.0e-10, "maxiter": 5})
    check_backend_result(result, "pyrol", "trust-region", hessp=True)
    check_network_trained(result)


@pytest.mark.jax
@pytest.mark.optax
@needs_learned_components
@pytest.mark.parametrize("method, module", [("adam", None), ("soap", "soap_jax"), ("shampoo", "flax")])
def test_nn_weights_optax(learned_truth, tmp_path, monkeypatch, method, module):
    pytest.importorskip("optax")
    if module is not None:
        pytest.importorskip(module)
    result = optimize_nn(monkeypatch, tmp_path, learned_truth, NN_WEIGHTS_ONLY,
                         {"backend": "optax", "method": method, "gtol": 1.0e-10, "ftol": 0.0, "maxiter": 10,
                          "optax": {"learning_rate": 1.0e-3}})
    check_backend_result(result, "optax", method, hessp=False)
    check_network_trained(result)


@pytest.mark.jax
@needs_learned_components
def test_nn_weights_and_coefficient_tao_blmvm(learned_truth, tmp_path, monkeypatch):
    result = optimize_nn(monkeypatch, tmp_path, learned_truth, NN_WITH_COEFFICIENT,
                         {"backend": "tao", "gtol": 1.0e-10, "maxiter": 5})
    check_backend_result(result, "tao", "blmvm", hessp=False)
    check_network_trained(result)
    assert result["parameters"]["neural_hamiltonian.residual_scale"]["optimal"] != 1.5e-3


@pytest.mark.jax
@pytest.mark.pyrol
@needs_learned_components
def test_nn_weights_and_coefficient_pyrol_lbfgs(learned_truth, tmp_path, monkeypatch):
    pytest.importorskip("pyrol")
    result = optimize_nn(monkeypatch, tmp_path, learned_truth, NN_WITH_COEFFICIENT,
                         {"backend": "pyrol", "gtol": 1.0e-10, "maxiter": 5})
    check_backend_result(result, "pyrol", "lbfgs", hessp=False)
    check_network_trained(result)


@pytest.mark.jax
@pytest.mark.optax
@needs_learned_components
def test_nn_weights_and_coefficient_optax_partitioned_adam(learned_truth, tmp_path, monkeypatch):
    pytest.importorskip("optax")
    # the coefficient gets a 10x larger learning rate than the weights (both in scaled variables)
    result = optimize_nn(monkeypatch, tmp_path, learned_truth, NN_WITH_COEFFICIENT,
                         {"backend": "optax", "gtol": 1.0e-10, "ftol": 0.0, "maxiter": 10,
                          "optax": {"learning_rate": 1.0e-3,
                                    "partition": {"coeffs": {"kwargs": {"learning_rate": 1.0e-2}}}}})
    check_backend_result(result, "optax", "adam", hessp=False)
    assert result["optimizer"]["optax"]["partition"] == {"coeffs": {"kwargs": {"learning_rate": 1.0e-2}}}
    check_network_trained(result)


@pytest.mark.jax
@pytest.mark.optax
@needs_learned_components
def test_nn_weights_adam_then_bntr_stages(learned_truth, tmp_path, monkeypatch):
    """The chained example's optimizers (section 8.1): weights are written after every stage."""
    pytest.importorskip("optax")
    result = optimize_nn(monkeypatch, tmp_path, learned_truth, NN_WEIGHTS_ONLY,
                         {"gtol": 1.0e-10, "stages": [
                             {"backend": "optax", "method": "adam", "maxiter": 5, "ftol": 0.0,
                              "optax": {"learning_rate": 1.0e-3}},
                             {"backend": "tao", "method": "bntr", "maxiter": 3}]})
    stages = result["stages"]
    assert [(stage["backend"], stage["method"]) for stage in stages] == [("optax", "adam"), ("tao", "bntr")]
    assert stages[0]["nhvp"] == 0 and stages[1]["nhvp"] > 0 and result["optimizer"]["hessp_used"]
    check_network_trained(result)
    for k, stage in enumerate(stages):
        path = stage["weights_files"]["neural_hamiltonian"]
        assert path.endswith(f"stage{k}__neural_hamiltonian.npz")
        assert np.load(path)["theta"].size == result["networks"]["neural_hamiltonian"]["n_params"]
    # the last stage's weights are the optimal ones
    final = np.load(stages[-1]["weights_files"]["neural_hamiltonian"])["theta"]
    np.testing.assert_array_equal(final, np.load(result["networks"]["neural_hamiltonian"]["optimal_weights_file"])["theta"])


@pytest.mark.jax
@needs_learned_components
def test_nn_weights_coefficient_and_initial_state_tao_blmvm(learned_truth, tmp_path, monkeypatch):
    """The teacher twin with a perturbed initial state (section 8.3): weights, coefficient and state."""
    parameters = {**NN_WITH_COEFFICIENT, "initial-conditions.ox": {"initial": 0.11}}
    result = optimize(monkeypatch, tmp_path, learned_truth, "coeffs+ic-field", parameters,
                      {"backend": "tao", "gtol": 1.0e-10, "maxiter": 5},
                      window={"start_index": 0, "num_steps": NN_STEPS}, **NN_SPEC)
    check_backend_result(result, "tao", "blmvm", hessp=False)
    check_network_trained(result)
    assert result["parameters"]["neural_hamiltonian.residual_scale"]["optimal"] != 1.5e-3
    norms = result["initial_gradient"]["segment_gradient_norms"]
    assert set(norms) == {"coeffs", "weights:neural_hamiltonian.weights", "ic:0"}
    # at the analytic start the network's last layer is zero, so its output, and with it the
    # gradient in residual_scale (which multiplies it), is exactly zero; it moves once the weights do
    assert norms["coeffs"] == 0.0 and norms["weights:neural_hamiltonian.weights"] > 0 and norms["ic:0"] > 0
    assert (tmp_path / "opt" / "opt" / "truth__trajectory-1" / "optimal_ic.h5").exists()
