"""The twin problems and result checks shared by the optimizer-backend workflow tests.

Used by tests/integration/test_optimizer_backends_workflow.py (serial) and
tests/integration/test_optimizer_backends_mpi.py (2 ranks), so both run the same problems:

- the 3-step double-vortex twin (tests/tswe_small.cfg; truth ox = oy = 0.1, c0 = 0.07) for the
  coeffs, ic-params, ic-field and coeffs+ic-field targets;
- the elliptic twin (kappa = 2) for the steady target;
- the learned-Hamiltonian teacher twin for network weights (Firedrake main and JAX).

The truth runs themselves are made by tests/workflow_runs.py.
"""

import pytest

NUM_STEPS = 3
WINDOW = {"start_index": 0, "num_steps": NUM_STEPS}
TRAJECTORY = [{"type": "trajectory", "obs_every": 1}]
# ic-params start: off the truth ox = oy = 0.1, as in tests/integration/test_optimizer_end_to_end.py
IC_PARAMS = {"initial-conditions.ox": {"initial": 0.11, "scale": 0.1},
             "initial-conditions.oy": {"initial": 0.095, "scale": 0.1}}
# coeffs start: c0 = 0.05 against the truth 0.07, inside explicit bounds so every backend sees them
COEFFS = {"hyperviscosity.c0": {"initial": 0.05, "bounds": [0.01, 0.2]}, "hyperviscosity.s": {"fixed": True}}
# ic-field guess: the analytic initial condition at ox = 0.11, oy = 0.095
IC_FIELD = {"initial-conditions.ox": {"initial": 0.11}, "initial-conditions.oy": {"initial": 0.095}}
# the double vortex's depressions reach about h = 680 (truth and guess alike), so h >= 700 cuts
# them off: the guess is projected, and the constrained optimum has dofs on the bound
IC_BOUNDS = {"h": [700.0, None]}
# coeffs+ic-field: the coefficient and the initial state together
COMBINED = {"hyperviscosity.c0": {"initial": 0.05, "bounds": [0.01, 0.2]}, "hyperviscosity.s": {"fixed": True},
            **IC_FIELD}
STEADY_PARAMETERS = {"elliptic.coefficients.kappa": {"initial": 1.0, "bounds": [0.1, 10.0], "log": True}}
STEADY_LOSSES = [{"type": "steady", "fields": ["u"]}]
NN_STEPS = 4
NN_SPEC = {"model_changes": {"overrides": {"neural_hamiltonian.weights_file": None}},
           "networks": {"neural_hamiltonian": {}}}
NN_WEIGHTS_ONLY = {"neural_hamiltonian.residual_scale": {"fixed": True}}
# residual_scale free, from 1.5e-3 against the truth's 1e-3
NN_WITH_COEFFICIENT = {"neural_hamiltonian.residual_scale": {"initial": 1.5e-3, "bounds": [1.0e-4, 1.0e-2]}}


def _learned_components_problems():
    """The reasons learned components are unsupported here (empty if they are supported)."""
    from dimswe.ml.compat import learned_components_problems

    return learned_components_problems()


needs_learned_components = pytest.mark.skipif(bool(_learned_components_problems()),
                                              reason="learned components unsupported here (Firedrake main needed)")


def check_backend_result(result, backend, method, hessp):
    """The optimizer section records the backend, the method used, the HVP use and the ftol rule."""
    optimizer = result["optimizer"]
    assert (optimizer["backend"], optimizer["method"]) == (backend, method)
    assert optimizer["hessp_used"] is hessp and (optimizer["nhvp"] > 0) is hessp
    # TAO and PyROL have no function-value test
    assert (optimizer["ftol"] is None) is (backend in ("tao", "pyrol"))


def loss_ratio(result):
    """final_loss / initial_loss."""
    return result["final_loss"] / result["initial_loss"]


def check_ic_bounds(result):
    """The guess was projected, every bounded dof is feasible, and the bound is active."""
    report = result["ic_bounds"]
    assert report["projected_dofs"] > 0
    h = report["variables"]["h"]
    assert h["min"] >= 700.0 * (1.0 - 1.0e-12), h
    assert h["dofs_at_lower"] > 0, h
    assert "cellmin_min" in h and "cellmean_min" in h


def check_network_trained(result):
    """The loss decreased and the weights moved."""
    assert 0 < result["final_loss"] < result["initial_loss"]
    assert result["networks"]["neural_hamiltonian"]["change_norm"] > 0
