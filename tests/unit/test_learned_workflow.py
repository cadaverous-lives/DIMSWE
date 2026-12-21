"""Workflow support for learned components (plans/jax-nn-plan.md section 6), without running a model.

Spec handling (model_changes, networks, second-order methods, weight decay), the
learned-model cfg used for optimization and validation, history columns, the weight-decay
wrapper and the pretraining spec. Everything here is pure Python and runs on any install.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workflows.common import PROJECT_ROOT, WORKFLOWS_DIR, load_yaml
from workflows.learned import (
    active_learned_blocks,
    add_weight_decay,
    apply_model_changes,
    check_learned_optimizer,
    coefficient_sections,
    normalize_model_changes,
    normalize_network_specs,
    parameters_for_case,
    resolve_networks,
    weight_file_paths,
)
from workflows.optimize_params import (
    DEFAULT_OPTIMIZER,
    HESSP_METHODS,
    History,
    check_spec_against_truth,
    load_spec,
    true_values,
)

EXAMPLES = WORKFLOWS_DIR / "examples"


def tswe_nn_truth():
    """The truth cfg of the learned-Hamiltonian twin: tswe-nn.cfg with teacher weights."""
    parameters = load_yaml(PROJECT_ROOT / "tswe-nn.cfg")
    parameters["neural_hamiltonian"]["weights_file"] = "runs/teachers/tswe-energy.npz"
    parameters["neural_hamiltonian"]["treat_as_coeffs"] = False
    return parameters


def physics_truth():
    """The analytic truth cfg of the physics example (mtswe-h1-physics.cfg)."""
    return load_yaml(PROJECT_ROOT / "mtswe-h1-physics.cfg")


# ---------------------------------------------------------------------------------------------
# Learned blocks and model changes
# ---------------------------------------------------------------------------------------------

def test_active_blocks_follow_parameter_vector_order():
    """The Hamiltonian comes first, then the forcing terms in order."""
    parameters = {"model": {"hamiltonian": "mtswe-nn", "forcing_terms": ["hyperviscosity", "neuralthreewayphysics"]}}
    assert active_learned_blocks(parameters) == ["neural_hamiltonian", "neuralthreewayphysics"]
    assert coefficient_sections(parameters) == ["neural_hamiltonian", "hyperviscosity", "neuralthreewayphysics"]
    assert active_learned_blocks({"model": {"hamiltonian": "tswe", "forcing_terms": ["threewayphysics"]}}) == []


def test_model_changes_add_blocks_then_apply_overrides():
    """Blocks are added first, so overrides can set entries of a new block; the truth is not changed."""
    truth = physics_truth()
    changes = {"blocks": {"neuralthreewayphysics": {"mode": "residual", "L": 9.0}},
               "overrides": {"model.forcing_terms": ["neuralthreewayphysics"], "neuralthreewayphysics.L": 8.0}}
    parameters = apply_model_changes(truth, changes)
    assert parameters["model"]["forcing_terms"] == ["neuralthreewayphysics"]
    assert parameters["neuralthreewayphysics"] == {"mode": "residual", "L": 8.0}
    assert "neuralthreewayphysics" not in truth and truth["model"]["forcing_terms"][-1] == "threewayphysics"
    with pytest.raises(KeyError, match="unknown configuration path"):
        apply_model_changes(truth, {"overrides": {"neuralthreewayphysics.L": 8.0}})
    with pytest.raises(ValueError, match="unknown keys"):
        normalize_model_changes({"override": {}})


@pytest.mark.parametrize("networks, match", [
    ({"hyperviscosity": {}}, "not a learned component"),
    ({"neural_hamiltonian": {"train": True}}, "unknown keys"),
    ({"neural_hamiltonian": {"scale": 0.0}}, "must be positive"),
    ({"neural_hamiltonian": {"fixed": "yes"}}, "true or false"),
])
def test_network_spec_errors(networks, match):
    """Invalid networks sections are rejected when the spec is loaded."""
    with pytest.raises(ValueError, match=match):
        normalize_network_specs(networks)


def test_networks_default_to_trained_for_coeffs_and_fixed_for_initial_conditions():
    """coeffs trains every active network; ic targets keep them fixed and reject trained ones."""
    truth = tswe_nn_truth()
    assert resolve_networks({"target": "coeffs", "networks": {}}, truth) == {"neural_hamiltonian": {"free": True, "scale": 1.0}}
    assert resolve_networks({"target": "ic-params", "networks": {}}, truth)["neural_hamiltonian"]["free"] is False
    # coeffs+ic-field optimizes the parameters too, so it trains them like coeffs (section 8.3)
    assert resolve_networks({"target": "coeffs+ic-field", "networks": {}}, truth)["neural_hamiltonian"]["free"] is True
    assert resolve_networks({"target": "ic-field", "networks": {}}, truth)["neural_hamiltonian"]["free"] is False
    with pytest.raises(ValueError, match="only optimizes the initial condition"):
        resolve_networks({"target": "ic-params", "networks": normalize_network_specs({"neural_hamiltonian": {}})}, truth)
    with pytest.raises(ValueError, match="does not use"):
        resolve_networks({"target": "coeffs", "networks": normalize_network_specs({"neuralthreewayphysics": {}})}, truth)


def test_second_order_methods_are_allowed_with_network_weights():
    """Hessian-vector products cover network weights, so every method passes; weight decay needs weights."""
    truth = tswe_nn_truth()
    for method in HESSP_METHODS:
        check_learned_optimizer({**DEFAULT_OPTIMIZER, "method": method}, truth)
    check_learned_optimizer({**DEFAULT_OPTIMIZER, "method": "trust-constr", "weight_decay": 1e-3}, truth)
    with pytest.raises(ValueError, match="model has none"):
        check_learned_optimizer({**DEFAULT_OPTIMIZER, "weight_decay": 1e-3}, physics_truth())


# ---------------------------------------------------------------------------------------------
# Optimization specs
# ---------------------------------------------------------------------------------------------

def test_hamiltonian_example_spec_against_its_truth():
    """The twin example: residual_scale fixed, the energy network trained, no true value for weights."""
    spec = load_spec(EXAMPLES / "optimize_nn_hamiltonian.cfg")
    check_spec_against_truth(spec, tswe_nn_truth())
    assert spec["optimizer"]["weight_decay"] == 0.0


def test_physics_example_spec_against_its_truth():
    """The physics example adds the neuralthreewayphysics block to the analytic truth."""
    spec = load_spec(EXAMPLES / "optimize_nn_physics.cfg")
    check_spec_against_truth(spec, physics_truth())
    # without model_changes the block and its coefficients do not exist
    spec["model_changes"] = normalize_model_changes(None)
    with pytest.raises(KeyError, match="unknown configuration path"):
        check_spec_against_truth(spec, physics_truth())


def test_spec_with_learned_components_accepts_second_order_methods(tmp_path):
    """trust-constr (Hessian-vector products) with the learned Hamiltonian passes the truth check."""
    text = (EXAMPLES / "optimize_nn_hamiltonian.cfg").read_text(encoding="utf-8")
    assert "method: L-BFGS-B" in text
    path = tmp_path / "spec.cfg"
    path.write_text(text.replace("method: L-BFGS-B", "method: trust-constr"), encoding="utf-8")
    spec = load_spec(path)
    assert spec["optimizer"]["method"] == "trust-constr"
    check_spec_against_truth(spec, tswe_nn_truth())


@pytest.mark.parametrize("name, method", [("optimize_nn_hamiltonian_newton_cg.cfg", "Newton-CG"),
                                          ("optimize_nn_hamiltonian_trust_constr.cfg", "trust-constr")])
def test_second_order_twin_examples(name, method):
    """The second-order twin examples load, pass the truth check, and differ only in name and optimizer."""
    spec = load_spec(EXAMPLES / name)
    assert spec["optimizer"]["method"] == method
    check_spec_against_truth(spec, tswe_nn_truth())
    first_order, second_order = load_yaml(EXAMPLES / "optimize_nn_hamiltonian.cfg"), load_yaml(EXAMPLES / name)
    for key in set(first_order) | set(second_order):
        if key not in ("optimization_name", "optimizer"):
            assert first_order.get(key) == second_order.get(key), key


def test_networks_alone_need_something_free(tmp_path):
    """A learned spec may have no free coefficient, but then a network must be trained."""
    text = (EXAMPLES / "optimize_nn_hamiltonian.cfg").read_text(encoding="utf-8")
    path = tmp_path / "spec.cfg"
    path.write_text(text.replace("neural_hamiltonian: {scale: 1.0}", "neural_hamiltonian: {fixed: true}"),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="must be free"):
        check_spec_against_truth(load_spec(path), tswe_nn_truth())


@pytest.mark.parametrize("value", [-1.0, "big", True])
def test_weight_decay_must_be_nonnegative(tmp_path, value):
    """optimizer.weight_decay is validated with the optimizer section."""
    import yaml

    spec = yaml.safe_load((EXAMPLES / "optimize_nn_hamiltonian.cfg").read_text(encoding="utf-8"))
    spec["optimizer"]["weight_decay"] = value
    path = tmp_path / "spec.cfg"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="weight_decay"):
        load_spec(path)


def test_true_values_skip_parameters_the_truth_does_not_have():
    """Coefficients of a block added by model_changes have no true value."""
    job = {"truth_runs": [{"parameters": physics_truth()}]}
    values = true_values(job, ["neuralthreewayphysics.L", "threewayphysics.L"])
    assert values == {"threewayphysics.L": 10.0}


# ---------------------------------------------------------------------------------------------
# History, validation cfgs, weight decay
# ---------------------------------------------------------------------------------------------

def test_history_records_network_norms_instead_of_weights():
    """One column per coefficient, and per network its norm and its change from the start."""
    initial = np.array([1.0, 0.0])
    history = History(["a.b"], networks=[("neural_hamiltonian", 1, 3, initial)])
    history(0, np.array([2.0, 1.0, 0.0]), 1.0, 0.1)
    history(1, np.array([2.5, 3.0, 4.0]), 0.5, 0.01)
    assert list(history.rows[0]) == ["iteration", "loss", "grad_norm", "a.b", "neural_hamiltonian.weights_norm",
                                     "neural_hamiltonian.weights_change"]
    assert history.rows[1]["neural_hamiltonian.weights_norm"] == pytest.approx(5.0)
    assert history.rows[1]["neural_hamiltonian.weights_change"] == pytest.approx(np.hypot(2.0, 4.0))
    with pytest.raises(ValueError, match="expected 3"):
        history(2, np.array([1.0, 2.0]), 0.1, 0.1)


def test_validation_cfgs_use_the_trained_model_and_weights(tmp_path):
    """Validation applies the job's model_changes and points each network at the case's weights."""
    from workflows.validate import case_parameters

    files = weight_file_paths(tmp_path / "job", ["neural_hamiltonian"])["neural_hamiltonian"]
    result = {
        "target": "coeffs",
        "model_changes": normalize_model_changes({"overrides": {"neural_hamiltonian.weights_file": None}}),
        "networks": {"neural_hamiltonian": {"initial_weights_file": files["initial"],
                                            "optimal_weights_file": files["optimal"], "change_norm": 0.5}},
        "parameters": {"neural_hamiltonian.residual_scale": {"initial": 1e-3, "optimal": 2e-3, "free": True}},
    }
    optimal = case_parameters(result, "optimal", tswe_nn_truth())
    assert optimal["neural_hamiltonian"]["weights_file"] == files["optimal"]
    assert optimal["neural_hamiltonian"]["residual_scale"] == 2e-3
    assert optimal["neural_hamiltonian"]["treat_as_coeffs"] is False
    initial = case_parameters(result, "initial-guess", tswe_nn_truth())
    assert initial["neural_hamiltonian"]["weights_file"] == files["initial"]
    assert Path(files["optimal"]).name == "optimal__neural_hamiltonian.npz"
    # results without learned components keep the truth cfg
    assert parameters_for_case(physics_truth(), {"target": "coeffs"}, "optimal") == physics_truth()


def test_weight_decay_wraps_objective_gradient_and_hessp():
    """(lambda/2)||theta - theta0||^2 on the masked entries, with matching derivatives."""
    problem = SimpleNamespace(full_fun=lambda x: float(np.sum(x ** 2)), full_jac=lambda x: 2 * x,
                              full_hessp=lambda x, v: 2 * v)
    mask = np.array([False, True, True])
    theta0 = np.array([1.0, -1.0])
    add_weight_decay(problem, mask, theta0, 0.5)
    x = np.array([1.0, 2.0, 3.0])
    assert problem.full_fun(x) == pytest.approx(14.0 + 0.25 * (1.0 + 16.0))
    assert np.allclose(problem.full_jac(x), [2.0, 4.0 + 0.5, 6.0 + 2.0])
    assert np.allclose(problem.full_hessp(x, np.ones(3)), [2.0, 2.5, 2.5])
    # zero decay leaves the problem unchanged
    untouched = SimpleNamespace(full_fun=1, full_jac=2, full_hessp=None)
    add_weight_decay(untouched, mask, theta0, 0.0)
    assert (untouched.full_fun, untouched.full_jac) == (1, 2)


# ---------------------------------------------------------------------------------------------
# Pretraining specs, scripts and examples
# ---------------------------------------------------------------------------------------------

def test_pretraining_spec_and_block_checks(tmp_path):
    """The example loads; residual networks have nothing to pretrain."""
    from workflows.pretrain_nn import check_block, load_pretrain_spec

    spec = load_pretrain_spec(EXAMPLES / "pretrain_nn_hamiltonian.cfg")
    check_block(spec, apply_model_changes(tswe_nn_truth(), spec["model_changes"]))
    with pytest.raises(ValueError, match="mlp or icnn"):
        check_block(spec, tswe_nn_truth())
    physics = {**spec, "block": "neuralthreewayphysics"}
    parameters = apply_model_changes(physics_truth(), load_spec(EXAMPLES / "optimize_nn_physics.cfg")["model_changes"])
    with pytest.raises(ValueError, match="mode: rates"):
        check_block(physics, parameters)
    path = tmp_path / "bad.cfg"
    path.write_text("block: neural_hamiltonian\nepochs: 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown pretraining spec keys"):
        load_pretrain_spec(path)


@pytest.mark.parametrize("name", ["truth_nn_hamiltonian.cfg", "optimize_nn_hamiltonian.cfg", "optimize_nn_physics.cfg",
                                  "pretrain_nn_hamiltonian.cfg", "optimize_nn_hamiltonian_newton_cg.cfg",
                                  "optimize_nn_hamiltonian_trust_constr.cfg"])
def test_learned_examples_are_valid_yaml(name):
    """The learned-component examples parse."""
    assert load_yaml(EXAMPLES / name)


def test_root_learned_cfgs_select_learned_components():
    """tswe-nn.cfg and mtswe-cf-nnphysics.cfg activate their learned blocks."""
    assert active_learned_blocks(load_yaml(PROJECT_ROOT / "tswe-nn.cfg")) == ["neural_hamiltonian"]
    assert active_learned_blocks(load_yaml(PROJECT_ROOT / "mtswe-cf-nnphysics.cfg")) == ["neuralthreewayphysics"]


@pytest.mark.parametrize("name", ["pretrain_nn", "make_teacher_weights", "optimize_params", "run_pipeline"])
def test_wrappers_honour_dimswe_venv(name):
    """Every wrapper activates ${DIMSWE_VENV:-~/venv-firedrake}, so Firedrake main can be selected."""
    wrapper = (WORKFLOWS_DIR / f"{name}.sh").read_text(encoding="utf-8")
    assert 'source "${DIMSWE_VENV:-$HOME/venv-firedrake}/bin/activate"' in wrapper
