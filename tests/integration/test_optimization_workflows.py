import math
import re

import pytest
import yaml

from workflows.common import (
    PROJECT_ROOT,
    WORKFLOWS_DIR,
    build_observation_schedule,
    check_paths_exist,
    classify_parameter,
    expand_parameter_specs,
    expand_value_spec,
    loss_label,
    summarize_series,
    validate_target_and_losses,
)
from workflows.generate_cfgs import classify_swept_parameters, validate_sweep_paths
from workflows.optimize_params import normalize_parameter_specs

WORKFLOWS = WORKFLOWS_DIR


def test_expand_value_spec_linspace_and_geomspace():
    assert expand_value_spec({"linspace": [0.0008, 0.0012, 3]}) == [0.0008, 0.001, 0.0012]
    assert expand_value_spec({"geomspace": [1.0, 100.0, 3]}) == [1.0, 10.0, 100.0]
    assert expand_value_spec([1, 2]) == [1, 2]
    assert expand_value_spec(5) == [5]


def test_expand_value_spec_random_is_seeded_and_in_range():
    spec = {"random": {"low": 0.08, "high": 0.12, "n": 4, "seed": 7}}
    first = expand_value_spec(spec)
    assert first == expand_value_spec(spec)
    assert len(first) == 4
    assert all(0.08 <= value <= 0.12 for value in first)


@pytest.mark.parametrize(
    "spec",
    [
        {"linspace": [0.0, 1.0]},
        {"geomspace": [0.0, 1.0, 3]},
        {"random": {"low": 0.0, "high": 1.0, "n": 2}},
        {"linspace": [0, 1, 2], "values": [1]},
    ],
)
def test_expand_value_spec_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        expand_value_spec(spec)


def test_expand_parameter_specs_expands_every_entry():
    expanded = expand_parameter_specs({"a.b": {"linspace": [0, 1, 2]}, "a.c": [3]})
    assert expanded == {"a.b": [0.0, 1.0], "a.c": [3]}


def test_classify_parameter_tags_ic_and_coefficients():
    parameters = {
        "initial-conditions": {"ox": 0.1},
        "hyperviscosity": {"c0": 0.07, "treat_as_coeffs": False},
        "mesh": {"nx": 10},
    }
    assert classify_parameter("initial-conditions.ox", parameters) == "ic"
    assert classify_parameter("hyperviscosity.c0", parameters) == "coeff"
    assert classify_parameter("hyperviscosity.treat_as_coeffs", parameters) == "other"
    assert classify_parameter("mesh.nx", parameters) == "other"


def test_strict_paths_reject_typos():
    template = {"hyperviscosity": {"c0": 0.07, "treat_as_coeffs": False}}
    with pytest.raises(KeyError):
        check_paths_exist(template, ["hyperviscosity.cO"], "test")
    sweep = {"sweep_name": "s", "parameters": {"hyperviscosity.cO": [1.0]}}
    with pytest.raises(KeyError):
        validate_sweep_paths(sweep, template)
    validate_sweep_paths({**sweep, "strict_paths": False}, template)


def test_classify_swept_parameters_includes_tied_sets():
    template = {"initial-conditions": {"ox": 0.1, "oy": 0.1}, "hyperviscosity": {"c0": 1.0, "treat_as_coeffs": False}}
    sweep = {
        "parameters": {"hyperviscosity.c0": [1.0]},
        "tied_parameter_sets": [{"initial-conditions.ox": 0.1, "initial-conditions.oy": 0.1}],
    }
    assert classify_swept_parameters(sweep, template) == {
        "hyperviscosity.c0": "coeff",
        "initial-conditions.ox": "ic",
        "initial-conditions.oy": "ic",
    }


def test_final_schedule_compares_once_at_window_end():
    schedule = build_observation_schedule({"type": "final"}, 0, 20, 2, 31)
    assert schedule["block_start_indices"] == [0]
    assert schedule["block_steps"] == 20
    assert schedule["obs_steps"] == [20]
    assert schedule["block_obs_indices"] == [[10]]


def test_windowed_schedule_restarts_every_window():
    schedule = build_observation_schedule({"type": "windowed", "window_steps": 4}, 0, 20, 2, 31)
    assert schedule["block_start_indices"] == [0, 2, 4, 6, 8]
    assert schedule["block_steps"] == 4
    assert schedule["obs_steps"] == [4]
    assert schedule["block_obs_indices"] == [[2], [4], [6], [8], [10]]


def test_trajectory_schedule_compares_every_obs_every_steps():
    schedule = build_observation_schedule({"type": "trajectory", "obs_every": 4}, 3, 16, 2, 31)
    assert schedule["block_start_indices"] == [3]
    assert schedule["obs_steps"] == [4, 8, 12, 16]
    assert schedule["block_obs_indices"] == [[5, 7, 9, 11]]


@pytest.mark.parametrize(
    "loss, start, num_steps",
    [
        ({"type": "final"}, 0, 21),
        ({"type": "final"}, 0, 80),
        ({"type": "windowed", "window_steps": 3}, 0, 12),
        ({"type": "windowed", "window_steps": 8}, 0, 12),
        ({"type": "trajectory", "obs_every": 3}, 0, 12),
        ({"type": "unknown"}, 0, 4),
    ],
)
def test_schedule_rejects_inconsistent_windows(loss, start, num_steps):
    with pytest.raises(ValueError):
        build_observation_schedule(loss, start, num_steps, 2, 31)


def test_windowed_loss_is_rejected_for_initial_condition_targets():
    with pytest.raises(ValueError):
        validate_target_and_losses("ic-field", [{"type": "windowed", "window_steps": 2}], "per-run")
    with pytest.raises(ValueError):
        validate_target_and_losses("ic-params", [{"type": "windowed", "window_steps": 2}], "per-run")
    validate_target_and_losses("coeffs", [{"type": "windowed", "window_steps": 2}], "per-run")


def test_joint_mode_is_only_for_coefficients():
    with pytest.raises(ValueError):
        validate_target_and_losses("ic-params", [{"type": "final"}], "joint")
    validate_target_and_losses("coeffs", [{"type": "final"}], "joint")


def test_duplicate_loss_labels_are_rejected():
    with pytest.raises(ValueError):
        validate_target_and_losses("coeffs", [{"type": "final"}, {"type": "final"}], "per-run")
    assert loss_label({"type": "windowed", "window_steps": 4}) == "windowed-4"
    assert loss_label({"type": "trajectory", "obs_every": 2}) == "trajectory-2"


def test_normalize_parameter_specs_handles_fixed_shorthand_and_bounds():
    normalized = normalize_parameter_specs(
        "coeffs",
        {"a.b": {"fixed": 3.2}, "a.c": 0.5, "a.d": {"initial": 1.0, "bounds": [None, 2.0]}},
    )
    assert normalized["a.b"] == {"initial": 3.2, "bounds": None, "scale": None, "fixed": True}
    assert normalized["a.c"]["initial"] == 0.5 and normalized["a.c"]["fixed"] is False
    assert normalized["a.d"]["bounds"] == [float("-inf"), 2.0]
    # ic-params takes per-parameter bounds too (TODO-thermal-sw-initial-conditions.md §4a); it used to reject them
    accepted = normalize_parameter_specs("ic-params", {"initial-conditions.subsaturation": {"initial": 0.01, "bounds": [0, 0.05]}})
    assert accepted["initial-conditions.subsaturation"]["bounds"] == [0.0, 0.05]
    with pytest.raises(ValueError):
        normalize_parameter_specs("coeffs", {"a.b": {"initial": 1.0, "scale": 0.0}})


def test_summarize_series_splits_training_and_forecast():
    summary = summarize_series([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, float("nan"), 0.5], 1.0)
    assert summary["final"] == 0.5
    assert summary["max"] == 2.0
    assert summary["train_max"] == 2.0
    assert summary["forecast_max"] == 0.5


@pytest.mark.parametrize(
    "name",
    ["truth_coeff_sweep.cfg", "truth_ic_sweep.cfg", "optimize_coeff.cfg", "optimize_ic_params.cfg", "optimize_ic_field.cfg",
     "optimize_coeff_trust_constr.cfg", "optimize_ic_params_newton_cg.cfg", "advection_truth_sweep.cfg",
     "optimize_advection_ic.cfg", "advection_sweep.cfg", "truth_subsaturation_sweep.cfg",
     "optimize_ic_params_subsaturation.cfg"],
)
def test_example_optimization_cfgs_are_valid_yaml(name):
    data = yaml.safe_load((WORKFLOWS / "examples" / name).read_text(encoding="utf-8"))
    assert data


@pytest.mark.parametrize(
    "name",
    ["optimize_coeff.cfg", "optimize_ic_params.cfg", "optimize_ic_field.cfg",
     "optimize_coeff_trust_constr.cfg", "optimize_ic_params_newton_cg.cfg", "optimize_advection_ic.cfg",
     "optimize_ic_params_subsaturation.cfg"],
)
def test_example_optimization_specs_pass_validation(name):
    from workflows.optimize_params import load_spec

    spec = load_spec(WORKFLOWS / "examples" / name)
    assert spec["target"] in ("coeffs", "ic-params", "ic-field")


@pytest.mark.parametrize("name", ["optimize_params", "validate"])
def test_optimization_wrappers_use_explicit_mpi_ranks(name):
    wrapper = (WORKFLOWS / f"{name}.sh").read_text(encoding="utf-8")
    assert 'MPI_RANKS="$1"' in wrapper
    assert f'mpiexec -n "$MPI_RANKS" python -m workflows.{name} "$@"' in wrapper


def test_ic_field_target_is_guarded_to_serial():
    # serial backends (scipy, optax) only; tao and pyrol run the distributed ic-field vector in parallel
    source = (WORKFLOWS / "optimize_params.py").read_text(encoding="utf-8")
    # every stage of a multi-stage job is checked (section 8.1 of TODO-optimization-backends.md)
    assert ('serial = [stage.get("backend", "scipy") for stage in optimizer_stages(spec["optimizer"])\n'
            '              if not method_table(stage)["distributed"]]') in source
    # the targets with an initial-state field (section 8.3 adds coeffs+ic-field)
    assert 'spec["target"] in IC_BOUNDS_TARGETS and serial and MPI.COMM_WORLD.Get_size() > 1' in source
    from workflows.optimize_params import IC_BOUNDS_TARGETS

    assert IC_BOUNDS_TARGETS == ("ic-field", "coeffs+ic-field")
    from workflows.optimize_params import METHOD_TABLES

    assert [name for name, table in METHOD_TABLES.items() if table["distributed"]] == ["tao", "pyrol"]


def test_ic_params_gradient_uses_ufl_derivative_not_finite_differences():
    source = (PROJECT_ROOT / "dimswe" / "optimize_common.py").read_text(encoding="utf-8")
    assert "ufl.derivative(expr, func, direction)" in source
    assert "ic_map.backward(self.jac(" in source


def test_run_batch_writes_manifest_runs_where_the_manifest_says(tmp_path):
    """run_batch.py must write truth runs to the manifest's run_directory, where optimize_params reads them."""
    import argparse

    pytest.importorskip("mpi4py")
    from workflows import run_batch

    cfg = tmp_path / "a.cfg"
    cfg.write_text(yaml.safe_dump({"output": {}}), encoding="utf-8")
    run_directory = tmp_path / "truth" / "a"
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {"runs_root": str(tmp_path / "truth"),
             "runs": [{"run_name": "a", "cfg_path": str(cfg), "run_directory": str(run_directory)}]}
        ),
        encoding="utf-8",
    )
    specs = run_batch.build_run_specifications(argparse.Namespace(manifest=str(manifest), cfgs=[], runs_root=None))
    assert specs[0]["run_directory"] == run_directory
    run_info, _ = run_batch.prepare_run(cfg, "a", specs[0]["run_directory"], {}, "test")
    assert run_info["parameters"]["output"]["outfile_name"] == str(run_directory / "sim")

    moved = run_batch.build_run_specifications(
        argparse.Namespace(manifest=str(manifest), cfgs=[], runs_root=str(tmp_path / "elsewhere"))
    )
    assert moved[0]["run_directory"] == tmp_path / "elsewhere" / "a"


def test_relative_gtol_scales_with_initial_gradient():
    from workflows.optimize_params import optimizer_gtol

    report = {"grad_max": 3.0e-7}
    assert optimizer_gtol({"gtol": 1.0e-6, "tolerance": "relative"}, report) == pytest.approx(3.0e-13)
    assert optimizer_gtol({"gtol": 1.0e-6, "tolerance": "absolute"}, report) == 1.0e-6
    assert optimizer_gtol({"gtol": 1.0e-6}, report) == pytest.approx(3.0e-13)
    with pytest.raises(ValueError):
        optimizer_gtol({"gtol": 1.0e-6, "tolerance": "other"}, report)


def test_relative_gtol_does_not_stop_on_a_small_but_real_gradient():
    """With an absolute gtol, L-BFGS-B stops at iteration 0 when the starting gradient is small."""
    np = pytest.importorskip("numpy")
    scipy_optimize = pytest.importorskip("scipy.optimize")
    from workflows.optimize_params import optimizer_gtol

    # loss ~1.48 that varies weakly with the parameter: initial gradient ~1e-7, optimum far away
    target, weight = 5.0, 1.0e-8
    fun = lambda z: 1.48 + weight * float(np.sum((z - target) ** 2))
    jac = lambda z: 2.0 * weight * (z - target)
    z0 = np.zeros(1)
    report = {"grad_max": float(np.max(np.abs(jac(z0))))}

    absolute = scipy_optimize.minimize(fun, z0, jac=jac, method="L-BFGS-B",
        options={"gtol": optimizer_gtol({"gtol": 1.0e-6, "tolerance": "absolute"}, report), "ftol": 0.0})
    assert absolute.nit == 0

    relative = scipy_optimize.minimize(fun, z0, jac=jac, method="L-BFGS-B",
        options={"gtol": optimizer_gtol({"gtol": 1.0e-6, "tolerance": "relative"}, report), "ftol": 0.0})
    assert relative.nit > 0
    assert relative.x[0] == pytest.approx(target, rel=1e-3)


def test_sweep_plots_skip_fields_without_positive_errors(tmp_path, capsys):
    """Fields whose errors are all zero or NaN must be skipped, not crash the log-scale chart."""
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from workflows.common import write_csv
    from workflows import plot_validation

    rows = []
    for run in ["l-6", "l-9"]:
        for loss in ["final", "windowed-4"]:
            rows.append({
                "job": f"{run}__{loss}", "case": "optimal", "truth_run": run, "loss": loss,
                "threewayphysics.L__true": 6.0, "threewayphysics.L__value": 6.1,
                "h__rel_l2__final": 1.0e-4, "Qr__rel_l2__final": float("nan"), "Qc__rel_l2__final": 0.0,
            })
    write_csv(tmp_path / "summary.csv", rows)
    plot_validation.apply_style()
    plot_validation.render_sweep(tmp_path)

    written = {path.name for path in (tmp_path / "plots").iterdir()}
    assert "errors-by-loss__h.png" in written
    assert "errors-by-loss__Qc.png" not in written and "errors-by-loss__Qr.png" not in written
    assert "Skipped errors-by-loss plots for ['Qc', 'Qr']" in capsys.readouterr().out


def test_default_plot_fields_include_moisture_and_skip_fixed_fields():
    from workflows.plot_validation import default_fields

    available = ["Qc", "Qc_l", "Qr", "Qv", "Qv_l", "S", "bottom_topography", "coriolis", "eta", "h", "qsat", "rh", "v"]
    groups = {"fields": {"prognostic": ["v", "h", "S", "Qv", "Qc", "Qr"], "moisture": ["Qv_l", "Qc_l", "rh", "qsat"],
                         "diagnostic": ["eta"]}}
    assert default_fields(groups, available) == ["v", "h", "S", "Qv", "Qc", "Qr", "Qv_l", "Qc_l", "rh", "qsat"]
    # validations written before field groups were recorded: everything except fixed fields
    fallback = default_fields({}, available)
    assert {"Qv", "Qc", "Qr", "qsat", "rh"} <= set(fallback)
    assert "coriolis" not in fallback and "bottom_topography" not in fallback


def optimizer_spec_with(**changes):
    """Return the default optimizer spec with changes applied, as load_spec would build it."""
    from workflows.optimize_params import apply_optimizer_defaults

    return apply_optimizer_defaults(changes)


def test_default_optimizer_spec_is_unchanged_first_order():
    from workflows.optimize_params import DEFAULT_OPTIMIZER, apply_optimizer_defaults, validate_optimizer_spec

    # null resolves to the backend's default: scipy's is L-BFGS-B for every target, so a spec
    # without backend or method still runs (and records) L-BFGS-B
    assert DEFAULT_OPTIMIZER["backend"] == "scipy" and DEFAULT_OPTIMIZER["method"] is None
    assert apply_optimizer_defaults({})["method"] == "L-BFGS-B"
    assert DEFAULT_OPTIMIZER["use_hessp"] is None
    assert DEFAULT_OPTIMIZER["use_bounds"] is True
    assert DEFAULT_OPTIMIZER["xtol"] is None
    # null: stages when the timestepper supports it, else states (dimswe.optimize_common.resolve_checkpoint)
    assert DEFAULT_OPTIMIZER["checkpoint"] is None
    for target in ("coeffs", "ic-params", "ic-field"):
        validate_optimizer_spec(optimizer_spec_with(), target, {})


@pytest.mark.parametrize(
    "changes, target",
    [
        ({"method": "trust-constr"}, "coeffs"),
        ({"method": "trust-constr", "use_hessp": True, "xtol": 1.0e-10}, "coeffs"),
        ({"method": "Newton-CG", "use_bounds": False}, "coeffs"),
        ({"method": "Newton-CG", "xtol": 1.0e-8}, "ic-params"),
        ({"method": "trust-ncg"}, "ic-field"),
        ({"method": "trust-krylov", "use_hessp": True}, "ic-params"),
        ({"method": "newton-cg", "use_hessp": False}, "ic-field"),  # finite differences of the gradient
        ({"method": "CG"}, "coeffs"),  # first-order methods keep scipy's warn-and-ignore bounds behaviour
        ({"method": "TNC"}, "coeffs"),
        ({"method": "Newton-CG", "checkpoint": "stages"}, "ic-params"),  # stage checkpoint (A1/A2)
        ({"checkpoint": "stages"}, "coeffs"),  # also speeds up first-order gradients
        ({"checkpoint": "states"}, "ic-params"),  # the recompute path, for memory-bound windows
        ({"mass_inverse": "factor"}, "ic-params"),  # LU-factored mass matrices, as before
        ({"mass_inverse": "cellwise"}, "coeffs"),
    ],
)
def test_second_order_optimizer_specs_are_accepted(changes, target):
    from workflows.optimize_params import validate_optimizer_spec

    validate_optimizer_spec(optimizer_spec_with(**changes), target, {})


@pytest.mark.parametrize(
    "changes, target, parameters, message",
    [
        ({"method": "not-a-method"}, "coeffs", {}, "Unknown optimizer.method"),
        ({"checkpoint": "everything"}, "coeffs", {}, "optimizer.checkpoint"),
        ({"mass_inverse": "lumped"}, "coeffs", {}, "optimizer.mass_inverse"),
        ({"method": "dogleg"}, "ic-params", {}, "full Hessian"),
        ({"method": "trust-exact"}, "ic-field", {}, "full Hessian"),
        ({"method": "Newton-CG"}, "coeffs", {}, "cannot handle bounds"),
        ({"method": "trust-ncg"}, "coeffs", {}, "cannot handle bounds"),
        ({"method": "L-BFGS-B", "use_hessp": True}, "coeffs", {}, "does not use Hessian-vector products"),
        ({"method": "trust-krylov", "use_hessp": False}, "ic-params", {}, "requires Hessian-vector products"),
        ({"method": "trust-constr", "use_hessp": "yes"}, "coeffs", {}, "use_hessp must be"),
        ({"method": "Newton-CG", "use_bounds": "no"}, "coeffs", {}, "use_bounds must be"),
        ({"method": "Newton-CG", "use_bounds": False}, "coeffs", {"a.b": {"bounds": [0.0, 1.0]}}, "would be ignored"),
        ({"method": "Newton-CG", "xtol": -1.0}, "ic-params", {}, "positive number"),
        ({"method": "L-BFGS-B", "xtol": 1.0e-8}, "coeffs", {}, "xtol is only used by"),
    ],
)
def test_invalid_optimizer_specs_are_rejected(changes, target, parameters, message):
    from workflows.optimize_params import validate_optimizer_spec

    with pytest.raises(ValueError, match=message):
        validate_optimizer_spec(optimizer_spec_with(**changes), target, parameters)


def write_example_with_optimizer(tmp_path, name, optimizer_changes):
    """Copy an example optimization spec to tmp_path with changed optimizer settings."""
    data = yaml.safe_load((WORKFLOWS / "examples" / name).read_text(encoding="utf-8"))
    data["optimizer"] = {**(data.get("optimizer") or {}), **optimizer_changes}
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_load_spec_accepts_trust_constr_for_coeffs(tmp_path):
    from workflows.optimize_params import load_spec

    spec = load_spec(write_example_with_optimizer(tmp_path, "optimize_coeff.cfg", {"method": "trust-constr", "xtol": 1.0e-10}))
    assert spec["optimizer"]["method"] == "trust-constr"
    assert spec["optimizer"]["use_bounds"] is True


def test_load_spec_rejects_newton_cg_for_bounded_coeffs(tmp_path):
    from workflows.optimize_params import load_spec

    # the example sets per-parameter bounds, so use_bounds: false is rejected too
    with pytest.raises(ValueError, match="cannot handle bounds"):
        load_spec(write_example_with_optimizer(tmp_path, "optimize_coeff.cfg", {"method": "Newton-CG"}))
    with pytest.raises(ValueError, match="would be ignored"):
        load_spec(write_example_with_optimizer(tmp_path, "optimize_coeff.cfg", {"method": "Newton-CG", "use_bounds": False}))


@pytest.mark.parametrize("name", ["optimize_ic_params.cfg", "optimize_ic_field.cfg"])
def test_load_spec_accepts_newton_cg_for_unbounded_targets(tmp_path, name):
    from workflows.optimize_params import load_spec

    spec = load_spec(write_example_with_optimizer(tmp_path, name, {"method": "Newton-CG"}))
    assert spec["optimizer"]["method"] == "Newton-CG"
    assert spec["optimizer"]["use_hessp"] is None


def test_optimizer_summary_records_method_counts_and_status():
    from types import SimpleNamespace

    from workflows.optimize_params import optimizer_summary

    spec = optimizer_spec_with(method="trust-constr", xtol=1.0e-10)
    result = SimpleNamespace(success=True, status=1, message="`gtol` termination condition is satisfied.", nit=7, hessp_used=True)
    problem = SimpleNamespace(nfev=9, njev=8, nhvp=23)
    summary = optimizer_summary(spec, result, problem, gtol=3.0e-12)
    assert summary["method"] == "trust-constr"
    assert summary["xtol"] == 1.0e-10
    assert summary["use_hessp"] is None and summary["use_bounds"] is True
    assert (summary["nit"], summary["nfev"], summary["njev"], summary["nhvp"]) == (7, 9, 8, 23)
    assert summary["hessp_used"] is True
    assert summary["success"] is True and summary["status"] == 1
    assert summary["gtol_used"] == 3.0e-12


def test_optimizer_summary_is_backward_compatible_for_first_order_runs():
    from types import SimpleNamespace

    from workflows.optimize_params import optimizer_summary

    # results without HVP information (first-order runs, or problems without an nhvp counter)
    result = SimpleNamespace(success=False, status=1, message="STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT", nit=100)
    problem = SimpleNamespace(nfev=120, njev=120)
    summary = optimizer_summary(optimizer_spec_with(), result, problem, gtol=1.0e-6)
    assert summary["method"] == "L-BFGS-B"
    assert summary["nhvp"] == 0 and summary["hessp_used"] is False
    # the fields validate.py and plot_validation.py read are unchanged
    for key in ("success", "status", "message", "nit", "nfev", "njev", "gtol_used"):
        assert key in summary


def test_history_appends_cumulative_counters_after_existing_columns(tmp_path):
    from types import SimpleNamespace

    from workflows.common import write_csv
    from workflows.optimize_params import HISTORY_COUNTERS, History

    problem = SimpleNamespace(nfev=1, njev=1, nhvp=0)
    history = History(["a.b", "a.c"], problem=problem)
    history(0, [1.0, 2.0], 5.0, 0.5)
    problem.nfev, problem.njev, problem.nhvp = 2, 2, 6
    history(1, [1.5, 2.5], 1.0, 0.1)
    assert list(history.rows[0]) == ["iteration", "loss", "grad_norm", "a.b", "a.c", *HISTORY_COUNTERS]
    assert [row["nhvp"] for row in history.rows] == [0, 6]
    assert [row["nfev"] for row in history.rows] == [1, 2]

    write_csv(tmp_path / "history.csv", history.rows)
    header = (tmp_path / "history.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == "iteration,loss,grad_norm,a.b,a.c,nfev,njev,nhvp"


def test_history_without_problem_keeps_previous_columns():
    from workflows.optimize_params import History

    history = History(None)
    history(0, [0.0], None, None)
    assert list(history.rows[0]) == ["iteration", "loss", "grad_norm"]


# Step 13: workflow-level reporting of second-order runs. These follow a result from
# optimizer_summary through result.yaml to validate.summary_row and summary.csv, without running
# the model.


def test_bounds_rejection_message_names_the_method_target_and_remedies():
    from workflows.optimize_params import validate_optimizer_spec

    with pytest.raises(ValueError) as error:
        validate_optimizer_spec(optimizer_spec_with(method="Newton-CG"), "coeffs", {})
    message = str(error.value)
    # the user's spelling of the method, the reason, and each way out are all in the message
    for text in ("Newton-CG", "coeffs target", "trust-constr", "L-BFGS-B", "optimizer.use_bounds: false"):
        assert text in message


def test_run_job_forwards_second_order_options_to_optimize():
    """run_job needs Firedrake, so check by inspection that the new optimizer options reach optimize()."""
    # run_job builds History and calls run_optimizer, whose stage_kwargs passes the options (one
    # function for one stage and for multi-stage jobs, section 8.1 of TODO-optimization-backends.md)
    source = (WORKFLOWS / "optimize_params.py").read_text(encoding="utf-8")
    run_job_source = source[source.index("def run_job("):source.index("def main(")]
    for text in ("History(names, problem=problem, networks=state.history_networks, state_size=state_size)",
                 "run_optimizer(", '"optimizer": optimizer_section'):
        assert text in run_job_source, text
    kwargs_source = source[source.index("def stage_kwargs("):source.index("def run_optimizer(")]
    for text in ('"use_hessp": stage["use_hessp"]', '"use_bounds": bool(stage["use_bounds"])', 'stage["xtol"]',
                 '"backend_options": backend_options(stage)'):
        assert text in kwargs_source, text
    runner_source = source[source.index("def run_optimizer("):source.index("def write_stage_weights(")]
    assert "optimize(None, callback=history, return_result=True, problem=problem, **kwargs)" in runner_source
    assert "optimizer_summary(" in runner_source


def second_order_result(**optimizer_changes):
    """Return a minimal result.yaml mapping, as run_job writes it, for a trust-constr coeffs run."""
    from types import SimpleNamespace

    from workflows.optimize_params import optimizer_summary

    spec = optimizer_spec_with(method="trust-constr", xtol=1.0e-10)
    scipy_result = SimpleNamespace(success=True, status=1, message="`gtol` termination condition is satisfied.",
                                   nit=6, hessp_used=True)
    optimizer = optimizer_summary(spec, scipy_result, SimpleNamespace(nfev=8, njev=7, nhvp=19), gtol=1.0e-12)
    optimizer.update(optimizer_changes)
    return {
        "job_name": "l-6__final", "target": "coeffs", "loss_label": "final",
        "initial_loss": 2.0, "final_loss": 1.0e-9, "optimizer": optimizer,
        "parameters": {"hyperviscosity.c0": {"initial": 0.05, "optimal": 0.0699, "true": 0.07, "free": True}},
    }


def test_second_order_optimizer_summary_survives_result_yaml(tmp_path):
    np = pytest.importorskip("numpy")
    from types import SimpleNamespace

    from workflows.common import dump_yaml, load_yaml, to_builtin
    from workflows.optimize_params import optimizer_summary

    # scipy and the counters may hand back numpy scalars; result.yaml must still hold builtins
    scipy_result = SimpleNamespace(success=np.bool_(True), status=np.int64(1), message="ok", nit=np.int64(4),
                                   hessp_used=np.bool_(True))
    problem = SimpleNamespace(nfev=np.int64(5), njev=np.int64(5), nhvp=np.int64(11))
    summary = optimizer_summary(optimizer_spec_with(method="Newton-CG", xtol=1.0e-9), scipy_result, problem, gtol=1.0e-8)
    dump_yaml(to_builtin({"optimizer": summary}), tmp_path / "result.yaml")
    loaded = load_yaml(tmp_path / "result.yaml")["optimizer"]
    assert loaded["method"] == "Newton-CG" and loaded["xtol"] == 1.0e-9
    assert (loaded["nit"], loaded["nfev"], loaded["njev"], loaded["nhvp"]) == (4, 5, 5, 11)
    assert loaded["hessp_used"] is True and loaded["use_hessp"] is None and loaded["use_bounds"] is True


def test_validation_summary_row_records_method_and_hvp_counts():
    from workflows.validate import summary_row

    row = summary_row(second_order_result(), {"case": "optimal", "truth_name": "l-6"}, {"errors": {}}, [])
    assert row["method"] == "trust-constr"
    assert (row["nit"], row["nfev"], row["njev"], row["nhvp"]) == (6, 8, 7, 19)
    assert row["hessp_used"] is True
    # the existing leading columns keep their order; the new ones follow nfev
    columns = list(row)
    assert columns[:10] == ["job", "case", "truth_run", "target", "loss", "initial_loss", "final_loss",
                            "optimizer_success", "nit", "nfev"]
    assert columns[10:14] == ["method", "njev", "nhvp", "hessp_used"]
    assert row["hyperviscosity.c0__value"] == 0.0699


def test_validation_summary_row_accepts_results_written_before_hvp_support():
    from workflows.validate import summary_row

    result = second_order_result()
    result["optimizer"] = {"success": True, "status": 0, "message": "CONVERGENCE", "nit": 12, "nfev": 15}
    row = summary_row(result, {"case": "initial-guess", "truth_name": "l-6"}, {"errors": {}}, [])
    assert (row["method"], row["njev"], row["nhvp"], row["hessp_used"]) == ("", 0, 0, False)
    assert row["hyperviscosity.c0__value"] == 0.05  # the initial-guess case reports the initial value


def test_summary_csv_compares_first_and_second_order_runs(tmp_path):
    from types import SimpleNamespace

    from workflows.common import read_csv, write_csv
    from workflows.optimize_params import optimizer_summary
    from workflows.validate import summary_row

    first_order = second_order_result()
    first_order["job_name"] = "l-6__final__lbfgsb"
    first_order["optimizer"] = optimizer_summary(
        optimizer_spec_with(), SimpleNamespace(success=True, status=0, message="CONVERGENCE", nit=25),
        SimpleNamespace(nfev=31, njev=31), gtol=1.0e-12)
    plan = {"case": "optimal", "truth_name": "l-6"}
    rows = [summary_row(result, plan, {"errors": {}}, []) for result in (first_order, second_order_result())]
    write_csv(tmp_path / "summary.csv", rows)
    loaded = {row["job"]: row for row in read_csv(tmp_path / "summary.csv")}

    assert loaded["l-6__final__lbfgsb"]["method"] == "L-BFGS-B"
    assert loaded["l-6__final__lbfgsb"]["nhvp"] == 0.0
    assert loaded["l-6__final__lbfgsb"]["hessp_used"] == "False"
    assert loaded["l-6__final"]["method"] == "trust-constr"
    assert (loaded["l-6__final"]["njev"], loaded["l-6__final"]["nhvp"]) == (7.0, 19.0)
    assert loaded["l-6__final"]["hessp_used"] == "True"


# Step 14: first- versus second-order example pairs. Each second-order example solves exactly the
# problem of its first-order counterpart, so their outputs can be compared job by job.
EXAMPLE_METHOD_PAIRS = [
    ("optimize_coeff.cfg", "optimize_coeff_trust_constr.cfg", "trust-constr"),
    ("optimize_ic_params.cfg", "optimize_ic_params_newton_cg.cfg", "Newton-CG"),
]


@pytest.mark.parametrize("first_order, second_order, method", EXAMPLE_METHOD_PAIRS)
def test_second_order_examples_match_their_first_order_problem(first_order, second_order, method):
    first = yaml.safe_load((WORKFLOWS / "examples" / first_order).read_text(encoding="utf-8"))
    second = yaml.safe_load((WORKFLOWS / "examples" / second_order).read_text(encoding="utf-8"))
    assert first["optimizer"]["method"] == "L-BFGS-B"
    assert second["optimizer"]["method"] == method
    # distinct output roots, so the two runs do not overwrite each other's job directories
    assert first["optimization_name"] != second["optimization_name"]
    assert first.get("output_root") == second.get("output_root")
    # the optimization problem itself is identical
    problem_keys = (set(first) | set(second)) - {"optimizer", "optimization_name"}
    for key in sorted(problem_keys):
        assert first.get(key) == second.get(key), key
    # the shared stopping settings are identical too, so only the method differs
    for key in ("gtol", "ftol"):
        assert first["optimizer"].get(key) == second["optimizer"].get(key), key


@pytest.mark.parametrize("first_order, second_order, method", EXAMPLE_METHOD_PAIRS)
def test_second_order_examples_resolve_to_hessian_vector_products(first_order, second_order, method):
    from workflows.optimize_params import HESSP_METHODS, load_spec, target_has_bounds

    first = load_spec(WORKFLOWS / "examples" / first_order)["optimizer"]
    second_spec = load_spec(WORKFLOWS / "examples" / second_order)
    second = second_spec["optimizer"]
    assert first["method"].upper() not in HESSP_METHODS and first["use_hessp"] is None
    assert second["method"].upper() in HESSP_METHODS and second["use_hessp"] is True
    assert second["xtol"] is not None
    if target_has_bounds(second_spec["target"], second["use_bounds"], second_spec["parameters"]):
        # only trust-constr handles bounds (the coefficient bounds of coeffs, or ic-params parameter bounds)
        assert second["method"] == "trust-constr"


def test_second_order_examples_are_listed_in_the_workflow_readme():
    readme = (WORKFLOWS / "README.md").read_text(encoding="utf-8")
    for _, second_order, _ in EXAMPLE_METHOD_PAIRS:
        assert f"examples/{second_order}" in readme


# Step 17: documentation of the second-order capability.


def test_readme_no_longer_claims_first_order_only():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "only a Jacobian" not in readme
    assert "forward-over-adjoint" in readme and "2.11" in readme and "petsc-opt.pdf" in readme


def test_workflow_readme_documents_second_order_methods_and_reporting():
    from workflows.optimize_params import DEFAULT_OPTIMIZER, HESSP_METHODS

    readme = (WORKFLOWS / "README.md").read_text(encoding="utf-8")
    assert "### Optimizer methods" in readme
    assert "forward-over-adjoint" in readme and "equation 2.11 of `petsc-opt.pdf`" in readme
    # every HVP method, as spelled in scipy, and the rejected full-Hessian methods
    for method in ("Newton-CG", "trust-ncg", "trust-krylov", "trust-constr", "dogleg", "trust-exact"):
        assert f"`{method}`" in readme, method
    assert len(HESSP_METHODS) == 4
    # every optimizer spec key is shown in the spec example
    for key in DEFAULT_OPTIMIZER:
        assert f"  {key}:" in readme, key
    # the new result fields and the comparison script
    for text in ("`nhvp`", "`hessp_used`", "`optimize_seconds`", "compare_optimizers.sh", "optimizer-comparison.csv"):
        assert text in readme, text


# Phase 5 of TODO-thermal-sw-initial-conditions.md (§4a): bounds for the ic-params target.

IC_SPECS = {
    "free_bounded": {"initial-conditions.subsaturation": {"initial": 0.01, "bounds": [0.0, 0.05], "scale": None, "fixed": False}},
    "free_unbounded": {"initial-conditions.ox": {"initial": 0.1, "bounds": None, "scale": None, "fixed": False}},
    "fixed_bounded": {"initial-conditions.ox": {"initial": 0.1, "bounds": None, "scale": None, "fixed": False},
                      "initial-conditions.subsaturation": {"initial": 0.01, "bounds": [0.0, 0.05], "scale": None, "fixed": True}},
    "half_open": {"initial-conditions.q0": {"initial": 0.002, "bounds": [0.0, None], "scale": None, "fixed": False}},
}


@pytest.mark.parametrize("case, use_bounds, defaults, expected", [
    ("free_bounded", True, None, True),
    ("free_bounded", False, None, False),
    ("free_unbounded", True, None, False),
    ("fixed_bounded", True, None, False),
    ("half_open", True, None, True),
    # the initial condition's defaults bound a parameter the spec leaves unbounded
    ("free_unbounded", True, {"initial-conditions.ox": (0.0, 1.0)}, True),
    ("free_unbounded", True, {"initial-conditions.ox": (float("-inf"), float("inf"))}, False),
])
def test_target_has_bounds_for_ic_params(case, use_bounds, defaults, expected):
    """ic-params is bounded when a free parameter has a finite bound, from its spec or the defaults."""
    from workflows.optimize_params import normalize_parameter_specs, target_has_bounds

    specs = normalize_parameter_specs("ic-params", IC_SPECS[case])
    assert target_has_bounds("ic-params", use_bounds, specs, defaults) is expected


def test_target_has_bounds_for_coeffs_and_ic_field():
    """coeffs is bounded unless use_bounds is false; ic-field never is."""
    from workflows.optimize_params import target_has_bounds

    assert target_has_bounds("coeffs", True) and not target_has_bounds("coeffs", False)
    assert not target_has_bounds("ic-field", True, IC_SPECS["free_bounded"])


def test_merge_ic_bounds_uses_spec_bounds_inside_the_defaults():
    """Spec bounds replace the defaults when inside them; parameters without spec bounds keep the defaults."""
    from workflows.optimize_params import merge_ic_bounds

    names = ["initial-conditions.subsaturation", "initial-conditions.ox"]
    lb, ub = merge_ic_bounds(names, {names[0]: [0.0, 0.05], names[1]: None}, [0.0, float("-inf")], [1.0, float("inf")])
    assert list(lb) == [0.0, float("-inf")] and list(ub) == [0.05, float("inf")]
    with pytest.raises(ValueError, match="outside the initial condition's default bounds"):
        merge_ic_bounds(names[:1], {names[0]: [-0.1, 0.1]}, [0.0], [1.0])
    with pytest.raises(ValueError, match="outside the initial condition's default bounds"):
        merge_ic_bounds(names[:1], {names[0]: [0.0, 2.0]}, [0.0], [1.0])


def test_check_initial_in_bounds(capsys):
    """A free start outside the bounds raises, one on a bound warns, and fixed parameters are not checked."""
    import numpy as np

    from workflows.optimize_params import check_initial_in_bounds

    names = ["a", "b"]
    lb, ub = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    with pytest.raises(ValueError, match="outside their bounds"):
        check_initial_in_bounds(names, np.array([1.5, 0.5]), lb, ub, np.array([True, True]))
    check_initial_in_bounds(names, np.array([1.5, 0.5]), lb, ub, np.array([False, True]))
    check_initial_in_bounds(names, np.array([0.0, 0.5]), lb, ub, np.array([True, True]))
    assert "start exactly on a bound" in capsys.readouterr().out


def test_validate_rejects_newton_cg_with_ic_params_spec_bounds():
    """A second-order method that ignores bounds is rejected for bounded ic-params, with the coeffs-style message."""
    from workflows.optimize_params import DEFAULT_OPTIMIZER, normalize_parameter_specs, validate_optimizer_spec

    bounded = normalize_parameter_specs("ic-params", IC_SPECS["free_bounded"])
    with pytest.raises(ValueError, match="cannot handle bounds, and the ic-params target is bounded"):
        validate_optimizer_spec({**DEFAULT_OPTIMIZER, "method": "Newton-CG"}, "ic-params", bounded)
    # trust-constr handles them; without bounds Newton-CG is fine
    validate_optimizer_spec({**DEFAULT_OPTIMIZER, "method": "trust-constr"}, "ic-params", bounded)
    unbounded = normalize_parameter_specs("ic-params", IC_SPECS["free_unbounded"])
    validate_optimizer_spec({**DEFAULT_OPTIMIZER, "method": "Newton-CG"}, "ic-params", unbounded)
    # spec bounds with use_bounds: false would be ignored, so they are rejected
    with pytest.raises(ValueError, match="use_bounds is false"):
        validate_optimizer_spec({**DEFAULT_OPTIMIZER, "use_bounds": False}, "ic-params", bounded)


def ic_params_job(method="L-BFGS-B", use_bounds=True, specs=None, defaults=((0.0, 1.0),)):
    """A stand-in for Job with the spec and an ic_map whose default_bounds are given (no Firedrake)."""
    from types import SimpleNamespace

    import numpy as np

    from workflows.optimize_params import DEFAULT_OPTIMIZER, normalize_parameter_specs

    parameters = normalize_parameter_specs("ic-params", specs or IC_SPECS["free_bounded"])
    lb = np.array([low for low, _ in defaults], dtype=float)
    ub = np.array([high for _, high in defaults], dtype=float)
    return SimpleNamespace(
        spec={"optimizer": {**DEFAULT_OPTIMIZER, "method": method, "use_bounds": use_bounds}, "parameters": parameters},
        ic_map=SimpleNamespace(default_bounds=lambda: (lb.copy(), ub.copy())),
    )


def ic_params_bounds(job, initial, free=None):
    """Job.ic_params_bounds on the stand-in, for its parameters in spec order."""
    import numpy as np

    from workflows.optimize_params import Job

    names = list(job.spec["parameters"])
    resolved = {name: {"bounds": entry["bounds"]} for name, entry in job.spec["parameters"].items()}
    free = np.ones(len(names), dtype=bool) if free is None else np.asarray(free)
    return Job.ic_params_bounds(job, names, resolved, np.asarray(initial, dtype=float), free)


def test_build_problem_bounds_for_ic_params():
    """The spec bounds (inside the defaults) are passed on; the start point is checked against them."""
    lb, ub = ic_params_bounds(ic_params_job(), [0.01])
    assert list(lb) == [0.0] and list(ub) == [0.05]
    with pytest.raises(ValueError, match="outside their bounds"):
        ic_params_bounds(ic_params_job(), [0.06])


def test_build_problem_applies_default_bounds_and_rejects_newton_cg():
    """Without spec bounds the IC defaults bound subsaturation, so Newton-CG fails before the job starts."""
    specs = {"initial-conditions.subsaturation": {"initial": 0.01}}
    lb, ub = ic_params_bounds(ic_params_job(specs=specs), [0.01])
    assert list(lb) == [0.0] and list(ub) == [1.0]
    with pytest.raises(ValueError, match="cannot handle bounds, and the ic-params target is bounded"):
        ic_params_bounds(ic_params_job(method="Newton-CG", specs=specs), [0.01])
    # use_bounds: false drops the defaults, so Newton-CG runs unbounded
    assert ic_params_bounds(ic_params_job(method="Newton-CG", use_bounds=False, specs=specs), [0.01]) is None


def test_build_problem_keeps_unbounded_ic_params_unbounded():
    """Parameters without spec or default bounds (ox) keep the problem unbounded, as before Phase 5."""
    job = ic_params_job(method="Newton-CG", specs={"initial-conditions.ox": {"initial": 0.1}},
                        defaults=((float("-inf"), float("inf")),))
    assert ic_params_bounds(job, [0.1]) is None


def test_build_problem_widens_bounds_of_fixed_parameters():
    """A fixed parameter outside its bounds is not an error; its bounds are widened to contain it."""
    specs = {"initial-conditions.ox": {"initial": 0.1},
             "initial-conditions.subsaturation": {"initial": 0.2, "bounds": [0.0, 0.05], "fixed": True}}
    job = ic_params_job(specs=specs, defaults=((0.0, 1.0), (0.0, 1.0)))
    lb, ub = ic_params_bounds(job, [0.1, 0.2], free=[True, False])
    assert ub[1] == 0.2 and lb[1] == 0.0



# Phase 4 of TODO-optimization-backends.md (section 8): optimizer.backend and the backend sections.


@pytest.mark.parametrize(
    "changes, target, resolved",
    [
        ({"backend": "tao"}, "ic-field", "lmvm"),                       # unbounded: TAO's default
        ({"backend": "tao"}, "coeffs", "blmvm"),                        # bounded: TAO's bounded default
        ({"backend": "tao", "method": "bntr"}, "coeffs", "bntr"),
        ({"backend": "tao", "method": "nls", "use_bounds": False, "xtol": 1.0e-10}, "coeffs", "nls"),
        ({"backend": "tao", "method": "LMVM"}, "ic-params", "LMVM"),     # names are case-insensitive
        ({"backend": "pyrol", "method": "trust-region"}, "coeffs", "trust-region"),
        ({"backend": "pyrol", "method": "newton-krylov"}, "ic-field", "newton-krylov"),
        ({"backend": "pyrol"}, "coeffs", "lbfgs"),
        ({"backend": "optax"}, "coeffs", "adam"),
        ({"backend": "optax", "method": "lbfgs"}, "ic-params", "lbfgs"),
        ({"backend": "optax", "optax": {"partition": {"coeffs": {"kwargs": {"learning_rate": 0.1}}}}}, "coeffs", "adam"),
        ({"backend": "optax", "optax": {"partition": {"weights:neural_hamiltonian.weights": {"method": "sgd"}}}},
         "coeffs", "adam"),
        ({"backend": "optax", "method": "soap", "weight_decay": 1.0e-6}, "coeffs", "soap"),
    ],
)
def test_backend_specs_are_accepted(changes, target, resolved):
    from workflows.optimize_params import resolve_method, target_has_bounds, validate_optimizer_spec

    spec = optimizer_spec_with(**changes)
    validate_optimizer_spec(spec, target, {})
    assert resolve_method(spec, target_has_bounds(target, spec["use_bounds"], {})) == resolved


@pytest.mark.parametrize(
    "changes, target, message",
    [
        ({"backend": "petsc"}, "coeffs", "Unknown optimizer.backend"),
        ({"backend": "tao", "method": "L-BFGS-B"}, "coeffs", "expected one of the tao methods"),
        ({"backend": "tao", "method": "lmvm"}, "coeffs", "cannot handle bounds with optimizer.backend tao"),
        ({"backend": "tao", "method": "lmvm", "use_hessp": True}, "ic-field", "does not use Hessian-vector products"),
        ({"backend": "tao", "method": "bntr", "use_hessp": False}, "coeffs", "requires Hessian-vector products"),
        ({"backend": "tao", "tao": {"options": {"tao_type": "bntr"}}}, "coeffs", "choose it with optimizer.method"),
        ({"backend": "tao", "tao": {"monitor": True}}, "coeffs", "optimizer.tao has unknown keys"),
        ({"tao": {"options": {"tao_max_it": 5}}}, "coeffs", "optimizer.tao is set, but optimizer.backend is scipy"),
        ({"backend": "pyrol", "method": "cg"}, "coeffs", "cannot handle bounds"),
        ({"backend": "pyrol", "method": "newton-krylov"}, "coeffs", "cannot handle bounds"),
        ({"backend": "pyrol", "pyrol": {"parameters": [1, 2]}}, "coeffs", "must be a mapping of ROL parameters"),
        ({"backend": "optax", "method": "lbfgs"}, "coeffs", "cannot handle bounds"),
        ({"backend": "optax", "optax": {"kwargs": {"learning_rate": 0.1}}}, "coeffs", "optimizer.optax.learning_rate"),
        ({"backend": "optax", "optax": {"learning_rate": -1.0}}, "coeffs", "must be a positive number"),
        ({"backend": "optax", "optax": {"patience": 2.5}}, "coeffs", "must be a positive integer"),
        ({"backend": "optax", "optax": {"partition": {"ic": {"kwargs": {}}}}}, "coeffs", "matches no segment"),
        ({"backend": "optax", "optax": {"partition": {"coeffs": {"lr": 0.1}}}}, "coeffs", "{method, kwargs, schedule}"),
        ({"backend": "optax", "optax": {"partition": {"coeffs": {"method": "lbfgs"}}}}, "coeffs", "method must be one of"),
        ({"backend": "optax", "method": "lbfgs", "use_bounds": False, "optax": {"clip_norm": 1.0}}, "coeffs",
         "does not take optimizer.optax.clip_norm"),
        ({"backend": "optax", "method": "adamw", "weight_decay": 1.0e-4}, "coeffs", "decayed twice"),
        ({"backend": "optax", "method": "soap", "weight_decay": 1.0e-4, "optax": {"kwargs": {"weight_decay": 0.01}}},
         "coeffs", "decayed twice"),
        ({"backend": "optax", "weight_decay": 1.0e-4, "optax": {"partition": {"weights": {"method": "adamw"}}}},
         "coeffs", "decayed twice"),
    ],
)
def test_invalid_backend_specs_are_rejected(changes, target, message):
    from workflows.optimize_params import validate_optimizer_spec

    with pytest.raises(ValueError, match=re.escape(message)):
        validate_optimizer_spec(optimizer_spec_with(**changes), target, {})


def test_optax_schedule_names_are_checked():
    pytest.importorskip("optax")
    from workflows.optimize_params import validate_optimizer_spec

    good = {"name": "exponential_decay", "kwargs": {"init_value": 0.1, "transition_steps": 100, "decay_rate": 0.5}}
    validate_optimizer_spec(optimizer_spec_with(backend="optax", optax={"schedule": good}), "coeffs", {})
    for section in ({"schedule": {"name": "nope"}},
                    {"partition": {"coeffs": {"schedule": {"name": "nope"}}}}):
        with pytest.raises(ValueError, match="is not a function of optax.schedules"):
            validate_optimizer_spec(optimizer_spec_with(backend="optax", optax=section), "coeffs", {})


def test_backend_sections_get_their_defaults_and_become_backend_options():
    from workflows.optimize_params import BACKEND_SECTION_DEFAULTS, apply_optimizer_defaults, backend_options

    scipy = apply_optimizer_defaults({})
    assert backend_options(scipy) is None and not any(name in scipy for name in ("tao", "pyrol", "optax"))
    tao = apply_optimizer_defaults({"backend": "tao", "tao": {"options": {"tao_ls_type": "armijo"}}})
    assert tao["method"] is None   # TAO's default depends on the bounds, so the job resolves it
    assert backend_options(tao) == {"options": {"tao_ls_type": "armijo"}}
    pyrol = apply_optimizer_defaults({"backend": "pyrol"})
    assert pyrol["pyrol"] == BACKEND_SECTION_DEFAULTS["pyrol"] and pyrol["method"] == "lbfgs"
    assert backend_options(pyrol) == {}
    optax = apply_optimizer_defaults({"backend": "optax", "optax": {"learning_rate": 0.01, "clip_norm": 1.0,
                                                                    "kwargs": {"b1": 0.8}}})
    assert backend_options(optax) == {"kwargs": {"b1": 0.8, "learning_rate": 0.01}, "clip_norm": 1.0}
    # optax's L-BFGS sets its step with a line search, so it gets no learning rate unless one is given
    lbfgs = apply_optimizer_defaults({"backend": "optax", "method": "lbfgs"})
    assert backend_options(lbfgs) == {"kwargs": {}}


def test_relative_gtol_uses_the_backends_gradient_norm():
    from workflows.optimize_params import optimizer_gtol

    report = {"grad_max": 3.0, "grad_norm": 5.0}
    assert optimizer_gtol(optimizer_spec_with(), report) == pytest.approx(3.0e-6)                  # scipy: max-norm
    for backend in ("tao", "pyrol", "optax"):
        assert optimizer_gtol(optimizer_spec_with(backend=backend), report) == pytest.approx(5.0e-6)  # 2-norm
    assert optimizer_gtol(optimizer_spec_with(backend="tao", tolerance="absolute"), report) == 1.0e-6


def test_optimizer_summary_records_backend_and_its_result_fields():
    from types import SimpleNamespace

    from workflows.optimize_params import optimizer_summary

    spec = {**optimizer_spec_with(backend="tao"), "method": "bntr"}
    result = SimpleNamespace(success=True, status=4, message="CONVERGED_GATOL", nit=6, hessp_used=True,
                             tao_type="bntr", tao_reason=3, gnorm=1.0e-9)
    summary = optimizer_summary(spec, result, SimpleNamespace(nfev=7, njev=7, nhvp=30), gtol=1.0e-8)
    assert (summary["backend"], summary["method"], summary["ftol"]) == ("tao", "bntr", None)
    assert summary["tao"] == {"options": {}}
    assert summary["backend_result"] == {"tao_type": "bntr", "tao_reason": 3, "gnorm": 1.0e-9}
    # scipy keeps ftol and has no backend_result
    scipy = optimizer_summary(optimizer_spec_with(), SimpleNamespace(success=True, status=0, message="ok", nit=3),
                              SimpleNamespace(nfev=4, njev=4), gtol=1.0e-8)
    assert scipy["backend"] == "scipy" and scipy["ftol"] == 1.0e-10 and "backend_result" not in scipy


def test_ftol_is_reported_unused_by_tao_and_pyrol(capsys):
    from workflows.optimize_params import validate_optimizer_spec

    validate_optimizer_spec(optimizer_spec_with(backend="tao"), "coeffs", {})
    assert "ftol" not in capsys.readouterr().out
    validate_optimizer_spec(optimizer_spec_with(backend="pyrol", ftol=1.0e-14), "coeffs", {})
    assert "optimizer.ftol is not used by the pyrol backend" in capsys.readouterr().out
    validate_optimizer_spec(optimizer_spec_with(backend="optax", ftol=1.0e-14), "coeffs", {})
    assert "ftol" not in capsys.readouterr().out


def test_bounded_ic_params_resolve_to_the_backends_bounded_method():
    """A null method resolves per backend from the bounds (as the job does), so bounded ic-params get blmvm."""
    from workflows.optimize_params import bounded_method_message, ignores_bounds, resolve_method

    tao = optimizer_spec_with(backend="tao")
    assert resolve_method(tao, True) == "blmvm" and not ignores_bounds(tao, "blmvm")
    assert ignores_bounds(tao, "lmvm") and ignores_bounds(tao, "nls")
    # scipy's first-order methods keep scipy's warn-and-ignore behaviour
    assert not ignores_bounds(optimizer_spec_with(), "CG") and ignores_bounds(optimizer_spec_with(), "Newton-CG")
    message = bounded_method_message("lmvm", "ic-params", "tao")
    for text in ("lmvm", "optimizer.backend tao", "blmvm", "bntr", "optimizer.use_bounds: false"):
        assert text in message, text


def test_pyrol_parameter_file_is_resolved_against_the_spec(tmp_path):
    from workflows.optimize_params import load_spec

    (tmp_path / "rol.yaml").write_text("ROL: {Step: {Trust Region: {Initial Radius: 2.0}}}\n", encoding="utf-8")
    spec = load_spec(write_example_with_optimizer(
        tmp_path, "optimize_ic_params.cfg", {"backend": "pyrol", "method": "lbfgs", "pyrol": {"parameter_file": "rol.yaml"}}))
    assert spec["optimizer"]["pyrol"]["parameter_file"] == str((tmp_path / "rol.yaml").resolve())
    with pytest.raises(ValueError, match="does not exist"):
        load_spec(write_example_with_optimizer(
            tmp_path, "optimize_ic_params.cfg", {"backend": "pyrol", "method": "lbfgs", "pyrol": {"parameter_file": "missing.yaml"}}))


# Backend examples (section 8): each solves the problem of a SciPy example with another backend.
BACKEND_EXAMPLES = [
    ("optimize_coeff.cfg", "optimize_coeff_tao.cfg", "tao", "blmvm"),
    ("optimize_coeff.cfg", "optimize_coeff_pyrol_linmore.cfg", "pyrol", "trust-region"),
    ("optimize_ic_field.cfg", "optimize_ic_field_tao.cfg", "tao", "lmvm"),
    ("optimize_ic_field.cfg", "optimize_ic_field_pyrol.cfg", "pyrol", "lbfgs"),
    ("optimize_nn_hamiltonian.cfg", "optimize_nn_hamiltonian_optax_adam.cfg", "optax", "adam"),
    ("optimize_nn_hamiltonian.cfg", "optimize_nn_hamiltonian_optax_soap.cfg", "optax", "soap"),
    ("optimize_nn_hamiltonian.cfg", "optimize_nn_hamiltonian_tao_bntr.cfg", "tao", "bntr"),
    ("optimize_elliptic.cfg", "optimize_elliptic_tao_bntr.cfg", "tao", "bntr"),
]


@pytest.mark.parametrize("base, example, backend, method", BACKEND_EXAMPLES)
def test_backend_examples_solve_their_base_problem(base, example, backend, method):
    """Only optimization_name and the optimizer section differ, so compare_optimizers pairs the jobs."""
    first = yaml.safe_load((WORKFLOWS / "examples" / base).read_text(encoding="utf-8"))
    second = yaml.safe_load((WORKFLOWS / "examples" / example).read_text(encoding="utf-8"))
    assert (second["optimizer"]["backend"], second["optimizer"]["method"]) == (backend, method)
    assert first["optimization_name"] != second["optimization_name"]
    for key in sorted((set(first) | set(second)) - {"optimizer", "optimization_name"}):
        assert first.get(key) == second.get(key), key


@pytest.mark.parametrize("base, example, backend, method", BACKEND_EXAMPLES)
def test_backend_examples_pass_validation(base, example, backend, method):
    from workflows.optimize_params import load_spec, load_steady_spec

    loader = load_steady_spec if "elliptic" in example else load_spec
    spec = loader(WORKFLOWS / "examples" / example)
    assert (spec["optimizer"]["backend"], spec["optimizer"]["method"]) == (backend, method)


def test_backend_examples_are_listed_in_the_workflow_readme():
    readme = (WORKFLOWS / "README.md").read_text(encoding="utf-8")
    for _, example, _, _ in BACKEND_EXAMPLES:
        assert f"examples/{example}" in readme, example


def test_ftol_null_is_only_allowed_where_it_is_unused():
    from workflows.optimize_params import validate_optimizer_spec

    for backend in ("tao", "pyrol"):
        validate_optimizer_spec(optimizer_spec_with(backend=backend, ftol=None), "ic-field", {})
    for backend in ("scipy", "optax"):
        with pytest.raises(ValueError, match="optimizer.ftol must be a nonnegative number"):
            validate_optimizer_spec(optimizer_spec_with(backend=backend, ftol=None), "ic-field", {})
    with pytest.raises(ValueError, match="optimizer.ftol must be a nonnegative number"):
        validate_optimizer_spec(optimizer_spec_with(ftol=-1.0), "coeffs", {})


# Phase 4b (section 8.1): multi-stage runs.


def test_stages_merge_the_top_level_keys_and_backend_sections():
    from workflows.optimize_params import apply_optimizer_defaults, optimizer_stages, validate_optimizer_spec

    spec = apply_optimizer_defaults({
        "gtol": 1.0e-7, "maxiter": 50, "weight_decay": 1.0e-6,
        "optax": {"learning_rate": 1.0e-2},
        "stages": [{"backend": "optax", "method": "adam", "maxiter": 200, "optax": {"patience": 30}},
                   {"backend": "tao", "method": "bntr"}]})
    first, second = optimizer_stages(spec)
    assert (first["backend"], first["method"], first["maxiter"], first["gtol"]) == ("optax", "adam", 200, 1.0e-7)
    # the top-level optax section is the default of the optax stage, merged with the stage's own
    assert first["optax"]["learning_rate"] == 1.0e-2 and first["optax"]["patience"] == 30
    assert (second["backend"], second["method"], second["maxiter"]) == ("tao", "bntr", 50)
    assert second["tao"] == {"options": {}} and "optax" not in second
    # job-level keys reach every stage, and the top level keeps them
    assert first["weight_decay"] == second["weight_decay"] == spec["weight_decay"] == 1.0e-6
    assert "optax" not in spec
    validate_optimizer_spec(spec, "coeffs", {})
    # a job without stages is its own single stage
    single = apply_optimizer_defaults({})
    assert optimizer_stages(single) == [single]


@pytest.mark.parametrize(
    "optimizer, message",
    [
        ({"stages": []}, "non-empty list of stage mappings"),
        ({"stages": {"backend": "tao"}}, "non-empty list of stage mappings"),
        ({"stages": [{"stages": [{}]}]}, "cannot be nested"),
        ({"stages": [{"backend": "tao", "checkpoint": "states"}]}, "stages[0] has unknown keys ['checkpoint']"),
        ({"stages": [{"backend": "tao", "optax": {"learning_rate": 0.1}}]}, "stages[0].optax is set, but the stage's backend is tao"),
        ({"pyrol": {"parameters": {}}, "stages": [{"backend": "tao"}]}, "optimizer.pyrol is set, but no stage uses backend pyrol"),
        ({"stages": [{"backend": "tao"}, {"backend": "nope"}]}, "stages[1]: Unknown optimizer.backend"),
        ({"stages": [{"backend": "tao", "tao": {"monitor": 1}}]}, "stages[0]: optimizer.tao has unknown keys"),
    ],
)
def test_invalid_stages_are_rejected_when_the_spec_is_loaded(optimizer, message):
    from workflows.optimize_params import apply_optimizer_defaults

    with pytest.raises(ValueError, match=re.escape(message)):
        apply_optimizer_defaults(optimizer)


def test_each_stage_is_validated_for_its_backend():
    from workflows.optimize_params import apply_optimizer_defaults, validate_optimizer_spec

    # TAO lmvm cannot handle the bounds of the coeffs target, even after a stage that can
    spec = apply_optimizer_defaults({"stages": [{"backend": "optax"}, {"backend": "tao", "method": "lmvm"}]})
    with pytest.raises(ValueError, match=re.escape("optimizer.stages[1]: optimizer.method lmvm cannot handle bounds")):
        validate_optimizer_spec(spec, "coeffs", {})
    # adamw with optimizer.weight_decay is rejected in the stage that uses it
    spec = apply_optimizer_defaults({"weight_decay": 1.0e-4,
                                     "stages": [{"backend": "optax", "method": "adamw"}, {"backend": "tao"}]})
    with pytest.raises(ValueError, match=re.escape("optimizer.stages[0]: optax adamw")):
        validate_optimizer_spec(spec, "coeffs", {})


def test_history_records_the_stage_of_each_iteration():
    from workflows.optimize_params import History

    history = History(["a.b"])
    history(0, [1.0], 2.0, 0.5)
    history.set_stage(1)
    history(1, [1.5], 1.0, 0.1)
    assert "stage" not in history.rows[0] and history.rows[1]["stage"] == 1


def test_multi_stage_example_solves_the_nn_problem():
    """Only optimization_name and the optimizer section differ from the single-optimizer NN example."""
    from workflows.optimize_params import load_spec, optimizer_stages

    base = yaml.safe_load((WORKFLOWS / "examples" / "optimize_nn_hamiltonian.cfg").read_text(encoding="utf-8"))
    chain = yaml.safe_load((WORKFLOWS / "examples" / "optimize_nn_hamiltonian_adam_then_bntr.cfg").read_text(encoding="utf-8"))
    for key in sorted((set(base) | set(chain)) - {"optimizer", "optimization_name"}):
        assert base.get(key) == chain.get(key), key
    stages = optimizer_stages(load_spec(WORKFLOWS / "examples" / "optimize_nn_hamiltonian_adam_then_bntr.cfg")["optimizer"])
    assert [(stage["backend"], stage["method"]) for stage in stages] == [("optax", "adam"), ("tao", "bntr")]
    readme = (WORKFLOWS / "README.md").read_text(encoding="utf-8")
    assert "examples/optimize_nn_hamiltonian_adam_then_bntr.cfg" in readme and "  stages:" in readme


# Phase 4c (section 8.2): bounds on initial-state components (ic_bounds).


def test_ic_bounds_are_normalized_and_make_ic_field_bounded():
    from workflows.optimize_params import normalize_ic_bounds, target_has_bounds

    bounds = normalize_ic_bounds("ic-field", {"h": [0.0, None], "S": [None, 1.0e5]})
    assert bounds == {"h": [0.0, math.inf], "S": [-math.inf, 1.0e5]}
    assert target_has_bounds("ic-field", True, {}, ic_bounds=bounds)
    assert not target_has_bounds("ic-field", True, {}) and not target_has_bounds("ic-field", False, {}, ic_bounds=bounds)
    assert normalize_ic_bounds("ic-field", None) == {}


@pytest.mark.parametrize(
    "target, ic_bounds, message",
    [
        ("ic-params", {"h": [0.0, None]}, "bound ic-params parameters with parameters.<name>.bounds"),
        ("coeffs", {"h": [0.0, None]}, "needs target ic-field"),
        ("ic-field", {"h": [1.0, 0.0]}, "low < high"),
        ("ic-field", {"h": [0.0, 0.0]}, "low < high"),
        ("ic-field", {"h": 0.0}, "must be [low, high]"),
        ("ic-field", {"h": [0.0, None, 1.0]}, "must be [low, high]"),
        ("ic-field", [["h", 0.0]], "must map state variables"),
    ],
)
def test_invalid_ic_bounds_are_rejected(target, ic_bounds, message):
    from workflows.optimize_params import normalize_ic_bounds

    with pytest.raises(ValueError, match=re.escape(message)):
        normalize_ic_bounds(target, ic_bounds)


@pytest.mark.parametrize(
    "changes, accepted",
    [
        ({}, True),                                               # SciPy L-BFGS-B handles bounds
        ({"method": "trust-constr"}, True),
        ({"method": "Newton-CG"}, False),                         # an HVP method that ignores bounds
        ({"backend": "tao"}, True),                               # null resolves to blmvm
        ({"backend": "tao", "method": "bntr"}, True),
        ({"backend": "tao", "method": "lmvm"}, False),            # strict bounds
        ({"backend": "pyrol", "method": "newton-krylov"}, False),
        ({"backend": "optax"}, True),                             # projection
        ({"use_bounds": False}, False),                           # ic_bounds would be ignored
    ],
)
def test_ic_bounds_follow_the_method_rules(changes, accepted):
    from workflows.optimize_params import normalize_ic_bounds, validate_optimizer_spec

    bounds = normalize_ic_bounds("ic-field", {"h": [0.0, None]})
    spec = optimizer_spec_with(**changes)
    if accepted:
        validate_optimizer_spec(spec, "ic-field", {}, bounds)
    else:
        with pytest.raises(ValueError, match="cannot handle bounds|would be ignored"):
            validate_optimizer_spec(spec, "ic-field", {}, bounds)


def test_load_spec_keeps_ic_bounds(tmp_path):
    from workflows.optimize_params import load_spec

    path = write_example_with_optimizer(tmp_path, "optimize_ic_field.cfg", {})
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["ic_bounds"] = {"h": [0.0, None]}
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert load_spec(path)["ic_bounds"] == {"h": [0.0, math.inf]}
    data["optimizer"]["method"] = "Newton-CG"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="bounded by ic_bounds"):
        load_spec(path)


def test_bounded_ic_field_example_differs_only_in_name_bounds_and_optimizer():
    from workflows.optimize_params import load_spec

    base = yaml.safe_load((WORKFLOWS / "examples" / "optimize_ic_field.cfg").read_text(encoding="utf-8"))
    bounded = yaml.safe_load((WORKFLOWS / "examples" / "optimize_ic_field_tao_bounded.cfg").read_text(encoding="utf-8"))
    for key in sorted((set(base) | set(bounded)) - {"optimizer", "optimization_name", "ic_bounds"}):
        assert base.get(key) == bounded.get(key), key
    spec = load_spec(WORKFLOWS / "examples" / "optimize_ic_field_tao_bounded.cfg")
    assert spec["ic_bounds"] == {"h": [0.0, math.inf]} and spec["optimizer"]["method"] == "blmvm"
    assert "examples/optimize_ic_field_tao_bounded.cfg" in (WORKFLOWS / "README.md").read_text(encoding="utf-8")


# Phase 4d (section 8.3): the coeffs+ic-field target.


def write_combined_spec(tmp_path, parameters, **changes):
    """A coeffs+ic-field spec built from examples/optimize_ic_field.cfg, written to tmp_path."""
    data = yaml.safe_load((WORKFLOWS / "examples" / "optimize_ic_field.cfg").read_text(encoding="utf-8"))
    data.update({"target": "coeffs+ic-field", "parameters": parameters, **changes})
    path = tmp_path / "combined.cfg"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_combined_target_takes_coefficients_and_initial_condition_seeds(tmp_path):
    from workflows.optimize_params import load_spec, target_has_bounds

    spec = load_spec(write_combined_spec(tmp_path, {
        "hyperviscosity.c0": {"initial": 0.05, "bounds": [0.01, 0.2]},
        "initial-conditions.ox": {"initial": 0.11}},
        ic_bounds={"h": [0.0, None]}, optimizer={"backend": "tao"}))
    assert spec["target"] == "coeffs+ic-field" and spec["ic_bounds"] == {"h": [0.0, math.inf]}
    # bounded by the coefficient bounds, so TAO's default is blmvm
    assert target_has_bounds("coeffs+ic-field", True, spec["parameters"])
    from workflows.optimize_params import resolve_method

    assert resolve_method(spec["optimizer"], True) == "blmvm"


@pytest.mark.parametrize(
    "parameters, changes, message",
    [
        ({"initial-conditions.ox": {"initial": 0.11}}, {}, "needs a free coefficient or a trained network"),
        ({"hyperviscosity.c0": {"fixed": 0.05}}, {}, "needs a free coefficient or a trained network"),
        ({"hyperviscosity.c0": 0.05, "initial-conditions.ox": {"initial": 0.11, "bounds": [0.0, 1.0]}}, {},
         "only set the initial guess"),
        ({"hyperviscosity.c0": 0.05}, {"window": {"start_index": 1, "num_steps": 4}}, "window.start_index 0"),
        ({"hyperviscosity.c0": 0.05}, {"losses": [{"type": "windowed", "window_steps": 2}]}, "not supported for target"),
        ({"hyperviscosity.c0": 0.05}, {"truth": {"manifest": "x.yaml", "mode": "joint"}}, "only supported for the coeffs"),
        ({"hyperviscosity.c0": 0.05}, {"optimizer": {"backend": "tao", "method": "lmvm"}}, "cannot handle bounds"),
    ],
)
def test_invalid_combined_specs_are_rejected(tmp_path, parameters, changes, message):
    from workflows.optimize_params import load_spec

    with pytest.raises(ValueError, match=re.escape(message)):
        load_spec(write_combined_spec(tmp_path, parameters, **changes))


def test_validation_cases_of_the_combined_target(tmp_path):
    """validate.py re-applies the optimal coefficients and starts from optimal_ic.h5."""
    from workflows.validate import case_parameters, initial_state_setter

    truth = {"hyperviscosity": {"c0": 0.07, "s": 3.2, "treat_as_coeffs": False},
             "initial-conditions": {"ox": 0.1, "oy": 0.1}}
    result = {"target": "coeffs+ic-field",
              "parameters": {"hyperviscosity.c0": {"initial": 0.05, "optimal": 0.069, "free": True}},
              "initial_guess_parameters": {"initial-conditions.ox": 0.11}}
    optimal = case_parameters(result, "optimal", truth)
    assert optimal["hyperviscosity"]["c0"] == 0.069 and optimal["hyperviscosity"]["treat_as_coeffs"] is False
    assert optimal["initial-conditions"]["ox"] == 0.1
    guess = case_parameters(result, "initial-guess", truth)
    assert guess["hyperviscosity"]["c0"] == 0.05 and guess["initial-conditions"]["ox"] == 0.11
    assert initial_state_setter(result, "optimal", tmp_path) is not None
    assert initial_state_setter({"target": "coeffs"}, "optimal", tmp_path) is None


def test_combined_example_and_readme():
    from workflows.optimize_params import load_spec

    spec = load_spec(WORKFLOWS / "examples" / "optimize_nn_hamiltonian_ic_field_tao.cfg")
    assert spec["target"] == "coeffs+ic-field" and spec["truth"]["mode"] == "per-run"
    readme = (WORKFLOWS / "README.md").read_text(encoding="utf-8")
    assert "examples/optimize_nn_hamiltonian_ic_field_tao.cfg" in readme and "| `coeffs+ic-field` |" in readme


# Phase 5 (section 3.7): optimizer.inner_product.


def test_inner_product_is_a_job_level_choice():
    from workflows.optimize_params import apply_optimizer_defaults, validate_optimizer_spec

    for value in ("l2", "auto", "diagonal"):
        validate_optimizer_spec(optimizer_spec_with(inner_product=value, backend="tao"), "ic-field", {})
    with pytest.raises(ValueError, match="optimizer.inner_product must be one of l2, auto, diagonal"):
        validate_optimizer_spec(optimizer_spec_with(inner_product="L2"), "ic-field", {})
    # it changes the problem's variables, so it is set once for all stages
    with pytest.raises(ValueError, match="stages\\[0\\] has unknown keys \\['inner_product'\\]"):
        apply_optimizer_defaults({"stages": [{"backend": "tao", "inner_product": "auto"}]})
    staged = apply_optimizer_defaults({"inner_product": "auto", "stages": [{"backend": "tao"}, {"backend": "pyrol"}]})
    assert all(stage["inner_product"] == "auto" for stage in staged["stages"])
    staged = apply_optimizer_defaults({"inner_product": "diagonal", "stages": [{"backend": "tao"}, {"backend": "scipy"}]})
    assert all(stage["inner_product"] == "diagonal" for stage in staged["stages"])
