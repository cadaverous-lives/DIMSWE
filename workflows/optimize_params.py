"""Find optimal model parameters against truth runs with adjoint-based optimization.

Step 2 of the optimization workflow. For every truth run (or for all truth runs jointly) and
every listed loss, this builds the model on the truth mesh, loads the truth states the loss
needs, and minimizes the loss with dimswe.optimize_common and dimswe.optimize_scipy. Each optimization writes its own directory::

    <output_root>/<optimization_name>/<truth-run>__<loss-label>/
        optimize.cfg       resolved optimization spec for this job
        result.yaml        initial, optimal and true values, final loss, optimizer status,
                           evaluation counts (nit, nfev, njev, nhvp, hessp_used) and the
                           optimizer wall time (optimize_seconds)
        history.csv        loss, gradient norm, parameters and cumulative nfev/njev/nhvp per
                           optimizer iteration
        optimal.cfg        truth cfg with the optimal parameters written back
        optimal_ic.h5      optimized initial state (ic-field target only)
        weights/           initial and optimal network weights (models with learned components)
        taylor-test.yaml   gradient check results (when optimizer.check_gradient is enabled)

Learned components (dimswe.ml): the spec's model_changes turn the truth cfg into the model being
trained (for example model.hamiltonian: tswe-nn and a neural_hamiltonian block), and the coeffs
target then trains the network weights next to the listed coefficients (workflows/learned.py).

Truth runs of time-invariant (elliptic) models are optimized as steady-state problems instead: one
forward/adjoint solve per evaluation and no time window (see workflows/steady_state.py for the spec).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from workflows.common import (
    build_observation_schedule,
    check_paths_exist,
    classify_parameter,
    deep_copy_parameters,
    dump_yaml,
    format_value_for_name,
    load_yaml,
    loss_label,
    resolve_path,
    resolve_runs_root,
    resolve_truth_runs,
    root_print,
    set_by_dotted_path,
    timestamp_utc,
    to_builtin,
    validate_target_and_losses,
    write_csv,
)

DEFAULT_OPTIMIZER = {
    # optimizer backend (dimswe.optimize_common.BACKENDS): scipy (scipy.optimize.minimize), tao
    # (PETSc TAO, parallel), pyrol (Trilinos ROL, parallel) or optax (JAX first-order methods)
    "backend": "scipy",
    # null: the backend's default method for the problem (METHOD_TABLES default_unbounded or
    # default_bounded); scipy's is L-BFGS-B either way, so specs without a backend are unchanged
    "method": None,
    "gtol": 1.0e-6,
    "ftol": 1.0e-10,
    "maxiter": 100,
    "check_gradient": False,
    # relative: gtol is a fraction of the initial gradient's largest component, so stopping does
    # not depend on the overall size of the loss; absolute: gtol is passed to scipy unchanged
    "tolerance": "relative",
    # Hessian-vector products: null passes them to every method that uses them (Newton-CG,
    # trust-ncg, trust-krylov, trust-constr), true requires them, false never passes them
    "use_hessp": None,
    # false optimizes without bounds, including the model's default coefficient bounds; needed for
    # second-order methods that cannot handle bounds (Newton-CG, trust-ncg, trust-krylov)
    "use_bounds": True,
    # step tolerance, only used by Newton-CG (its only stopping tolerance) and trust-constr;
    # null keeps scipy's default
    "xtol": None,
    # storage of the gradient and HVP sweeps (docs/hvp_performance_plan.md, items A1/A2): states
    # stores the trajectory and recomputes stage values within each step; stages also stores the
    # stage values and stage adjoints during each gradient, so the gradient skips the recompute
    # and HVPs at the gradient's point only solve the tangent and second-order adjoint stages.
    # null (the default) selects stages whenever the timestepper supports it (explicit RK and
    # LieSplit of those), else states (dimswe.optimize_common.resolve_checkpoint)
    "checkpoint": None,
    # inversion of the mass matrices of the explicit RK stage solves (dimswe.assembly.MassSolver):
    # auto divides by a diagonal (lumped) mass and uses the cellwise inverse for DG fields where
    # they apply, and LU-factors the rest; diagonal and cellwise restrict that choice; factor
    # always LU-factors (the previous behaviour). All are exact; each cheap inverse is checked once.
    "mass_inverse": "auto",
    # weight decay (lambda/2) ||theta - theta0||^2 on the trained network weights, with theta0 the
    # initial weights (workflows/learned.py); 0 switches it off
    "weight_decay": 0.0,
    # inner product of the optimization variables (section 3.7 of TODO-optimization-backends.md):
    # l2 is the Euclidean one of the scaled variables; auto uses the L2 inner product (with the
    # lumped mass) on field variables, the initial state and steady field parameters, so the
    # optimizer's steps, gradients and gtol test do not depend on the mesh; diagonal does the same
    # with the diagonal of the consistent mass, which also covers H(div) fields (the CF velocity)
    # and higher-order Lagrange on simplices, where auto raises; scalars stay l2
    "inner_product": "l2",
}

# allowed optimizer.checkpoint values (dimswe.optimize_common.CHECKPOINT_MODES, kept in sync by
# tests/unit/test_workflow_optimizer_tables.py)
CHECKPOINT_MODES = ("states", "stages")
# allowed optimizer.mass_inverse values (dimswe.assembly.MASS_INVERSE_MODES, kept in sync by
# tests/unit/test_workflow_optimizer_tables.py)
MASS_INVERSE_MODES = ("auto", "diagonal", "cellwise", "factor")
# allowed optimizer.inner_product values (dimswe.optimize_common.INNER_PRODUCTS, kept in sync by
# tests/unit/test_workflow_optimizer_tables.py)
INNER_PRODUCTS = ("l2", "auto", "diagonal")

# The optimizer backends' method tables, mirrored from dimswe.optimize_scipy/_tao/_pyrol/_optax
# (SCIPY_METHODS, TAO_METHODS, PYROL_METHODS, OPTAX_METHODS), which cannot be imported here without
# Firedrake; tests/unit/test_workflow_optimizer_tables.py keeps them in sync. Per backend:
#   known, hessp, hessp_required, bounded, strict_bounds, distributed, gtol_norm,
#   default_unbounded, default_bounded, case: as in dimswe.optimize_common.MethodTable;
#   full_hessian: methods needing the full Hessian matrix, which DIMSWE does not provide;
#   xtol: methods that use optimizer.xtol (None: all of them);
#   uses_ftol: False for backends that have no function-value test (TAO, PyROL).
_OPTAX_FIRST_ORDER = ("adam", "adamw", "rmsprop", "sgd")
_OPTAX_PRECOND = ("shampoo", "soap")
METHOD_TABLES: dict[str, dict[str, Any]] = {
    "scipy": {
        "known": ("NELDER-MEAD", "POWELL", "CG", "BFGS", "NEWTON-CG", "L-BFGS-B", "TNC", "COBYLA", "COBYQA",
                  "SLSQP", "TRUST-CONSTR", "DOGLEG", "TRUST-NCG", "TRUST-EXACT", "TRUST-KRYLOV"),
        "hessp": ("NEWTON-CG", "TRUST-NCG", "TRUST-KRYLOV", "TRUST-CONSTR"),
        "hessp_required": ("TRUST-NCG", "TRUST-KRYLOV"),
        "bounded": ("L-BFGS-B", "TNC", "SLSQP", "TRUST-CONSTR", "NELDER-MEAD", "POWELL", "COBYLA", "COBYQA"),
        "full_hessian": ("DOGLEG", "TRUST-EXACT"),
        "xtol": ("NEWTON-CG", "TRUST-CONSTR"),
        # scipy warns about, and ignores, bounds for first-order methods it cannot bound
        "strict_bounds": False,
        "distributed": False,
        "gtol_norm": "max",
        "uses_ftol": True,
        "default_unbounded": "L-BFGS-B",
        "default_bounded": "L-BFGS-B",
        "case": "upper",
        "bounded_hint": "use trust-constr (or a first-order method such as L-BFGS-B)",
    },
    "tao": {
        "known": ("lmvm", "blmvm", "bqnls", "bqnkls", "cg", "bncg", "nls", "ntr", "ntl", "bnls", "bntr", "bntl",
                  "tron"),
        "hessp": ("nls", "ntr", "ntl", "bnls", "bntr", "bntl", "tron"),
        "hessp_required": ("nls", "ntr", "ntl", "bnls", "bntr", "bntl", "tron"),
        "bounded": ("blmvm", "bqnls", "bqnkls", "bncg", "bnls", "bntr", "bntl", "tron"),
        "full_hessian": (),
        "xtol": None,
        "strict_bounds": True,
        "distributed": True,
        "gtol_norm": "l2",
        "uses_ftol": False,
        "default_unbounded": "lmvm",
        "default_bounded": "blmvm",
        "case": "lower",
        "bounded_hint": "use a bounded TAO type (blmvm, bqnls, bqnkls, bncg, or bnls, bntr, bntl, tron with "
                        "Hessian-vector products)",
    },
    "pyrol": {
        "known": ("lbfgs", "newton-krylov", "trust-region", "cg"),
        "hessp": ("newton-krylov", "trust-region"),
        "hessp_required": ("newton-krylov",),
        "bounded": ("lbfgs", "trust-region"),
        "full_hessian": (),
        "xtol": None,
        "strict_bounds": True,
        "distributed": True,
        "gtol_norm": "l2",
        "uses_ftol": False,
        "default_unbounded": "lbfgs",
        "default_bounded": "lbfgs",
        "case": "lower",
        "bounded_hint": "use lbfgs, or trust-region (Lin-More) for Hessian-vector products",
    },
    "optax": {
        "known": _OPTAX_FIRST_ORDER + ("lbfgs",) + _OPTAX_PRECOND,
        "hessp": (),
        "hessp_required": (),
        "bounded": _OPTAX_FIRST_ORDER + _OPTAX_PRECOND,
        "full_hessian": (),
        "xtol": None,
        "strict_bounds": True,
        "distributed": False,
        "gtol_norm": "l2",
        "uses_ftol": True,
        "default_unbounded": "adam",
        "default_bounded": "adam",
        "case": "lower",
        "bounded_hint": "use a first-order method (adam, adamw, rmsprop, sgd, shampoo, soap: projected onto the "
                        "bounds)",
    },
}
BACKEND_NAMES = tuple(METHOD_TABLES)

# Each backend's own section of the optimizer spec (optimizer.<backend>), with its defaults. Only the
# selected backend's section may be given; it becomes dimswe's backend_options (backend_options()).
BACKEND_SECTION_DEFAULTS: dict[str, dict[str, Any]] = {
    "scipy": {},
    # PETSc options for TAO (a nested dict or flat 'tao_...' keys; dimswe.optimize_tao.tao_options)
    "tao": {"options": {}},
    # ROL ParameterList entries merged over DIMSWE's, and an optional ROL YAML file
    "pyrol": {"parameters": {}, "parameter_file": None},
    # learning_rate is passed in kwargs; schedule {name, kwargs} replaces it; partition gives
    # segments (coeffs, weights, ic-params, ic, or a segment name) their own {method, kwargs, schedule}
    "optax": {"learning_rate": 1.0e-3, "schedule": None, "clip_norm": None, "kwargs": {}, "partition": None,
              "patience": None},
}

# the optax partition labels each target's segments can have (dimswe.optimize_common.Segment kinds);
# a segment name such as weights:<owner>.weights or ic:<block> is also accepted. Steady segments are
# named after their coefficient (kappa, mu, c), so any label is accepted there, and dimswe checks
# that it matches a segment when the job runs.
PARTITION_KINDS = {"coeffs": ("coeffs", "weights"), "ic-params": ("ic-params",), "ic-field": ("ic",),
                   "coeffs+ic-field": ("coeffs", "weights", "ic"), "steady": ("steady-R", "steady-field")}

# The SciPy tables under their previous names (other code and tests read them)
KNOWN_METHODS = METHOD_TABLES["scipy"]["known"]
# methods that consume Hessian-vector products
HESSP_METHODS = METHOD_TABLES["scipy"]["hessp"]
# HVP methods that cannot run without them
HESSP_REQUIRED_METHODS = METHOD_TABLES["scipy"]["hessp_required"]
# methods that need the full Hessian matrix, which DIMSWE does not provide
FULL_HESSIAN_METHODS = METHOD_TABLES["scipy"]["full_hessian"]
# methods that honour bounds
BOUNDED_METHODS = METHOD_TABLES["scipy"]["bounded"]
# methods that use xtol
XTOL_METHODS = METHOD_TABLES["scipy"]["xtol"]


def method_table(optimizer_spec: dict[str, Any]) -> dict[str, Any]:
    """Return the METHOD_TABLES entry of the spec's backend (scipy for specs written before backends)."""
    backend = optimizer_spec.get("backend", "scipy")
    if backend not in METHOD_TABLES:
        raise ValueError(f"Unknown optimizer.backend {backend!r}; expected one of {', '.join(BACKEND_NAMES)}")
    return METHOD_TABLES[backend]


def normalize_method(table: dict[str, Any], method: str) -> str:
    """Return a method name in its table's case (SciPy's names are upper case, the others lower case)."""
    return method.upper() if table["case"] == "upper" else method.lower()


def resolve_method(optimizer_spec: dict[str, Any], bounded: bool) -> str:
    """Return optimizer.method, or the backend's default for a bounded or unbounded problem if it is null."""
    method = optimizer_spec.get("method")
    if method is not None:
        return method
    table = method_table(optimizer_spec)
    return table["default_bounded"] if bounded else table["default_unbounded"]


def ignores_bounds(optimizer_spec: dict[str, Any], method: str) -> bool:
    """True if the backend would reject (or silently ignore) bounds with this method.

    Mirrors dimswe.optimize_common.resolve_hessp_use: an unbounded HVP method always, and any
    unbounded method on a backend with strict bounds (all but SciPy, whose first-order methods keep
    scipy's warn-and-ignore behaviour).
    """
    table = method_table(optimizer_spec)
    name = normalize_method(table, method)
    return name not in table["bounded"] and (name in table["hessp"] or table["strict_bounds"])


def resolve_backend_paths(optimizer_spec: dict[str, Any], spec_path: Path) -> None:
    """Resolve optimizer.pyrol.parameter_file against the spec's directory (in place); it must exist."""
    section = optimizer_spec.get("pyrol") if optimizer_spec.get("backend") == "pyrol" else None
    if section and isinstance(section.get("parameter_file"), str):
        resolved = resolve_path(section["parameter_file"], spec_path.parent)
        if not resolved.is_file():
            raise ValueError(f"optimizer.pyrol.parameter_file {section['parameter_file']!r} does not exist ({resolved})")
        section["parameter_file"] = str(resolved)


# keys a stage of optimizer.stages may set (section 8.1); the others (check_gradient, checkpoint,
# mass_inverse, weight_decay) describe the job's problem and are set once, at the top level
STAGE_KEYS = ("backend", "method", "gtol", "ftol", "maxiter", "tolerance", "use_hessp", "use_bounds", "xtol",
              *BACKEND_NAMES)


def apply_optimizer_defaults(optimizer: dict[str, Any] | None) -> dict[str, Any]:
    """Return a spec's optimizer section with its defaults, and its stages resolved (section 8.1).

    Without stages, this is _apply_stage_defaults. With optimizer.stages (a non-empty list of
    mappings of STAGE_KEYS), every stage becomes a full optimizer spec: the top-level keys merged
    with the stage's own, and the top-level backend sections as defaults for the stages of that
    backend. Each stage then gets _apply_stage_defaults, and the result is the top-level section
    (with DEFAULT_OPTIMIZER, and without backend sections) plus stages: the resolved stage specs.
    """
    raw = dict(optimizer or {})
    if "stages" not in raw:
        return _apply_stage_defaults(raw)
    stages = raw.pop("stages")
    if not isinstance(stages, list) or not stages or not all(isinstance(stage, dict) for stage in stages):
        raise ValueError("optimizer.stages must be a non-empty list of stage mappings")
    top = {**DEFAULT_OPTIMIZER, **raw}
    sections = {name: top.pop(name) for name in BACKEND_NAMES if name in top}
    resolved = []
    for k, stage in enumerate(stages):
        if "stages" in stage:
            raise ValueError(f"optimizer.stages[{k}] has stages of its own; stages cannot be nested")
        unknown = sorted(set(stage) - set(STAGE_KEYS))
        if unknown:
            raise ValueError(f"optimizer.stages[{k}] has unknown keys {unknown}; a stage may set "
                             f"{', '.join(STAGE_KEYS)} (the other optimizer keys apply to the whole job)")
        merged = {**top, **{key: value for key, value in stage.items() if key not in BACKEND_NAMES}}
        backend = merged["backend"]
        for name in BACKEND_NAMES:
            if name != backend and stage.get(name):
                raise ValueError(f"optimizer.stages[{k}].{name} is set, but the stage's backend is {backend}")
        section = {**(sections.get(backend) or {}), **(stage.get(backend) or {})}
        if section:
            merged[backend] = section
        try:
            resolved.append(_apply_stage_defaults(merged))
        except ValueError as exc:
            raise ValueError(f"optimizer.stages[{k}]: {exc}") from exc
    used = {stage["backend"] for stage in resolved}
    for name, section in sections.items():
        if section and name not in used:
            raise ValueError(f"optimizer.{name} is set, but no stage uses backend {name}")
    return {**top, "stages": resolved}


def optimizer_stages(optimizer_spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the resolved stage specs of an optimizer section (one for a single-stage job)."""
    return list(optimizer_spec.get("stages") or [optimizer_spec])


def _apply_stage_defaults(optimizer: dict[str, Any] | None) -> dict[str, Any]:
    """Return one stage's optimizer section with DEFAULT_OPTIMIZER and the backend section's defaults.

    The selected backend's section (optimizer.<backend>) gets BACKEND_SECTION_DEFAULTS; a section
    of another backend, or an unknown key in the selected one, is an error. A null method is
    resolved here when the backend's default does not depend on bounds (scipy: L-BFGS-B, so specs
    without a backend record L-BFGS-B as before); otherwise when the job knows its bounds.
    """
    merged = {**DEFAULT_OPTIMIZER, **(optimizer or {})}
    table = method_table(merged)
    backend = merged["backend"]
    for other in BACKEND_NAMES:
        if other != backend and merged.get(other):
            raise ValueError(f"optimizer.{other} is set, but optimizer.backend is {backend}; "
                             f"remove it or set optimizer.backend: {other}")
        if other != backend:
            merged.pop(other, None)
    section = merged.get(backend) or {}
    if not isinstance(section, dict):
        raise ValueError(f"optimizer.{backend} must be a mapping")
    unknown = sorted(set(section) - set(BACKEND_SECTION_DEFAULTS[backend]))
    if unknown:
        raise ValueError(f"optimizer.{backend} has unknown keys {unknown}; allowed: "
                         f"{', '.join(BACKEND_SECTION_DEFAULTS[backend]) or 'none'}")
    if BACKEND_SECTION_DEFAULTS[backend]:
        merged[backend] = {**BACKEND_SECTION_DEFAULTS[backend], **section}
    else:
        merged.pop(backend, None)
    if merged["method"] is None and table["default_bounded"] == table["default_unbounded"]:
        merged["method"] = table["default_unbounded"]
    return merged


def backend_options(optimizer_spec: dict[str, Any]) -> dict[str, Any] | None:
    """Return the backend_options passed to dimswe (run_minimize) for the spec's backend section.

    tao: {'options': ...}; pyrol: {'parameters', 'parameter_file'} (unset entries left out);
    optax: {'kwargs': {learning_rate, ...}, 'schedule', 'clip_norm', 'partition', 'patience'}
    (unset entries left out); scipy: None.
    """
    backend = optimizer_spec.get("backend", "scipy")
    section = optimizer_spec.get(backend) or {}
    if backend == "tao":
        return {"options": dict(section.get("options") or {})}
    if backend == "pyrol":
        return {key: section[key] for key in ("parameters", "parameter_file") if section.get(key)}
    if backend == "optax":
        method = optimizer_spec.get("method")
        options: dict[str, Any] = {}
        kwargs = dict(section.get("kwargs") or {})
        kwargs.setdefault("learning_rate", float(section.get("learning_rate", 1.0e-3)))
        # optax's lbfgs takes no learning rate by default (its line search sets the step)
        if method is not None and method.lower() == "lbfgs" and "learning_rate" not in (section.get("kwargs") or {}):
            kwargs.pop("learning_rate")
        options["kwargs"] = kwargs
        for key in ("schedule", "clip_norm", "partition", "patience"):
            if section.get(key) is not None:
                options[key] = section[key]
        return options
    return None


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for parameter optimization."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("optimize_cfg", help="Path to the optimization YAML spec")
    parser.add_argument("--dry-run", action="store_true", help="Validate the spec and print planned jobs")
    parser.add_argument("--skip-existing", action="store_true", help="Skip jobs whose result.yaml already exists")
    parser.add_argument("--only", nargs="*", default=None, help="Only run jobs whose name contains one of these strings")
    parser.add_argument("--check-gradient", action="store_true", help="Run a Taylor test before optimizing")
    return parser.parse_args()


def normalize_parameter_specs(target: str, parameter_specs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize the parameters section of a spec into {path: {initial, bounds, scale, fixed}}.

    Entries may be a mapping or a bare number (the initial value). ``initial`` may be omitted, in
    which case the value from the truth cfg is used, which is mainly useful for fixed entries.
    """
    normalized = {}
    for path, spec in (parameter_specs or {}).items():
        if not isinstance(spec, dict):
            spec = {"initial": spec}
        unknown = set(spec) - {"initial", "bounds", "scale", "fixed"}
        if unknown:
            raise ValueError(f"Parameter '{path}' has unknown keys {sorted(unknown)}")
        entry = {
            "initial": spec.get("initial"),
            "bounds": spec.get("bounds"),
            "scale": spec.get("scale"),
            "fixed": spec.get("fixed", False),
        }
        if entry["fixed"] is not False and entry["fixed"] is not True:
            # `fixed: 3.2` is shorthand for a fixed parameter with that value
            entry["initial"] = entry["fixed"]
            entry["fixed"] = True
        if entry["bounds"] is not None:
            bounds = entry["bounds"]
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError(f"Parameter '{path}' bounds must be [low, high]")
            low = float("-inf") if bounds[0] is None else float(bounds[0])
            high = float("inf") if bounds[1] is None else float(bounds[1])
            if not low <= high:
                raise ValueError(f"Parameter '{path}' bounds must satisfy low <= high")
            entry["bounds"] = [low, high]
        if entry["scale"] is not None and float(entry["scale"]) <= 0:
            raise ValueError(f"Parameter '{path}' scale must be positive")
        normalized[path] = entry
    return normalized


# targets that optimize the discrete initial state, and so may take ic_bounds (section 8.2)
IC_BOUNDS_TARGETS = ("ic-field", "coeffs+ic-field")


def normalize_ic_bounds(target: str, ic_bounds: Any) -> dict[str, list[float]]:
    """Normalize the spec's ic_bounds into {state variable: [low, high]} with infinite bounds for null.

    ic_bounds bounds every dof of a state variable of the initial state (section 8.2 of
    TODO-optimization-backends.md), for example h: [0.0, null]. Only targets that optimize the
    discrete initial state take it (IC_BOUNDS_TARGETS); ic-params bounds its parameters with
    parameters.<name>.bounds instead. Whether the names are state variables of the model is
    checked when the job builds its problem.

    Raises:
        ValueError: ic_bounds with another target, or an entry that is not [low, high] with
            low < high.
    """
    if not ic_bounds:
        return {}
    if target not in IC_BOUNDS_TARGETS:
        raise ValueError(f"ic_bounds bounds the discrete initial state, so it needs target {' or '.join(IC_BOUNDS_TARGETS)}, "
                         f"not {target}" + ("; bound ic-params parameters with parameters.<name>.bounds"
                                            if target == "ic-params" else ""))
    if not isinstance(ic_bounds, dict):
        raise ValueError("ic_bounds must map state variables to [low, high]")
    normalized = {}
    for name, bounds in ic_bounds.items():
        if not isinstance(bounds, list) or len(bounds) != 2 or isinstance(bounds[0], bool) or isinstance(bounds[1], bool):
            raise ValueError(f"ic_bounds.{name} must be [low, high] (null for unbounded)")
        low = -math.inf if bounds[0] is None else float(bounds[0])
        high = math.inf if bounds[1] is None else float(bounds[1])
        if not low < high:
            raise ValueError(f"ic_bounds.{name} must satisfy low < high, got [{low}, {high}]")
        normalized[str(name)] = [low, high]
    return normalized


def target_has_bounds(
    target: str,
    use_bounds: bool,
    parameter_specs: dict[str, dict[str, Any]] | None = None,
    default_bounds: dict[str, tuple[float, float]] | None = None,
    ic_bounds: dict[str, list[float]] | None = None,
) -> bool:
    """Return True if an optimization target passes bounds to scipy.

    - coeffs and coeffs+ic-field: always bounded (the model's coefficient bounds, possibly narrowed
      per parameter) unless use_bounds is false.
    - ic-params: bounded when use_bounds is true and a free parameter has a finite bound, from
      its spec bounds or, when the spec sets none, from default_bounds (the initial condition's
      PARAMETER_BOUNDS, e.g. subsaturation in [0, 1]). At validation time only the spec bounds are
      known, since the workflow cannot import dimswe without Firedrake; Job.build_problem repeats
      the check with the defaults.
    - ic-field: bounded when use_bounds is true and ic_bounds (per state variable, section 8.2 of
      TODO-optimization-backends.md) has a finite bound.
    - steady (elliptic coefficients): bounded when use_bounds is true and a free parameter has spec
      bounds; the model's default coefficient bounds are only known to the job, which resolves a
      null method from the problem's actual bounds.

    Args:
        target: optimization target.
        use_bounds: optimizer.use_bounds.
        parameter_specs: normalized spec parameters ({path: {initial, bounds, scale, fixed}}).
        default_bounds: {path: (low, high)} default bounds of the initial condition.
        ic_bounds: normalized ic_bounds ({state variable: [low, high]}), for ic-field.
    """
    if not use_bounds:
        return False
    if target in ("coeffs", "coeffs+ic-field"):
        return True
    if target == "ic-field":
        return any(math.isfinite(value) for bounds in (ic_bounds or {}).values() for value in bounds)
    if target not in ("ic-params", "steady"):
        return False
    for path, entry in (parameter_specs or {}).items():
        if entry.get("fixed"):
            continue
        bounds = entry.get("bounds")
        if bounds is None:
            bounds = (default_bounds or {}).get(path)
        if bounds is not None and any(math.isfinite(float(value)) for value in bounds):
            return True
    return False


def bounded_method_message(method: str, target: str, backend: str = "scipy") -> str:
    """The error for a method that would ignore the target's bounds (one wording for every target).

    The remedy names the backend's bounded methods (METHOD_TABLES bounded_hint).
    """
    source = ("the model's coefficient bounds" if target in ("coeffs", "coeffs+ic-field")
              else "ic_bounds" if target == "ic-field"
              else "its parameter bounds" if target == "steady"
              else "its parameter bounds (spec bounds, or the initial condition's defaults such as "
                   "initial-conditions.subsaturation in [0, 1])")
    where = "" if backend == "scipy" else f" with optimizer.backend {backend}"
    return (
        f"optimizer.method {method} cannot handle bounds{where}, and the {target} target is bounded by {source}; "
        f"{METHOD_TABLES[backend]['bounded_hint']}, or set optimizer.use_bounds: false "
        "to optimize without bounds"
    )


def merge_ic_bounds(
    names: list[str],
    spec_bounds: dict[str, list[float] | None],
    default_lb: Any,
    default_ub: Any,
) -> tuple[Any, Any]:
    """Combine spec bounds with the initial condition's default bounds for the ic-params target.

    A parameter with spec bounds uses them, and they must lie inside its default bounds (so
    initial-conditions.subsaturation cannot be given [-0.1, 0.1]); otherwise it gets the defaults.

    Args:
        names: dotted parameter paths, in the order of the defaults.
        spec_bounds: {path: [low, high] or None}.
        default_lb, default_ub: default bounds per name (from ParametricInitialCondition.default_bounds).

    Returns:
        (lb, ub) as float numpy arrays.

    Raises:
        ValueError: spec bounds outside the default bounds.
    """
    import numpy as np

    lb = np.array(default_lb, dtype=float)
    ub = np.array(default_ub, dtype=float)
    for k, name in enumerate(names):
        bounds = spec_bounds.get(name)
        if bounds is None:
            continue
        low, high = float(bounds[0]), float(bounds[1])
        if low < lb[k] or high > ub[k]:
            raise ValueError(
                f"Parameter '{name}' bounds [{low}, {high}] lie outside the initial condition's default "
                f"bounds [{lb[k]}, {ub[k]}]"
            )
        lb[k], ub[k] = low, high
    return lb, ub


def check_initial_in_bounds(names: list[str], initial: Any, lb: Any, ub: Any, free: Any) -> None:
    """Check the start point of a bounded target (coeffs and ic-params alike).

    Raises if a free parameter starts outside its bounds, and warns (on rank 0) if one starts exactly
    on a bound: L-BFGS-B projects the gradient onto the bounds, so a parameter on a bound with an
    outward-pointing gradient contributes zero and can make the optimizer stop at once. Fixed
    parameters are not checked (free_mask excludes them).

    Args:
        names: parameter names.
        initial, lb, ub: arrays of initial values and bounds.
        free: boolean array, True for free parameters.

    Raises:
        ValueError: a free parameter starts outside its bounds.
    """
    outside = [name for k, name in enumerate(names) if free[k] and not lb[k] <= initial[k] <= ub[k]]
    if outside:
        raise ValueError(f"Initial values of {outside} lie outside their bounds {list(zip(lb, ub))}")
    on_bound = [name for k, name in enumerate(names) if free[k] and initial[k] in (lb[k], ub[k])]
    if on_bound:
        root_print(f"  warning: {on_bound} start exactly on a bound and may be unable to move; start strictly inside the bounds")


def validate_optimizer_spec(optimizer_spec: dict[str, Any], target: str, parameter_specs: dict[str, dict[str, Any]],
                            ic_bounds: dict[str, list[float]] | None = None) -> None:
    """Validate the optimizer section of a spec: each stage against its backend (section 8.1).

    A job with optimizer.stages validates every resolved stage (validate_stage_spec, with the
    stage's index in the message); a single-stage job is its own one stage. ic_bounds is the
    normalized spec ic_bounds (section 8.2), which makes an ic-field target bounded.
    """
    if "stages" not in optimizer_spec:
        validate_stage_spec(optimizer_spec, target, parameter_specs, ic_bounds)
        return
    for k, stage in enumerate(optimizer_spec["stages"]):
        try:
            validate_stage_spec(stage, target, parameter_specs, ic_bounds)
        except ValueError as exc:
            raise ValueError(f"optimizer.stages[{k}]: {exc}") from exc


def validate_stage_spec(optimizer_spec: dict[str, Any], target: str, parameter_specs: dict[str, dict[str, Any]],
                        ic_bounds: dict[str, list[float]] | None = None) -> None:
    """Validate one stage's optimizer spec (or a single-stage job's) against its backend's method table.

    optimizer_spec must already include the defaults (apply_optimizer_defaults). Raises ValueError
    for an unknown backend or method, methods needing a full Hessian, invalid use_hessp / use_bounds
    / xtol values, HVPs requested for a method that does not use them (or disabled for one that
    requires them), bounds combined with a method that would ignore them (HVP methods on SciPy,
    every unbounded method on the other backends), and invalid backend sections
    (validate_backend_section). A null method is checked as the backend's default for the target.
    With TAO and PyROL, which have no function-value test, an ftol other than the default is
    reported (rank 0) as unused. target is coeffs, ic-params, ic-field or steady.
    """
    table = method_table(optimizer_spec)
    backend = optimizer_spec.get("backend", "scipy")
    use_bounds = optimizer_spec["use_bounds"]
    if not isinstance(use_bounds, bool):
        raise ValueError("optimizer.use_bounds must be true or false")
    bounded = target_has_bounds(target, use_bounds, parameter_specs, ic_bounds=ic_bounds)
    given = optimizer_spec["method"]
    method = resolve_method(optimizer_spec, bounded)
    if not isinstance(method, str) or normalize_method(table, method) not in table["known"]:
        expected = ("the scipy.optimize.minimize methods" if backend == "scipy"
                    else f"the {backend} methods {', '.join(table['known'])}")
        raise ValueError(f"Unknown optimizer.method {given!r}; expected one of {expected}")
    name = normalize_method(table, method)
    if name in table["full_hessian"]:
        raise ValueError(
            f"optimizer.method {method} needs the full Hessian matrix, which DIMSWE does not provide; "
            f"use a Hessian-vector-product method instead: {', '.join(table['hessp'])}"
        )

    use_hessp = optimizer_spec["use_hessp"]
    if use_hessp not in (None, True, False):
        raise ValueError("optimizer.use_hessp must be true, false or null")
    if use_hessp is True and name not in table["hessp"]:
        hint = (f"use one of {', '.join(table['hessp'])}" if table["hessp"]
                else f"the {backend} backend has no such method")
        raise ValueError(f"optimizer.use_hessp is true, but {method} does not use Hessian-vector products; {hint}")
    if use_hessp is False and name in table["hessp_required"]:
        raise ValueError(f"optimizer.method {method} requires Hessian-vector products; do not set optimizer.use_hessp: false")

    if not use_bounds:
        bounded_paths = [path for path, entry in parameter_specs.items() if entry.get("bounds") is not None]
        if bounded_paths:
            raise ValueError(f"Parameters {bounded_paths} set bounds, but optimizer.use_bounds is false, so they would be ignored")
        if ic_bounds:
            raise ValueError(f"ic_bounds bounds {sorted(ic_bounds)}, but optimizer.use_bounds is false, so it would be ignored")
    if bounded and ignores_bounds(optimizer_spec, method):
        raise ValueError(bounded_method_message(method, target, backend))

    # null defers the choice to the timestepper (dimswe.optimize_common.resolve_checkpoint)
    if optimizer_spec["checkpoint"] is not None and optimizer_spec["checkpoint"] not in CHECKPOINT_MODES:
        raise ValueError(f"optimizer.checkpoint must be null or one of {', '.join(CHECKPOINT_MODES)}, "
                         f"not {optimizer_spec['checkpoint']!r}")

    if optimizer_spec.get("inner_product", "l2") not in INNER_PRODUCTS:
        raise ValueError(f"optimizer.inner_product must be one of {', '.join(INNER_PRODUCTS)}, "
                         f"not {optimizer_spec.get('inner_product')!r}")

    if optimizer_spec["mass_inverse"] not in MASS_INVERSE_MODES:
        raise ValueError(f"optimizer.mass_inverse must be one of {', '.join(MASS_INVERSE_MODES)}, "
                         f"not {optimizer_spec['mass_inverse']!r}")

    from workflows.learned import validate_weight_decay

    validate_weight_decay(optimizer_spec.get("weight_decay", 0.0))

    xtol = optimizer_spec["xtol"]
    if xtol is not None:
        if isinstance(xtol, bool) or not isinstance(xtol, (int, float)) or xtol <= 0:
            raise ValueError("optimizer.xtol must be a positive number or null")
        if table["xtol"] is not None and name not in table["xtol"]:
            raise ValueError(f"optimizer.xtol is only used by {', '.join(table['xtol'])}, not {method}")

    ftol = optimizer_spec.get("ftol")
    # null is allowed where ftol is unused (TAO, PyROL)
    if not (ftol is None and not table["uses_ftol"]) and (isinstance(ftol, bool) or not isinstance(ftol, (int, float))
                                                          or ftol < 0):
        raise ValueError("optimizer.ftol must be a nonnegative number")
    if not table["uses_ftol"] and ftol not in (None, DEFAULT_OPTIMIZER["ftol"]):
        root_print(f"  warning: optimizer.ftol is not used by the {backend} backend, which stops on its gradient "
                   "(gtol), step (xtol) and iteration (maxiter) tests only; result.yaml records ftol: null")
    validate_backend_section(optimizer_spec, target, name)


def _check_positive(value: Any, what: str, integer: bool = False) -> None:
    """Raise ValueError unless value is a positive number (an integer if integer is set)."""
    kinds = (int,) if integer else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or value <= 0:
        raise ValueError(f"{what} must be a positive {'integer' if integer else 'number'}")


def check_optax_schedule(schedule: Any, what: str) -> None:
    """Check an optax schedule entry {name, kwargs}: the name must be a function of optax.schedules.

    optax is imported for this (it needs no Firedrake); without it the optax backend cannot run,
    so that is an error naming the extra to install.
    """
    if schedule is None:
        return
    if not isinstance(schedule, dict) or set(schedule) - {"name", "kwargs"} or "name" not in schedule:
        raise ValueError(f"{what} must be {{name: <optax.schedules function>, kwargs: {{...}}}}")
    if not isinstance(schedule.get("kwargs") or {}, dict):
        raise ValueError(f"{what}.kwargs must be a mapping")
    try:
        import optax
    except ImportError as exc:
        raise ValueError("optimizer.backend optax needs optax: pip install 'dimswe[optax]'") from exc
    if not callable(getattr(optax.schedules, str(schedule["name"]), None)):
        raise ValueError(f"{what}.name {schedule['name']!r} is not a function of optax.schedules")


def validate_backend_section(optimizer_spec: dict[str, Any], target: str, method: str) -> None:
    """Check the selected backend's section (optimizer.<backend>) for the target and method.

    - tao: options is a mapping and does not set tao_type (the method is optimizer.method);
    - pyrol: parameters is a mapping and parameter_file a path or null;
    - optax: learning_rate, clip_norm and patience are positive; kwargs is a mapping without
      learning_rate (use optax.learning_rate); schedule names a function of optax.schedules;
      partition labels are segment kinds of the target (PARTITION_KINDS) or segment names of
      those kinds (weights:<owner>.weights, ic:<block>), and each entry's method is a first-order
      optax method; lbfgs takes no schedule, partition or clip_norm; decoupled weight decay (adamw,
      or a nonzero weight_decay of shampoo/soap) cannot be combined with optimizer.weight_decay,
      which would decay the weights twice.
    """
    backend = optimizer_spec.get("backend", "scipy")
    section = optimizer_spec.get(backend) or {}
    if backend == "tao":
        options = section.get("options") or {}
        if not isinstance(options, dict):
            raise ValueError("optimizer.tao.options must be a mapping of PETSc options")
        if "tao_type" in options or "type" in (options.get("tao") or {}):
            raise ValueError("optimizer.tao.options sets the TAO type; choose it with optimizer.method")
    elif backend == "pyrol":
        if not isinstance(section.get("parameters") or {}, dict):
            raise ValueError("optimizer.pyrol.parameters must be a mapping of ROL parameters")
        if section.get("parameter_file") is not None and not isinstance(section["parameter_file"], str):
            raise ValueError("optimizer.pyrol.parameter_file must be a path or null")
    elif backend == "optax":
        _check_positive(section.get("learning_rate"), "optimizer.optax.learning_rate")
        if section.get("clip_norm") is not None:
            _check_positive(section["clip_norm"], "optimizer.optax.clip_norm")
        if section.get("patience") is not None:
            _check_positive(section["patience"], "optimizer.optax.patience", integer=True)
        kwargs = section.get("kwargs") or {}
        if not isinstance(kwargs, dict):
            raise ValueError("optimizer.optax.kwargs must be a mapping")
        if "learning_rate" in kwargs:
            raise ValueError("set the learning rate with optimizer.optax.learning_rate, not in optimizer.optax.kwargs")
        check_optax_schedule(section.get("schedule"), "optimizer.optax.schedule")
        partition = section.get("partition") or {}
        if not isinstance(partition, dict):
            raise ValueError("optimizer.optax.partition must map segment labels to {method, kwargs, schedule}")
        if method == "lbfgs":
            for key in ("schedule", "partition", "clip_norm"):
                if section.get(key):
                    raise ValueError(f"optax lbfgs does not take optimizer.optax.{key}")
        kinds = PARTITION_KINDS.get(target, ())
        transforms = [(method, kwargs)]
        for label, entry in partition.items():
            kind = str(label).split(":", 1)[0]
            if target != "steady" and kind not in kinds:
                raise ValueError(f"optimizer.optax.partition label {label!r} matches no segment of the {target} target; "
                                 f"use one of {', '.join(kinds)}, or a segment name such as "
                                 f"{kinds[-1] if kinds else 'coeffs'}:<name>")
            entry = entry or {}
            if not isinstance(entry, dict) or set(entry) - {"method", "kwargs", "schedule"}:
                raise ValueError(f"optimizer.optax.partition.{label} must be {{method, kwargs, schedule}}")
            entry_method = str(entry.get("method", method)).lower()
            if entry_method not in _OPTAX_FIRST_ORDER + _OPTAX_PRECOND:
                raise ValueError(f"optimizer.optax.partition.{label}.method must be one of "
                                 f"{', '.join(_OPTAX_FIRST_ORDER + _OPTAX_PRECOND)}")
            check_optax_schedule(entry.get("schedule"), f"optimizer.optax.partition.{label}.schedule")
            transforms.append((entry_method, entry.get("kwargs") or {}))
        if float(optimizer_spec.get("weight_decay", 0.0)) > 0.0:
            for name, entry_kwargs in transforms:
                if name == "adamw" or (name in _OPTAX_PRECOND and float(entry_kwargs.get("weight_decay", 0.0)) > 0.0):
                    raise ValueError(f"optax {name} applies its own (decoupled) weight decay; with optimizer.weight_decay "
                                     "the weights would be decayed twice; use one or the other")


def load_spec(path: Path) -> dict[str, Any]:
    """Load, default and validate an optimization spec."""
    spec = load_yaml(path)
    spec["_source_path"] = str(path)
    spec.setdefault("optimization_name", path.stem)
    spec.setdefault("normalize", True)
    spec.setdefault("overrides", {})
    spec["optimizer"] = apply_optimizer_defaults(spec.get("optimizer"))
    for stage in optimizer_stages(spec["optimizer"]):
        resolve_backend_paths(stage, path)
    truth = spec.get("truth") or {}
    truth.setdefault("mode", "per-run")
    spec["truth"] = truth
    target = spec.get("target")
    validate_target_and_losses(target, spec.get("losses", []), truth["mode"])
    if "window" not in spec or "num_steps" not in spec["window"]:
        raise ValueError("window.num_steps is required")
    spec["window"].setdefault("start_index", 0)
    if target in ("ic-field", "ic-params", "coeffs+ic-field") and spec["window"]["start_index"] != 0:
        raise ValueError("Initial-condition targets must use window.start_index 0")
    spec["parameters"] = normalize_parameter_specs(target, spec.get("parameters"))
    from workflows.learned import normalize_model_changes, normalize_network_specs

    spec["model_changes"] = normalize_model_changes(spec.get("model_changes"))
    spec["networks"] = normalize_network_specs(spec.get("networks"))
    # the coeffs target can train network weights alone; whether the model has any is only known
    # from the truth cfg, so check_spec_against_truth checks that something is free
    learned = target in ("coeffs", "coeffs+ic-field") and bool(spec["model_changes"]["blocks"] or spec["networks"]
                                                              or spec["model_changes"]["overrides"])
    coefficient_entries = {path: entry for path, entry in spec["parameters"].items()
                           if not path.startswith("initial-conditions.")}

    if target in ("coeffs", "ic-params") and not spec["parameters"] and not learned:
        raise ValueError(f"Target '{target}' needs a parameters section")
    if (target in ("coeffs", "ic-params") and spec["parameters"] and not learned
            and all(entry["fixed"] for entry in spec["parameters"].values())):
        raise ValueError("At least one parameter must be free")
    # coeffs+ic-field optimizes coefficients or network weights next to the state; whether the
    # model has networks is only known from the truth cfg (check_spec_against_truth)
    if (target == "coeffs+ic-field" and not learned
            and not any(not entry["fixed"] for entry in coefficient_entries.values())):
        raise ValueError("Target 'coeffs+ic-field' needs a free coefficient or a trained network; "
                         "to optimize the initial state alone use target ic-field")
    # parameter kinds are checked against each truth cfg in check_spec_against_truth
    for parameter_path in spec["parameters"]:
        if not parameter_path.count(".") == 1:
            raise ValueError(f"Parameter '{parameter_path}' must be a two-level dotted path")
        if target == "coeffs" and parameter_path.startswith("initial-conditions."):
            raise ValueError("Initial-condition parameters cannot be optimized with the coeffs target")
        if target in ("ic-field", "ic-params") and not parameter_path.startswith("initial-conditions."):
            raise ValueError(f"Target '{target}' parameters must be initial-condition parameters")
    if target in ("ic-field", "coeffs+ic-field"):
        for path, entry in spec["parameters"].items():
            if path.startswith("initial-conditions.") and (entry["bounds"] is not None or entry["scale"] is not None
                                                           or entry["fixed"]):
                raise ValueError(f"{target} initial-condition parameters only set the initial guess; "
                                 f"bounds/scale/fixed are not used ('{path}')")
    spec["ic_bounds"] = normalize_ic_bounds(target, spec.get("ic_bounds"))
    validate_optimizer_spec(spec["optimizer"], target, spec["parameters"], spec["ic_bounds"])
    return spec


def check_spec_against_truth(spec: dict[str, Any], truth_parameters: dict[str, Any]) -> None:
    """Check that the optimized parameters exist in a truth cfg and have the expected kind.

    The checks use the model cfg, which is the truth cfg with the spec's model_changes (and, for
    the active components, its overrides), so the parameters of learned blocks added by
    model_changes are found. Learned components also get their networks resolved, and their
    optimizer settings (weight decay needs network weights) checked.
    """
    from workflows.learned import (
        apply_model_changes,
        check_learned_optimizer,
        coefficient_sections,
        resolve_networks,
    )

    model_parameters = apply_model_changes(truth_parameters, spec.get("model_changes"))
    paths = list(spec["parameters"])
    check_paths_exist(model_parameters, paths, f"truth cfg (with model_changes) for '{spec['optimization_name']}'")
    check_paths_exist(
        model_parameters,
        [path for path in spec["overrides"] if not path.startswith("output.")],
        "optimization overrides",
    )
    # the model actually used for optimization, i.e. after overrides
    effective = deep_copy_parameters(model_parameters)
    for path, value in spec["overrides"].items():
        set_by_dotted_path(effective, path, value)
    for path in paths:
        kind = classify_parameter(path, model_parameters)
        # coeffs+ic-field takes both: coefficients, and initial-condition parameters seeding the guess
        expected = ("coeff" if spec["target"] == "coeffs" else "ic" if spec["target"] != "coeffs+ic-field"
                    else "ic" if path.startswith("initial-conditions.") else "coeff")
        if kind != expected:
            raise ValueError(f"'{path}' is a '{kind}' parameter, but target '{spec['target']}' needs '{expected}'")
        if expected == "coeff":
            section = path.split(".")[0]
            if section not in coefficient_sections(effective):
                raise ValueError(f"Coefficient '{path}' belongs to inactive forcing term '{section}'")
    networks = resolve_networks(spec, effective)
    check_learned_optimizer(spec["optimizer"], effective)
    if spec["target"] in ("coeffs", "coeffs+ic-field"):
        free_coefficients = [path for path, entry in spec["parameters"].items()
                             if not entry["fixed"] and not path.startswith("initial-conditions.")]
        free_networks = [block for block, entry in networks.items() if entry["free"]]
        if not free_coefficients and not free_networks:
            raise ValueError("At least one parameter or network must be free")


def plan_jobs(spec: dict[str, Any], truth_runs: list[dict[str, Any]], output_dir: Path) -> list[dict[str, Any]]:
    """Expand a spec into one job per (truth group, loss) with its observation schedule."""
    window = spec["window"]
    if spec["truth"]["mode"] == "joint":
        groups = [{"name": spec["truth"].get("label", "joint"), "runs": truth_runs}]
    else:
        groups = [{"name": run["run_name"], "runs": [run]} for run in truth_runs]

    jobs = []
    for group in groups:
        reference = group["runs"][0]["parameters"]
        for run in group["runs"]:
            check_spec_against_truth(spec, run["parameters"])
            for key in ("dt", "num_steps"):
                if run["parameters"]["timestepping"][key] != reference["timestepping"][key]:
                    raise ValueError("Jointly optimized truth runs must share timestepping settings")
            if run["parameters"]["output"]["output_freq"] != reference["output"]["output_freq"]:
                raise ValueError("Jointly optimized truth runs must share output.output_freq")
        output_freq = reference["output"]["output_freq"]
        available = reference["timestepping"]["num_steps"] // output_freq + 1
        for loss in spec["losses"]:
            schedule = build_observation_schedule(
                loss, window["start_index"], window["num_steps"], output_freq, available
            )
            label = loss_label(loss)
            job_name = f"{format_value_for_name(group['name'])}__{label}"
            jobs.append(
                {
                    "name": job_name,
                    "group": group["name"],
                    "truth_runs": group["runs"],
                    "loss": loss,
                    "loss_label": label,
                    "schedule": schedule,
                    "job_dir": output_dir / job_name,
                }
            )
    return jobs


def describe_job(job: dict[str, Any]) -> str:
    """Return a human-readable summary of a planned job."""
    schedule = job["schedule"]
    return (
        f"{job['name']}: truth={[run['run_name'] for run in job['truth_runs']]} "
        f"loss={job['loss_label']} blocks={len(schedule['block_start_indices'])}x{schedule['block_steps']} steps "
        f"observations={schedule['obs_steps']}"
    )


def resolve_parameter_values(spec: dict[str, Any], truth_parameters: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """Return initial values, bounds, scales and free flags for the given dotted paths.

    Paths that are not listed in the spec keep their truth value and are held fixed.
    """
    from workflows.common import get_by_dotted_path

    resolved = {}
    for path in names:
        entry = spec["parameters"].get(path)
        truth_value = float(get_by_dotted_path(truth_parameters, path))
        if entry is None:
            resolved[path] = {"initial": truth_value, "bounds": None, "scale": None, "free": False}
            continue
        initial = truth_value if entry["initial"] is None else float(entry["initial"])
        resolved[path] = {
            "initial": initial,
            "bounds": entry["bounds"],
            "scale": entry["scale"],
            "free": not entry["fixed"],
        }
    return resolved


# cumulative evaluation counters recorded per iteration in history.csv; they come after the
# existing columns so consumers that read columns by name (or position) are unaffected
HISTORY_COUNTERS = ("nfev", "njev", "nhvp")


class History:
    """Collect optimizer iterations and write them as CSV.

    Each row holds the iteration, loss, gradient norm and parameter values. If a problem is given
    (an object with nfev / njev / nhvp counters, normally the ReducedProblem), the cumulative
    numbers of objective, gradient and Hessian-vector-product evaluations so far are appended,
    which shows the cost per iteration of first- versus second-order methods.

    networks, for models with trained network weights, lists (block, start, stop, initial) for
    each network: its slice of the parameter vector after the named coefficients and its initial
    weights. Each network then gets the columns <block>.weights_norm and <block>.weights_change
    (||theta|| and ||theta - theta0||) instead of one column per weight. In a multi-stage job
    (dimswe.optimize_common.run_minimize_stages calls set_stage), a last column stage holds the
    stage index; iteration numbers continue across stages. state_size counts the initial-state
    dofs that follow the parameters in a coeffs+ic-field vector (this rank's); they are not recorded.
    """

    def __init__(self, names: list[str] | None, problem: Any = None, networks: list[tuple] | None = None,
                 state_size: int = 0):
        self.names = names
        self.problem = problem
        self.networks = networks or []
        # rank-local initial-state dofs after the parameters (coeffs+ic-field), not recorded
        self.state_size = state_size
        self.rows: list[dict[str, Any]] = []
        # the current stage of a multi-stage job (set_stage); None for a single-stage job
        self.stage: int | None = None

    def set_stage(self, stage: int) -> None:
        """Record that the following iterations belong to stage (0-based); adds the stage column."""
        self.stage = stage

    def __call__(self, iteration: int, x_full: Any, fun_value: float | None, grad_norm: float | None) -> None:
        row: dict[str, Any] = {
            "iteration": iteration,
            "loss": float("nan") if fun_value is None else fun_value,
            "grad_norm": float("nan") if grad_norm is None else grad_norm,
        }
        if self.names is not None:
            # the weights of trained networks follow the named coefficients
            expected = len(self.names) + sum(stop - start for _, start, stop, _ in self.networks) + self.state_size
            if len(x_full) != expected:
                raise ValueError(f"History expected {expected} parameter values, got {len(x_full)}")
            for name, value in zip(self.names, x_full[:len(self.names)], strict=True):
                row[name] = float(value)
        for block, start, stop, initial in self.networks:
            import numpy as np

            theta = np.asarray(x_full[start:stop], dtype=float)
            row[f"{block}.weights_norm"] = float(np.linalg.norm(theta))
            row[f"{block}.weights_change"] = float(np.linalg.norm(theta - np.asarray(initial, dtype=float)))
        if self.problem is not None:
            for counter in HISTORY_COUNTERS:
                row[counter] = int(getattr(self.problem, counter, 0))
        if self.stage is not None:
            row["stage"] = self.stage
        self.rows.append(row)
        root_print(f"  iteration {iteration}: loss={row['loss']:.6e} |grad|={row['grad_norm']:.3e}")


class Job:
    """One optimization: a model on the truth mesh, its truth data, objective and optimizer."""

    def __init__(self, spec: dict[str, Any], job: dict[str, Any]):
        from dimswe.logger import EmptyLogger
        from dimswe.optimize_common import Lagrangian_ODEConstrainedOptimization
        from dimswe.timestepping import get_timestepper
        from workflows.losses import build_data_blocks, build_objective, needed_output_indices
        from workflows.opt_helpers import (
            build_model,
            enable_coefficients,
            load_truth_run,
            optimization_solver_parameters,
            output_time,
            truth_states_on_model,
        )

        self.spec = spec
        self.job = job
        self.target = spec["target"]
        self.schedule = job["schedule"]
        truth_runs = job["truth_runs"]

        from workflows.learned import apply_model_changes, resolve_networks

        # the model setup comes from the (first) truth run, so dt and discretization match the truth;
        # model_changes turn it into the model being trained (learned components)
        self.truth_parameters = truth_runs[0]["parameters"]
        parameters = apply_model_changes(self.truth_parameters, spec.get("model_changes"))
        for path, value in spec["overrides"].items():
            set_by_dotted_path(parameters, path, value)
        if self.target in ("coeffs", "coeffs+ic-field"):
            enable_coefficients(parameters, [path for path in spec["parameters"]
                                             if not path.startswith("initial-conditions.")])
        self.parameters = parameters
        self.networks = resolve_networks(spec, parameters)
        # filled by build_problem for models with network weights
        self.layout: list[dict[str, Any]] = []
        self.history_networks: list[tuple] = []
        self.initial_weights = None

        indices = needed_output_indices(self.schedule)
        loaded_runs = [load_truth_run(run["checkpoint"], indices) for run in truth_runs]
        self.mesh = loaded_runs[0][0]
        self.model = build_model(parameters, self.mesh)
        self.truth_states = [
            truth_states_on_model(self.model, mesh, loaded["xn0"], prefix=f"truth{r}")
            for r, (mesh, loaded) in enumerate(loaded_runs)
        ]
        start_times = [
            [output_time(run["parameters"], self.model, index) for index in self.schedule["block_start_indices"]]
            for run in truth_runs
        ]
        data_blocks, t_blocks = build_data_blocks(self.schedule, self.truth_states, start_times)
        self.objective = build_objective(self.model, self.schedule, data_blocks, t_blocks, spec["normalize"])

        self.timestepper = get_timestepper(parameters, self.model, EmptyLogger(), optimization_solver_parameters(spec["optimizer"]["mass_inverse"]))
        self.dt = parameters["timestepping"]["dt"]
        self.coeff, self.coeff_sub, _ = self.model.get_coeff_var("coeff")
        self.model.set_coeffs(parameters, self.coeff_sub)
        self.timestepper.set_coeff(self.coeff)
        self.optimizer = Lagrangian_ODEConstrainedOptimization(self.model, self.timestepper, self.objective, self.dt,
                                                               checkpoint=spec["optimizer"]["checkpoint"])
        self.optimizer.verbose = False

    def build_problem(self) -> tuple[Any, list[str] | None, dict[str, Any]]:
        """Build the ReducedProblem, the parameter names, and the resolved parameter values.

        - coeffs: the coefficients and network weights (coefficient_arrays);
        - ic-params: the initial condition's parameters, through a ParametricInitialCondition;
        - ic-field: the discrete initial state (ic_field_arrays);
        - coeffs+ic-field: [coefficients, network weights, initial state] (section 8.3 of
          TODO-optimization-backends.md), the driver's opt_type 'coeffs+ics'.

        The names are the coefficient (or ic-params parameter) names, None for ic-field; the
        initial-condition parameters seeding an ic-field guess are kept in ic_guess_resolved.
        """
        import numpy as np

        if self.target == "coeffs":
            names, resolved, initial, lb, ub, scale, free, weight_mask = self.coefficient_arrays()
            problem = self.optimizer.reduced_problem(
                initial, opt_type="coeffs", bounds=(lb, ub), scaling_factors=scale, free_mask=free
            )
            self.add_weight_decay(problem, weight_mask, initial)
            return problem, names, resolved

        if self.target == "ic-params":
            from dimswe.optimize_common import ParametricInitialCondition

            names = list(self.spec["parameters"])
            ic_names = [name.split(".", 1)[1] for name in names]
            resolved = resolve_parameter_values(self.spec, self.parameters, names)
            initial = np.array([resolved[name]["initial"] for name in names])
            self.ic_map = ParametricInitialCondition(self.model, self.parameters, ic_names)
            free = np.array([resolved[name]["free"] for name in names])
            scale = np.array([
                resolved[name]["scale"] if resolved[name]["scale"] is not None else (abs(resolved[name]["initial"]) or 1.0)
                for name in names
            ], dtype=float)
            bounds = self.ic_params_bounds(names, resolved, initial, free)
            problem = self.optimizer.reduced_problem(
                initial, opt_type="ic-params", coeffs0=self.coeff, ic_map=self.ic_map,
                bounds=bounds, scaling_factors=scale, free_mask=free,
            )
            return problem, names, resolved

        ic_initial, ic_scale, ic_bounds = self.ic_field_arrays()
        if self.target == "ic-field":
            problem = self.optimizer.reduced_problem(ic_initial, opt_type="ics", coeffs0=self.coeff,
                                                     scaling_factors=ic_scale, bounds=ic_bounds)
            return problem, None, self.ic_guess_resolved

        # coeffs+ic-field: [coefficients, network weights, initial state]; the state is free, and
        # unbounded unless ic_bounds says otherwise
        names, resolved, initial, lb, ub, scale, free, weight_mask = self.coefficient_arrays()
        self.parameter_size = initial.size
        if ic_bounds is None:
            ic_bounds = (np.full(ic_initial.size, -np.inf), np.full(ic_initial.size, np.inf))
        initial = np.concatenate([initial, ic_initial])
        problem = self.optimizer.reduced_problem(
            initial, opt_type="coeffs+ics",
            bounds=(np.concatenate([lb, ic_bounds[0]]), np.concatenate([ub, ic_bounds[1]])),
            scaling_factors=np.concatenate([scale, ic_scale]),
            free_mask=np.concatenate([free, np.ones(ic_initial.size, dtype=bool)]),
        )
        self.add_weight_decay(problem, np.concatenate([weight_mask, np.zeros(ic_initial.size, dtype=bool)]), initial)
        return problem, names, resolved

    def coefficient_arrays(self) -> tuple:
        """Return the coefficient part of the problem: (names, resolved, initial, lb, ub, scale, free, weight_mask).

        The coefficients are the model's (coefficient_paths), with spec values, bounds and
        scales; the network weights follow them (append_network_weights). weight_mask marks the
        trained weights, for weight decay.
        """
        import numpy as np

        from workflows.opt_helpers import coefficient_paths

        names = coefficient_paths(self.model)
        resolved = resolve_parameter_values(self.spec, self.parameters, names)
        initial = np.array([resolved[name]["initial"] for name in names], dtype=float)
        model_lb, model_ub = self.model.get_coeff_bounds()
        lb = np.array(model_lb, dtype=float)
        ub = np.array(model_ub, dtype=float)
        for k, name in enumerate(names):
            if resolved[name]["bounds"] is not None:
                lb[k], ub[k] = resolved[name]["bounds"]
        # dtype: a model whose only parameters are network weights has no named coefficients
        free = np.array([resolved[name]["free"] for name in names], dtype=bool)
        # with optimizer.use_bounds false the bounds are never passed to scipy, so the start
        # point need not lie inside them
        if self.spec["optimizer"]["use_bounds"]:
            check_initial_in_bounds(names, initial, lb, ub, free)
        # fixed coefficients are excluded by free_mask, so their bounds must just contain them
        lb[~free] = np.minimum(lb[~free], initial[~free])
        ub[~free] = np.maximum(ub[~free], initial[~free])
        scale = np.array([
            resolved[name]["scale"] if resolved[name]["scale"] is not None else (abs(resolved[name]["initial"]) or 1.0)
            for name in names
        ], dtype=float)
        weight_mask = np.zeros(len(names), dtype=bool)
        if self.model.has_network_weights():
            initial, lb, ub, scale, free, weight_mask = self.append_network_weights(
                initial, lb, ub, scale, free)
        return names, resolved, initial, lb, ub, scale, free, weight_mask

    def add_weight_decay(self, problem: Any, weight_mask: Any, initial: Any) -> None:
        """Add optimizer.weight_decay on the trained network weights (no-op without any)."""
        if weight_mask.any():
            from workflows.learned import add_weight_decay

            add_weight_decay(problem, weight_mask, initial[weight_mask], float(self.spec["optimizer"]["weight_decay"]))

    def ic_field_arrays(self) -> tuple:
        """Return the initial-state part of the problem: (initial, scale, bounds or None).

        The guess is the analytic initial condition with the spec's initial-condition parameter
        values (kept in ic_guess_resolved), projected onto ic_bounds when the spec sets them; the
        scaling is per state variable (each dof divided by its variable's largest truth magnitude),
        times the L2 factors with optimizer.inner_product: auto or diagonal (l2_scaling).
        """
        from dimswe.numpy_helpers import create_flattened_numpy_arr_from_mixed_function
        from workflows.opt_helpers import parameters_with_values, per_variable_scaling, project_initial_state

        names = [path for path in self.spec["parameters"] if path.startswith("initial-conditions.")]
        self.ic_guess_resolved = resolve_parameter_values(self.spec, self.parameters, names)
        guess_parameters = parameters_with_values(
            self.parameters, {name: self.ic_guess_resolved[name]["initial"] for name in names}
        )
        self.initial_guess_state = project_initial_state(self.model, guess_parameters, "x0_guess")
        initial = create_flattened_numpy_arr_from_mixed_function(self.initial_guess_state).copy()
        scale = per_variable_scaling(self.model, self.truth_states[0][self.schedule["block_start_indices"][0]][0])
        if self.spec["optimizer"].get("inner_product", "l2") != "l2":
            # the L2 inner product (lumped mass for auto, mass diagonal for diagonal), as a
            # scaling (section 3.7)
            scale = scale * self.l2_scaling(initial.size)
        bounds = None
        if self.spec.get("ic_bounds") and self.spec["optimizer"]["use_bounds"]:
            bounds = self.ic_field_bounds(initial.size)
            initial = self.project_onto_ic_bounds(initial, bounds)
        return initial, scale, bounds

    def l2_scaling(self, size: int) -> Any:
        """Return the L2 factors of the state dofs, repeated for every block of a size-dof vector.

        dimswe.optimize_common.l2_scaling on the model's state space with its own dx, for
        optimizer.inner_product (auto: the lumped mass, lumped_l2_scaling; diagonal: the diagonal
        of the consistent mass, diagonal_l2_scaling): multiplied into the scaling factors, the
        optimizer's Euclidean inner product becomes the L2 inner product of the (per-variable
        scaled) fields.
        """
        import numpy as np

        from dimswe.optimize_common import l2_scaling

        x, _, _ = self.model.get_x_var("l2_layout")
        factors = l2_scaling(x, self.spec["optimizer"].get("inner_product", "l2"), self.model.spaces.dx)
        if factors.size == 0 or size % factors.size:
            raise ValueError(f"the ic-field vector ({size} dofs) is not a whole number of states ({factors.size} dofs)")
        return np.tile(factors, size // factors.size)

    def ic_field_bounds(self, size: int) -> tuple[Any, Any]:
        """Return the (lb, ub) arrays of ic_bounds over the ic-field vector (section 8.2).

        Each listed state variable's dofs (dimswe.optimize_common.ic_component_slices) get its
        bounds, in every data block of the vector; the other variables are unbounded.

        Raises:
            ValueError: a name in ic_bounds is not a state variable of the model.
        """
        import numpy as np

        from dimswe.optimize_common import ic_component_slices

        slices = ic_component_slices(self.model)
        unknown = sorted(set(self.spec["ic_bounds"]) - set(slices))
        if unknown:
            raise ValueError(f"ic_bounds names {unknown}, which are not state variables of the model; "
                             f"its state variables are {', '.join(slices)}")
        block_size = max(piece.stop for piece in slices.values()) if slices else 0
        if block_size == 0 or size % block_size:
            raise ValueError(f"the ic-field vector ({size} dofs) is not a whole number of states ({block_size} dofs)")
        lb, ub = np.full(size, -np.inf), np.full(size, np.inf)
        for start in range(0, size, block_size):
            for name, (low, high) in self.spec["ic_bounds"].items():
                piece = slice(start + slices[name].start, start + slices[name].stop)
                lb[piece], ub[piece] = low, high
        self.ic_slices = slices
        return lb, ub

    def project_onto_ic_bounds(self, initial: Any, bounds: tuple[Any, Any]) -> Any:
        """Project the initial guess onto ic_bounds, and record (and warn about) the dofs moved.

        The number of dofs moved, over all ranks, is kept in ic_bounds_projected_dofs for
        result.yaml; rank 0 prints a warning when it is not zero.
        """
        import numpy as np
        from mpi4py import MPI

        projected = np.clip(initial, bounds[0], bounds[1])
        moved = int(np.count_nonzero(projected != initial))
        self.ic_bounds_projected_dofs = int(self.mesh.comm.allreduce(moved, op=MPI.SUM))
        if self.ic_bounds_projected_dofs:
            root_print(f"  warning: the initial guess lies outside ic_bounds at {self.ic_bounds_projected_dofs} dof(s); "
                       "they were projected onto the bounds")
        return projected

    def ic_bounds_report(self, state: Any, x_opt: Any) -> dict[str, Any]:
        """Describe the optimal initial state against ic_bounds, per bounded state variable.

        For every bounded variable: the global min and max of its dofs, how many dofs lie on the
        lower and upper bound (to a relative 1e-12, the round-off of the scaling), and, for densities, the domain minima of <dens>_cellmean and (on
        box cells) <dens>_cellmin (dimswe.positivity). A dof bound bounds the field pointwise only
        where the basis is nonnegative (P0, P1/Q1, Bernstein); with higher-order nodal spaces the
        field can dip below a lower bound between dofs, which the cellmin shows.
        """
        import numpy as np
        from mpi4py import MPI

        from dimswe.positivity import CellPositivity

        comm = self.mesh.comm
        report: dict[str, Any] = {}
        x_opt = np.asarray(x_opt, dtype=float)
        block_size = max(piece.stop for piece in self.ic_slices.values())
        for name, (low, high) in self.spec["ic_bounds"].items():
            values = np.concatenate([x_opt[start + self.ic_slices[name].start:start + self.ic_slices[name].stop]
                                     for start in range(0, x_opt.size, block_size)])
            report[name] = {
                "bounds": [low, high],
                "min": comm.allreduce(float(values.min()) if values.size else np.inf, op=MPI.MIN),
                "max": comm.allreduce(float(values.max()) if values.size else -np.inf, op=MPI.MAX),
                # on a bound up to round-off: the optimizer's scaled variable z = x / scale is on
                # the bound exactly, and x = z * scale need not reproduce it to the last bit
                "dofs_at_lower": int(comm.allreduce(int(np.count_nonzero(np.abs(values - low) <= 1e-12 * max(1.0, abs(low)))),
                                                    op=MPI.SUM)) if math.isfinite(low) else 0,
                "dofs_at_upper": int(comm.allreduce(int(np.count_nonzero(np.abs(values - high) <= 1e-12 * max(1.0, abs(high)))),
                                                    op=MPI.SUM)) if math.isfinite(high) else 0,
            }
        # the model's variable set (workflow models are built without statistics objects)
        dynamics = getattr(self.model, "dynamics", None)
        variableset = getattr(dynamics, "vars", None) or getattr(dynamics, "variableset", None)
        densities = [name for name in self.spec["ic_bounds"] if name in getattr(variableset, "density_names", [])]
        if densities:
            positivity = CellPositivity(self.model.spaces, variableset, densities, self.model.spaces.dx)
            _, x_sub, _ = state
            positivity.create(x_sub)
            positivity.compute()
            for statistic, value in positivity.domain_extrema().items():
                density = statistic.split("_cell", 1)[0]
                if statistic.endswith("_min"):
                    report[density][statistic[len(density) + 1:]] = float(value)
        return report


    def append_network_weights(self, initial: Any, lb: Any, ub: Any, scale: Any, free: Any) -> tuple:
        """Append the network weights to the coefficient arrays of the coeffs problem.

        The parameter vector is [coefficients, weights] (dimswe.dynamics); the weights are
        unbounded, scaled by networks.<block>.scale, and free unless networks.<block>.fixed.
        Returns the extended (initial, lb, ub, scale, free) and the mask of trained weights.
        """
        import numpy as np

        from workflows.learned import network_layout

        self.layout = network_layout(self.model)
        theta = np.asarray(self.model.get_numpy_weights(), dtype=float)
        self.initial_weights = theta.copy()
        w_free = np.zeros(theta.size, dtype=bool)
        w_scale = np.ones(theta.size)
        ncoeff = len(initial)
        for entry in self.layout:
            block = entry["block"]
            piece = slice(entry["offset"], entry["offset"] + entry["size"])
            w_free[piece] = self.networks[block]["free"]
            w_scale[piece] = self.networks[block]["scale"]
            self.history_networks.append((block, ncoeff + piece.start, ncoeff + piece.stop, theta[piece].copy()))
        weight_mask = np.concatenate([np.zeros(ncoeff, dtype=bool), w_free])
        return (np.concatenate([initial, theta]), np.concatenate([lb, np.full(theta.size, -np.inf)]),
                np.concatenate([ub, np.full(theta.size, np.inf)]), np.concatenate([scale, w_scale]),
                np.concatenate([free, w_free]), weight_mask)

    def ic_params_bounds(self, names: list[str], resolved: dict[str, Any], initial: Any, free: Any) -> tuple[Any, Any] | None:
        """Bounds of the ic-params target: spec bounds inside the initial condition's defaults (§4a).

        With optimizer.use_bounds false, or when no free parameter has a finite bound, the problem
        is unbounded (None), as before. Otherwise this checks the start point
        (check_initial_in_bounds) and repeats the method-against-bounds check of
        validate_optimizer_spec with the default bounds now known, so a second-order method that
        would ignore them fails before the job starts.

        Args:
            names: dotted parameter paths.
            resolved: resolve_parameter_values output.
            initial: initial parameter values (array).
            free: boolean array of free parameters.

        Returns:
            (lb, ub) arrays, or None for an unbounded problem.
        """
        import numpy as np

        optimizer_spec = self.spec["optimizer"]
        default_lb, default_ub = self.ic_map.default_bounds()
        defaults = {name: (default_lb[k], default_ub[k]) for k, name in enumerate(names)}
        # spec bounds must lie inside the defaults even when use_bounds is false (validation then
        # already rejects spec bounds, so only the defaults are left)
        lb, ub = merge_ic_bounds(names, {name: resolved[name]["bounds"] for name in names}, default_lb, default_ub)
        if not target_has_bounds("ic-params", optimizer_spec["use_bounds"], self.spec["parameters"], defaults):
            return None
        # a null method resolves to the backend's bounded default, which handles the bounds; every
        # stage of a multi-stage job is checked
        for stage in optimizer_stages(optimizer_spec):
            method = resolve_method(stage, True)
            if stage["use_bounds"] and ignores_bounds(stage, method):
                raise ValueError(bounded_method_message(method, "ic-params", stage.get("backend", "scipy")))
        check_initial_in_bounds(names, initial, lb, ub, free)
        # fixed parameters are excluded by free_mask, so their bounds must just contain them
        lb[~free] = np.minimum(lb[~free], initial[~free])
        ub[~free] = np.maximum(ub[~free], initial[~free])
        return lb, ub


def run_taylor_test(problem: Any, job_dir: Path) -> dict[str, Any]:
    """Run a Taylor test of the reduced gradient in a fixed random direction."""
    import numpy as np
    from mpi4py import MPI

    from dimswe.optimize_common import taylor_test

    # a fixed seed gives the same direction on every rank for replicated parameters; for a
    # distributed vector (ic-field) each rank draws its own entries, which is still a fixed
    # direction, and taylor_test takes the global dot product
    direction = np.random.default_rng(1234).standard_normal(problem.z0.size)
    eps, remainders, rates = taylor_test(problem, direction)
    result = {"eps": eps, "remainders": remainders, "rates": rates, "expected_rate": 2.0}
    root_print(f"  Taylor test rates (expect ~2): {np.round(rates, 3).tolist()}")
    if MPI.COMM_WORLD.Get_rank() == 0:
        dump_yaml(to_builtin(result), job_dir / "taylor-test.yaml")
    return result


def initial_gradient_report(problem: Any, names: list[str] | None, networks: list[tuple] | None = None) -> dict[str, Any]:
    """Evaluate the loss and gradient at the starting point and describe them.

    The evaluation is memoized by the ReducedProblem, so the optimizer reuses it at no extra cost.
    Gradient components are in the scaled optimizer variables (value / scale). grad_norm (2-norm)
    and grad_max (max-norm) are taken over the whole vector, on every rank, when it is distributed
    (ReducedProblem.global_norm / global_max_abs). Trained networks (History's networks entries)
    are reported by the norm of their gradient part, and a problem with several segments by each
    segment's global 2-norm (segment_gradient_norms; for coeffs+ic-field the coefficients, each
    network and the initial state).
    """
    import numpy as np

    loss = problem.fun(problem.z0)
    gradient = np.asarray(problem.jac(problem.z0), dtype=float)
    # problems without global reductions (test doubles) are serial
    global_norm = getattr(problem, "global_norm", lambda v: float(np.linalg.norm(v)))
    global_max = getattr(problem, "global_max_abs", lambda v: float(np.max(np.abs(v))) if v.size else 0.0)
    report: dict[str, Any] = {
        "loss": float(loss),
        "grad_norm": float(global_norm(gradient)),
        "grad_max": float(global_max(gradient)),
    }
    if names is not None:
        # the gradient over the full parameter vector, zero on fixed entries
        full = np.zeros(len(problem.free_mask))
        full[np.asarray(problem.free_mask, dtype=bool)] = gradient
        report["gradient"] = {name: float(full[k]) for k, name in enumerate(names) if problem.free_mask[k]}
        for block, start, stop, _ in networks or []:
            if np.any(problem.free_mask[start:stop]):
                report.setdefault("network_gradient_norm", {})[block] = float(np.linalg.norm(full[start:stop]))
    # the global 2-norm of each segment's part (coefficients, each network, each initial-state
    # block), when the problem has more than one segment
    segments = getattr(problem, "segments", None)
    if segments is not None and len(segments) > 1:
        report["segment_gradient_norms"] = {name: float(value) for name, value in problem.segment_norms(gradient).items()}
    root_print(f"  initial loss {report['loss']:.6e}, |grad| {report['grad_norm']:.3e}, max |grad_i| {report['grad_max']:.3e}")
    for name, value in report.get("gradient", {}).items():
        root_print(f"    dJ/d({name}/scale) = {value:.3e}")
    for block, value in report.get("network_gradient_norm", {}).items():
        root_print(f"    |dJ/d({block} weights/scale)| = {value:.3e}")
    for name, value in report.get("segment_gradient_norms", {}).items():
        root_print(f"    |dJ/d({name})| = {value:.3e}")
    return report


ZERO_GRADIENT_MESSAGE = (
    "The loss gradient is exactly zero at the initial guess, although the loss is {loss:.6e}, so "
    "the optimizer cannot move. The loss does not depend on the free parameters there. For "
    "threewayphysics this usually means a threshold is never crossed in the training window: rain "
    "only forms where cloud water exceeds qprecip, so if it never does, gamma_r and qprecip have no "
    "effect. Use a longer training window (window.num_steps), an initial guess closer to the truth "
    "(for example a smaller initial qprecip), or check that the parameters are active in the model."
)


def optimizer_gtol(optimizer_spec: dict[str, Any], report: dict[str, Any]) -> float:
    """Return the gtol passed to the backend, scaled by the initial gradient for relative tolerances.

    A relative gtol is a fraction of the initial gradient in the norm of the backend's gradient
    test (METHOD_TABLES gtol_norm): its largest component for SciPy (max-norm), its 2-norm for
    TAO, PyROL and optax.
    """
    gtol = float(optimizer_spec["gtol"])
    tolerance = optimizer_spec.get("tolerance", "relative")
    if tolerance == "absolute":
        return gtol
    if tolerance != "relative":
        raise ValueError("optimizer.tolerance must be 'relative' or 'absolute'")
    norm = method_table(optimizer_spec)["gtol_norm"]
    return gtol * (report["grad_max"] if norm == "max" else report["grad_norm"])


def true_values(job: dict[str, Any], names: list[str]) -> dict[str, float] | None:
    """Return the truth parameter values of a job (None for joint jobs whose runs differ).

    Parameters that the truth cfg does not have (those of a learned block added by
    model_changes) have no true value and are left out.
    """
    from workflows.common import get_by_dotted_path, has_dotted_path

    names = [name for name in names
             if all(has_dotted_path(run["parameters"], name) for run in job["truth_runs"])]
    if len(job["truth_runs"]) != 1:
        values = {}
        for name in names:
            run_values = {float(get_by_dotted_path(run["parameters"], name)) for run in job["truth_runs"]}
            if len(run_values) != 1:
                return None
            values[name] = run_values.pop()
        return values
    return {name: float(get_by_dotted_path(job["truth_runs"][0]["parameters"], name)) for name in names}


# backend-specific fields of a backend's result, recorded in result.yaml under optimizer.backend_result
BACKEND_RESULT_FIELDS = ("tao_type", "tao_reason", "pyrol_method", "optax_method", "best_iteration", "fun_last",
                         "gnorm", "snorm")


def optimizer_summary(optimizer_spec: dict[str, Any], result: Any, problem: Any, gtol: float) -> dict[str, Any]:
    """Return the optimizer section of result.yaml.

    Contains the resolved optimizer spec (backend, the method actually used, use_hessp,
    use_bounds, xtol, and the backend's section) and the outcome: the backend's success, status and
    message, the gtol actually used, the number of optimizer iterations, and the problem's counts
    of actual objective, gradient and Hessian-vector-product evaluations (nfev, njev, nhvp;
    memoized repeats are not counted). hessp_used records whether HVPs were passed to the backend,
    since use_hessp: null resolves per method. ftol is null for backends that do not use it (TAO,
    PyROL). backend_result holds the backend's own result fields (BACKEND_RESULT_FIELDS), when
    there are any. Results written before HVP support lack nhvp and hessp_used, and results
    written before backends lack backend; readers should default them to 0, false and scipy.
    """
    summary_spec = {"backend": "scipy", **optimizer_spec}
    if not method_table(summary_spec)["uses_ftol"]:
        summary_spec["ftol"] = None
    extra = {key: getattr(result, key) for key in BACKEND_RESULT_FIELDS if hasattr(result, key)}
    summary = {
        **summary_spec,
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "gtol_used": gtol,
        "nit": int(getattr(result, "nit", -1)),
        "nfev": int(problem.nfev),
        "njev": int(problem.njev),
        "nhvp": int(getattr(problem, "nhvp", 0)),
        "hessp_used": bool(getattr(result, "hessp_used", False)),
    }
    if extra:
        summary["backend_result"] = extra
    return summary


def run_job(spec: dict[str, Any], job: dict[str, Any], check_gradient: bool) -> None:
    """Run one optimization job and write its outputs."""
    import numpy as np
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.Get_rank()
    # serial backends keep the whole vector on every rank, but the ic-field vector is distributed
    # (dimswe.optimize_common.require_layout_supported backs this up); every stage is checked
    # before the job starts, so a multi-stage run never fails halfway
    serial = [stage.get("backend", "scipy") for stage in optimizer_stages(spec["optimizer"])
              if not method_table(stage)["distributed"]]
    backend = serial[0] if serial else None
    if spec["target"] in IC_BOUNDS_TARGETS and serial and MPI.COMM_WORLD.Get_size() > 1:
        raise RuntimeError(
            f"The {spec['target']} target with optimizer.backend {backend} is serial only: {backend} treats the rank-local "
            "initial state as the whole optimization vector. Run it with 1 MPI rank, use a parallel backend "
            "(optimizer.backend: tao or pyrol), or use the ic-params target."
        )
    job_dir = job["job_dir"]
    if rank == 0:
        job_dir.mkdir(parents=True, exist_ok=True)
        job_spec = {key: value for key, value in spec.items() if not key.startswith("_")}
        job_spec.update({
            "source_cfg": spec["_source_path"],
            "job_name": job["name"],
            "truth_run_dirs": [str(run["run_dir"]) for run in job["truth_runs"]],
            "loss": job["loss"],
            "schedule": job["schedule"],
        })
        dump_yaml(to_builtin(job_spec), job_dir / "optimize.cfg")
    MPI.COMM_WORLD.barrier()

    root_print(f"Job: {describe_job(job)}")
    state = Job(spec, job)
    problem, names, resolved = state.build_problem()

    if check_gradient or spec["optimizer"]["check_gradient"]:
        run_taylor_test(problem, job_dir)

    report = initial_gradient_report(problem, names, state.history_networks)
    if report["grad_max"] == 0.0:
        raise RuntimeError(ZERO_GRADIENT_MESSAGE.format(loss=report["loss"]))

    # coeffs+ic-field: the state follows the parameters in the vector, and History ignores it
    state_size = problem.x0_full.size - state.parameter_size if hasattr(state, "parameter_size") else 0
    history = History(names, problem=problem, networks=state.history_networks, state_size=state_size)
    # the checkpoint mode actually used (null in the spec resolves per timestepper) is recorded
    x_opt, result, optimizer_section, stages = run_optimizer(
        state.optimizer.optimize, problem, spec["optimizer"], report, history,
        recorded={"checkpoint": state.optimizer.checkpoint})
    optimize_seconds = optimizer_section.pop("optimize_seconds")
    initial_loss = history.rows[0]["loss"] if history.rows else float("nan")
    final_loss = float(result.fun)

    summary: dict[str, Any] = {
        "created_at": timestamp_utc(),
        "job_name": job["name"],
        "target": spec["target"],
        "loss": job["loss"],
        "loss_label": job["loss_label"],
        "truth_runs": [run["run_name"] for run in job["truth_runs"]],
        "truth_run_dirs": [str(run["run_dir"]) for run in job["truth_runs"]],
        "window": spec["window"],
        "schedule": job["schedule"],
        "normalize": spec["normalize"],
        "optimizer": optimizer_section,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "optimize_seconds": optimize_seconds,
        "initial_gradient": report,
        "mpi_world_size": MPI.COMM_WORLD.Get_size(),
    }

    optimal_parameters = deep_copy_parameters(state.parameters)
    initial_parameters = deep_copy_parameters(state.parameters)
    if names is not None:
        initial_values = {name: resolved[name]["initial"] for name in names}
        optimal_values = {name: float(value) for name, value in zip(names, x_opt[:len(names)], strict=True)}
        summary["parameters"] = {
            name: {
                "initial": initial_values[name],
                "optimal": optimal_values[name],
                "free": resolved[name]["free"],
            }
            for name in names
        }
        truths = true_values(job, names)
        if truths is not None:
            for name in truths:
                entry = summary["parameters"][name]
                entry["true"] = truths[name]
                entry["abs_error"] = abs(entry["optimal"] - truths[name])
                entry["rel_error"] = entry["abs_error"] / abs(truths[name]) if truths[name] != 0 else float("nan")
                entry["initial_abs_error"] = abs(entry["initial"] - truths[name])
        for name, value in optimal_values.items():
            set_by_dotted_path(optimal_parameters, name, value)
        for name, value in initial_values.items():
            set_by_dotted_path(initial_parameters, name, value)
        if state.layout:
            summary["networks"] = write_network_weights(state, x_opt[len(names):], job_dir,
                                                        initial_parameters, optimal_parameters)
            if stages:
                write_stage_weights(state, stages, len(names), job_dir)
    if spec["target"] in IC_BOUNDS_TARGETS:
        # ic-field and coeffs+ic-field: write the optimized initial state (the end of the vector),
        # and record which IC parameters seeded the guess
        from dimswe.numpy_helpers import set_mixed_function_from_flattened_array
        from workflows.opt_helpers import OPTIMAL_IC_NAME, save_state

        x_state = np.asarray(x_opt)[getattr(state, "parameter_size", 0):]
        summary["initial_guess_parameters"] = {name: entry["initial"] for name, entry in state.ic_guess_resolved.items()}
        x0_opt, x0_opt_sub, _ = state.model.get_x_var(OPTIMAL_IC_NAME)
        set_mixed_function_from_flattened_array(x0_opt, x_state)
        save_state(job_dir / "optimal_ic.h5", state.mesh, x0_opt, OPTIMAL_IC_NAME)
        save_state(job_dir / "initial_guess_ic.h5", state.mesh, state.initial_guess_state, OPTIMAL_IC_NAME)
        summary["optimal_ic"] = str(job_dir / "optimal_ic.h5")
        if getattr(state, "ic_slices", None) is not None:
            summary["ic_bounds"] = {"projected_dofs": state.ic_bounds_projected_dofs,
                                    "variables": state.ic_bounds_report((x0_opt, x0_opt_sub, None), x_state)}
        summary["initial_guess_ic"] = str(job_dir / "initial_guess_ic.h5")
        for name, entry in state.ic_guess_resolved.items():
            set_by_dotted_path(initial_parameters, name, entry["initial"])

    if stages:
        summary["stages"] = [{key: value for key, value in entry.items() if key != "x_full"} for entry in stages]
    # the trained model relative to the truth cfg, which validate.py applies again
    summary["model_changes"] = spec.get("model_changes") or {"overrides": {}, "blocks": {}}

    if rank == 0:
        write_csv(job_dir / "history.csv", history.rows)
        dump_yaml(to_builtin(optimal_parameters), job_dir / "optimal.cfg")
        dump_yaml(to_builtin(initial_parameters), job_dir / "initial_guess.cfg")
        dump_yaml(to_builtin(summary), job_dir / "result.yaml")
    MPI.COMM_WORLD.barrier()


def stage_kwargs(stage: dict[str, Any], problem: Any, report: dict[str, Any]) -> dict[str, Any]:
    """Return the run_minimize keyword arguments of one resolved stage spec, and its gtol.

    A null method resolves to the backend's default for the problem's bounds (as run_minimize
    does), and a relative gtol to a fraction of the job's initial gradient in the stage's norm
    (optimizer_gtol), so "relative to the start" means the same in every stage (section 8.1).
    """
    bounded = bool(stage["use_bounds"]) and problem.reduced_bounds() is not None
    return {
        "backend": stage.get("backend", "scipy"),
        "method": resolve_method(stage, bounded),
        "gtol": optimizer_gtol(stage, report),
        # ftol may be null for backends without a function-value test, which ignore it
        "ftol": float(stage["ftol"] or 0.0),
        "maxiter": int(stage["maxiter"]),
        "use_hessp": stage["use_hessp"],
        "use_bounds": bool(stage["use_bounds"]),
        "xtol": None if stage["xtol"] is None else float(stage["xtol"]),
        "backend_options": backend_options(stage),
    }


def run_optimizer(optimize: Any, problem: Any, optimizer_spec: dict[str, Any], report: dict[str, Any],
                  history: History, recorded: dict[str, Any] | None = None) -> tuple:
    """Run a job's optimizer, one stage or several, and return what result.yaml records about it.

    A single-stage job runs optimize (the driver's optimize, which calls run_minimize) with
    use_hessp=optimizer_spec["use_hessp"], use_bounds=bool(optimizer_spec["use_bounds"]) and
    optimizer_spec["xtol"] as resolved by stage_kwargs. A job with optimizer.stages runs
    dimswe.optimize_common.run_minimize_stages on the same problem (section 8.1): history gets a
    stage column and continued iteration numbers.

    recorded holds entries recorded in the optimizer section in place of the spec's (the
    checkpoint mode actually used). Returns (x_opt, result, optimizer section, stages):
    the optimizer section is optimizer_summary's, plus optimize_seconds (the optimizer's wall
    time, which the caller moves to the top of result.yaml); for a multi-stage job its backend and
    method name the chain ('optax+tao', 'adam+bntr'), nit is the total and hessp_used whether any
    stage used HVPs, and stages is the list of per-stage entries (run_minimize_stages's, with
    each stage's resolved spec and gtol_used); None for a single-stage job.
    """
    from dimswe.optimize_common import run_minimize_stages

    recorded = recorded or {}
    stages = optimizer_stages(optimizer_spec)
    arguments = [stage_kwargs(stage, problem, report) for stage in stages]
    # wall time of the optimizer loop alone (excluding setup, the gradient report and output), so
    # first- and second-order methods can be compared by cost as well as by evaluation counts
    start_time = time.perf_counter()
    if "stages" not in optimizer_spec:
        kwargs = arguments[0]
        x_opt, result = optimize(None, callback=history, return_result=True, problem=problem, **kwargs)
        seconds = time.perf_counter() - start_time
        section = optimizer_summary({**optimizer_spec, **recorded, "method": kwargs["method"]}, result, problem,
                                    kwargs["gtol"])
        entries = None
    else:
        x_opt, result = run_minimize_stages(problem, arguments, callback=history)
        seconds = time.perf_counter() - start_time
        entries = [{**stage, **entry, "gtol_used": kwargs["gtol"]}
                   for stage, entry, kwargs in zip(stages, result.stages, arguments, strict=True)]
        last = {**stages[-1], **recorded, "method": arguments[-1]["method"]}
        section = optimizer_summary(last, result, problem, arguments[-1]["gtol"])
        top = {key: value for key, value in optimizer_spec.items() if key != "stages"}
        section.update({**top, **recorded,
                        "backend": "+".join(entry["backend"] for entry in entries),
                        "method": "+".join(entry["method"] for entry in entries),
                        "nit": sum(entry["nit"] for entry in entries),
                        "hessp_used": any(entry["hessp_used"] for entry in entries),
                        "nstages": len(entries)})
        # per-stage settings and outcomes are in the stages entries
        for key in ("ftol", "gtol", "gtol_used", "maxiter", "xtol", "use_hessp", *BACKEND_NAMES):
            section.pop(key, None)
        section.pop("backend_result", None)
    section["optimize_seconds"] = seconds
    root_print(f"  finished: {result.message} after {section['nit']} iteration(s)")
    root_print(f"  evaluations: nfev={problem.nfev} njev={problem.njev} nhvp={problem.nhvp} "
               f"(backend {section['backend']}, method {section['method']})")
    if section["nit"] == 0:
        root_print(
            "  warning: the optimizer stopped without taking a step; see initial_gradient in "
            "result.yaml, and consider a tighter gtol or optimizer.tolerance: relative"
        )
    return x_opt, result, section, entries


def write_stage_weights(state: Job, stages: list[dict[str, Any]], ncoeff: int, job_dir: Path) -> None:
    """Write each network's weights after every stage of a multi-stage job (section 8.1).

    The files are weights/stage<k>__<block>.npz (k from 0), next to the initial and optimal ones,
    and each stage entry gets weights_files: {block: path}.
    """
    import numpy as np

    from workflows.learned import save_weights

    directory = Path(job_dir).resolve() / "weights"
    for k, entry in enumerate(stages):
        files = {item["block"]: str(directory / f"stage{k}__{item['block']}.npz") for item in state.layout}
        save_weights(state.layout, np.asarray(entry["x_full"][ncoeff:], dtype=float), files)
        entry["weights_files"] = files


def write_network_weights(state: Job, optimal_weights: Any, job_dir: Path,
                          initial_parameters: dict[str, Any], optimal_parameters: dict[str, Any]) -> dict[str, Any]:
    """Write a job's initial and optimal network weights and point the cfgs at them.

    Each network's weights go to weights/{initial,optimal}__<block>.npz (with the network
    configuration, as dimswe.ml.networks.save_params writes them); initial_guess.cfg and
    optimal.cfg get the matching <block>.weights_file. Returns the networks section of
    result.yaml: per block the number of weights, whether they were trained, the two files and
    the norms of the weights and of their change.
    """
    import numpy as np

    from workflows.learned import save_weights, weight_file_paths

    optimal_weights = np.asarray(optimal_weights, dtype=float)
    paths = weight_file_paths(job_dir, [entry["block"] for entry in state.layout])
    save_weights(state.layout, state.initial_weights, {block: files["initial"] for block, files in paths.items()})
    save_weights(state.layout, optimal_weights, {block: files["optimal"] for block, files in paths.items()})
    networks = {}
    for entry in state.layout:
        block = entry["block"]
        piece = slice(entry["offset"], entry["offset"] + entry["size"])
        initial_parameters[block]["weights_file"] = paths[block]["initial"]
        optimal_parameters[block]["weights_file"] = paths[block]["optimal"]
        networks[block] = {
            "n_params": entry["size"],
            "free": state.networks[block]["free"],
            "scale": state.networks[block]["scale"],
            "initial_weights_file": paths[block]["initial"],
            "optimal_weights_file": paths[block]["optimal"],
            "initial_norm": float(np.linalg.norm(state.initial_weights[piece])),
            "optimal_norm": float(np.linalg.norm(optimal_weights[piece])),
            "change_norm": float(np.linalg.norm(optimal_weights[piece] - state.initial_weights[piece])),
        }
        root_print(f"  {block}: {entry['size']} weights, |theta - theta0| = {networks[block]['change_norm']:.3e}")
    return networks


def load_steady_spec(path: Path) -> dict[str, Any]:
    """Load and default a steady-state spec (elliptic truth runs; see workflows/steady_state.py)."""
    from workflows.steady_state import validate_steady_spec

    spec = load_yaml(path)
    spec["_source_path"] = str(path)
    spec.setdefault("optimization_name", path.stem)
    spec.setdefault("overrides", {})
    spec["optimizer"] = apply_optimizer_defaults(spec.get("optimizer"))
    for stage in optimizer_stages(spec["optimizer"]):
        resolve_backend_paths(stage, path)
    spec["truth"] = {"mode": "per-run", **(spec.get("truth") or {})}
    validate_steady_spec(spec)
    # the optimizer against its backend, with the spec bounds (the model's default coefficient
    # bounds are only known to the job, where dimswe checks again)
    parameters = {path: (entry if isinstance(entry, dict) else {"initial": entry})
                  for path, entry in (spec.get("parameters") or {}).items()}
    validate_optimizer_spec(spec["optimizer"], "steady", parameters)
    return spec


def is_steady_state_spec(spec_path: Path) -> tuple[bool, list[dict[str, Any]]]:
    """Resolve the truth runs and tell whether they are time-invariant (elliptic) runs.

    Time-invariant truth runs route the optimization to workflows/steady_state.py (one truth
    solve, no time window). Mixing elliptic and time-dependent truth runs is an error.
    """
    from workflows.steady_state import is_time_invariant_cfg

    raw = load_yaml(spec_path)
    truth_runs = resolve_truth_runs(raw.get("truth") or {}, spec_path.parent)
    kinds = {is_time_invariant_cfg(run["parameters"]) for run in truth_runs}
    if len(kinds) > 1:
        raise ValueError("truth runs mix time-invariant (elliptic) and time-dependent models")
    return kinds.pop(), truth_runs


def main() -> None:
    """Validate the spec, plan jobs, and run each optimization.

    Elliptic truth runs are optimized as steady-state problems (workflows/steady_state.py);
    everything else goes through the time-dependent path below.
    """
    args = parse_args()
    spec_path = resolve_path(args.optimize_cfg)
    steady, truth_runs = is_steady_state_spec(spec_path)
    if steady:
        from workflows.steady_state import plan_steady_jobs, run_steady_job

        spec = load_steady_spec(spec_path)
        run_one = run_steady_job
        output_root = resolve_runs_root(spec.get("output_root", "runs/optimizations"))
        output_dir = output_root / spec["optimization_name"]
        jobs = plan_steady_jobs(spec, truth_runs, output_dir)
    else:
        spec = load_spec(spec_path)
        run_one = run_job
        output_root = resolve_runs_root(spec.get("output_root", "runs/optimizations"))
        output_dir = output_root / spec["optimization_name"]
        jobs = plan_jobs(spec, truth_runs, output_dir)
    if args.only:
        jobs = [job for job in jobs if any(token in job["name"] for token in args.only)]

    root_print(f"Optimization '{spec['optimization_name']}' target={spec['target']}"
               f"{' (steady state)' if steady else ''} -> {output_dir}")
    for job in jobs:
        root_print(f"  planned {describe_job(job) if not steady else job['name']}")
    if args.dry_run:
        return

    from mpi4py import MPI

    failures = []
    for job in jobs:
        if args.skip_existing and (job["job_dir"] / "result.yaml").exists():
            root_print(f"Skipping existing job {job['name']}")
            continue
        try:
            run_one(spec, job, args.check_gradient)
        except Exception as exc:  # pragma: no cover - defensive error reporting
            error_text = f"{type(exc).__name__}: {exc}"
            # the job summary below only carries the message, so print the full traceback from the
            # failing rank (not root_print: the root rank may not be the one that failed)
            print(f"[rank {MPI.COMM_WORLD.Get_rank()}] job {job['name']} failed:\n{traceback.format_exc()}", flush=True)
        else:
            error_text = None
        errors = [text for text in MPI.COMM_WORLD.allgather(error_text) if text]
        if errors:
            failures.append((job["name"], errors[0]))
            root_print(f"Job failed: {job['name']}: {errors[0]}")
    if failures:
        raise RuntimeError(f"{len(failures)} optimization job(s) failed: {failures}")


if __name__ == "__main__":
    main()
