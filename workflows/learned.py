"""Learned components (dimswe.ml) in the optimization workflow (plans/jax-nn-plan.md section 6).

A learned component is a cfg block whose model part has network weights:

- ``neural_hamiltonian``: active when ``model.hamiltonian`` is ``tswe-nn`` or ``mtswe-nn``;
- ``neuralthreewayphysics``: active when it is listed in ``model.forcing_terms``.

The optimization spec describes the model being trained relative to the truth cfg, and the
networks to train:

.. code-block:: yaml

    model_changes:              # applied to the truth cfg, for optimization and validation
      overrides: {model.hamiltonian: tswe-nn}
      blocks:
        neural_hamiltonian: {energy_part: internal, hidden: [16, 16], residual_scale: 1.0e-3}
    networks:                   # optional; by default every active network is trained (coeffs)
      neural_hamiltonian: {scale: 1.0}      # or {fixed: true}

Unlike the spec's ``overrides`` (optimization only, as before), ``model_changes`` are recorded in
result.yaml and applied again by validate.py, since the validation runs must use the trained
model. The trained weights are written to ``<job>/weights/{initial,optimal}__<block>.npz`` and
set as the block's ``weights_file`` in initial_guess.cfg and optimal.cfg.

The spec functions here are pure Python (dry runs and tests need no Firedrake); the model-side
helpers import Firedrake and JAX lazily.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from workflows.common import check_paths_exist, set_by_dotted_path

HAMILTONIAN_BLOCK = "neural_hamiltonian"
PHYSICS_BLOCK = "neuralthreewayphysics"
LEARNED_BLOCKS = (HAMILTONIAN_BLOCK, PHYSICS_BLOCK)
LEARNED_HAMILTONIAN_SUFFIX = "-nn"


# ---------------------------------------------------------------------------------------------
# Spec (pure Python)
# ---------------------------------------------------------------------------------------------

def active_learned_blocks(parameters: dict[str, Any]) -> list[str]:
    """Return the learned blocks a cfg activates, in parameter-vector order.

    The model orders its parameter owners as the Hamiltonian, then the forcing terms in
    model.forcing_terms order, and the network weights follow that order.
    """
    model = parameters.get("model", {})
    blocks = []
    if str(model.get("hamiltonian", "")).endswith(LEARNED_HAMILTONIAN_SUFFIX):
        blocks.append(HAMILTONIAN_BLOCK)
    blocks += [term for term in model.get("forcing_terms", []) or [] if term == PHYSICS_BLOCK]
    return blocks


def coefficient_sections(parameters: dict[str, Any]) -> list[str]:
    """Return the cfg sections whose entries can be model coefficients in this cfg.

    These are the active forcing terms and, with a learned Hamiltonian, its block.
    """
    sections = list(parameters.get("model", {}).get("forcing_terms", []) or [])
    if HAMILTONIAN_BLOCK in active_learned_blocks(parameters):
        sections.insert(0, HAMILTONIAN_BLOCK)
    return sections


def normalize_model_changes(changes: Any) -> dict[str, dict[str, Any]]:
    """Normalize the spec's model_changes into {'overrides': {...}, 'blocks': {...}}."""
    changes = changes or {}
    if not isinstance(changes, dict):
        raise ValueError("model_changes must be a mapping with 'overrides' and/or 'blocks'")
    unknown = set(changes) - {"overrides", "blocks"}
    if unknown:
        raise ValueError(f"model_changes has unknown keys {sorted(unknown)}; use 'overrides' and 'blocks'")
    overrides = dict(changes.get("overrides") or {})
    blocks = dict(changes.get("blocks") or {})
    for name, block in blocks.items():
        if not isinstance(block, dict):
            raise ValueError(f"model_changes.blocks.{name} must be a mapping (a whole cfg block)")
    return {"overrides": overrides, "blocks": blocks}


def apply_model_changes(truth_parameters: dict[str, Any], changes: dict[str, Any] | None) -> dict[str, Any]:
    """Return a copy of a truth cfg with model_changes applied: whole blocks first, then overrides.

    Blocks replace (or add) top-level sections; override paths must exist after the blocks are
    added (so an override can also change an entry of a new block).
    """
    changes = normalize_model_changes(changes)
    parameters = copy.deepcopy(truth_parameters)
    for name, block in changes["blocks"].items():
        parameters[name] = copy.deepcopy(block)
    check_paths_exist(parameters, list(changes["overrides"]), "model_changes.overrides")
    for path, value in changes["overrides"].items():
        set_by_dotted_path(parameters, path, copy.deepcopy(value))
    return parameters


def normalize_network_specs(networks: Any) -> dict[str, dict[str, Any]]:
    """Normalize the spec's networks section into {block: {'fixed': bool, 'scale': float}}."""
    normalized = {}
    for block, entry in (networks or {}).items():
        entry = {} if entry is None else entry
        if not isinstance(entry, dict):
            raise ValueError(f"networks.{block} must be a mapping, such as {{}} or {{fixed: true}}")
        unknown = set(entry) - {"fixed", "scale"}
        if unknown:
            raise ValueError(f"networks.{block} has unknown keys {sorted(unknown)}; use 'fixed' and 'scale'")
        if block not in LEARNED_BLOCKS:
            raise ValueError(f"networks.{block}: not a learned component; use one of {list(LEARNED_BLOCKS)}")
        fixed = entry.get("fixed", False)
        if not isinstance(fixed, bool):
            raise ValueError(f"networks.{block}.fixed must be true or false")
        scale = float(entry.get("scale", 1.0))
        if scale <= 0:
            raise ValueError(f"networks.{block}.scale must be positive")
        normalized[block] = {"fixed": fixed, "scale": scale}
    return normalized


def resolve_networks(spec: dict[str, Any], model_parameters: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return {block: {'free': bool, 'scale': float}} for every active learned block.

    The coeffs and coeffs+ic-field targets train every active network unless
    networks.<block>.fixed is set; the initial-condition targets (ic-params, ic-field) keep the
    weights fixed and reject trained networks.
    """
    active = active_learned_blocks(model_parameters)
    specs = spec.get("networks") or {}
    inactive = [block for block in specs if block not in active]
    if inactive:
        raise ValueError(f"networks lists {inactive}, which the model (after model_changes) does not use; "
                         f"active learned components: {active}")
    resolved = {}
    # the targets that optimize the model parameters (and so can train network weights)
    trains = spec["target"] in ("coeffs", "coeffs+ic-field")
    for block in active:
        entry = specs.get(block, {"fixed": not trains, "scale": 1.0})
        free = not entry["fixed"]
        if free and not trains:
            raise ValueError(f"networks.{block} is trained, but target '{spec['target']}' only optimizes the "
                             f"initial condition; set networks.{block}.fixed: true or use the coeffs or "
                             "coeffs+ic-field target")
        resolved[block] = {"free": free, "scale": entry["scale"]}
    return resolved


def check_learned_optimizer(optimizer_spec: dict[str, Any], model_parameters: dict[str, Any]) -> None:
    """Check the optimizer settings that concern learned components.

    Every method works with learned components, second-order ones included: the Hessian-vector
    products cover the network weights (plans/jax-nn-plan.md section 8). weight_decay needs a model
    with network weights.
    """
    active = active_learned_blocks(model_parameters)
    decay = optimizer_spec.get("weight_decay", 0.0)
    if decay and not active:
        raise ValueError("optimizer.weight_decay regularizes network weights, but the model has none")


def validate_weight_decay(value: Any) -> float:
    """Return optimizer.weight_decay as a nonnegative float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError("optimizer.weight_decay must be a nonnegative number")
    return float(value)


def weight_file_paths(job_dir: Path, blocks: list[str]) -> dict[str, dict[str, str]]:
    """Return the initial and optimal weights files of a job's networks ({block: {case: path}})."""
    directory = Path(job_dir).resolve() / "weights"
    return {block: {case: str(directory / f"{case}__{block}.npz") for case in ("initial", "optimal")}
            for block in blocks}


def parameters_for_case(truth_parameters: dict[str, Any], result: dict[str, Any], case: str) -> dict[str, Any]:
    """The truth cfg with a job's model_changes and, for each trained network, the case's weights file.

    case is 'optimal' or 'initial-guess'. Results without model_changes (written before learned
    components or without them) give the truth cfg unchanged.
    """
    parameters = apply_model_changes(truth_parameters, result.get("model_changes"))
    key = "optimal_weights_file" if case == "optimal" else "initial_weights_file"
    for block, entry in (result.get("networks") or {}).items():
        parameters[block]["weights_file"] = entry[key]
    return parameters


# ---------------------------------------------------------------------------------------------
# Model side (Firedrake and JAX, imported lazily)
# ---------------------------------------------------------------------------------------------

def block_network(parameters: dict[str, Any], block: str) -> tuple[Any, Any]:
    """Return (network, config) of a learned block, built exactly as the model builds it.

    No mesh is needed: the network depends on the block's architecture settings only (the
    Hamiltonian's reference scales enter its features, not its network, so placeholders are used
    when the cfg does not give them).
    """
    from types import SimpleNamespace

    if block == HAMILTONIAN_BLOCK:
        from dimswe.ml.energies import energy_network
        from dimswe.neural_hamiltonians import parse_neural_hamiltonian_config

        config = parse_neural_hamiltonian_config(parameters, SimpleNamespace(H0=1.0, g=1.0))
        network, _ = energy_network(config.architecture, config.learns_topography, hidden=config.hidden,
                                    activation=config.activation, feature_scale=config.feature_scale)
        return network, config
    if block == PHYSICS_BLOCK:
        from dimswe.ml.rates import physics_network
        from dimswe.neural_physics import parse_neural_physics_config

        config = parse_neural_physics_config(parameters)
        return physics_network(config.mode, hidden=config.hidden, activation=config.activation), config
    raise ValueError(f"{block!r} is not a learned component; use one of {list(LEARNED_BLOCKS)}")

def network_layout(model: Any) -> list[dict[str, Any]]:
    """Return the networks of a model in weights-vector order: [{block, owner, offset, size}].

    offset is the position in the model's weights vector (model.get_numpy_weights()).
    """
    layout = []
    offset = 0
    for owner in model.dynamics.parameter_owners:
        get_weights = getattr(owner, "get_network_weights", None)
        for _, weights in (get_weights() if callable(get_weights) else []):
            size = int(weights.ufl_shape[0])
            layout.append({"block": owner.name, "owner": owner, "offset": offset, "size": size})
            offset += size
    if offset != model.get_weights_size():
        raise ValueError(f"network layout covers {offset} weights, the model has {model.get_weights_size()}")
    if len({entry["block"] for entry in layout}) != len(layout):
        raise ValueError("the workflow supports one network per learned component")
    return layout


def save_weights(layout: list[dict[str, Any]], weights: Any, paths: dict[str, str]) -> None:
    """Write each network's slice of a weights vector with its configuration (on rank 0).

    paths maps a block to its .npz file. The weights are replicated on every rank, so only rank 0
    writes.
    """
    from mpi4py import MPI

    from dimswe.ml.networks import save_params

    if MPI.COMM_WORLD.Get_rank() == 0:
        for entry in layout:
            path = Path(paths[entry["block"]])
            path.parent.mkdir(parents=True, exist_ok=True)
            save_params(str(path), entry["owner"].network, weights[entry["offset"]:entry["offset"] + entry["size"]])
    MPI.COMM_WORLD.barrier()


def add_weight_decay(problem: Any, weight_mask: Any, theta0: Any, decay: float) -> None:
    """Add ``(decay/2) ||theta - theta0||^2`` over the masked entries to a ReducedProblem's objective.

    The full-space objective and gradient (and the HVP, when there is one) are wrapped, so the
    scaling, the free mask and the memoization of the ReducedProblem apply to the penalty too.
    Call before the problem is first evaluated.
    """
    import numpy as np

    if decay == 0.0:
        return
    mask = np.asarray(weight_mask, dtype=bool)
    theta0 = np.asarray(theta0, dtype=float)
    fun, jac, hessp = problem.full_fun, problem.full_jac, problem.full_hessp

    def full_fun(x):
        """Loss plus the weight penalty."""
        return float(fun(x)) + 0.5 * decay * float(np.sum((np.asarray(x)[mask] - theta0) ** 2))

    def full_jac(x):
        """Gradient plus decay * (theta - theta0) on the weights."""
        gradient = np.array(jac(x), dtype=float)
        gradient[mask] += decay * (np.asarray(x)[mask] - theta0)
        return gradient

    problem.full_fun, problem.full_jac = full_fun, full_jac
    if hessp is not None:
        def full_hessp(x, v):
            """HVP plus decay * v on the weights."""
            product = np.array(hessp(x, v), dtype=float)
            product[mask] += decay * np.asarray(v)[mask]
            return product

        problem.full_hessp = full_hessp
