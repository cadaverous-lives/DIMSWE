"""Pretrain a learned component offline, by regression on states of truth runs.

A cheap warm start before the PDE-constrained optimization (plans/jax-nn-plan.md section 6): the
network is fitted, pointwise at the quadrature points the model evaluates it at, to the analytic
part it replaces, so a fully learned component starts close to the analytic model:

- ``neural_hamiltonian`` (architecture ``mlp`` or ``icnn``): the learned density e_theta(h, S[, b])
  against the analytic internal (hS/2) or potential (hS/2 + S b) energy density, and, weighted
  by ``derivative_weight``, its h and S derivatives against the analytic ones (the learned parts
  of B_h and B_S, which drive the dynamics). Never the kinetic energy. A ``residual`` network
  already starts at the analytic energy, so it is rejected.
- ``neuralthreewayphysics`` (mode ``rates``): the condensation, evaporation and autoconversion
  rates against the analytic ThreeWayPhysics rates (before its caps), with ``gamma_r``,
  ``qprecip`` from ``reference_rates`` (default: the block's values) and the block's ``L``.

Each term is nondimensionalized (energies by g H0^2, h derivatives by g H0, S derivatives by H0,
rates by rate_scale), and the mean squared misfit over all points is minimized with
scipy.optimize.minimize (L-BFGS-B) on JAX gradients. Every rank gathers all points and runs the
same fit; rank 0 writes the outputs.

Spec::

    pretrain_name: tswe-energy-mlp
    truth: {manifest: ../generated/truth-tswe-nn/manifest.yaml}   # and/or runs: [...]
    outputs: null               # truth output indices to use (default: all)
    model_changes: {...}        # as in the optimization spec: the model with the learned block
    block: neural_hamiltonian   # or neuralthreewayphysics
    derivative_weight: 1.0      # Hamiltonian only
    reference_rates: {}         # physics only: gamma_r, qprecip of the target rates
    optimizer: {maxiter: 500, gtol: 1.0e-10}
    output_root: runs/pretrain

Outputs, under <output_root>/<pretrain_name>/: ``weights.npz`` (use it as the block's
weights_file) and ``pretrain.yaml`` (points, initial and final loss per term, optimizer status).

Usage: bash workflows/pretrain_nn.sh <mpi-ranks> <pretrain.cfg>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from workflows.common import (  # noqa: E402
    dump_yaml,
    load_yaml,
    resolve_path,
    resolve_runs_root,
    resolve_truth_runs,
    root_print,
    timestamp_utc,
    to_builtin,
)
from workflows.learned import (  # noqa: E402
    HAMILTONIAN_BLOCK,
    PHYSICS_BLOCK,
    active_learned_blocks,
    apply_model_changes,
    normalize_model_changes,
)

DEFAULT_OPTIMIZER = {"maxiter": 500, "gtol": 1.0e-10}


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pretrain_cfg", help="Path to the pretraining YAML spec")
    parser.add_argument("--dry-run", action="store_true", help="Validate the spec and print the plan")
    return parser.parse_args()


def load_pretrain_spec(path: Path) -> dict[str, Any]:
    """Load, default and validate a pretraining spec (pure Python)."""
    spec = load_yaml(path)
    allowed = {"pretrain_name", "truth", "outputs", "model_changes", "block", "derivative_weight",
               "reference_rates", "optimizer", "output_root"}
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"unknown pretraining spec keys {sorted(unknown)}; allowed: {sorted(allowed)}")
    spec["_source_path"] = str(path)
    spec.setdefault("pretrain_name", path.stem)
    spec["model_changes"] = normalize_model_changes(spec.get("model_changes"))
    if spec.get("block") not in (HAMILTONIAN_BLOCK, PHYSICS_BLOCK):
        raise ValueError(f"block must be {HAMILTONIAN_BLOCK} or {PHYSICS_BLOCK}, not {spec.get('block')!r}")
    spec["derivative_weight"] = float(spec.get("derivative_weight", 1.0))
    if spec["derivative_weight"] < 0:
        raise ValueError("derivative_weight must be nonnegative")
    spec["reference_rates"] = dict(spec.get("reference_rates") or {})
    if set(spec["reference_rates"]) - {"gamma_r", "qprecip"}:
        raise ValueError("reference_rates takes gamma_r and qprecip")
    spec["optimizer"] = {**DEFAULT_OPTIMIZER, **(spec.get("optimizer") or {})}
    if spec.get("outputs") is not None:
        spec["outputs"] = [int(index) for index in spec["outputs"]]
    return spec


def check_block(spec: dict[str, Any], model_parameters: dict[str, Any]) -> None:
    """Check that the block is active and has something to pretrain (pure Python)."""
    block = spec["block"]
    if block not in active_learned_blocks(model_parameters):
        raise ValueError(f"{block} is not active in the truth cfg with model_changes")
    settings = model_parameters[block]
    if block == HAMILTONIAN_BLOCK and settings.get("architecture", "residual") == "residual":
        raise ValueError("a residual Hamiltonian network already starts at the analytic energy; pretrain an "
                         "mlp or icnn architecture")
    if block == PHYSICS_BLOCK and settings.get("mode", "residual") != "rates":
        raise ValueError("a residual physics network already starts at the analytic rates; pretrain mode: rates")
    if block == PHYSICS_BLOCK:
        for name in ("gamma_r", "qprecip"):
            if spec["reference_rates"].get(name, settings.get(name)) is None:
                raise ValueError(f"the target rates need {name}: set reference_rates.{name} or {block}.{name}")


def point_values(model: Any, owner: Any, block: str, state: Any) -> Any:
    """Return the network's features at this rank's quadrature points, shape (npoints, nfeatures).

    Hamiltonian: (h, S[, b]); physics: (qv, qc, qr, s, h, q_sat, b), as the model passes them.
    """
    import numpy as np
    from firedrake import Function

    from dimswe.physics import qsat

    names = model.get_x_var_list()
    fields = {name: state.subfunctions[k] for k, name in enumerate(names)}
    h, S = fields["h"], fields["S"]
    if block == HAMILTONIAN_BLOCK:
        expressions = [h, S] + ([owner.bottom_topography] if owner.config.learns_topography else [])
    else:
        s = S / h
        expressions = [fields["Qv"] / h, fields["Qc"] / h, fields["Qr"] / h, s, h,
                       qsat(h, s, owner.B, owner.q0, owner.H0, owner.g), owner.B]
    columns = []
    for expression in expressions:
        values = Function(owner.point_space.space())
        values.interpolate(expression)
        columns.append(np.asarray(values.dat.data_ro).reshape(-1).copy())
    return np.stack(columns, axis=-1)


def gather_points(spec: dict[str, Any], truth_runs: list[dict[str, Any]]) -> tuple[Any, Any, dict[str, Any]]:
    """Load the truth states and return (all points on every rank, the block's owner, model parameters)."""
    import numpy as np
    from mpi4py import MPI

    from workflows.opt_helpers import TRUTH_STATE_NAME, build_model, load_truth_run, truth_states_on_model

    local = []
    owner = None
    model_parameters = None
    for run in truth_runs:
        parameters = apply_model_changes(run["parameters"], spec["model_changes"])
        check_block(spec, parameters)
        available = parameters["timestepping"]["num_steps"] // parameters["output"]["output_freq"] + 1
        indices = spec["outputs"] if spec["outputs"] is not None else list(range(available))
        if not indices or max(indices) >= available or min(indices) < 0:
            raise ValueError(f"outputs must lie in [0, {available - 1}] for {run['run_name']}")
        mesh, loaded = load_truth_run(run["checkpoint"], indices)
        model = build_model(parameters, mesh)
        owner = next(o for o in model.dynamics.parameter_owners if getattr(o, "name", None) == spec["block"])
        model_parameters = parameters
        states = truth_states_on_model(model, mesh, loaded[TRUTH_STATE_NAME], prefix="pretrain")
        for state in states.values():
            local.append(point_values(model, owner, spec["block"], state[0]))
    local_points = np.concatenate(local) if local else np.zeros((0, 0))
    points = np.concatenate(MPI.COMM_WORLD.allgather(local_points))
    return points, owner, model_parameters


def hamiltonian_loss(owner: Any, points: Any, derivative_weight: float) -> tuple[Any, dict[str, Any]]:
    """Return the loss function of theta and its terms for the learned energy density.

    Target: the analytic internal (hS/2) or potential (hS/2 + S b) energy density and its h and S
    derivatives, nondimensionalized by g H0^2, g H0 and H0.
    """
    import jax
    import jax.numpy as jnp

    density = owner.density
    z = jnp.asarray(points)
    h, S = z[:, 0], z[:, 1]
    potential = owner.config.learns_topography
    b = z[:, 2] if potential else 0.0
    target = h * S / 2. + (S * b if potential else 0.0)
    target_dh = S / 2.
    target_dS = h / 2. + (b if potential else 0.0)
    E0, H0, g = density.energy_scale, density.reference_depth, density.reference_buoyancy

    value_and_gradient = jax.vmap(jax.value_and_grad(density, argnums=0), in_axes=(0, None))

    def terms(theta):
        """The three mean squared misfits."""
        e, de = value_and_gradient(z, theta)
        return {"energy": jnp.mean(((e - target) / E0) ** 2),
                "dh": jnp.mean(((de[:, 0] - target_dh) / (g * H0)) ** 2),
                "dS": jnp.mean(((de[:, 1] - target_dS) / H0) ** 2)}

    def loss(theta):
        """Energy misfit plus derivative_weight times the derivative misfits."""
        t = terms(theta)
        return t["energy"] + derivative_weight * (t["dh"] + t["dS"])

    return loss, terms


def physics_loss(owner: Any, points: Any, reference: dict[str, float]) -> tuple[Any, dict[str, Any]]:
    """Return the loss function of theta and its terms for the learned rates (mode rates).

    Target: the analytic ThreeWayPhysics rates before its caps, divided by rate_scale.
    """
    import jax
    import jax.numpy as jnp

    from dimswe.ml.rates import RATE_NAMES, PhysicsRate

    z = jnp.asarray(points)
    qv, qc, q_sat = z[:, 0], z[:, 1], z[:, 5]
    g = owner.g
    beta2 = g * owner.config.L
    gamma_v = 1. / (1. + q_sat * 20. * beta2 / g)
    targets = [jnp.maximum(0.0, gamma_v * (qv - q_sat) / owner.tau_v),
               jnp.maximum(0.0, gamma_v * (q_sat - qv) / owner.tau_v),
               jnp.maximum(0.0, reference["gamma_r"] * (qc - reference["qprecip"]) / owner.tau_r)]
    rates = [jax.vmap(PhysicsRate(owner.network, k, 'rates', owner.rate_scale, owner.q0, owner.H0, owner.g),
                      in_axes=(0, None)) for k in range(len(RATE_NAMES))]

    def terms(theta):
        """Mean squared misfit of each rate."""
        return {name: jnp.mean(((rate(z, theta) - target) / owner.rate_scale) ** 2)
                for name, rate, target in zip(RATE_NAMES, rates, targets)}

    def loss(theta):
        """Sum of the rate misfits."""
        return sum(terms(theta).values())

    return loss, terms


def fit(loss: Any, terms: Any, theta0: Any, optimizer: dict[str, Any]) -> dict[str, Any]:
    """Minimize loss(theta) with L-BFGS-B from theta0; return the weights and a report."""
    import jax
    import numpy as np
    import scipy.optimize

    value_and_grad = jax.jit(jax.value_and_grad(loss))

    def fun(theta):
        """Loss and gradient as float64 numpy, for scipy."""
        value, gradient = value_and_grad(theta)
        return float(value), np.asarray(gradient, dtype=np.float64)

    initial_terms = {name: float(value) for name, value in terms(theta0).items()}
    result = scipy.optimize.minimize(fun, np.asarray(theta0, dtype=np.float64), jac=True, method="L-BFGS-B",
                                     options={"maxiter": int(optimizer["maxiter"]), "gtol": float(optimizer["gtol"])})
    final_terms = {name: float(value) for name, value in terms(result.x).items()}
    return {
        "theta": np.asarray(result.x, dtype=np.float64),
        "initial_loss": float(loss(theta0)),
        "final_loss": float(result.fun),
        "initial_terms": initial_terms,
        "final_terms": final_terms,
        "success": bool(result.success),
        "message": str(result.message),
        "nit": int(result.nit),
        "nfev": int(result.nfev),
    }


def main() -> None:
    """Load the spec, gather the points, fit and write the weights."""
    args = parse_args()
    spec_path = resolve_path(args.pretrain_cfg)
    spec = load_pretrain_spec(spec_path)
    truth_runs = resolve_truth_runs(spec.get("truth") or {}, spec_path.parent)
    for run in truth_runs:
        check_block(spec, apply_model_changes(run["parameters"], spec["model_changes"]))
    output_dir = resolve_runs_root(spec.get("output_root", "runs/pretrain")) / spec["pretrain_name"]
    root_print(f"Pretraining {spec['block']} on {[run['run_name'] for run in truth_runs]} -> {output_dir}")
    if args.dry_run:
        return

    import numpy as np
    from mpi4py import MPI

    from dimswe.ml.networks import save_params
    from dimswe.ml.weights import get_weights

    points, owner, model_parameters = gather_points(spec, truth_runs)
    root_print(f"  {points.shape[0]} points, {points.shape[1]} features")
    if spec["block"] == HAMILTONIAN_BLOCK:
        loss, terms = hamiltonian_loss(owner, points, spec["derivative_weight"])
    else:
        settings = model_parameters[PHYSICS_BLOCK]
        reference = {name: float(spec["reference_rates"].get(name, settings.get(name))) for name in ("gamma_r", "qprecip")}
        loss, terms = physics_loss(owner, points, reference)
    theta0 = np.asarray(get_weights(owner.weights), dtype=np.float64)
    report = fit(loss, terms, theta0, spec["optimizer"])
    root_print(f"  loss {report['initial_loss']:.6e} -> {report['final_loss']:.6e} in {report['nit']} iterations "
               f"({report['message']})")

    if MPI.COMM_WORLD.Get_rank() == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_params(str(output_dir / "weights.npz"), owner.network, report.pop("theta"))
        summary = {
            "created_at": timestamp_utc(),
            "source_cfg": spec["_source_path"],
            "block": spec["block"],
            "truth_runs": [run["run_name"] for run in truth_runs],
            "n_points": int(points.shape[0]),
            "n_params": int(owner.network.n_params),
            "weights_file": str(output_dir / "weights.npz"),
            **report,
        }
        dump_yaml(to_builtin(summary), output_dir / "pretrain.yaml")
    MPI.COMM_WORLD.barrier()


if __name__ == "__main__":
    main()
