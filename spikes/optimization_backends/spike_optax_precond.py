"""Phase 0 spike: Shampoo and SOAP for network weights (TODO-optimization-backends.md, section 9,
optax item 6, and section 7.6).

Checks:

- Google Research's optax Shampoo (``scalable_shampoo/optax/distributed_shampoo.py``, fetched and
  patched for float64 state by ``patch_shampoo.py``) and ``soap_jax`` (``SOAP_JAX`` from git)
  import with the current JAX/optax. (An earlier version of this spike tested PyPI
  ``optax-shampoo`` 0.0.6, which does not run on JAX 0.12; see RESULTS.md.)
- Unpatched upstream Shampoo fails under ``jax_enable_x64``, and the patch leaves the float32
  (x64 off) behaviour unchanged.
- Each returns an optax ``GradientTransformation`` and runs in float64 under ``jax_enable_x64``.
- On a two-layer-MLP-shaped parameter pytree with a Kronecker-structured, ill-conditioned
  objective (f = sum over layers of 1/2 ||A W B − T||², plus biases), how many iterations Adam,
  SOAP and Shampoo need to reach the same loss.
- The plan's mechanism of section 7.6: a flat weights segment ``z`` is unflattened into the
  network's pytree with ``jax.flatten_util.ravel_pytree`` (as ``dimswe.ml.networks`` does), the
  optimizer runs on the pytree, and the update is flattened back.
- The plan's claim that SOAP on a flat 1-D vector (``precondition_1d=False``) reduces to Adam.
- SOAP's default ``weight_decay`` (the plan assumed 0.01).

Run: ``python patch_shampoo.py --fetch`` once, then ``python spike_optax_precond.py`` (no Firedrake
needed).
"""

import inspect
import json
import os
import subprocess
import sys

import numpy as np

from spike_common import FAIL, INFO, PASS, SKIP, SpikeReport

report = SpikeReport("spike_optax_precond")

# Whether import_jax_x64 turns on float64. Only the float32 subprocess of
# check_shampoo_patch_matches_upstream_float32 sets this to False.
X64 = True

# Where patch_shampoo.py writes the patched package.
SHAMPOO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party")


def import_jax_x64():
    """Import jax with float64 enabled (unless X64 is False) and return (jax, jnp, optax)."""
    import jax
    if X64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import optax
    return jax, jnp, optax


def import_shampoo():
    """Return the patched Google Research distributed_shampoo module (raises if it does not import).

    The package is written to SHAMPOO_DIR by ``patch_shampoo.py``; the patch is recognized by its
    ``_state_dtype`` helper, so an unpatched copy on the path is rejected.
    """
    import_jax_x64()  # x64 must be set before the module traces anything
    if SHAMPOO_DIR not in sys.path:
        sys.path.insert(0, SHAMPOO_DIR)
    from scalable_shampoo.optax import distributed_shampoo
    if not hasattr(distributed_shampoo, "_state_dtype"):
        raise ImportError("scalable_shampoo found at " + distributed_shampoo.__file__
                          + " is not the float64-patched copy; run patch_shampoo.py")
    return distributed_shampoo


def import_soap():
    """Return the soap_jax.soap function (raises if it does not import)."""
    from soap_jax import soap
    return soap


def kron_problem(seed=0):
    """A two-layer MLP-shaped problem with a Kronecker-structured, ill-conditioned Hessian.

    Returns (params0, loss, optimum_loss): params0 is a dict pytree {"layer0": {"w", "b"},
    "layer1": {...}}, loss(params) is a JAX function, optimum_loss is its minimum (0).
    """
    jax, jnp, _ = import_jax_x64()
    rng = np.random.default_rng(seed)
    shapes = [(4, 8), (8, 2)]
    data = []
    for (m, n) in shapes:
        # left/right factors with condition number ~30 each, so the Hessian (B Bᵀ ⊗ AᵀA) has ~1e3
        qa, _ = np.linalg.qr(rng.standard_normal((m, m)))
        qb, _ = np.linalg.qr(rng.standard_normal((n, n)))
        a = qa @ np.diag(np.geomspace(1.0, 30.0, m)) @ qa.T
        b = qb @ np.diag(np.geomspace(1.0, 30.0, n)) @ qb.T
        target = rng.standard_normal((m, n))
        data.append((jnp.asarray(a), jnp.asarray(b), jnp.asarray(target), jnp.asarray(rng.standard_normal(n))))

    def loss(params):
        total = 0.0
        for i, (a, b, target, bias_target) in enumerate(data):
            layer = params["layer" + str(i)]
            total = total + 0.5 * jnp.sum((a @ layer["w"] @ b - target) ** 2) \
                + 0.5 * jnp.sum((layer["b"] - bias_target) ** 2)
        return total

    params0 = {"layer" + str(i): {"w": jnp.zeros(s, dtype=jnp.float64), "b": jnp.zeros(s[1], dtype=jnp.float64)}
               for i, s in enumerate(shapes)}
    return params0, loss, 0.0


def run_flat(opt, loss, params0, maxiter, tol):
    """Optimize through a flat vector, as the backend will (section 7.6).

    The flat z is unflattened into the pytree with ravel_pytree's unravel, the optimizer updates
    the pytree, and the result is flattened back. Returns (iterations to loss <= tol or maxiter,
    final loss, dtypes seen in the optimizer state).
    """
    jax, jnp, optax = import_jax_x64()
    from jax.flatten_util import ravel_pytree
    z, unravel = ravel_pytree(params0)
    value_and_grad = jax.jit(jax.value_and_grad(lambda zz: loss(unravel(zz))))
    params = unravel(z)
    state = opt.init(params)
    update = jax.jit(opt.update)
    its = maxiter
    f = None
    for k in range(maxiter):
        f, g = value_and_grad(z)
        if float(f) <= tol:
            its = k
            break
        updates, state = update(unravel(g), state, unravel(z))
        z = ravel_pytree(optax.apply_updates(unravel(z), updates))[0]
    dtypes = sorted({str(x.dtype) for x in jax.tree_util.tree_leaves(state)
                     if hasattr(x, "dtype") and getattr(x, "ndim", 0) > 0})
    return its, float(loss(unravel(z))), dtypes


def check_imports():
    """Which of the two packages import with this JAX/optax, and what they need."""
    jax, _, optax = import_jax_x64()
    out = ["jax " + jax.__version__, "optax " + optax.__version__]
    status = PASS
    try:
        ds = import_shampoo()
        with open(os.path.join(SHAMPOO_DIR, "scalable_shampoo", "UPSTREAM.txt")) as handle:
            commit = [line for line in handle if line.startswith("Commit:")][0].split()[1][:7]
        out.append("patched google-research distributed_shampoo (" + commit + ") imports from "
                   + os.path.relpath(ds.__file__))
    except Exception as exc:  # noqa: BLE001
        out.append("Shampoo FAILS: " + type(exc).__name__ + ": " + str(exc)[:200])
        status = FAIL
    try:
        import importlib.metadata as md
        soap = import_soap()
        out.append("soap_jax " + md.version("soap-jax") + " imports")
        _ = soap
    except Exception as exc:  # noqa: BLE001
        out.append("soap_jax FAILS: " + type(exc).__name__ + ": " + str(exc)[:200])
        status = FAIL
    return status, "; ".join(out)


def check_soap_defaults():
    """SOAP signature: weight_decay default, precondition_1d present, dtype options."""
    soap = import_soap()
    sig = inspect.signature(soap)
    defaults = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
    keys = ["learning_rate", "b1", "b2", "weight_decay", "precondition_frequency", "precondition_1d",
            "max_precond_dim", "mu_dtype", "qr_dtype"]
    shown = {k: defaults.get(k, "MISSING") for k in keys}
    status = INFO if "precondition_1d" in defaults else FAIL
    return status, str(shown)


LEARNING_RATES = (0.3, 0.1, 0.03, 0.01, 0.003)


def make_optimizer(name, lr):
    """Build the optax optimizer for one method at learning rate lr."""
    _, _, optax = import_jax_x64()
    if name == "adam":
        return optax.adam(lr)
    if name == "soap":
        return import_soap()(learning_rate=lr, precondition_frequency=1)
    if name in SHAMPOO_SETTINGS:
        ds = import_shampoo()
        kwargs = dict(SHAMPOO_SETTINGS[name])
        kwargs["graft_type"] = getattr(ds.GraftingType, kwargs["graft_type"])
        return ds.distributed_shampoo(learning_rate=lr, block_size=128, **kwargs)
    raise ValueError(name)


# Shampoo settings compared in the spike. Both precondition from the first step and recompute the
# preconditioner every step (the problem is tiny). Upstream's default SGD grafting is not used:
# it gives every layer SGD's step length, so it needs lr < 2/lambda_max (about 2.5e-6 here) and
# diverges at every rate in LEARNING_RATES (check_shampoo_sgd_grafting).
SHAMPOO_SETTINGS = {
    # Recommended for DIMSWE: a Kronecker factor per weight dimension (no merging of small dims
    # into one vector) and inverse square roots of the factors instead of the default fourth roots.
    "shampoo": dict(start_preconditioning_step=1, preconditioning_compute_steps=1, graft_type="ADAGRAD",
                    best_effort_shape_interpretation=False, exponent_override=2, beta2=0.99),
    # Upstream defaults apart from the grafting: small dims are merged (the (4, 8) weight becomes a
    # 32-vector with one 32x32 full-matrix statistic) and the inverse root exponent is automatic.
    "shampoo-defaults": dict(start_preconditioning_step=1, preconditioning_compute_steps=1, graft_type="RMSPROP"),
}


def check_method(name, maxiter=1000):
    """Best relative loss after ``maxiter`` iterations over a learning-rate sweep, and float64 state.

    The Kronecker problem's Hessian has a condition number of about 8e5, which no constant-rate
    first-order method solves to a tight tolerance in a few thousand steps. So the methods are
    compared by the loss each reaches in a fixed budget, at its best rate from LEARNING_RATES.
    PASS means the method runs in float64 and cuts the loss by at least 100x.
    """
    params0, loss, _ = kron_problem()
    f0 = float(loss(params0))
    rows = []
    best = None
    dtypes_seen = set()
    for lr in LEARNING_RATES:
        _, final, dtypes = run_flat(make_optimizer(name, lr), loss, params0, maxiter, tol=0.0)
        dtypes_seen.update(dtypes)
        rel = final / f0
        rows.append(format(lr, "g") + ":" + format(rel, ".1e"))
        if np.isfinite(rel) and (best is None or rel < best[1]):
            best = (lr, rel)
    detail = ("loss/f0 after " + str(maxiter) + " iterations per lr {" + ", ".join(rows) + "}; best lr="
              + format(best[0], "g") + " loss/f0=" + format(best[1], ".1e") + "; state dtypes " + str(sorted(dtypes_seen)))
    float64_only = all(d in ("float64", "int32", "int64") for d in dtypes_seen) and "float64" in dtypes_seen
    return (PASS if (best[1] < 1e-2 and float64_only) else FAIL), detail


def check_shampoo_upstream_fails_x64():
    """Unpatched upstream (float32 state) fails under jax_enable_x64: the reason for the patch.

    The patch only replaces ``jnp.float32`` by ``_state_dtype()`` in both patched modules, so
    making both ``_state_dtype`` helpers return float32 again reproduces upstream exactly. PASS
    means one update raises the expected dtype mismatch.
    """
    jax, jnp, _ = import_jax_x64()
    ds = import_shampoo()
    from scalable_shampoo.optax import quantization_utils as qu
    params0, loss, _ = kron_problem()
    patched = (ds._state_dtype, qu._state_dtype)
    ds._state_dtype = qu._state_dtype = lambda: jnp.float32
    try:
        opt = make_optimizer("shampoo", 0.01)
        state = opt.init(params0)
        opt.update(jax.grad(loss)(params0), state, params0)
        return FAIL, "upstream float32 state ran under x64 (the patch may be unnecessary)"
    except TypeError as exc:
        first = [line for line in str(exc).splitlines() if "dtypes do not match" in line or "differ" in line]
        return PASS, "upstream raises TypeError: " + (first[-1] if first else str(exc)[:200]).strip()
    finally:
        ds._state_dtype, qu._state_dtype = patched


def shampoo_trace(name, lr, steps):
    """Losses over ``steps`` Shampoo updates, plus the extreme eigenvalues of the first statistic.

    Used in this process (float64) and in a float32 subprocess, to compare the patched code with
    upstream behaviour. Returns a JSON-able dict.
    """
    jax, jnp, optax = import_jax_x64()
    params0, loss, _ = kron_problem()
    params = jax.tree_util.tree_map(lambda x: x.astype(jnp.float64 if X64 else jnp.float32), params0)
    opt = make_optimizer(name, lr)
    state = opt.init(params)
    value_and_grad = jax.jit(jax.value_and_grad(loss))
    update = jax.jit(opt.update)
    losses = []
    for _ in range(steps):
        f, g = value_and_grad(params)
        losses.append(float(f))
        updates, state = update(g, state, params)
        params = optax.apply_updates(params, updates)
    stats = np.asarray(state.stats["layer0"]["w"].statistics[0], dtype=np.float64)
    eigs = np.linalg.eigvalsh(0.5 * (stats + stats.T))
    return {"losses": losses, "stat_eig_min": float(eigs[0]), "stat_eig_max": float(eigs[-1]),
            "dtype": str(stats.dtype)}


def float32_trace(name, lr, steps):
    """Run shampoo_trace in a subprocess with jax_enable_x64 off (float32, upstream behaviour)."""
    env = dict(os.environ, JAX_ENABLE_X64="0")
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "--trace32", name, str(lr), str(steps)],
                         check=True, capture_output=True, text=True, env=env)
    return json.loads(out.stdout.strip().splitlines()[-1])


def check_shampoo_patch_matches_upstream_float32():
    """With x64 off the patched code is upstream; with x64 on it should follow the same path.

    Compares 10 float64 steps in this process with 10 float32 steps in a subprocess (the
    recommended settings at a stable rate). The loss rises transiently from 26 to about 1e3 over
    these steps, which amplifies float32 rounding, so PASS means the losses agree to 1e-3
    relative overall (the first steps agree to about float32 precision, which is reported).
    """
    trace64 = shampoo_trace("shampoo", 0.01, 10)
    trace32 = float32_trace("shampoo", 0.01, 10)
    rels = [abs(a - b) / max(abs(a), 1e-30) for a, b in zip(trace64["losses"], trace32["losses"])]
    return (PASS if max(rels) < 1e-3 else FAIL), (
        "relative loss difference, float64 patched vs float32 upstream: steps 0-2 max "
        + format(max(rels[:3]), ".1e") + ", steps 0-9 max " + format(max(rels), ".1e") + "; final losses "
        + format(trace64["losses"][-1], ".6g") + " / " + format(trace32["losses"][-1], ".6g"))


def check_shampoo_float32_statistics():
    """Float32 statistics lose positive semidefiniteness where float64 keeps it (INFO).

    20 steps of the near-default settings at lr 0.03, where the 32x32 statistic's eigenvalues
    span many orders of magnitude.
    """
    trace64 = shampoo_trace("shampoo-defaults", 0.03, 20)
    trace32 = float32_trace("shampoo-defaults", 0.03, 20)
    return INFO, ("first statistic eigenvalues (min, max): float64 (" + format(trace64["stat_eig_min"], ".2e")
                  + ", " + format(trace64["stat_eig_max"], ".2e") + "); float32 (" + format(trace32["stat_eig_min"], ".2e")
                  + ", " + format(trace32["stat_eig_max"], ".2e") + ")")


def check_shampoo_sgd_grafting():
    """Upstream's default SGD grafting diverges on this problem at the swept rates (INFO).

    SGD grafting gives each layer the step length of plain SGD, so it inherits SGD's stability
    limit lr < 2/lambda_max.
    """
    params0, loss, _ = kron_problem()
    ds = import_shampoo()
    opt = ds.distributed_shampoo(learning_rate=min(LEARNING_RATES), block_size=128, start_preconditioning_step=1,
                                 preconditioning_compute_steps=1, graft_type=ds.GraftingType.SGD)
    _, final, _ = run_flat(opt, loss, params0, 20, tol=0.0)
    return INFO, ("loss after 20 steps at lr " + format(min(LEARNING_RATES), "g") + ": " + format(final, ".2e")
                  + " (f0 " + format(float(loss(params0)), ".3g") + ")")


def check_soap_flat_equals_adam():
    """Section 7.6 claim: SOAP on a flat 1-D vector (no 1-D preconditioning) follows Adam's path.

    SOAP's first update is zero (it only initializes the preconditioner), so SOAP step k+1 is
    compared with Adam step k. The zero first step matters for the backend: a step-norm (xtol)
    stopping test must not fire on it.
    """
    jax, jnp, optax = import_jax_x64()
    soap = import_soap()
    rng = np.random.default_rng(3)
    d = jnp.asarray(np.geomspace(1.0, 100.0, 12))
    b = jnp.asarray(rng.standard_normal(12))
    grad = jax.grad(lambda z: 0.5 * jnp.dot(d * z, z) - jnp.dot(b, z))
    paths = {}
    for name, opt in (("adam", optax.adam(0.05, b1=0.95, b2=0.95)),
                      ("soap", soap(learning_rate=0.05, b1=0.95, b2=0.95, precondition_1d=False))):
        z = jnp.zeros(12)
        state = opt.init(z)
        path = []
        for _ in range(51):
            updates, state = opt.update(grad(z), state, z)
            z = optax.apply_updates(z, updates)
            path.append(np.asarray(z))
        paths[name] = path
    first_soap_step = float(np.max(np.abs(paths["soap"][0])))
    shifted = max(float(np.max(np.abs(paths["adam"][k] - paths["soap"][k + 1]))) for k in range(50))
    ok = first_soap_step == 0.0 and shifted < 1e-6
    return (PASS if ok else INFO), ("first SOAP step size " + format(first_soap_step, ".1e")
                                    + "; max |adam step k - soap step k+1| over 50 steps: " + format(shifted, ".1e"))


if __name__ == "__main__" and sys.argv[1:2] == ["--trace32"]:
    # float32 subprocess for the Shampoo comparisons: print one JSON line and exit
    X64 = False
    print(json.dumps(shampoo_trace(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))))
elif __name__ == "__main__":
    report.run("optax 6", "patched Shampoo and soap_jax import", check_imports)
    try:
        import_soap()
        soap_ok = True
    except Exception:  # noqa: BLE001
        soap_ok = False
    try:
        import_shampoo()
        shampoo_ok = True
    except Exception:  # noqa: BLE001
        shampoo_ok = False
    report.run("optax 7.6", "SOAP defaults (weight_decay, precondition_1d)", check_soap_defaults) if soap_ok else None
    # Adam is only the reference for the comparison, so its outcome is recorded as INFO
    report.run("optax 6", "adam on the Kronecker MLP problem (reference)",
               lambda: (INFO, check_method("adam")[1]))
    if soap_ok:
        report.run("optax 6", "SOAP on the Kronecker MLP problem, float64", lambda: check_method("soap"))
        report.run("optax 7.6", "SOAP on a flat 1-D vector follows Adam", check_soap_flat_equals_adam)
    else:
        report.add("optax 6", "SOAP runs", SKIP, "soap_jax does not import")
    if shampoo_ok:
        report.run("optax 7.6", "unpatched upstream Shampoo fails under x64", check_shampoo_upstream_fails_x64)
        report.run("optax 7.6", "patched Shampoo (float64) matches upstream (float32)",
                   check_shampoo_patch_matches_upstream_float32)
        report.run("optax 6", "Shampoo on the Kronecker MLP problem, float64 (recommended settings)",
                   lambda: check_method("shampoo"))
        report.run("optax 7.6", "Shampoo with upstream defaults apart from grafting (reference)",
                   lambda: (INFO, check_method("shampoo-defaults")[1]))
        report.run("optax 7.6", "Shampoo with upstream's default SGD grafting", check_shampoo_sgd_grafting)
        report.run("optax 7.6", "Shampoo statistics in float32 vs float64", check_shampoo_float32_statistics)
    else:
        report.add("optax 6", "Shampoo runs", SKIP, "patched Shampoo not found; run patch_shampoo.py --fetch")
    report.summary()
