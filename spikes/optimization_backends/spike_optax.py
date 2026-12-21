"""Phase 0 spike: optax (TODO-optimization-backends.md, section 9, optax items 1-5).

Checks, on the numpy ``QuadraticProblem`` stand-in for ``ReducedProblem``:

1. optax imports and runs in float64 once ``jax_enable_x64`` is on (state and updates stay float64).
2. ``adam`` (projected onto bounds) and ``lbfgs`` reach the minimizer of the quadratic.
3. ``lbfgs`` with its zoom line search works on an objective that is *not* JAX code, wrapped as a
   ``jax.custom_vjp`` around ``jax.pure_callback`` (plan section 7.4), and how many forward/adjoint
   evaluations it costs per iteration compared with SciPy L-BFGS-B. Also checks the plan's claim
   that a plain Python ``value_fn`` is not enough.
4. ``optax.partition`` on a dict of segments (``coeffs``, ``weights:<block>``, ``ic:<b>``) applies a
   different learning rate per segment kind.
5. ``optax.projections.projection_box`` with ±inf bounds leaves unbounded entries alone.

Run: ``python spike_optax.py`` (no Firedrake needed).
"""

import numpy as np

from spike_common import FAIL, INFO, PASS, QuadraticProblem, SpikeReport

report = SpikeReport("spike_optax")


def import_jax_x64():
    """Import jax with float64 enabled, as DIMSWE's ``import_jax`` does, and return (jax, jnp, optax)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import optax
    return jax, jnp, optax


def check_x64():
    """Item 1: optax works in float64 (adam state and updates keep the parameters' dtype)."""
    jax, jnp, optax = import_jax_x64()
    params = {"w": jnp.ones(4, dtype=jnp.float64)}
    opt = optax.adam(1e-3)
    state = opt.init(params)
    updates, state = opt.update({"w": jnp.full(4, 0.5)}, state, params)
    dtypes = {str(leaf.dtype) for leaf in jax.tree_util.tree_leaves((state, updates))
              if hasattr(leaf, "dtype") and leaf.ndim > 0}
    detail = "jax " + jax.__version__ + ", optax " + optax.__version__ + ", array dtypes " + str(sorted(dtypes))
    return (PASS if dtypes == {"float64"} else FAIL), detail


def run_projected_adam(problem, lr=0.05, maxiter=3000, gtol=1e-8):
    """Run the plan's optax loop (section 7.3) with adam and box projection; return (z, iterations)."""
    jax, jnp, optax = import_jax_x64()
    opt = optax.adam(lr)
    z = jnp.asarray(problem.z0)
    lb = jnp.asarray(problem.lb) if problem.bounded else None
    ub = jnp.asarray(problem.ub) if problem.bounded else None
    if problem.bounded:
        z = optax.projections.projection_box(z, lb, ub)
    state = opt.init(z)
    for k in range(maxiter):
        g = jnp.asarray(problem.jac(np.asarray(z)))
        if problem.projected_gradient_norm(np.asarray(z)) <= gtol:
            return np.asarray(z), k
        updates, state = opt.update(g, state, z)
        z = optax.apply_updates(z, updates)
        if problem.bounded:
            z = optax.projections.projection_box(z, lb, ub)
    return np.asarray(z), maxiter


def check_adam(bounded):
    """Item 2: projected adam converges on the quadratic (bounded or not)."""
    problem = QuadraticProblem(n=20, condition=100.0, bounded=bounded)
    z, its = run_projected_adam(problem)
    err = problem.error(z)
    detail = "iterations=" + str(its) + " max error=" + format(err, ".2e") + " " + problem.counters()
    return (PASS if err < 1e-5 else FAIL), detail


def make_jax_objective(problem):
    """Wrap problem.fun/jac (numpy code) as a differentiable JAX function (plan section 7.4).

    The primal is a ``jax.pure_callback`` to ``problem.fun``; the VJP is a callback to
    ``problem.jac`` times the cotangent. ``problem`` memoizes its last point, so repeated
    callbacks at the same point cost nothing.
    """
    jax, jnp, _ = import_jax_x64()

    @jax.custom_vjp
    def objective(z):
        return jax.pure_callback(lambda zz: np.float64(problem.fun(np.asarray(zz))),
                                 jax.ShapeDtypeStruct((), jnp.float64), z)

    def fwd(z):
        return objective(z), z

    def bwd(z, cotangent):
        grad = jax.pure_callback(lambda zz: problem.jac(np.asarray(zz)),
                                 jax.ShapeDtypeStruct(z.shape, jnp.float64), z)
        return (cotangent * grad,)

    objective.defvjp(fwd, bwd)
    return objective


def run_optax_lbfgs(problem, value_fn, maxiter=200, gtol=1e-10):
    """Run optax.lbfgs eagerly with the documented loop; return (z, iterations)."""
    jax, jnp, optax = import_jax_x64()
    opt = optax.lbfgs()
    value_and_grad = optax.value_and_grad_from_state(value_fn)
    z = jnp.asarray(problem.z0)
    state = opt.init(z)
    for k in range(maxiter):
        value, grad = value_and_grad(z, state=state)
        if float(jnp.linalg.norm(grad)) <= gtol:
            return np.asarray(z), k
        updates, state = opt.update(grad, state, z, value=value, grad=grad, value_fn=value_fn)
        z = optax.apply_updates(z, updates)
    return np.asarray(z), maxiter


def check_lbfgs_callback():
    """Items 2-3: optax.lbfgs on the pure_callback objective, with evaluation counts vs SciPy."""
    import scipy.optimize as spo
    problem = QuadraticProblem(n=20, condition=100.0)
    z, its = run_optax_lbfgs(problem, make_jax_objective(problem))
    err = problem.error(z)
    optax_cost = problem.counters()
    ref = QuadraticProblem(n=20, condition=100.0)
    res = spo.minimize(ref.fun, ref.z0, jac=ref.jac, method="L-BFGS-B",
                       options={"gtol": 1e-10, "ftol": 0.0, "maxiter": 200})
    detail = ("optax: iterations=" + str(its) + " error=" + format(err, ".1e") + " " + optax_cost
              + " (" + format(problem.nfev / max(its, 1), ".2f") + " evals/iteration); scipy L-BFGS-B: nit="
              + str(res.nit) + " error=" + format(ref.error(res.x), ".1e") + " " + ref.counters()
              + " (" + format(ref.nfev / max(res.nit, 1), ".2f") + " evals/iteration)")
    return (PASS if err < 1e-6 else FAIL), detail


def check_lbfgs_jit():
    """Item 3: the same wrapped objective inside a jitted optax.lbfgs step (callbacks under tracing)."""
    jax, jnp, optax = import_jax_x64()
    problem = QuadraticProblem(n=20, condition=100.0)
    value_fn = make_jax_objective(problem)
    opt = optax.lbfgs()
    value_and_grad = optax.value_and_grad_from_state(value_fn)

    @jax.jit
    def step(z, state):
        value, grad = value_and_grad(z, state=state)
        updates, state = opt.update(grad, state, z, value=value, grad=grad, value_fn=value_fn)
        return optax.apply_updates(z, updates), state, jnp.linalg.norm(grad)

    z = jnp.asarray(problem.z0)
    state = opt.init(z)
    its = 0
    for its in range(200):
        z, state, gnorm = step(z, state)
        if float(gnorm) <= 1e-10:
            break
    err = problem.error(np.asarray(z))
    return (PASS if err < 1e-6 else FAIL), "iterations=" + str(its) + " error=" + format(err, ".1e") + " " + problem.counters()


def check_plain_value_fn():
    """Item 3: a plain numpy value_fn (no custom_vjp wrapper) is rejected by the zoom line search."""
    problem = QuadraticProblem(n=20, condition=100.0)
    try:
        run_optax_lbfgs(problem, lambda z: problem.fun(np.asarray(z)), maxiter=5)
    except Exception as exc:  # noqa: BLE001 - the expected outcome is an error
        return PASS, "plain value_fn fails as expected: " + type(exc).__name__ + ": " + str(exc)[:160]
    return INFO, "plain value_fn worked; the custom_vjp wrapper may be unnecessary"


def check_partition():
    """Item 4: optax.partition with labels by segment kind gives each kind its own learning rate."""
    jax, jnp, optax = import_jax_x64()
    params = {"coeffs": jnp.zeros(3), "weights:block0": jnp.zeros(5), "ic:0": jnp.zeros(4)}
    labels = {name: name.split(":")[0] for name in params}
    opt = optax.partition({"coeffs": optax.sgd(1e-4), "weights": optax.sgd(1e-2), "ic": optax.sgd(1.0)},
                          labels)
    grads = jax.tree_util.tree_map(jnp.ones_like, params)
    state = opt.init(params)
    updates, state = opt.update(grads, state, params)
    steps = {k: float(-v[0]) for k, v in updates.items()}
    ok = np.allclose([steps["coeffs"], steps["weights:block0"], steps["ic:0"]], [1e-4, 1e-2, 1.0])
    return (PASS if ok else FAIL), "step per segment for a unit gradient: " + str(steps)


def check_projection_box_inf():
    """Item 5: projection_box with ±inf bounds clips only the finite sides and makes no NaN."""
    jax, jnp, optax = import_jax_x64()
    z = jnp.array([-5.0, 0.5, 5.0, 7.0])
    lb = jnp.array([-1.0, -jnp.inf, -jnp.inf, 0.0])
    ub = jnp.array([1.0, jnp.inf, 2.0, jnp.inf])
    out = np.asarray(optax.projections.projection_box(z, lb, ub))
    expected = np.array([-1.0, 0.5, 2.0, 7.0])
    ok = np.array_equal(out, expected) and not np.isnan(out).any()
    return (PASS if ok else FAIL), "projected " + str(out.tolist())


def check_schedules():
    """Section 7.2 option: the schedule names the config will accept exist in optax.schedules."""
    _, _, optax = import_jax_x64()
    wanted = ["constant_schedule", "cosine_decay_schedule", "exponential_decay",
              "warmup_cosine_decay_schedule", "piecewise_constant_schedule", "linear_schedule"]
    missing = [w for w in wanted if not hasattr(optax.schedules, w)]
    return (PASS if not missing else FAIL), ("all present" if not missing else "missing " + str(missing))


if __name__ == "__main__":
    report.run("optax 1", "float64 throughout with jax_enable_x64", check_x64)
    report.run("optax 2", "projected adam, unbounded quadratic", lambda: check_adam(False))
    report.run("optax 2", "projected adam, bounded quadratic", lambda: check_adam(True))
    report.run("optax 2/3", "lbfgs + zoom line search on a pure_callback objective (eager)", check_lbfgs_callback)
    report.run("optax 3", "lbfgs step under jax.jit with the pure_callback objective", check_lbfgs_jit)
    report.run("optax 3", "plain numpy value_fn without the wrapper", check_plain_value_fn)
    report.run("optax 4", "optax.partition on a segment dict", check_partition)
    report.run("optax 5", "projection_box with ±inf bounds", check_projection_box_inf)
    report.run("optax 7.2", "learning-rate schedule names", check_schedules)
    report.summary()
