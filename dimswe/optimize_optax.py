"""optax optimizer backend: JAX first-order methods and L-BFGS on a ``ReducedProblem`` (serial).

optax (and JAX) are optional: this module imports without them, and running it raises an
ImportError that names the ``optax`` extra. The import turns on ``jax_enable_x64``, so the
optimizer state is float64 like the rest of DIMSWE (TODO-optimization-backends.md section 7).

Reached through ``run_minimize(problem, backend='optax', ...)``, or a driver's
``optimize(..., backend='optax')``. Methods (``OPTAX_METHODS``):

- ``adam`` (default), ``adamw``, ``rmsprop``, ``sgd``: first-order methods, with bounds handled
  by projecting onto the box after every step; the result is the **best** iterate seen;
- ``lbfgs``: optax's L-BFGS with its zoom line search, unbounded; the objective is wrapped as a
  JAX function (``jax_objective``) so the line search can evaluate it;
- ``shampoo``, ``soap`` (experimental, extra ``optax-precond``): Kronecker-factored preconditioners
  for the network weights (section 7.6). They see each network's weights in its layer shapes (the
  segment's ``unravel``), apply to the ``weights`` segments only, and every other segment gets
  ``adam`` with the same learning rate unless ``partition`` says otherwise. Shampoo is Google
  Research's distributed Shampoo, vendored in ``dimswe.third_party.scalable_shampoo`` with a
  float64 patch and DIMSWE's own defaults (``SHAMPOO_DEFAULTS``); SOAP is ``soap_jax``, with
  ``weight_decay`` 0 by default.

The optimization vector z is the reduced, scaled vector (x / scale on free entries), so learning
rates are in those variables. It is presented to optax as a dict keyed by segment name (see
``ReducedProblem.segments``), so ``backend_options['partition']`` can give each kind of parameter
(``coeffs``, ``weights``, ``ic``, ``ic-params``) or each named segment its own transform.

backend_options:

- ``kwargs``: keyword arguments of the method (``learning_rate`` defaults to 1e-3 for the
  first-order methods; ``memory_size`` to 10 for lbfgs);
- ``schedule``: ``{'name': <optax.schedules function>, 'kwargs': {...}}``, used as the learning rate;
- ``partition``: ``{label: {'method': ..., 'kwargs': ..., 'schedule': ...}}``; a segment's label is
  its name if listed, else its kind if listed, else it uses the main method;
- ``clip_norm``: clip the gradient to this global norm before the method;
- ``patience``: iterations without a relative improvement of ``ftol`` before stopping (default 20
  for first-order methods, 1 for lbfgs).

Stopping: ``gtol`` on the 2-norm of the projected gradient, ``ftol`` through ``stalled`` with
``patience`` (first-order methods are not monotone), ``xtol`` on the step 2-norm (zero steps at
the start, such as SOAP's first, do not count), and ``maxiter`` updates. ``ftol <= 0`` (or None)
turns the ftol test off: with ftol 0, ``stalled`` would stop an oscillating run whenever
``patience`` iterations pass without a new best value, which is not what "no ftol" means.
"""
import numpy as np
import scipy as sp

from .optimize_common import (IterationReporter, MethodTable, finish_result, ftol_reached, projected_gradient_norm,
                              resolve_hessp_use, stalled)

FIRST_ORDER_METHODS = ('adam', 'adamw', 'rmsprop', 'sgd')
# Kronecker-factored preconditioners for network weights (section 7.6); first-order in cost
PRECOND_METHODS = ('shampoo', 'soap')

# optax's capabilities for the shared validation (TODO-optimization-backends.md section 7.5)
OPTAX_METHODS = MethodTable(
    backend='optax',
    known=FIRST_ORDER_METHODS + ('lbfgs',) + PRECOND_METHODS,
    hessp=(),
    hessp_required=(),
    bounded=FIRST_ORDER_METHODS + PRECOND_METHODS,
    gradient_required=FIRST_ORDER_METHODS + ('lbfgs',) + PRECOND_METHODS,
    # lbfgs has no bound handling, so bounds with it are an error
    strict_bounds=True,
    # optax keeps the whole vector on every rank
    distributed=False,
    gtol_norm='l2',
    default_unbounded='adam',
    default_bounded='adam',
    case='lower',
    bounds_hint=('use a first-order method (adam, adamw, rmsprop, sgd: projected onto the bounds), SciPy L-BFGS-B '
                 'or TAO blmvm, or optimize without bounds (use_bounds=False)'),
)

OPTAX_OPTION_KEYS = ('kwargs', 'schedule', 'partition', 'clip_norm', 'patience')
DEFAULT_LEARNING_RATE = 1e-3

# DIMSWE's Shampoo defaults, not upstream's (Phase 0, on a Kronecker-structured two-layer problem;
# TODO-optimization-backends.md section 7.6): a Kronecker factor per weight dimension (upstream
# merges small dimensions into one vector), inverse square roots of the factors (upstream: fourth
# roots), Adagrad grafting (upstream's SGD grafting needs lr < 2/lambda_max and diverged at every
# rate tried), and a preconditioner recomputed every step (the factors are small).
SHAMPOO_DEFAULTS = {
    'block_size': 128,
    'beta2': 0.99,
    'start_preconditioning_step': 1,
    'preconditioning_compute_steps': 1,
    'graft_type': 'ADAGRAD',
    'best_effort_shape_interpretation': False,
    'exponent_override': 2,
    'weight_decay': 0.0,
}
# DIMSWE's SOAP defaults: no decoupled weight decay (soap-jax 0.2.2's default too)
SOAP_DEFAULTS = {'weight_decay': 0.0}
DEFAULT_PATIENCE = {'lbfgs': 1}
DEFAULT_FIRST_ORDER_PATIENCE = 20


def import_optax():
    """Import jax (with float64 enabled) and optax; return (jax, jnp, optax).

    Raises ImportError naming the optax extra when either is missing. x64 is process-global and
    is turned on before any array is created, as dimswe.ml.jax_setup does for the learned
    components; unlike that module, this works on the Firedrake release too.
    """
    try:
        import jax
        jax.config.update('jax_enable_x64', True)
        import jax.numpy as jnp
        import optax
    except ImportError as exc:
        raise ImportError("the optax optimizer backend needs jax and optax: pip install 'dimswe[optax]' "
                          "(or pip install optax); " + str(exc)) from exc
    return jax, jnp, optax


def require_dependencies():
    """Raise ImportError (naming the optax extra) if jax or optax cannot be imported."""
    import_optax()


def import_shampoo():
    """Return the vendored, float64-patched distributed_shampoo module (needs flax and chex).

    Raises ImportError naming the optax-precond extra when flax or chex is missing.
    """
    import_optax()   # x64 must be on before the module builds any state
    try:
        from .third_party.scalable_shampoo import distributed_shampoo
    except ImportError as exc:
        raise ImportError("optax method shampoo needs flax and chex: pip install 'dimswe[optax-precond]'; "
                          + str(exc)) from exc
    return distributed_shampoo


def import_soap():
    """Return the soap_jax module, raising ImportError naming the optax-precond extra when missing."""
    import_optax()
    try:
        import soap_jax
    except ImportError as exc:
        raise ImportError("optax method soap needs soap-jax: pip install 'dimswe[optax-precond]' (soap-jax is "
                          "installed from git, see pyproject.toml); " + str(exc)) from exc
    return soap_jax


def shampoo_kwargs(kwargs):
    """Return distributed_shampoo's keyword arguments: SHAMPOO_DEFAULTS updated with kwargs.

    graft_type is given by name (for example 'RMSPROP') and turned into the module's enum;
    learning_rate defaults to DEFAULT_LEARNING_RATE.
    """
    merged = dict(SHAMPOO_DEFAULTS, **(kwargs or {}))
    merged.setdefault('learning_rate', DEFAULT_LEARNING_RATE)
    return merged


def soap_kwargs(kwargs):
    """Return soap_jax.soap's keyword arguments: SOAP_DEFAULTS updated with kwargs."""
    merged = dict(SOAP_DEFAULTS, **(kwargs or {}))
    merged.setdefault('learning_rate', DEFAULT_LEARNING_RATE)
    return merged


def jax_objective(problem):
    """Return the problem's objective as a differentiable JAX function of the reduced vector z.

    optax's L-BFGS line search evaluates a value_fn that jax.value_and_grad can differentiate
    (section 7.4). The Firedrake objective is numpy code, so the primal is a jax.pure_callback to
    problem.fun and the VJP a callback to problem.jac times the cotangent. The problem memoizes
    its last point, so a callback repeated at the same point costs nothing; the objective is
    deterministic in z, so it qualifies as pure.
    """
    jax, jnp, _ = import_optax()

    @jax.custom_vjp
    def objective(z):
        return jax.pure_callback(lambda zz: np.float64(problem.fun(np.asarray(zz))),
                                 jax.ShapeDtypeStruct((), jnp.float64), z)

    def forward(z):
        return objective(z), z

    def backward(z, cotangent):
        gradient = jax.pure_callback(lambda zz: np.asarray(problem.jac(np.asarray(zz)), dtype=np.float64),
                                     jax.ShapeDtypeStruct(z.shape, jnp.float64), z)
        return (cotangent * gradient,)

    objective.defvjp(forward, backward)
    return objective


class SegmentTree:
    """Convert the reduced vector z to and from a dict of float64 arrays keyed by segment name.

    Segments without free entries are left out. With layered=True, a 'weights' segment with an
    unravel function becomes its network's parameter pytree (layer matrices and biases) instead
    of one flat array; ravel_pytree flattens it back. Labels for optax.partition come from
    labels(partition): a segment's name if it is a partition key, else its kind if that is, else
    '__default__' (the main method).
    """

    def __init__(self, problem, layered=False):
        """Read the segments' slices of z (and, if layered, the weights' unravel) from the problem."""
        slices = problem.segment_slices()
        self.size = problem.z0.size
        self.slices = {seg.name: slices[seg.name] for seg in problem.segments
                       if slices[seg.name].stop > slices[seg.name].start}
        self.kinds = {seg.name: seg.kind for seg in problem.segments if seg.name in self.slices}
        self.unravels = {seg.name: seg.unravel for seg in problem.segments
                         if layered and seg.name in self.slices and seg.kind == 'weights' and seg.unravel is not None}
        # every segment name and kind, free or not: what a partition label may refer to
        self.known_labels = {seg.name for seg in problem.segments} | {seg.kind for seg in problem.segments}

    def to_tree(self, jnp, z):
        """Return {segment name: jnp float64 array, or a layer pytree for layered weights} for z."""
        z = np.asarray(z, dtype=np.float64)
        tree = {}
        for name, sl in self.slices.items():
            flat = jnp.asarray(z[sl])
            tree[name] = self.unravels[name](flat) if name in self.unravels else flat
        return tree

    def from_tree(self, tree):
        """Return the reduced vector z held by a tree of to_tree's form."""
        from jax.flatten_util import ravel_pytree
        z = np.empty(self.size)
        for name, sl in self.slices.items():
            value = ravel_pytree(tree[name])[0] if name in self.unravels else tree[name]
            z[sl] = np.asarray(value, dtype=np.float64)
        return z

    def labels(self, partition):
        """Return {segment name: partition label} (see the class docstring)."""
        return {name: name if name in partition else self.kinds[name] if self.kinds[name] in partition
                else '__default__' for name in self.slices}


def make_transform(optax, method, kwargs=None, schedule=None):
    """Return the optax GradientTransformation of a first-order or preconditioned method.

    kwargs are the method's keyword arguments; learning_rate defaults to DEFAULT_LEARNING_RATE
    (shampoo and soap start from SHAMPOO_DEFAULTS / SOAP_DEFAULTS). schedule {'name', 'kwargs'}
    names a function of optax.schedules whose result replaces the learning rate.
    """
    if method not in FIRST_ORDER_METHODS + PRECOND_METHODS:
        raise ValueError('unknown optax first-order method ' + repr(method) + '; choose one of '
                         + ', '.join(FIRST_ORDER_METHODS + PRECOND_METHODS))
    if method == 'shampoo':
        kwargs = shampoo_kwargs(kwargs)
    elif method == 'soap':
        kwargs = soap_kwargs(kwargs)
    else:
        kwargs = dict(kwargs or {})
        kwargs.setdefault('learning_rate', DEFAULT_LEARNING_RATE)
    if schedule:
        name = schedule.get('name')
        if not hasattr(optax.schedules, str(name)):
            raise ValueError('unknown optax schedule ' + repr(name))
        kwargs['learning_rate'] = getattr(optax.schedules, name)(**(schedule.get('kwargs') or {}))
    if method == 'shampoo':
        shampoo = import_shampoo()
        graft = kwargs['graft_type']
        if isinstance(graft, str):
            if not hasattr(shampoo.GraftingType, graft.upper()):
                raise ValueError('unknown Shampoo graft_type ' + repr(graft))
            kwargs['graft_type'] = getattr(shampoo.GraftingType, graft.upper())
        return shampoo.distributed_shampoo(**kwargs)
    if method == 'soap':
        return import_soap().soap(**kwargs)
    return getattr(optax, method)(**kwargs)


def build_first_order(optax, method, options, tree):
    """Return the optax transformation for a first-order run: partition, method and clipping.

    Without options['partition'] it is the method itself; with it, optax.partition applies each
    label's transform to its segments, and segments without a label get the main method. A label
    must be a segment name or kind of the problem (ValueError otherwise).
    clip_by_global_norm(options['clip_norm']) is chained in front when set.
    """
    main = make_transform(optax, method, options.get('kwargs'), options.get('schedule'))
    partition = options.get('partition') or {}
    if method in PRECOND_METHODS:
        # the preconditioner applies to the network weights only; every other segment gets adam
        # with the same learning rate (or schedule), unless the user's partition says otherwise
        learning_rate = {'learning_rate': (options.get('kwargs') or {}).get('learning_rate', DEFAULT_LEARNING_RATE)}
        adam = make_transform(optax, 'adam', learning_rate, options.get('schedule'))
        transforms = {'__default__': adam, 'weights': main}
        for label, spec in partition.items():
            spec = dict(spec or {})
            unknown = sorted(set(spec) - {'method', 'kwargs', 'schedule'})
            if unknown:
                raise ValueError('unknown keys ' + str(unknown) + ' in optax partition entry ' + repr(label))
            transforms[label] = make_transform(optax, spec.get('method', method), spec.get('kwargs'),
                                               spec.get('schedule'))
        transform = optax.partition(transforms, tree.labels(transforms))
    elif partition:
        transforms = {'__default__': main}
        for label, spec in partition.items():
            spec = dict(spec or {})
            unknown = sorted(set(spec) - {'method', 'kwargs', 'schedule'})
            if unknown:
                raise ValueError('unknown keys ' + str(unknown) + ' in optax partition entry ' + repr(label))
            transforms[label] = make_transform(optax, spec.get('method', method), spec.get('kwargs'),
                                               spec.get('schedule'))
        transform = optax.partition(transforms, tree.labels(partition))
    else:
        transform = main
    # a label that matches no segment would silently do nothing, so it is an error
    unmatched = sorted(str(label) for label in partition if label not in tree.known_labels)
    if unmatched:
        raise ValueError('optax partition labels ' + str(unmatched) + ' match no segment name or kind; this '
                         'problem has ' + ', '.join(sorted(tree.known_labels)))
    if options.get('clip_norm') is not None:
        transform = optax.chain(optax.clip_by_global_norm(float(options['clip_norm'])), transform)
    return transform


def check_preconditioned_layout(problem, method):
    """Check that shampoo/soap can see the network weights as layer matrices; raise ValueError if not.

    The problem needs at least one 'weights' segment with free entries, and every such segment
    needs an unravel function (its network), all of its entries free (networks.<block>.fixed
    fixes a whole network, so a partly fixed one means a bespoke free mask) and scale 1, so that
    its reduced entries are the network's weights themselves (section 7.6).
    """
    slices = problem.segment_slices()
    weights = [seg for seg in problem.segments if seg.kind == 'weights' and slices[seg.name].stop > slices[seg.name].start]
    if not weights:
        raise ValueError('optax method ' + method + ' preconditions network weights, but this problem trains no network')
    start = 0
    for seg in problem.segments:
        if seg.kind == 'weights' and seg in weights:
            sl = slices[seg.name]
            if seg.unravel is None:
                raise ValueError('optax method ' + method + ' needs the layer shapes of ' + seg.name
                                 + ', but the model does not provide its network')
            if sl.stop - sl.start != seg.size:
                raise ValueError('optax method ' + method + ' needs all weights of ' + seg.name + ' free, '
                                 + 'but only part of the network is optimized')
            if not np.all(problem.scale[start:start + seg.size] == 1.0):
                raise ValueError('optax method ' + method + ' needs scale 1 on the weights of ' + seg.name)
        start += seg.size


def check_options(method, backend_options):
    """Validate backend_options for method; return them as a dict."""
    options = dict(backend_options or {})
    unknown = sorted(set(options) - set(OPTAX_OPTION_KEYS))
    if unknown:
        raise ValueError('unknown optax backend_options ' + str(unknown) + '; allowed: ' + ', '.join(OPTAX_OPTION_KEYS))
    if method == 'lbfgs':
        for key in ('partition', 'schedule', 'clip_norm'):
            if options.get(key):
                raise ValueError('optax lbfgs does not take backend_options[' + repr(key) + ']')
    return options


def run_optax_minimize(problem, method='adam', use_jacobian=True, gtol=1e-5, ftol=1e-5, maxiter=200000,
                       callback=None, return_result=False, verbose=True, use_hessp=None, use_bounds=True,
                       xtol=None, backend_options=None):
    """Minimize a ReducedProblem with an optax method; return x_full or (x_full, OptimizeResult).

    The signature is the one shared by every backend (see run_minimize); see the module docstring
    for the methods, backend_options and stopping rules. Each iteration costs one objective and
    one gradient evaluation (lbfgs adds its line-search evaluations). callback(iteration, x_full,
    f, gnorm) is called at every evaluated iterate, from iteration 0.

    The OptimizeResult has x (reduced; the best iterate for first-order methods, the last for
    lbfgs), fun, nit (updates made), success, status (0 converged, 1 iteration limit), message
    (the stop reason), optax_method, and for first-order methods x_last and fun_last (the last
    iterate) and best_iteration, plus the counters of finish_result (hessp_used is False: optax
    uses no Hessian-vector products).
    """
    jax, jnp, optax = import_optax()
    name = OPTAX_METHODS.normalize(method)
    if name not in OPTAX_METHODS.known:
        raise ValueError('unknown optax method ' + repr(method) + '; choose one of ' + ', '.join(OPTAX_METHODS.known))
    bounds = problem.reduced_bounds() if use_bounds else None
    resolve_hessp_use(name, use_hessp, use_jacobian, problem.has_hessp(), bounds is not None, table=OPTAX_METHODS)
    options = check_options(name, backend_options)
    patience = int(options.get('patience', DEFAULT_PATIENCE.get(name, DEFAULT_FIRST_ORDER_PATIENCE)))
    reporter = IterationReporter(problem, callback)
    if name == 'lbfgs':
        outcome = _run_lbfgs(jax, jnp, optax, problem, options, gtol, ftol, maxiter, xtol, patience, reporter)
    else:
        outcome = _run_first_order(jnp, optax, problem, name, options, bounds, gtol, ftol, maxiter, xtol, patience,
                                   reporter)
    z, value, nit, reason, extra = outcome
    converged = reason != 'maxiter'
    messages = {'gtol': 'projected gradient norm <= gtol', 'ftol': 'no relative improvement > ftol within patience',
                'xtol': 'step norm <= xtol', 'maxiter': 'iteration limit reached'}
    res = sp.optimize.OptimizeResult(x=z, fun=float(value), nit=int(nit), success=converged,
                                     status=0 if converged else 1, message=messages[reason], optax_method=name,
                                     **extra)
    finish_result(res, problem, 'optax', False, verbose, use_jacobian=use_jacobian)
    x_opt = problem.to_full(z)
    if return_result:
        return x_opt, res
    return x_opt


def _run_first_order(jnp, optax, problem, method, options, bounds, gtol, ftol, maxiter, xtol, patience, reporter):
    """Projected first-order loop (section 7.3); returns (best z, best f, nit, reason, extra fields)."""
    import jax
    if method in PRECOND_METHODS:
        check_preconditioned_layout(problem, method)
    tree = SegmentTree(problem, layered=method in PRECOND_METHODS)
    transform = build_first_order(optax, method, options, tree)
    lb, ub = bounds if bounds is not None else (None, None)

    def project(z):
        # projection onto the box after every step (projected gradient method)
        return z if bounds is None else np.clip(z, lb, ub)

    # one compiled step: the transformation's update and apply_updates. Shampoo's and SOAP's
    # updates are many small array operations, which run hundreds of times slower op by op
    @jax.jit
    def step_tree(gradient_tree, state, z_tree):
        updates, state = transform.update(gradient_tree, state, z_tree)
        return optax.apply_updates(z_tree, updates), state

    z = project(np.array(problem.z0, dtype=float))
    state = transform.init(tree.to_tree(jnp, z))
    history = []
    best_value, best_z, best_iteration = np.inf, z.copy(), 0
    moved = False
    step = None
    reason = 'maxiter'
    k = 0
    while True:
        value = problem.fun(z)
        gradient = problem.jac(z)
        reporter.report(k, z, value)
        history.append(value)
        if value < best_value:
            best_value, best_z, best_iteration = value, z.copy(), k
        if projected_gradient_norm(z, gradient, lb, ub, vector_norm=problem.global_norm) <= gtol:
            reason = 'gtol'
            break
        if k > 0 and ftol and ftol > 0 and stalled(history, ftol, patience):
            reason = 'ftol'
            break
        # zero steps at the start (for example SOAP's first update) do not count for xtol
        if xtol is not None and moved and step <= xtol:
            reason = 'xtol'
            break
        if k >= maxiter:
            break
        z_tree, state = step_tree(tree.to_tree(jnp, gradient), state, tree.to_tree(jnp, z))
        z_new = project(tree.from_tree(z_tree))
        step = float(problem.global_norm(z_new - z))
        moved = moved or step > 0.0
        z = z_new
        k += 1
    extra = {'x_last': z.copy(), 'fun_last': float(history[-1]), 'best_iteration': int(best_iteration)}
    return best_z, best_value, k, reason, extra


def _run_lbfgs(jax, jnp, optax, problem, options, gtol, ftol, maxiter, xtol, patience, reporter):
    """optax L-BFGS loop with the zoom line search (section 7.4); returns (z, f, nit, reason, {})."""
    kwargs = dict(options.get('kwargs') or {})
    kwargs.setdefault('memory_size', 10)
    transform = optax.lbfgs(**kwargs)
    objective = jax_objective(problem)
    value_and_grad = optax.value_and_grad_from_state(objective)
    params = jnp.asarray(np.array(problem.z0, dtype=np.float64))
    state = transform.init(params)
    history = []
    step = None
    reason = 'maxiter'
    k = 0
    while True:
        # value and gradient come from the line search's state when it already has them
        jax_value, gradient = value_and_grad(params, state=state)
        z = np.asarray(params, dtype=np.float64)
        value = float(jax_value)
        reporter.report(k, z, value)
        history.append(value)
        if problem.global_norm(np.asarray(gradient)) <= gtol:
            reason = 'gtol'
            break
        if k > 0 and ftol and ftol > 0 and (stalled(history, ftol, patience) if patience > 1
                                            else ftol_reached(history[-2], value, ftol)):
            reason = 'ftol'
            break
        if xtol is not None and step is not None and 0.0 < step <= xtol:
            reason = 'xtol'
            break
        if k >= maxiter:
            break
        updates, state = transform.update(gradient, state, params, value=jax_value, grad=gradient,
                                          value_fn=objective)
        new_params = optax.apply_updates(params, updates)
        step = float(problem.global_norm(np.asarray(new_params) - z))
        params = new_params
        k += 1
    return np.asarray(params, dtype=np.float64), history[-1], k, reason, {}
