"""Unit tests of the optax backend's Kronecker-factored methods, shampoo and soap (section 7.6).

The problem is Phase 0's two-layer Kronecker test (spikes/optimization_backends/
spike_optax_precond.py): per layer, 0.5 ||A W B - T||^2 + 0.5 ||b - b_t||^2 with left and right
factors of condition number ~30 each, so each weight matrix has a Kronecker-structured Hessian of
condition ~1e3 that a per-matrix preconditioner can undo and Adam's diagonal one cannot. Two
replicated coefficients with their own quadratic sit in front of the weights, as in a driver's
'coeffs' run with a network. The weights segment carries the network's unravel (here
ravel_pytree's), as _ODEConstrainedOptimization._parameter_segments attaches it.

The tests check convergence against Adam, that every segment other than the weights gets Adam,
the layered pytree and float64 state, DIMSWE's Shampoo and SOAP defaults, bounds, and the layout
and missing-package errors. They run in the optax CI job, which installs the optax-precond extra;
the Shampoo tests skip without flax and chex, the SOAP tests without soap_jax.
"""

import sys

import numpy as np
import pytest

pytest.importorskip('optax')

from dimswe.optimize_common import ReducedProblem, Segment, run_minimize  # noqa: E402
from dimswe.optimize_optax import (PRECOND_METHODS, SHAMPOO_DEFAULTS, SOAP_DEFAULTS, SegmentTree,  # noqa: E402
                                   build_first_order, import_optax, import_shampoo, import_soap, make_transform,
                                   run_optax_minimize, shampoo_kwargs, soap_kwargs)

pytestmark = pytest.mark.optax

jax, jnp, optax = import_optax()
from jax.flatten_util import ravel_pytree  # noqa: E402

SHAPES = [(4, 8), (8, 2)]
COEFF_TARGET = np.array([0.3, -0.7])
WEIGHTS_NAME = 'weights:net.weights'


def needs(method):
    """Skip unless the packages of a preconditioned method are installed."""
    module = {'shampoo': 'flax', 'soap': 'soap_jax'}[method]
    pytest.importorskip(module)
    if method == 'shampoo':
        pytest.importorskip('chex')


class KroneckerProblem:
    """Two coefficients and a two-layer network's weights; see the module docstring."""

    def __init__(self, seed=0):
        """Draw the factors and targets from a seeded generator (Phase 0's construction)."""
        rng = np.random.default_rng(seed)
        self.data = []
        for (m, n) in SHAPES:
            qa, _ = np.linalg.qr(rng.standard_normal((m, m)))
            qb, _ = np.linalg.qr(rng.standard_normal((n, n)))
            a = qa @ np.diag(np.geomspace(1.0, 30.0, m)) @ qa.T
            b = qb @ np.diag(np.geomspace(1.0, 30.0, n)) @ qb.T
            self.data.append((jnp.asarray(a), jnp.asarray(b), jnp.asarray(rng.standard_normal((m, n))),
                              jnp.asarray(rng.standard_normal(n))))
        params0 = [{'w': jnp.zeros(s), 'b': jnp.zeros(s[1])} for s in SHAPES]
        flat, self.unravel = ravel_pytree(params0)
        self.nweights = flat.size
        self.weights_grad = jax.jit(jax.grad(lambda w: self.weights_loss(w)))

    def weights_loss(self, w):
        """The network part of the loss, a JAX function of the flat weights."""
        total = 0.0
        for layer, (a, b, target, bias_target) in zip(self.unravel(w), self.data):
            total = total + 0.5 * jnp.sum((a @ layer['w'] @ b - target) ** 2) \
                + 0.5 * jnp.sum((layer['b'] - bias_target) ** 2)
        return total

    def fun(self, x):
        """The full objective: the network loss plus the coefficients' quadratic."""
        return float(self.weights_loss(jnp.asarray(x[2:]))) + 0.5 * float(np.sum((x[:2] - COEFF_TARGET) ** 2))

    def jac(self, x):
        """The gradient of fun."""
        return np.concatenate([x[:2] - COEFF_TARGET, np.asarray(self.weights_grad(jnp.asarray(x[2:])))])

    def relative_weights_loss(self, x):
        """Network loss at x relative to its value at zero weights (the start)."""
        return float(self.weights_loss(jnp.asarray(x[2:]))) / float(self.weights_loss(jnp.zeros(self.nweights)))

    def problem(self, unravel=True, free_mask=None, scale=None, bounds=None, with_weights=True):
        """A ReducedProblem from zero, with segments 'coeffs' (2 entries) and the network's weights.

        unravel=False leaves the weights segment without its unravel; with_weights=False labels
        the network's entries as a second coefficients segment instead.
        """
        if with_weights:
            second = Segment(WEIGHTS_NAME, 'weights', self.nweights, False, self.unravel if unravel else None)
        else:
            second = Segment('more-coeffs', 'coeffs', self.nweights)
        return ReducedProblem(self.fun, self.jac, np.zeros(2 + self.nweights), free_mask=free_mask,
                              scaling_factors=scale, bounds=bounds, segments=[Segment('coeffs', 'coeffs', 2), second])


def run(problem, method, maxiter, learning_rate=0.01, **kw):
    """Run a fixed number of iterations (gtol and ftol off) and return (x_full, result)."""
    options = {'kwargs': {'learning_rate': learning_rate}}
    options.update(kw.pop('backend_options', {}))
    return run_optax_minimize(problem, method=method, gtol=0.0, ftol=0.0, maxiter=maxiter, verbose=False,
                              return_result=True, backend_options=options, **kw)


# Phase 0 measured, and this problem reproduces through the backend (1000 iterations, learning
# rate 0.01, relative network loss): Adam 8.5e-2, SOAP 3.4e-4, Shampoo 5.4e-11. The thresholds
# leave 10x (SOAP) and ~200x (Shampoo) for platform differences in the eigendecompositions and
# matrix roots, and both stay far below Adam's value, which is what the methods are for.
PRECOND_THRESHOLDS = {'shampoo': 1e-8, 'soap': 3e-3}
ADAM_FLOOR = 1e-2


@pytest.mark.parametrize('method', PRECOND_METHODS)
def test_preconditioned_methods_beat_adam_on_a_kronecker_problem(method):
    needs(method)
    kron = KroneckerProblem()
    x_adam, _ = run(kron.problem(), 'adam', 1000)
    x, res = run(kron.problem(), method, 1000)
    assert kron.relative_weights_loss(x_adam) > ADAM_FLOOR, 'the problem no longer separates the methods'
    assert kron.relative_weights_loss(x) < PRECOND_THRESHOLDS[method], (method, kron.relative_weights_loss(x))
    # the coefficients' own quadratic is solved by the Adam half of the run. Checked on the last
    # iterate: x is the best iterate by the *total* loss, and SOAP's network loss is not monotone,
    # so its best iterate can come early (625 of 1000 locally, earlier on CI, where the
    # coefficients were 2e-6 from their target), while the last iterate's coefficients are Adam's
    np.testing.assert_allclose(res.x_last[:2], COEFF_TARGET, atol=1e-8)
    assert res.optax_method == method and res.nit == 1000 and res.status == 1


@pytest.mark.parametrize('method', PRECOND_METHODS)
def test_segments_other_than_weights_get_adam_with_the_same_learning_rate(method):
    needs(method)
    kron = KroneckerProblem()
    # the two parts of the loss are separate, so the coefficients' iterates must be Adam's exactly
    _, res = run(kron.problem(), method, 40, learning_rate=0.02)
    _, res_adam = run(kron.problem(), 'adam', 40, learning_rate=0.02)
    np.testing.assert_allclose(res.x_last[:2], res_adam.x_last[:2], rtol=1e-12, atol=0.0)
    # ... unless the user's partition gives them another transform
    sgd = {'partition': {'coeffs': {'method': 'sgd', 'kwargs': {'learning_rate': 0.1}}}}
    _, res_sgd = run(kron.problem(), method, 40, learning_rate=0.02, backend_options=sgd)
    np.testing.assert_allclose(res_sgd.x_last[:2], COEFF_TARGET * (1.0 - 0.9 ** 40), rtol=1e-12)


@pytest.mark.parametrize('method', PRECOND_METHODS)
def test_weights_are_seen_in_layer_shapes_with_float64_state(method):
    needs(method)
    kron = KroneckerProblem()
    problem = kron.problem()
    tree = SegmentTree(problem, layered=True)
    z = np.random.default_rng(1).standard_normal(problem.z0.size)
    pytree = tree.to_tree(jnp, z)
    assert [tuple(layer['w'].shape) for layer in pytree[WEIGHTS_NAME]] == SHAPES
    assert pytree['coeffs'].shape == (2,)
    np.testing.assert_array_equal(tree.from_tree(pytree), z)
    # every floating-point array of the optimizer state is float64 (the vendored Shampoo is
    # patched from float32 to the x64 dtype; SOAP follows its parameters)
    state = build_first_order(optax, method, {}, tree).init(pytree)
    dtypes = {leaf.dtype for leaf in jax.tree_util.tree_leaves(state) if jnp.issubdtype(leaf.dtype, jnp.floating)}
    assert dtypes == {jnp.dtype('float64')}


def test_shampoo_defaults_and_options():
    assert shampoo_kwargs(None) == dict(SHAMPOO_DEFAULTS, learning_rate=1e-3)
    merged = shampoo_kwargs({'learning_rate': 0.1, 'block_size': 16})
    assert merged['block_size'] == 16 and merged['learning_rate'] == 0.1 and merged['exponent_override'] == 2
    # DIMSWE's choices from Phase 0 (section 7.6), not upstream's
    assert SHAMPOO_DEFAULTS['graft_type'] == 'ADAGRAD' and SHAMPOO_DEFAULTS['exponent_override'] == 2
    assert SHAMPOO_DEFAULTS['best_effort_shape_interpretation'] is False
    assert SHAMPOO_DEFAULTS['weight_decay'] == 0.0


def test_soap_defaults():
    assert SOAP_DEFAULTS == {'weight_decay': 0.0}
    assert soap_kwargs(None) == {'weight_decay': 0.0, 'learning_rate': 1e-3}
    assert soap_kwargs({'weight_decay': 0.1})['weight_decay'] == 0.1


def test_shampoo_graft_type_by_name():
    needs('shampoo')
    shampoo = import_shampoo()
    assert shampoo.GraftingType.RMSPROP is not None
    make_transform(optax, 'shampoo', {'graft_type': 'rmsprop'})
    with pytest.raises(ValueError, match='unknown Shampoo graft_type'):
        make_transform(optax, 'shampoo', {'graft_type': 'newton'})


@pytest.mark.parametrize('method', PRECOND_METHODS)
def test_bounds_are_projected(method):
    needs(method)
    kron = KroneckerProblem()
    n = 2 + kron.nweights
    lb = np.full(n, -np.inf)
    lb[1] = -0.5                       # above the coefficient's target -0.7: active at the solution
    x, _ = run(kron.problem(bounds=(lb, np.full(n, np.inf))), method, 200)
    assert x[1] == -0.5 and np.all(x >= lb)


@pytest.mark.parametrize('method', PRECOND_METHODS)
def test_layout_errors(method):
    kron = KroneckerProblem()
    n = 2 + kron.nweights
    with pytest.raises(ValueError, match='trains no network'):
        run(kron.problem(with_weights=False), method, 1)
    weights_fixed = np.ones(n, dtype=bool)
    weights_fixed[2:] = False
    with pytest.raises(ValueError, match='trains no network'):
        run(kron.problem(free_mask=weights_fixed), method, 1)
    with pytest.raises(ValueError, match='layer shapes'):
        run(kron.problem(unravel=False), method, 1)
    part_fixed = np.ones(n, dtype=bool)
    part_fixed[5] = False
    with pytest.raises(ValueError, match='all weights'):
        run(kron.problem(free_mask=part_fixed), method, 1)
    scale = np.ones(n)
    scale[-1] = 2.0
    with pytest.raises(ValueError, match='scale 1'):
        run(kron.problem(scale=scale), method, 1)
    # scaled coefficients are fine: only the weights must be the network's own values
    scale = np.ones(n)
    scale[0] = 2.0
    needs(method)
    run(kron.problem(scale=scale), method, 1)


def test_reached_through_run_minimize():
    needs('shampoo')
    kron = KroneckerProblem()
    _, res = run_minimize(kron.problem(), backend='optax', method='Shampoo', gtol=0.0, ftol=0.0, maxiter=3,
                          verbose=False, return_result=True)
    assert res.optax_method == 'shampoo' and res.nit == 3


@pytest.mark.parametrize('method, module, importer', [('shampoo', 'flax', import_shampoo),
                                                      ('soap', 'soap_jax', import_soap)])
def test_missing_packages_name_the_extra(monkeypatch, method, module, importer):
    # a None entry in sys.modules makes the import fail; drop cached modules that import it
    monkeypatch.setitem(sys.modules, module, None)
    for name in list(sys.modules):
        if name.startswith('dimswe.third_party.scalable_shampoo'):
            monkeypatch.delitem(sys.modules, name)
    with pytest.raises(ImportError, match=r'optax-precond'):
        importer()
    kron = KroneckerProblem()
    with pytest.raises(ImportError, match=r'optax-precond'):
        run(kron.problem(), method, 1)
