"""Unit tests of the optax optimizer backend (TODO-optimization-backends.md sections 7 and 10).

Seeded quadratics f(x) = 0.5 sum_i d_i (x_i - c_i)^2 wrapped in a ReducedProblem. They check
every method against the known minimizer (first-order methods to their stopping tolerance, with
a decaying learning rate where the method needs one; projected onto bounds), the best iterate,
partitioned learning rates per segment, gradient clipping and schedules, the ftol and xtol
stopping rules, the callback rows, lbfgs through the JAX wrapper, and the validation errors.

optax is installed only in the dedicated CI job (marker optax); elsewhere these tests skip.
"""

import numpy as np
import pytest

pytest.importorskip('optax')

from dimswe.optimize_common import ReducedProblem, Segment, run_minimize  # noqa: E402
from dimswe.optimize_optax import OPTAX_METHODS, require_dependencies, run_optax_minimize  # noqa: E402

pytestmark = pytest.mark.optax

N = 8
# learning rates halving every 100 steps, so Adam-type methods settle instead of oscillating
DECAY = {'name': 'exponential_decay', 'kwargs': {'init_value': 0.1, 'transition_steps': 100, 'decay_rate': 0.5}}


class Quadratic:
    """f(x) = 0.5 sum d (x - c)^2 with d in [1, 10], and lower bounds active on every third entry."""

    def __init__(self, seed=0, n=N):
        rng = np.random.default_rng(seed)
        self.d = np.geomspace(1.0, 10.0, n)
        self.c = rng.standard_normal(n)
        self.lb = np.full(n, -np.inf)
        self.lb[::3] = self.c[::3] + 0.5
        self.ub = np.full(n, np.inf)

    def fun(self, x):
        return 0.5 * float(np.sum(self.d * (x - self.c) ** 2))

    def jac(self, x):
        return self.d * (x - self.c)

    def minimizer(self, bounded):
        return np.maximum(self.c, self.lb) if bounded else self.c.copy()

    def problem(self, bounded=False, segments=None, scaled=False):
        n = self.c.size
        scale = np.linspace(0.5, 2.0, n) if scaled else None
        return ReducedProblem(self.fun, self.jac, np.zeros(n), scaling_factors=scale,
                              bounds=(self.lb, self.ub) if bounded else None, segments=segments)


FIRST_ORDER = {
    'sgd': {'kwargs': {'learning_rate': 0.15}},
    'adam': {'schedule': DECAY},
    'adamw': {'schedule': DECAY, 'kwargs': {'weight_decay': 0.0}},
    'rmsprop': {'schedule': DECAY},
}


@pytest.mark.parametrize('bounded', [False, True])
@pytest.mark.parametrize('method', sorted(FIRST_ORDER))
def test_first_order_methods_reach_the_minimizer(method, bounded):
    q = Quadratic()
    x, res = run_optax_minimize(q.problem(bounded=bounded), method=method, gtol=1e-7, ftol=0.0, maxiter=4000,
                                return_result=True, verbose=False, backend_options=FIRST_ORDER[method])
    assert res.success, res.message
    assert 'gradient' in res.message
    # the projected gradient is below gtol = 1e-7 and every curvature d is at least 1, so the
    # error is at most 1e-7 per entry
    assert np.allclose(x, q.minimizer(bounded), atol=1e-7)
    assert res.backend == 'optax' and res.optax_method == method and not res.hessp_used
    if bounded:
        assert np.all(x >= q.lb)


def test_lbfgs_through_the_jax_wrapper():
    q = Quadratic(seed=1)
    problem = q.problem(scaled=True)
    x, res = run_optax_minimize(problem, method='lbfgs', gtol=1e-10, ftol=0.0, maxiter=200, return_result=True,
                                verbose=False)
    assert res.success, res.message
    assert np.allclose(x, q.minimizer(False), atol=1e-8)
    # the memo and value_and_grad_from_state keep evaluations near one per iteration (Phase 0: 1.09)
    assert problem.nfev <= 2 * res.nit + 2


def test_best_iterate_is_returned():
    q = Quadratic(seed=2)
    # a large constant step makes Adam oscillate, so the last iterate is not the best; with
    # ftol 0 the stall test is off, so the oscillating run is not stopped before maxiter
    problem = q.problem()
    x, res = run_optax_minimize(problem, method='adam', gtol=0.0, ftol=0.0, maxiter=60, return_result=True,
                                verbose=False, backend_options={'kwargs': {'learning_rate': 0.5}})
    assert res.fun <= res.fun_last
    assert q.fun(x) == pytest.approx(res.fun)
    assert np.allclose(problem.to_reduced(x), res.x)
    assert res.nit == 60 and not res.success and res.status == 1


def test_partition_gives_each_segment_its_own_transform():
    q = Quadratic(seed=3)
    segments = [Segment('coeffs', 'coeffs', 3), Segment('weights:net.w', 'weights', N - 3)]
    problem = q.problem(segments=segments)
    # coefficients frozen by a zero learning rate; the weights train with the main method
    x = run_optax_minimize(problem, method='sgd', gtol=1e-9, ftol=0.0, maxiter=3000, verbose=False,
                           backend_options={'kwargs': {'learning_rate': 0.15},
                                            'partition': {'coeffs': {'kwargs': {'learning_rate': 0.0}}}})
    assert np.allclose(x[:3], 0.0)
    assert np.allclose(x[3:], q.c[3:], atol=1e-7)
    # a segment's name takes precedence over its kind
    x = run_optax_minimize(q.problem(segments=segments), method='sgd', gtol=1e-9, ftol=0.0, maxiter=3000,
                           verbose=False, backend_options={'kwargs': {'learning_rate': 0.15}, 'partition': {
                               'weights': {'kwargs': {'learning_rate': 0.0}},
                               'weights:net.w': {'kwargs': {'learning_rate': 0.15}}}})
    assert np.allclose(x, q.c, atol=1e-7)


def test_clip_norm_and_schedule_run():
    q = Quadratic(seed=4)
    x = run_optax_minimize(q.problem(), method='adam', gtol=1e-7, ftol=0.0, maxiter=4000, verbose=False,
                           backend_options={'schedule': DECAY, 'clip_norm': 1.0})
    assert np.allclose(x, q.c, atol=1e-5)


def test_ftol_stops_a_stalled_run_and_patience_counts():
    q = Quadratic(seed=5)
    _, res = run_optax_minimize(q.problem(), method='adam', gtol=0.0, ftol=0.5, maxiter=500, return_result=True,
                                verbose=False, backend_options={'patience': 3})
    assert res.success and 'ftol' in res.message and res.nit < 500


def test_xtol_stops_on_a_small_step():
    q = Quadratic(seed=6)
    _, res = run_optax_minimize(q.problem(), method='sgd', gtol=0.0, ftol=0.0, xtol=1e3, maxiter=100,
                                return_result=True, verbose=False)
    assert res.success and 'xtol' in res.message and res.nit == 1


def test_callback_rows_start_at_zero_without_duplicates():
    q = Quadratic(seed=7)
    rows = []
    _, res = run_optax_minimize(q.problem(), method='sgd', gtol=1e-6, ftol=0.0, maxiter=1000, return_result=True,
                                verbose=False, backend_options={'kwargs': {'learning_rate': 0.15}},
                                callback=lambda it, x, f, g: rows.append((it, f, g)))
    iterations = [row[0] for row in rows]
    assert iterations == list(range(res.nit + 1))
    assert rows[0][1] == pytest.approx(q.fun(np.zeros(N)))
    assert all(g is not None for _, _, g in rows)


def test_validation_errors():
    q = Quadratic()
    with pytest.raises(ValueError, match='unknown optax method'):
        run_optax_minimize(q.problem(), method='L-BFGS-B', verbose=False)
    with pytest.raises(ValueError, match='cannot handle bounds'):
        run_optax_minimize(q.problem(bounded=True), method='lbfgs', verbose=False)
    with pytest.raises(ValueError, match='unknown optax backend_options'):
        run_optax_minimize(q.problem(), method='adam', verbose=False, backend_options={'options': {}})
    with pytest.raises(ValueError, match='unknown optax schedule'):
        run_optax_minimize(q.problem(), method='adam', verbose=False, backend_options={'schedule': {'name': 'nope'}})
    with pytest.raises(ValueError, match='unknown keys'):
        run_optax_minimize(q.problem(), method='adam', verbose=False,
                           backend_options={'partition': {'coeffs': {'lr': 1.0}}})
    with pytest.raises(ValueError, match='does not take'):
        run_optax_minimize(q.problem(), method='lbfgs', verbose=False, backend_options={'clip_norm': 1.0})
    # a partition label must name a segment or a segment kind of the problem
    segments = [Segment('coeffs', 'coeffs', 3), Segment('weights:net.w', 'weights', N - 3)]
    with pytest.raises(ValueError, match='match no segment'):
        run_optax_minimize(q.problem(segments=segments), method='adam', verbose=False,
                           backend_options={'partition': {'weights:other.w': {'kwargs': {'learning_rate': 0.0}}}})


def test_defaults_through_run_minimize():
    q = Quadratic(seed=8)
    _, res = run_minimize(q.problem(bounded=True), backend='optax', method=None, gtol=1e-6, ftol=0.0, maxiter=5,
                          return_result=True, verbose=False)
    assert res.optax_method == 'adam' == OPTAX_METHODS.default_method(True)


def test_missing_optax_names_the_extra(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'optax', None)
    with pytest.raises(ImportError, match=r"dimswe\[optax\]"):
        require_dependencies()
