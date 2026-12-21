"""Unit tests of multi-stage runs, run_minimize_stages (TODO-optimization-backends.md sections 8.1, 10).

A seeded quadratic f(x) = 0.5 sum d_i (x_i - c_i)^2 (d over two decades, so a first-order warm-up
leaves work for the second stage) is wrapped in a ReducedProblem with exact derivatives. The tests
chain backends (optax Adam then SciPy L-BFGS-B, Adam then TAO lmvm, SciPy then TAO with bounds),
and check the minimizer, the continued iteration numbers (no repeated row), the per-stage counter
increments against the totals, the memo at stage boundaries, the stages entries, and the
validation done before any stage runs. optax and petsc4py are optional; their tests skip without
them.
"""

import numpy as np
import pytest

from dimswe.optimize_common import ReducedProblem, Segment, run_minimize_stages

N = 10


class Quadratic:
    """f(x) = 0.5 sum d (x - c)^2, with lower bounds active on every third entry."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.d = np.geomspace(1.0, 100.0, N)
        self.c = rng.standard_normal(N)
        self.lb = np.full(N, -np.inf)
        self.lb[::3] = self.c[::3] + 0.5
        self.ub = np.full(N, np.inf)
        self.calls = 0

    def fun(self, x):
        self.calls += 1
        return 0.5 * float(np.sum(self.d * (x - self.c) ** 2))

    def jac(self, x):
        return self.d * (x - self.c)

    def hessp(self, x, v):
        return self.d * v

    def minimizer(self, bounded):
        return np.maximum(self.c, self.lb) if bounded else self.c.copy()

    def problem(self, bounded=False):
        return ReducedProblem(self.fun, self.jac, np.zeros(N), bounds=(self.lb, self.ub) if bounded else None,
                              full_hessp=self.hessp)


class Rows:
    """A callback recording (iteration, stage, f) rows, with the set_stage hook History has."""

    def __init__(self):
        self.rows = []
        self.stage = None

    def set_stage(self, stage):
        self.stage = stage

    def __call__(self, iteration, x_full, f, gnorm):
        self.rows.append((iteration, self.stage, f))


ADAM = {'backend': 'optax', 'method': 'adam', 'maxiter': 30, 'gtol': 1e-10, 'ftol': 0.0,
        'backend_options': {'kwargs': {'learning_rate': 0.05}}}


def check_iterations(rows, nstages):
    """Iteration numbers run 0, 1, 2, ... once each, and every stage reports."""
    numbers = [row[0] for row in rows]
    assert numbers == list(range(len(numbers))), numbers
    assert [stage for stage in range(nstages) if any(row[1] == stage for row in rows)] == list(range(nstages))


def check_counters(problem, res):
    """The per-stage increments add up to the totals."""
    for counter in ('nfev', 'njev', 'nhvp'):
        assert sum(entry[counter] for entry in res.stages) == getattr(problem, counter) == getattr(res, 'problem_' + counter)


@pytest.mark.optax
@pytest.mark.parametrize('second', [{'backend': 'scipy', 'method': 'L-BFGS-B'}, {'backend': 'tao', 'method': 'lmvm'}])
def test_adam_then_a_quasi_newton_method_reach_the_minimizer(second):
    pytest.importorskip('optax')
    if second['backend'] == 'tao':
        pytest.importorskip('petsc4py')
    q = Quadratic(seed=1)
    problem = q.problem()
    rows = Rows()
    x, res = run_minimize_stages(problem, [ADAM, {**second, 'gtol': 1e-9, 'ftol': 0.0, 'maxiter': 200}], callback=rows)
    np.testing.assert_allclose(x, q.minimizer(False), atol=1e-7)
    assert [(entry['backend'], entry['method']) for entry in res.stages] == [('optax', 'adam'),
                                                                             (second['backend'], second['method'])]
    # Adam alone does not converge in 30 steps; the second stage finishes the job
    assert not res.stages[0]['success'] and res.stages[1]['success']
    assert res.stages[1]['fun'] < res.stages[0]['fun']
    check_iterations(rows.rows, 2)
    check_counters(problem, res)


def test_scipy_then_tao_with_bounds_and_the_memo_at_the_boundary():
    pytest.importorskip('petsc4py')
    q = Quadratic(seed=2)
    problem = q.problem(bounded=True)
    rows = Rows()
    first = {'backend': 'scipy', 'method': 'L-BFGS-B', 'maxiter': 3, 'gtol': 1e-12, 'ftol': 0.0}
    x, res = run_minimize_stages(problem, [first, {'backend': 'tao', 'gtol': 1e-9, 'maxiter': 200}], callback=rows)
    np.testing.assert_allclose(x, q.minimizer(True), atol=1e-7)
    # method None resolves to TAO's bounded default
    assert res.stages[1]['method'] == 'blmvm'
    check_iterations(rows.rows, 2)
    check_counters(problem, res)
    # the next stage's first point is the last stage's result, evaluated already: restart keeps
    # the memo, so evaluating it again costs no call
    q2 = Quadratic(seed=2)
    problem2 = q2.problem(bounded=True)
    run_minimize_stages(problem2, [first])
    calls_after_first = q2.calls
    problem2.fun(problem2.z0)
    problem2.jac(problem2.z0)
    assert q2.calls == calls_after_first, 'restart lost the memo'


def test_a_converged_stage_stops_at_once():
    q = Quadratic(seed=3)
    problem = q.problem()
    solve = {'backend': 'scipy', 'method': 'L-BFGS-B', 'gtol': 1e-10, 'ftol': 0.0, 'maxiter': 500}
    x, res = run_minimize_stages(problem, [solve, solve])
    np.testing.assert_allclose(x, q.minimizer(False), atol=1e-7)
    assert res.stages[1]['nit'] == 0 and res.stages[1]['nfev'] == 0 and res.stages[1]['njev'] == 0


def test_restart_sets_the_start_and_checks_the_size():
    problem = Quadratic().problem()
    problem.restart(np.ones(N))
    np.testing.assert_array_equal(problem.z0, np.ones(N))
    with pytest.raises(ValueError, match='restart point has 3 entries'):
        problem.restart(np.ones(3))


def test_stages_are_validated_before_any_runs():
    q = Quadratic()
    with pytest.raises(ValueError, match='at least one stage'):
        run_minimize_stages(q.problem(), [])
    with pytest.raises(ValueError, match='unknown keys'):
        run_minimize_stages(q.problem(), [{'backend': 'scipy'}, {'backend': 'scipy', 'stages': []}])
    with pytest.raises(ValueError, match='unknown optimizer backend'):
        run_minimize_stages(q.problem(), [{'backend': 'scipy'}, {'backend': 'nope'}])
    assert q.calls == 0


class FakeComm:
    """Two ranks, for a distributed layout (no communication is needed before the check fails)."""
    rank = 0
    size = 2

    def allgather(self, value):
        return [value, value]

    def allreduce(self, value, op=None):
        return 2 * value

    def bcast(self, value, root=0):
        return value


def test_a_stage_that_cannot_take_the_layout_is_rejected_first():
    """A serial stage after a parallel one fails before the parallel one runs (section 8.1)."""
    q = Quadratic()
    problem = ReducedProblem(q.fun, q.jac, np.zeros(N), comm=FakeComm(), segments=[Segment('ic:0', 'ic', N, True)])
    with pytest.raises(ValueError, match='distributed'):
        run_minimize_stages(problem, [{'backend': 'tao', 'method': 'lmvm'}, {'backend': 'scipy'}])
    assert q.calls == 0
