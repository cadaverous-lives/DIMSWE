"""Unit tests of the PETSc TAO optimizer backend (TODO-optimization-backends.md sections 4 and 10).

The problems are seeded quadratics, f(x) = 0.5 sum_i d_i (x_i - c_i)^2 with d spread over two
decades, wrapped in a ReducedProblem with exact gradient and Hessian-vector product. They check
every TAO type in the plan's test list against the known minimizer (with and without bounds and
scaling), the HVP plumbing, counters and result fields, the callback rows, the step tolerance,
option overrides and cleanup, and the validation errors. The parallel test (marker mpi) runs a
problem with replicated and distributed parts on 2 ranks.
"""

import numpy as np
import pytest

pytest.importorskip('petsc4py')

from dimswe.optimize_common import ReducedProblem, Segment, run_minimize  # noqa: E402
from dimswe.optimize_tao import TAO_METHODS, run_tao_minimize, tao_options  # noqa: E402

N = 12


class Quadratic:
    """f(x) = 0.5 sum d (x - c)^2 on N entries, with bounds that make a third of them active."""

    def __init__(self, seed=0, n=N):
        rng = np.random.default_rng(seed)
        self.d = np.geomspace(1.0, 100.0, n)
        self.c = rng.standard_normal(n)
        # lower bounds above c on every third entry, so those bounds are active at the optimum
        self.lb = np.full(n, -np.inf)
        self.lb[::3] = self.c[::3] + 0.5
        self.ub = np.full(n, np.inf)

    def fun(self, x):
        return 0.5 * float(np.sum(self.d * (x - self.c) ** 2))

    def jac(self, x):
        return self.d * (x - self.c)

    def hessp(self, x, v):
        return self.d * v

    def minimizer(self, bounded):
        return np.maximum(self.c, self.lb) if bounded else self.c.copy()

    def problem(self, bounded=False, scaled=False):
        """ReducedProblem with exact derivatives; scaled uses non-unit scaling factors."""
        n = self.c.size
        scale = np.linspace(0.5, 2.0, n) if scaled else None
        bounds = (self.lb, self.ub) if bounded else None
        return ReducedProblem(self.fun, self.jac, np.zeros(n), scaling_factors=scale, bounds=bounds,
                              full_hessp=self.hessp)


UNBOUNDED = ('lmvm', 'cg', 'nls', 'ntr')
BOUNDED = ('blmvm', 'bncg', 'bnls', 'bntr')


@pytest.mark.parametrize('scaled', [False, True])
@pytest.mark.parametrize('method', UNBOUNDED + BOUNDED)
def test_tao_types_reach_the_minimizer(method, scaled):
    q = Quadratic()
    bounded = method in BOUNDED
    problem = q.problem(bounded=bounded, scaled=scaled)
    # gtol is absolute on the 2-norm; the initial gradient norm is about 1e2, and a far tighter
    # gtol ends in DIVERGED_LS_FAILURE at the minimizer (Phase 0), so 1e-8 (x to about 1e-8, as d >= 1)
    x, res = run_tao_minimize(problem, method=method, gtol=1e-8, maxiter=2000, return_result=True, verbose=False)
    assert res.success, res.message
    assert np.allclose(x, q.minimizer(bounded), atol=1e-7)
    assert res.backend == 'tao' and res.tao_type == method and res.message == res.tao_reason
    assert res.hessp_used == (method in TAO_METHODS.hessp)
    assert (res.problem_nhvp > 0) == res.hessp_used
    assert res.problem_nfev > 0 and res.problem_njev > 0 and res.nit > 0
    assert res.gnorm <= 1e-8
    if bounded:
        assert np.all(x >= q.lb - 1e-12)


def test_unbounded_newton_types_ignore_missing_bounds_and_run_unbounded():
    # bounded types also solve unbounded problems
    q = Quadratic(seed=1)
    x = run_tao_minimize(q.problem(), method='bntr', gtol=1e-8, verbose=False)
    assert np.allclose(x, q.minimizer(False), atol=1e-7)


def test_callback_rows_start_at_zero_without_duplicates():
    q = Quadratic(seed=2)
    rows = []
    _, res = run_tao_minimize(q.problem(), method='lmvm', gtol=1e-8, return_result=True, verbose=False,
                              callback=lambda it, x, f, g: rows.append((it, f, g)))
    iterations = [row[0] for row in rows]
    assert iterations[0] == 0 and iterations == sorted(set(iterations))
    assert iterations[-1] == res.nit
    assert rows[0][1] == pytest.approx(q.fun(np.zeros(N)))
    assert all(f is not None and g is not None for _, f, g in rows)


def test_ftol_is_not_used():
    # a huge ftol would stop an ftol-based optimizer at once; TAO only uses its gradient test
    q = Quadratic(seed=3)
    x = run_tao_minimize(q.problem(), method='lmvm', gtol=1e-8, ftol=0.5, verbose=False)
    assert np.allclose(x, q.minimizer(False), atol=1e-7)


def test_xtol_sets_the_step_tolerance():
    q = Quadratic(seed=4)
    _, res = run_tao_minimize(q.problem(), method='lmvm', gtol=1e-12, xtol=1e3, return_result=True, verbose=False)
    assert res.tao_reason == 'CONVERGED_STEPTOL' and res.nit <= 2


def test_user_options_override_defaults_and_are_removed():
    from petsc4py import PETSc
    q = Quadratic(seed=5)
    _, res = run_tao_minimize(q.problem(), method='lmvm', gtol=1e-12, maxiter=500, return_result=True,
                              verbose=False, backend_options={'options': {'tao_max_it': 3}})
    assert res.nit == 3 and res.tao_reason == 'DIVERGED_MAXITS' and not res.success
    leftover = [key for key in PETSc.Options().getAll() if key.startswith('dimswe_tao_')]
    assert leftover == []


def test_tao_options():
    assert tao_options(None, None, False) == {}
    # the limited-memory BFGS types get scalar J0 rescaling by default; the user's choice wins
    assert tao_options(None, None, False, method='lmvm') == {'tao_lmvm_mat_lmvm_scale_type': 'scalar'}
    assert tao_options(None, None, False, method='blmvm') == {'tao_blmvm_mat_lmvm_scale_type': 'scalar'}
    assert tao_options(None, None, False, method='bntr') == {}
    assert tao_options({'options': {'tao_lmvm_mat_lmvm_scale_type': 'diagonal'}}, None, False, method='lmvm') == {
        'tao_lmvm_mat_lmvm_scale_type': 'diagonal'}
    assert tao_options({'options': {'tao': {'ls_type': 'armijo'}}}, 1e-6, True) == {
        'tao_steptol': 1e-6, 'tao_monitor': '', 'tao_ls_type': 'armijo'}
    with pytest.raises(ValueError, match='unknown tao backend_options'):
        tao_options({'parameters': {}}, None, False)
    with pytest.raises(ValueError, match='method='):
        tao_options({'options': {'tao_type': 'nls'}}, None, False)


def test_validation_errors():
    q = Quadratic()
    with pytest.raises(ValueError, match='unknown TAO method'):
        run_tao_minimize(q.problem(), method='L-BFGS-B', verbose=False)
    # strict bounds: an unbounded type with bounds is an error, not silently unbounded
    with pytest.raises(ValueError, match='cannot handle bounds'):
        run_tao_minimize(q.problem(bounded=True), method='lmvm', verbose=False)
    # Newton types need HVPs
    no_hessp = ReducedProblem(q.fun, q.jac, np.zeros(N))
    with pytest.raises(ValueError, match='requires Hessian-vector products'):
        run_tao_minimize(no_hessp, method='nls', verbose=False)
    with pytest.raises(ValueError, match='needs the gradient'):
        run_tao_minimize(q.problem(), method='lmvm', use_jacobian=False, verbose=False)


@pytest.mark.parametrize('method', [
    'lmvm',
    pytest.param('blmvm', marks=pytest.mark.xfail(strict=True, reason=(
        "known limitation: blmvm resets its line search's initial step to 1 and TAO clamps the LMVM's "
        "initial inverse-Hessian scale to [1e-7, 100], so its first step on this badly scaled problem "
        "overflows; such problems need parameter scales"))),
])
def test_badly_scaled_problem_whose_objective_overflows(method):
    """A state-like problem in physical units, with an objective that is infinite far away.

    c ~ 1e4 and curvatures ~ 1e9-1e11, started 1% off, so ||g0|| ~ 1e13 and a unit step along
    -g0 leaves |x| < 1e6, where the objective returns inf (a model run that blew up). With TAO's
    defaults (unscaled first step, diagonal J0 rescaling) lmvm stopped after two evaluations with
    DIVERGED_LS_FAILURE (CI, PR #30); DIMSWE's lmvm defaults (scaled first step, scalar J0
    rescaling, as SciPy's L-BFGS-B) converge, and TAO's diagonal rescaling again reproduces the
    failure. blmvm still fails (strict xfail, so a fix in TAO shows up).
    """
    rng = np.random.default_rng(0)
    c = 1e4 * (1.0 + rng.random(20))
    d = 1e9 * np.geomspace(1.0, 100.0, 20)

    def fun(x):
        return np.inf if np.max(np.abs(x)) > 1e6 else 0.5 * float(np.sum(d * (x - c) ** 2))

    def problem():
        bounds = (np.full(20, -np.inf), np.full(20, np.inf)) if method == 'blmvm' else None
        return ReducedProblem(fun, lambda x: d * (x - c), 1.01 * c, bounds=bounds)

    gtol = 1e-6 * np.linalg.norm(d * 0.01 * c)
    x, res = run_tao_minimize(problem(), method=method, gtol=gtol, maxiter=500, return_result=True, verbose=False)
    assert res.success, res.message
    # the projected gradient is below gtol and every curvature is at least 1e9
    assert np.allclose(x, c, rtol=0.0, atol=gtol / 1e9)
    _, res = run_tao_minimize(problem(), method=method, gtol=gtol, maxiter=500, return_result=True, verbose=False,
                              backend_options={'options': {'tao_' + method + '_mat_lmvm_scale_type': 'diagonal'}})
    assert res.tao_reason == 'DIVERGED_LS_FAILURE'


@pytest.mark.parametrize('method', ['lmvm', 'blmvm'])
def test_lmvm_types_need_few_evaluations_per_iteration(method):
    """On well-scaled quadratics each iteration costs about one objective evaluation.

    Every evaluation is a full forward solve in DIMSWE, so a default that makes line searches
    backtrack would multiply the cost of a run (an Armijo line search took 7.7 evaluations per
    iteration here, scalar rescaling with More-Thuente 1.1). The bound 1.5 leaves room for the
    line search's occasional extra trial point.
    """
    nfev = nit = 0
    for seed in range(6):
        q = Quadratic(seed=seed)
        problem = q.problem(bounded=method == 'blmvm', scaled=True)
        _, res = run_tao_minimize(problem, method=method, gtol=1e-8, maxiter=2000, return_result=True, verbose=False)
        assert res.success, res.message
        nfev, nit = nfev + problem.nfev, nit + res.nit
    assert nfev / nit <= 1.5, nfev / nit


def test_lmvm_matrix_options_do_not_leak():
    """lmvm's matrix options are set without the solver's prefix for one solve, then removed."""
    from petsc4py import PETSc
    run_tao_minimize(Quadratic().problem(), method='lmvm', gtol=1e-8, verbose=False)
    assert not PETSc.Options().hasName('tao_lmvm_mat_lmvm_scale_type')


@pytest.mark.parametrize('options', [{}, {'tao_bnk_sval': 0.1}], ids=['default', 'shifted'])
@pytest.mark.parametrize('method', ['bnls', 'bntr', 'bntl'])
def test_bounded_newton_types_on_a_nonconvex_problem(method, options):
    """A box-constrained quadratic with negative curvature in half of the directions.

    The bounded Newton types regularize a Newton step that is not a descent direction by shifting
    the Hessian (MatShift), which the shell Hessian must support: the coefficient driver test on
    CI (PR #30) failed in MatShift_Python before ReducedHessian.shift existed. A positive initial
    perturbation (tao_bnk_sval) makes TAO shift on every iteration, so the 'shifted' cases
    exercise it. The minimizer is c where the curvature is positive, and the bound farther from c
    where it is negative.
    """
    rng = np.random.default_rng(0)
    n = 10
    d = np.where(np.arange(n) % 2 == 0, 1.0, -1.0) * np.geomspace(1.0, 10.0, n)
    c = rng.uniform(-0.5, 0.5, n)
    lb, ub = np.full(n, -1.0), np.full(n, 1.0)
    problem = ReducedProblem(lambda x: 0.5 * float(np.sum(d * (x - c) ** 2)), lambda x: d * (x - c),
                             np.zeros(n), bounds=(lb, ub), full_hessp=lambda x, v: d * v)
    x, res = run_tao_minimize(problem, method=method, gtol=1e-8, maxiter=200, return_result=True, verbose=False,
                              backend_options={'options': options})
    expected = np.where(d > 0, c, np.where(c > 0, lb, ub))
    assert res.success, res.message
    assert np.allclose(x, expected, atol=1e-8)


def test_bounds_can_be_switched_off():
    q = Quadratic(seed=6)
    x = run_tao_minimize(q.problem(bounded=True), method='lmvm', use_bounds=False, gtol=1e-8, verbose=False)
    assert np.allclose(x, q.minimizer(False), atol=1e-7)


def test_run_minimize_picks_tao_defaults(capsys):
    q = Quadratic(seed=7)
    _, res = run_minimize(q.problem(bounded=True), backend='tao', method=None, gtol=1e-8, return_result=True,
                          verbose=True)
    assert res.tao_type == 'blmvm' and res.success
    out = capsys.readouterr().out
    assert 'optimizer final gradient norm' in out
    _, res = run_minimize(q.problem(), backend='tao', method=None, gtol=1e-8, return_result=True, verbose=False)
    assert res.tao_type == 'lmvm'


@pytest.mark.mpi
@pytest.mark.parametrize('method', ['blmvm', 'bntr'])
def test_tao_on_two_ranks_with_replicated_and_distributed_parts(method):
    """Under mpiexec -n 2: 3 replicated entries plus a distributed field of 2 + rank entries per rank."""
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip('run with mpiexec -n 2 pytest -m mpi')
    nrep, nloc = 3, 2 + comm.rank
    offset = sum(2 + r for r in range(comm.rank))
    nglobal = sum(2 + r for r in range(comm.size))
    # the same global quadratic on every rank count: entry i of the distributed part has d, c from
    # one global sequence, so the minimizer is known entry by entry
    rng = np.random.default_rng(0)
    c_all = rng.standard_normal(nrep + nglobal)
    d_all = np.geomspace(1.0, 100.0, nrep + nglobal)
    index = np.concatenate([np.arange(nrep), nrep + offset + np.arange(nloc)])
    c, d = c_all[index], d_all[index]
    distributed = np.arange(index.size) >= nrep
    lb = np.full(index.size, -np.inf)
    lb[0] = c[0] + 0.25                   # an active bound on a replicated entry
    lb[nrep] = c[nrep] + 0.25             # and on a distributed one, on every rank

    def fun(x):
        # replicated part counted once, distributed part summed over the ranks
        terms = 0.5 * d * (x - c) ** 2
        return float(terms[~distributed].sum() + comm.allreduce(terms[distributed].sum()))

    problem = ReducedProblem(fun, lambda x: d * (x - c), np.zeros(index.size), bounds=(lb, np.full(index.size, np.inf)),
                             full_hessp=lambda x, v: d * v, comm=comm,
                             segments=[Segment('coeffs', 'coeffs', nrep), Segment('ic:0', 'ic', nloc, True)])
    problem.check_replicated_values = True
    x, res = run_tao_minimize(problem, method=method, gtol=1e-8, return_result=True, verbose=False)
    assert res.success, res.message
    assert np.allclose(x, np.maximum(c, lb), atol=1e-7)
    # replicated entries and scalars agree on every rank
    assert problem.check_replicated(problem.to_reduced(x)) == 0.0
    assert len(set(comm.allgather(res.nit))) == 1 and len(set(comm.allgather(res.fun))) == 1
