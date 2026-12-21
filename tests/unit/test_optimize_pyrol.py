"""Unit tests of the PyROL optimizer backend (TODO-optimization-backends.md sections 5 and 10).

Seeded quadratics f(x) = 0.5 sum_i d_i (x_i - c_i)^2 wrapped in a ReducedProblem with exact
derivatives. They check every method against the known minimizer (with and without bounds and
scaling), Hessian-vector product use and the secant model, ROL's vector axioms on the PETSc-backed
vector, the numpy bounds operations against a reference, the callback rows, xtol and the success
rule, user parameters, validation errors, a badly scaled problem, and a 2-rank run (marker mpi).

Following Phase 0, these tests assert answers, result fields and callback rows, never iteration
or evaluation counts: ROL's iteration paths differ between environments with the same rol-python
build. rol-python is installed only in the dedicated CI job (marker pyrol); elsewhere they skip.
"""

import numpy as np
import pytest

pytest.importorskip('pyrol')
pytest.importorskip('petsc4py')

from dimswe.optimize_common import ReducedProblem, ReducedVecMap, Segment, run_minimize  # noqa: E402
from dimswe.optimize_pyrol import (PYROL_METHODS, import_pyrol, make_classes, pyrol_parameters,  # noqa: E402
                                   run_pyrol_minimize)

pytestmark = pytest.mark.pyrol

N = 12


class Quadratic:
    """f(x) = 0.5 sum d (x - c)^2, d in [1, 100], with lower bounds active on every third entry."""

    def __init__(self, seed=0, n=N):
        rng = np.random.default_rng(seed)
        self.d = np.geomspace(1.0, 100.0, n)
        self.c = rng.standard_normal(n)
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

    def problem(self, bounded=False, scaled=False, hessp=True):
        n = self.c.size
        scale = np.linspace(0.5, 2.0, n) if scaled else None
        return ReducedProblem(self.fun, self.jac, np.zeros(n), scaling_factors=scale,
                              bounds=(self.lb, self.ub) if bounded else None,
                              full_hessp=self.hessp if hessp else None)


CASES = [('lbfgs', False), ('lbfgs', True), ('newton-krylov', False), ('trust-region', False),
         ('trust-region', True), ('cg', False)]


@pytest.mark.parametrize('scaled', [False, True])
@pytest.mark.parametrize('method,bounded', CASES)
def test_methods_reach_the_minimizer(method, bounded, scaled):
    q = Quadratic()
    x, res = run_pyrol_minimize(q.problem(bounded=bounded, scaled=scaled), method=method, gtol=1e-8, maxiter=3000,
                                return_result=True, verbose=False)
    assert res.success, res.message
    # the gradient 2-norm is below gtol = 1e-8 and every curvature is at least 1
    assert np.allclose(x, q.minimizer(bounded), atol=1e-8)
    assert res.backend == 'pyrol' and res.pyrol_method == method
    assert res.hessp_used == (method in PYROL_METHODS.hessp)
    assert (res.problem_nhvp > 0) == res.hessp_used
    if bounded:
        assert np.all(x >= q.lb)


@pytest.mark.parametrize('bounded', [False, True])
def test_trust_region_with_the_secant_model(bounded):
    q = Quadratic(seed=1)
    x, res = run_pyrol_minimize(q.problem(bounded=bounded, hessp=False), method='trust-region', gtol=1e-8,
                                maxiter=3000, return_result=True, verbose=False)
    assert res.success and not res.hessp_used and res.problem_nhvp == 0
    assert np.allclose(x, q.minimizer(bounded), atol=1e-8)


def test_vector_axioms_on_the_petsc_vector():
    pyrol = import_pyrol()
    Vector = make_classes(pyrol)[0]
    problem = Quadratic().problem()
    vmap = ReducedVecMap(problem)
    rng = np.random.default_rng(0)
    x, y, z = (Vector(vmap.to_vec(rng.standard_normal(N))) for _ in range(3))
    errors = x.checkVector(y, z, False)
    assert max(abs(e) for e in errors) < 1e-12


def test_bounds_operations_match_numpy():
    pyrol = import_pyrol()
    Vector, Bounds = make_classes(pyrol)[:2]
    problem = Quadratic().problem(bounded=True)
    vmap = ReducedVecMap(problem)
    lb, ub = problem.reduced_bounds()
    lower, upper = Vector(vmap.to_vec(lb)), Vector(vmap.to_vec(ub))
    lower.array[np.isneginf(lb)] = -np.inf
    upper.array[np.isposinf(ub)] = np.inf
    bounds = Bounds(lower, upper)
    rng = np.random.default_rng(1)
    values = rng.standard_normal(N) * 2
    x = Vector(vmap.to_vec(values))
    bounds.project(x)
    assert np.array_equal(x.array, np.maximum(values, lb))
    assert bounds.isFeasible(x)
    v = Vector(vmap.to_vec(np.ones(N)))
    bounds.pruneLowerActive(v, x, 1e-12)
    assert np.array_equal(v.array, np.where(x.array <= lb + 1e-12, 0.0, 1.0))
    g = Vector(vmap.to_vec(rng.standard_normal(N)))
    v = Vector(vmap.to_vec(np.ones(N)))
    bounds.pruneLowerActive(v, g, x, 1e-12, 0.0)
    assert np.array_equal(v.array, np.where((x.array <= lb + 1e-12) & (g.array > 0.0), 0.0, 1.0))


def test_callback_rows_start_at_zero_without_duplicates():
    q = Quadratic(seed=2)
    rows = []
    _, res = run_pyrol_minimize(q.problem(), method='lbfgs', gtol=1e-8, return_result=True, verbose=False,
                                callback=lambda it, x, f, g: rows.append((it, f, g)))
    iterations = [row[0] for row in rows]
    assert iterations[0] == 0 and iterations == sorted(set(iterations))
    assert rows[0][1] == pytest.approx(q.fun(np.zeros(N)))
    assert all(f is not None and g is not None for _, f, g in rows)


def test_xtol_and_the_success_rule():
    q = Quadratic(seed=3)
    # with xtol, stopping on the step test is convergence
    _, res = run_pyrol_minimize(q.problem(), method='lbfgs', gtol=1e-12, xtol=1e3, return_result=True, verbose=False)
    assert res.success and 'Step Tolerance' in res.message


def test_ftol_is_not_used():
    q = Quadratic(seed=4)
    x = run_pyrol_minimize(q.problem(), method='lbfgs', gtol=1e-8, ftol=0.5, verbose=False)
    assert np.allclose(x, q.minimizer(False), atol=1e-8)


def test_user_parameters_override_defaults(tmp_path):
    q = Quadratic(seed=5)
    _, res = run_pyrol_minimize(q.problem(), method='lbfgs', gtol=1e-12, return_result=True, verbose=False,
                                backend_options={'parameters': {'Status Test': {'Iteration Limit': 3}}})
    assert res.nit == 3 and not res.success
    path = tmp_path / 'rol.yaml'
    path.write_text('ROL:\n  Status Test:\n    Iteration Limit: 2\n')
    _, res = run_pyrol_minimize(q.problem(), method='lbfgs', gtol=1e-12, return_result=True, verbose=False,
                                backend_options={'parameter_file': str(path)})
    assert res.nit == 2


def test_pyrol_parameters():
    spec = pyrol_parameters('trust-region', 1e-6, 50, None, False, True, None)
    assert spec['Status Test'] == {'Gradient Tolerance': 1e-6, 'Iteration Limit': 50, 'Use Relative Tolerances': False,
                                   'Step Tolerance': 0.0}
    assert spec['General']['Secant']['Use as Hessian'] is True
    assert spec['Step']['Trust Region']['Subproblem Model'] == 'Lin-More'
    with pytest.raises(ValueError, match='unknown pyrol backend_options'):
        pyrol_parameters('lbfgs', 1e-6, 50, None, False, False, {'options': {}})


def test_validation_errors():
    q = Quadratic()
    with pytest.raises(ValueError, match='unknown pyrol method'):
        run_pyrol_minimize(q.problem(), method='L-BFGS-B', verbose=False)
    # Phase 0: ROL's bounded Newton-Krylov is not offered
    with pytest.raises(ValueError, match='cannot handle bounds'):
        run_pyrol_minimize(q.problem(bounded=True), method='newton-krylov', verbose=False)
    with pytest.raises(ValueError, match='cannot handle bounds'):
        run_pyrol_minimize(q.problem(bounded=True), method='cg', verbose=False)
    with pytest.raises(ValueError, match='requires Hessian-vector products'):
        run_pyrol_minimize(q.problem(hessp=False), method='newton-krylov', verbose=False)


def test_defaults_through_run_minimize():
    q = Quadratic(seed=6)
    _, res = run_minimize(q.problem(bounded=True), backend='pyrol', method=None, gtol=1e-8, return_result=True,
                          verbose=False)
    assert res.pyrol_method == 'lbfgs' and res.success


@pytest.mark.parametrize('method,bounded', [
    ('trust-region', False), ('trust-region', True), ('newton-krylov', False), ('lbfgs', True),
    pytest.param('lbfgs', False, marks=pytest.mark.xfail(strict=True, reason=(
        "known limitation: ROL's line search starts each iteration from a unit step along the raw "
        "gradient and ROL 2 has no first-iteration scaling, so the first step overflows"))),
    pytest.param('cg', False, marks=pytest.mark.xfail(strict=True, reason=(
        "known limitation: as for lbfgs, ROL's first nonlinear-CG step is a unit step along the "
        "raw gradient"))),
])
def test_badly_scaled_problem_whose_objective_overflows(method, bounded):
    """The TAO test's badly scaled problem: physical units, an objective that is inf far away.

    Without xtol, a run stopped by a zero step is a failure, so the unbounded lbfgs and cg runs
    report success False instead of a converged step test.
    """
    rng = np.random.default_rng(0)
    c = 1e4 * (1.0 + rng.random(20))
    d = 1e9 * np.geomspace(1.0, 100.0, 20)

    def fun(x):
        return np.inf if np.max(np.abs(x)) > 1e6 else 0.5 * float(np.sum(d * (x - c) ** 2))

    bounds = (np.full(20, -np.inf), np.full(20, np.inf)) if bounded else None
    problem = ReducedProblem(fun, lambda x: d * (x - c), 1.01 * c, bounds=bounds, full_hessp=lambda x, v: d * v)
    gtol = 1e-6 * np.linalg.norm(d * 0.01 * c)
    x, res = run_pyrol_minimize(problem, method=method, gtol=gtol, maxiter=500, return_result=True, verbose=False)
    assert res.success, res.message
    # the gradient norm is below gtol and every curvature is at least 1e9
    assert np.allclose(x, c, rtol=0.0, atol=gtol / 1e9)


def test_missing_rol_python_names_the_extra(monkeypatch):
    import sys
    from dimswe.optimize_pyrol import require_dependencies
    monkeypatch.setitem(sys.modules, 'pyrol', None)
    with pytest.raises(ImportError, match=r"dimswe\[pyrol\]"):
        require_dependencies()


@pytest.mark.mpi
@pytest.mark.parametrize('method', ['lbfgs', 'trust-region'])
def test_pyrol_on_two_ranks_with_replicated_and_distributed_parts(method):
    """Under mpiexec -n 2: 3 replicated entries and a distributed field of 2 + rank entries per rank.

    The bounds are active on a replicated and on a distributed entry; every rank must end with
    the minimizer, the same scalars, and identical replicated entries.
    """
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip('run with mpiexec -n 2 pytest -m mpi')
    nrep, nloc = 3, 2 + comm.rank
    offset = sum(2 + r for r in range(comm.rank))
    nglobal = sum(2 + r for r in range(comm.size))
    rng = np.random.default_rng(0)
    c_all = rng.standard_normal(nrep + nglobal)
    d_all = np.geomspace(1.0, 100.0, nrep + nglobal)
    index = np.concatenate([np.arange(nrep), nrep + offset + np.arange(nloc)])
    c, d = c_all[index], d_all[index]
    distributed = np.arange(index.size) >= nrep
    lb = np.full(index.size, -np.inf)
    lb[0] = c[0] + 0.25
    lb[nrep] = c[nrep] + 0.25

    def fun(x):
        terms = 0.5 * d * (x - c) ** 2
        return float(terms[~distributed].sum() + comm.allreduce(terms[distributed].sum()))

    problem = ReducedProblem(fun, lambda x: d * (x - c), np.zeros(index.size),
                             bounds=(lb, np.full(index.size, np.inf)), full_hessp=lambda x, v: d * v, comm=comm,
                             segments=[Segment('coeffs', 'coeffs', nrep), Segment('ic:0', 'ic', nloc, True)])
    problem.check_replicated_values = True
    x, res = run_pyrol_minimize(problem, method=method, gtol=1e-8, maxiter=3000, return_result=True, verbose=False)
    assert res.success, res.message
    assert np.allclose(x, np.maximum(c, lb), atol=1e-8)
    assert problem.check_replicated(problem.to_reduced(x)) == 0.0
    assert len(set(comm.allgather(res.nit))) == 1 and len(set(comm.allgather(res.fun))) == 1
