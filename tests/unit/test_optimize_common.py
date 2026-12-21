"""Unit tests of the backend-neutral optimizer pieces (TODO-optimization-backends.md section 3).

Covers the method tables and the shared validation (resolve_hessp_use with strict bounds), the
backend registry and dispatch, ReducedProblem segments and their global reductions, the
collective memo, IterationReporter, finish_result, the stopping helpers and ReducedVecMap.

Parallel behaviour is checked with FakeComm, a stand-in communicator that plays rank `rank` of
`size` ranks whose peers hold the same local values; ReducedVecMap needs petsc4py and its
parallel round trip runs under mpiexec (marker mpi). No model runs are involved.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from dimswe.optimize_common import (
    BACKENDS,
    IterationReporter,
    MethodTable,
    ReducedProblem,
    Segment,
    _ODEConstrainedOptimization,
    available_backends,
    finish_result,
    ftol_reached,
    get_backend,
    projected_gradient_norm,
    require_layout_supported,
    resolve_hessp_use,
    run_minimize,
    stalled,
)
from dimswe.optimize_scipy import SCIPY_METHODS, run_scipy_minimize


class FakeComm:
    """Stand-in for an mpi4py communicator, seen from one rank.

    Every other rank is assumed to hold the same local values as this one, so allreduce of x
    gives size * x and allgather gives [x] * size. peer_values, if given, replaces what the
    other ranks contribute to allgather (to make ranks disagree), and root_value what bcast
    returns on a rank other than 0.
    """

    def __init__(self, size=2, rank=0, peer_values=None, root_value=None):
        self.size = size
        self.rank = rank
        self.peer_values = peer_values
        self.root_value = root_value

    def allreduce(self, value):
        """Sum over ranks that all hold value."""
        return value * self.size

    def allgather(self, value):
        """This rank's value followed by the peers' values."""
        peers = [value] * (self.size - 1) if self.peer_values is None else list(self.peer_values)
        return [value] + peers

    def bcast(self, value, root=0):
        """rank 0's value: this rank's own on rank 0, else root_value."""
        return value if self.rank == root else self.root_value


# a strict, parallel table like the TAO backend's, to test the shared validation
STRICT = MethodTable(
    backend='strict', known=('lmvm', 'blmvm', 'nls', 'bnls'), hessp=('nls', 'bnls'),
    hessp_required=('nls', 'bnls'), bounded=('blmvm', 'bnls'), gradient_required=('lmvm', 'blmvm', 'nls', 'bnls'),
    strict_bounds=True, distributed=True, gtol_norm='l2', default_unbounded='lmvm', default_bounded='blmvm')


def quadratic(n=4, comm=None, segments=None, **kwargs):
    """ReducedProblem for f(x) = 0.5 |x - 1|^2 with gradient x - 1 and Hessian I."""
    return ReducedProblem(lambda x: 0.5 * float(np.sum((x - 1.0) ** 2)), lambda x: x - 1.0, np.zeros(n),
                          full_hessp=lambda x, v: v, comm=comm, segments=segments, **kwargs)


# --- method tables, validation and the registry ---------------------------------------------

def test_scipy_table_matches_module_constants():
    from dimswe import optimize_scipy
    assert SCIPY_METHODS.hessp == optimize_scipy.HESSP_METHODS
    assert SCIPY_METHODS.bounded == optimize_scipy.BOUNDED_METHODS
    assert SCIPY_METHODS.normalize('l-bfgs-b') == 'L-BFGS-B'
    assert SCIPY_METHODS.default_method(True) == SCIPY_METHODS.default_method(False) == 'L-BFGS-B'
    assert not SCIPY_METHODS.distributed and not SCIPY_METHODS.strict_bounds


def test_resolve_hessp_use_defaults_to_scipy_table():
    # the SciPy table keeps first-order methods ignoring bounds, as before
    assert resolve_hessp_use('CG', None, True, has_hessp=True, has_bounds=True) is False
    assert resolve_hessp_use('trust-constr', None, True, has_hessp=True, has_bounds=True) is True


def test_strict_table_rejects_bounds_with_any_unbounded_method():
    with pytest.raises(ValueError, match='cannot handle bounds'):
        resolve_hessp_use('lmvm', None, True, has_hessp=True, has_bounds=True, table=STRICT)
    assert resolve_hessp_use('blmvm', None, True, has_hessp=True, has_bounds=True, table=STRICT) is False
    assert resolve_hessp_use('BNLS', None, True, has_hessp=True, has_bounds=True, table=STRICT) is True
    with pytest.raises(ValueError, match='requires Hessian-vector products'):
        resolve_hessp_use('nls', None, True, has_hessp=False, has_bounds=False, table=STRICT)


def test_backend_registry():
    function, table = get_backend('scipy')
    assert function is run_scipy_minimize and table is SCIPY_METHODS
    assert 'scipy' in BACKENDS and 'scipy' in available_backends()
    with pytest.raises(ValueError, match='unknown optimizer backend'):
        get_backend('nope')


def test_run_minimize_picks_the_default_method_and_rejects_options():
    problem = quadratic()
    x, res = run_minimize(problem, backend='scipy', method=None, return_result=True, verbose=False,
                          gtol=1e-10, ftol=1e-15)
    assert np.allclose(x, 1.0) and res.backend == 'scipy'
    with pytest.raises(ValueError, match='takes no backend_options'):
        run_minimize(quadratic(), backend='scipy', method='L-BFGS-B', verbose=False, backend_options={'a': 1})


# --- segments and global reductions -------------------------------------------------------------

def test_default_segment_and_size_check():
    problem = quadratic()
    assert problem.segments == (Segment('parameters', 'parameters', 4, False),)
    assert not problem.is_distributed
    with pytest.raises(ValueError, match='do not add up'):
        quadratic(segments=[Segment('a', 'coeffs', 3)])
    with pytest.raises(ValueError, match='unique'):
        quadratic(segments=[Segment('a', 'coeffs', 2), Segment('a', 'coeffs', 2)])


def test_segment_slices_follow_the_free_mask():
    segments = [Segment('coeffs', 'coeffs', 2), Segment('weights:net', 'weights', 3), Segment('ic:0', 'ic', 2, True)]
    free = np.array([True, False, True, True, False, True, True])
    problem = quadratic(n=7, segments=segments, free_mask=free)
    assert problem.segment_slices() == {'coeffs': slice(0, 1), 'weights:net': slice(1, 3), 'ic:0': slice(3, 5)}


def test_global_reductions_count_replicated_entries_once():
    segments = [Segment('coeffs', 'coeffs', 2), Segment('ic:0', 'ic', 2, True)]
    problem = quadratic(comm=FakeComm(size=3), segments=segments)
    assert problem.is_parallel and problem.is_distributed
    a = np.array([1.0, 2.0, 3.0, 4.0])
    # replicated part once, distributed part summed over three identical ranks
    assert problem.global_dot(a, a) == pytest.approx(1 + 4 + 3 * (9 + 16))
    assert problem.global_norm(a) == pytest.approx(np.sqrt(80.0))
    assert problem.global_max_abs(-a) == 4.0
    norms = problem.segment_norms(a)
    assert norms['coeffs'] == pytest.approx(np.sqrt(5.0))
    assert norms['ic:0'] == pytest.approx(np.sqrt(3 * 25.0))


def test_replicated_only_problems_reduce_locally():
    problem = quadratic(comm=FakeComm(size=4), segments=[Segment('coeffs', 'coeffs', 4)])
    assert problem.is_parallel and not problem.is_distributed
    a = np.arange(4.0)
    assert problem.global_dot(a, a) == pytest.approx(np.dot(a, a))


def test_check_replicated_reports_differences_between_ranks():
    segments = [Segment('coeffs', 'coeffs', 2), Segment('ic:0', 'ic', 2, True)]
    a = np.array([1.0, 2.0, 7.0, 8.0])
    same = quadratic(comm=FakeComm(rank=1, root_value=np.array([1.0, 2.0])), segments=segments)
    assert same.check_replicated(a) == 0.0
    differ = quadratic(comm=FakeComm(rank=1, root_value=np.array([1.0, 2.5])), segments=segments)
    assert differ.check_replicated(a) == pytest.approx(0.5)
    differ.check_replicated_values = True
    with pytest.raises(RuntimeError, match='differ between ranks'):
        differ.fun(a)


def test_collective_memo_recomputes_when_any_rank_misses():
    segments = [Segment('ic:0', 'ic', 4, True)]
    agree = quadratic(comm=FakeComm(), segments=segments)
    z = np.full(4, 0.5)
    agree.fun(z)
    agree.fun(z)
    assert agree.nfev == 1
    # another rank reports a cache miss, so this rank evaluates again with it
    disagree = quadratic(comm=FakeComm(peer_values=[False]), segments=segments)
    disagree.fun(z)
    disagree.fun(z)
    assert disagree.nfev == 2
    assert disagree.cached_fun(z) is None


def test_distributed_problem_needs_a_free_entry_on_some_rank_only():
    segments = [Segment('ic:0', 'ic', 2, True)]
    # no free entry on this rank, but the peers have some
    problem = ReducedProblem(lambda x: 0.0, lambda x: x, np.zeros(2), free_mask=np.zeros(2, dtype=bool),
                             comm=FakeComm(peer_values=[True]), segments=segments)
    assert problem.z0.size == 0
    with pytest.raises(ValueError, match='at least one parameter must be free'):
        ReducedProblem(lambda x: 0.0, lambda x: x, np.zeros(2), free_mask=np.zeros(2, dtype=bool))


def test_layout_check_rejects_distributed_problems_for_serial_backends():
    distributed = quadratic(comm=FakeComm(), segments=[Segment('ic:0', 'ic', 4, True)])
    with pytest.raises(ValueError, match='distributed over 2 MPI ranks'):
        require_layout_supported(distributed, SCIPY_METHODS)
    require_layout_supported(distributed, STRICT)
    require_layout_supported(quadratic(comm=FakeComm(), segments=[Segment('coeffs', 'coeffs', 4)]), SCIPY_METHODS)
    with pytest.raises(ValueError, match='distributed'):
        run_minimize(distributed, backend='scipy', method='L-BFGS-B', verbose=False)


def test_driver_segments_for_each_opt_type():
    weights = [SimpleNamespace(ufl_shape=(3,)), SimpleNamespace(ufl_shape=(2,))]
    model = SimpleNamespace(get_coeff_size=lambda: 2, get_network_weight_names=lambda: ['a.w', 'b.w'],
                            get_network_weights=lambda: weights)
    driver = object.__new__(_ODEConstrainedOptimization)
    driver.model = model
    driver.objective = SimpleNamespace(num_data_blocks=2)
    driver.local_x_size = 5
    names = lambda segments: [(seg.name, seg.size, seg.distributed) for seg in segments]
    assert names(driver._segments('coeffs', 7)) == [('coeffs', 2, False), ('weights:a.w', 3, False),
                                                    ('weights:b.w', 2, False)]
    assert names(driver._segments('ics', 10)) == [('ic:0', 5, True), ('ic:1', 5, True)]
    assert names(driver._segments('coeffs+ics', 17))[-1] == ('ic:1', 5, True)
    assert names(driver._segments('ic-params', 3)) == [('ic-params', 3, False)]
    # sizes that do not add up fall back to one replicated parameter segment
    assert names(driver._segments('coeffs', 9)) == [('coeffs', 9, False)]
    # a model without get_networks gives weights segments without unravel
    assert [seg.unravel for seg in driver._segments('coeffs', 7)] == [None, None, None]


def test_driver_segments_carry_each_networks_unravel():
    weights = [SimpleNamespace(ufl_shape=(3,)), SimpleNamespace(ufl_shape=(2,))]
    unravel_a, unravel_b = (lambda z: ('a', z)), (lambda z: ('b', z))
    model = SimpleNamespace(get_coeff_size=lambda: 2, get_network_weight_names=lambda: ['a.w', 'b.w'],
                            get_network_weights=lambda: weights,
                            get_networks=lambda: [SimpleNamespace(unravel=unravel_a), SimpleNamespace(unravel=unravel_b)])
    driver = object.__new__(_ODEConstrainedOptimization)
    driver.model = model
    driver.objective = SimpleNamespace(num_data_blocks=1)
    driver.local_x_size = 5
    assert [seg.unravel for seg in driver._segments('coeffs', 7)] == [None, unravel_a, unravel_b]
    # a network list that does not match the weights is ignored rather than misassigned
    model.get_networks = lambda: [SimpleNamespace(unravel=unravel_a)]
    assert [seg.unravel for seg in driver._segments('coeffs', 7)] == [None, None, None]


def test_taylor_test_uses_the_global_dot_product():
    from dimswe.optimize_common import taylor_test
    problem = quadratic()
    calls = []
    plain_dot = problem.global_dot
    # spy on the problem's global dot product: g.d must be taken over all ranks
    problem.global_dot = lambda a, b: calls.append(1) or plain_dot(a, b)
    _, _, rates = taylor_test(problem, np.ones(4))
    assert calls and np.allclose(rates, 2.0, atol=0.1)


# --- reporter and result -------------------------------------------------------------------------

def test_iteration_reporter_uses_the_memo_and_drops_repeats():
    problem = quadratic()
    rows = []
    reporter = IterationReporter(problem, lambda it, x, f, g: rows.append((it, f, g)))
    z = problem.z0
    reporter.report(0, z, f=99.0, gnorm=99.0)        # nothing cached: the backend's values
    problem.fun(z)
    problem.jac(z)
    reporter.report(0, z)                            # repeated iteration number: dropped
    reporter.report(1, z)                            # cached: the memo's values
    assert rows == [(0, 99.0, 99.0), (1, 2.0, pytest.approx(2.0))]
    IterationReporter(problem, None).report(0, z)    # no callback: no-op


def test_finish_result_prints_on_rank_zero_only(capsys):
    res = SimpleNamespace(success=True, status=0, message='ok', nit=3)
    finish_result(res, quadratic(), 'scipy', True, verbose=True)
    assert res.backend == 'scipy' and res.hessp_used is True and res.problem_nfev == 0
    assert 'optimizer num hessp evals' in capsys.readouterr().out
    finish_result(res, quadratic(comm=FakeComm(rank=1)), 'scipy', False, verbose=True)
    assert capsys.readouterr().out == ''


# --- stopping helpers ----------------------------------------------------------------------------

def test_ftol_and_stalled():
    assert ftol_reached(10.0, 9.99999, 1e-5)
    assert not ftol_reached(10.0, 9.0, 1e-5)
    assert ftol_reached(1e-3, 1e-3 - 1e-9, 1e-8)      # denominator at least 1
    assert not stalled([5.0, 4.0, 3.0], 1e-6, patience=2)
    assert stalled([5.0, 3.0, 3.5, 3.2], 1e-6, patience=2)
    assert not stalled([5.0], 1e-6, patience=2)


def test_projected_gradient_norm():
    z = np.array([0.0, 1.0])
    g = np.array([1.0, -1.0])
    assert projected_gradient_norm(z, g) == pytest.approx(np.sqrt(2.0))
    # both entries sit on a bound with the gradient pointing outwards: no feasible descent
    assert projected_gradient_norm(z, g, lb=np.array([0.0, -5.0]), ub=np.array([5.0, 1.0])) == 0.0
    assert projected_gradient_norm(z, g, vector_norm=lambda v: 7.0) == 7.0


# --- ReducedVecMap (petsc4py) --------------------------------------------------------------------

def test_reduced_vec_map_round_trip_serial():
    pytest.importorskip('petsc4py')
    from dimswe.optimize_common import ReducedVecMap
    segments = [Segment('coeffs', 'coeffs', 2), Segment('ic:0', 'ic', 3, True)]
    free = np.array([True, True, False, True, True])
    problem = quadratic(n=5, segments=segments, free_mask=free)
    vmap = ReducedVecMap(problem)
    z = np.array([1.0, 2.0, 3.0, 4.0])
    vec = vmap.to_vec(z)
    assert vec.getSize() == 4
    assert np.allclose(vmap.from_vec(vec), z)
    assert vec.dot(vec) == pytest.approx(problem.global_dot(z, z))
    lower, upper = vmap.bounds_vecs(np.array([-np.inf, 0.0, -1.0, 0.0]), np.array([np.inf, 1.0, 1.0, np.inf]))
    assert lower.getArray()[0] == -vmap.PETSc.INFINITY and upper.getArray()[3] == vmap.PETSc.INFINITY


@pytest.mark.mpi
def test_reduced_vec_map_round_trip_parallel():
    """Replicated entries on rank 0 only, distributed entries on their rank (mpiexec -n 2)."""
    pytest.importorskip('petsc4py')
    from mpi4py import MPI
    from dimswe.optimize_common import ReducedVecMap
    comm = MPI.COMM_WORLD
    nlocal = 2 + comm.rank        # distributed sizes differ between ranks
    segments = [Segment('coeffs', 'coeffs', 3), Segment('ic:0', 'ic', nlocal, True)]
    problem = quadratic(n=3 + nlocal, comm=comm, segments=segments)
    vmap = ReducedVecMap(problem)
    z = np.concatenate([[1.0, 2.0, 3.0], 10.0 * (comm.rank + 1) + np.arange(nlocal)])
    vec = vmap.to_vec(z)
    assert vec.getSize() == 3 + sum(2 + r for r in range(comm.size))
    assert vmap.local_size == nlocal + (3 if comm.rank == 0 else 0)
    assert np.allclose(vmap.from_vec(vec), z)
    assert vec.dot(vec) == pytest.approx(problem.global_dot(z, z))
    assert problem.check_replicated(z) == 0.0


@pytest.mark.mpi
def test_collective_memo_with_a_point_that_differs_on_one_rank_only():
    """Under mpiexec -n 2: a memo hit on one rank and a miss on another still evaluates on both.

    The objective is collective (an allreduce), as every distributed DIMSWE objective is. If the
    rank whose point is unchanged answered from its memo, the other rank's allreduce would wait
    forever; the collective memo makes every rank evaluate when any rank misses (section 3.2).
    """
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("run with mpiexec -n 2 pytest -m mpi")

    def fun(x):
        """0.5 |x - 1|^2 over all ranks' entries: a collective call."""
        return 0.5 * comm.allreduce(float(np.sum((x - 1.0) ** 2)), op=MPI.SUM)

    def jac(x):
        """Rank-local gradient of the distributed entries."""
        return x - 1.0

    problem = ReducedProblem(fun, jac, np.zeros(3), comm=comm, segments=[Segment('ic:0', 'ic', 3, True)])
    z = np.full(3, 0.5)
    f0 = problem.fun(z)
    assert problem.fun(z) == f0 and problem.nfev == 1          # a hit on every rank: no evaluation
    # the last rank moves its own entries only: a miss there, a hit everywhere else
    moved = z + (0.25 if comm.rank == comm.size - 1 else 0.0)
    f1 = problem.fun(moved)
    assert problem.nfev == 2, problem.nfev                     # every rank evaluated again
    assert f1 != f0 and comm.allgather(f1) == [f1] * comm.size
    expected = 0.5 * (3 * (comm.size - 1) * 0.25 + 3 * 0.0625)
    assert f1 == pytest.approx(expected)
