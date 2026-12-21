"""TAO through the time-dependent driver (Lagrangian_ODEConstrainedOptimization.optimize, backend='tao').

Small adjoint problems from tests.gradient_helpers.setup_problem (truth = the unperturbed
trajectory), started away from the truth and run for a few TAO iterations:

- initial states ('ics') with lmvm: the problem's segment is a distributed 'ic:0' block on the
  mesh communicator, and the loss drops by at least 10x. The loss is in physical units (about
  1e16 at a 1% perturbation), which is the case DIMSWE's lmvm defaults (Armijo line search,
  scaled first step) are for: TAO's defaults stopped after two evaluations here (CI, PR #30);
- coefficients ('coeffs', which have bounds) with the bounded Newton type bnls: Hessian-vector
  products are used and the loss drops;
- initial-condition parameters ('ic-params') with lmvm: the loss drops;
- an evaluation at an absurd point leaves no trace: the objective at the starting point is the
  same before and after it, since TAO's line searches backtrack from such points;
- under mpiexec -n 2 (marker mpi), initial states on two ranks, which SciPy cannot run: every
  rank ends with the same loss and iteration count.

Each test builds its own problem, so a test that drives the model somewhere absurd cannot affect
the next one.
"""
import numpy as np
import pytest

pytest.importorskip("firedrake")

from dimswe.optimize_common import ParametricInitialCondition  # noqa: E402
from tests.gradient_helpers import flat, setup_problem  # noqa: E402

NSTEPS = 2


@pytest.fixture
def setup():
    """A fresh small problem per test."""
    return setup_problem(NSTEPS)


def run(setup, problem, method, maxiter=8):
    """Run TAO on problem for at most maxiter iterations; return (initial loss, OptimizeResult)."""
    f0 = problem.fun(problem.z0)
    _, res = setup.optimizer.optimize(None, method=method, gtol=1e-12, maxiter=maxiter, return_result=True,
                                      problem=problem, backend="tao")
    return f0, res


def test_tao_initial_states(setup):
    x = flat(setup.x0[0]) * 1.01
    problem = setup.optimizer.reduced_problem(x, opt_type="ics", coeffs0=setup.coeff)
    assert [(seg.name, seg.distributed) for seg in problem.segments] == [("ic:0", True)]
    assert problem.comm is setup.model.mesh.comm
    f0, res = run(setup, problem, "lmvm")
    assert res.backend == "tao" and res.tao_type == "lmvm"
    assert res.fun < 0.1 * f0, (res.fun / f0, res.tao_reason, res.nit)


def test_tao_coefficients_with_hessian_vector_products(setup):
    problem = setup.optimizer.reduced_problem(flat(setup.coeff) * 1.1, opt_type="coeffs")
    assert all(not seg.distributed for seg in problem.segments)
    assert problem.reduced_bounds() is not None
    f0, res = run(setup, problem, "bnls", maxiter=4)
    assert res.hessp_used and res.problem_nhvp > 0
    assert res.fun < f0, (res.fun / f0, res.tao_reason, res.nit)


def test_tao_initial_condition_parameters(setup):
    ic_map = ParametricInitialCondition(setup.model, setup.parameters, ["ox", "oy"])
    x = ic_map.get_initial_values(setup.parameters) + np.array([0.01, -0.005])
    problem = setup.optimizer.reduced_problem(x, opt_type="ic-params", coeffs0=setup.coeff, ic_map=ic_map)
    assert [seg.name for seg in problem.segments] == ["ic-params"]
    f0, res = run(setup, problem, "lmvm")
    assert res.fun < f0, (res.fun / f0, res.tao_reason, res.nit)


def test_objective_recovers_after_an_absurd_evaluation(setup):
    x0 = flat(setup.x0[0])
    problem = setup.optimizer.reduced_problem(x0 * 1.01, opt_type="ics", coeffs0=setup.coeff)
    before = problem.fun(problem.z0)
    with np.errstate(all="ignore"):
        try:
            problem.fun(problem.z0 + 1e6 * np.abs(x0).max())    # may give inf or nan
        except Exception:                                    # or a solver error
            pass
    problem._fun_cache = None                                # force a fresh evaluation
    assert problem.fun(problem.z0) == pytest.approx(before, rel=1e-12)


@pytest.mark.mpi
def test_tao_initial_states_on_two_ranks(setup):
    """Under mpiexec -n 2: the initial-state field is distributed, and TAO runs it in parallel."""
    comm = setup.model.mesh.comm
    if comm.size < 2:
        pytest.skip("run with mpiexec -n 2 pytest -m mpi")
    x = flat(setup.x0[0]) * 1.01
    problem = setup.optimizer.reduced_problem(x, opt_type="ics", coeffs0=setup.coeff)
    assert problem.is_distributed
    f0, res = run(setup, problem, "lmvm")
    assert res.fun < 0.1 * f0, (res.fun / f0, res.tao_reason, res.nit)
    assert len(set(comm.allgather(res.fun))) == 1 and len(set(comm.allgather(res.nit))) == 1
    # the serial backends refuse the distributed layout
    with pytest.raises(ValueError, match="distributed over 2 MPI ranks"):
        setup.optimizer.optimize(None, problem=problem, backend="scipy")
