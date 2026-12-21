"""Parallel smoke tests of the learned components (marked mpi; run with ``mpiexec -n 2 pytest -m mpi``).

A serial reference cannot be computed inside an mpiexec run, so these compare quantities that do
not depend on the partition (as tests/integration/test_elliptic_iterative_solvers.py does):

- a JAX copy of the analytic energy (hS/2) or of the analytic rates, run through the learned
  Hamiltonian or physics, integrates exactly like the analytic model on the same partition; a
  wrong treatment of quadrature-point values across ranks would break the match;
- the gradient and the Hessian-vector product in the network weights pass Taylor tests on 2
  ranks. The weights are replicated on every rank and their gradient and HVP are sums over the
  ranks' points, so a missing or doubled reduction would fail them.

Skipped in serial and where learned components are unsupported.
"""

import numpy as np
import pytest
import yaml

pytest.importorskip("firedrake")

from firedrake import COMM_WORLD  # noqa: E402

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.optimize_common import compute_states, create_states  # noqa: E402
from tests.mpi_helpers import global_max_difference, max_op, shared_tmp, sum_op, write_cfg  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    build_model,
    flat,
    hessian_taylor_test,
    reduced_taylor_test,
    setup_problem,
)

_PROBLEMS = learned_components_problems()
pytestmark = [
    pytest.mark.mpi,
    pytest.mark.jax,
    pytest.mark.skipif(bool(_PROBLEMS), reason="learned components unsupported here: "
                       + (incompatibility_message(_PROBLEMS) if _PROBLEMS else "")),
]


@pytest.fixture(autouse=True)
def parallel_only():
    """Skip in serial."""
    if COMM_WORLD.size < 2:
        pytest.skip("run with mpiexec -n 2 pytest -m mpi")


@pytest.fixture(autouse=True)
def check_replicated_values(monkeypatch):
    """Make every ReducedProblem check that its replicated entries agree on all ranks.

    The coefficients and network weights are replicated, so a difference between ranks in a
    point or gradient means a missed reduction (TODO-optimization-backends.md section 3.2).
    """
    monkeypatch.setenv("DIMSWE_CHECK_REPLICATED", "1")


def final_states(cfgs, nsteps=2):
    """Run each cfg on one shared mesh; return the (initial, final) rank-local states of each run.

    The runs share the mesh of the first one. Meshes built separately from the same cfg are not
    always distributed over the ranks in the same way (it depends on what the process built
    before), and then rank-local arrays of the two runs hold different dofs.
    """
    states, mesh = [], None
    for cfg in cfgs:
        setup = build_model(cfg, mesh=mesh)
        mesh = setup.model.mesh if mesh is None else mesh
        xns, xn_subs, tns = create_states(setup.model, nsteps)
        compute_states(xns, xn_subs, tns, setup.model, setup.timestepper, nsteps, setup.dt, setup.x0, setup.t0)
        states.append((flat(xns[0][0]), flat(xns[nsteps][0])))
    return states


def assert_same_trajectory(learned, analytic):
    """The two runs agree to round-off, compared rank by rank and dof by dof.

    learned and analytic are (initial, final) pairs from final_states. The initial states come from
    the same analytic initial condition, so they agree exactly unless the two runs lay the dofs out
    differently over the ranks (a different mesh partition or numbering); that is checked first,
    since then the final states cannot be compared dof by dof. The failure message also has
    layout-independent statistics of the final states (global sum of squares and maximum).
    """
    (initial_learned, final_learned), (initial_analytic, final_analytic) = learned, analytic
    assert initial_learned.shape == initial_analytic.shape, "the two runs have different local sizes"
    layout = global_max_difference(initial_learned, initial_analytic)
    assert layout[0] <= 1e-12 * layout[1], ("the two runs start from different rank-local states: "
                                             "the dof layout differs", layout)
    difference, scale = global_max_difference(final_learned, final_analytic)
    norms = [COMM_WORLD.allreduce(float(np.sum(values**2)), op=sum_op()) for values in (final_learned, final_analytic)]
    maxima = [COMM_WORLD.allreduce(float(np.max(np.abs(values), initial=0.0)), op=max_op())
              for values in (final_learned, final_analytic)]
    assert scale > 0 and difference <= 1e-11 * scale, {
        "difference": difference, "scale": scale,
        "sum of squares (learned, analytic)": norms, "max |x| (learned, analytic)": maxima}




def test_jax_analytic_energy_in_parallel(tmp_path, monkeypatch):
    """The learned Hamiltonian with a JAX hS/2 integrates like tswe on 2 ranks."""
    from dimswe.ml.energies import LearnedEnergyDensity

    monkeypatch.setattr(LearnedEnergyDensity, '__call__', lambda self, z, theta: z[0] * z[1] / 2.)
    directory = shared_tmp(tmp_path)

    def learned(parameters):
        """tswe-nn with a fully learned internal energy."""
        parameters['model']['hamiltonian'] = 'tswe-nn'
        parameters['neural_hamiltonian'] = {'architecture': 'mlp', 'hidden': [4], 'treat_as_coeffs': False}

    def analytic(parameters):
        """tswe."""
        parameters['model']['hamiltonian'] = 'tswe'

    assert_same_trajectory(*final_states([write_cfg(directory, 'tests/mtswe-cf.cfg', 'learned.cfg', learned),
                                          write_cfg(directory, 'tests/mtswe-cf.cfg', 'analytic.cfg', analytic)]))


def test_jax_analytic_rates_in_parallel(tmp_path, monkeypatch):
    """neuralthreewayphysics with JAX analytic rates integrates like threewayphysics on 2 ranks."""
    import jax.numpy as jnp

    from dimswe.ml.rates import PhysicsRate

    with open('tests/mtswe-cf-physics.cfg') as handle:
        base = yaml.safe_load(handle)
    dt = float(base['timestepping']['dt'])
    gamma_r, qprecip, L = (float(base['threewayphysics'][name]) for name in ('gamma_r', 'qprecip', 'L'))

    def analytic_rate(self, z, theta):
        """The analytic ThreeWayPhysics rate of this component, before the caps."""
        qv, qc, q_sat = z[0], z[1], z[5]
        gamma_v = 1. / (1. + q_sat * 20. * L)
        rates = (jnp.maximum(0.0, gamma_v * (qv - q_sat) / dt), jnp.maximum(0.0, gamma_v * (q_sat - qv) / dt),
                 jnp.maximum(0.0, gamma_r * (qc - qprecip) / dt))
        return rates[self.component]

    monkeypatch.setattr(PhysicsRate, '__call__', analytic_rate)
    directory = shared_tmp(tmp_path)

    def learned(parameters):
        """neuralthreewayphysics in rates mode, in place of threewayphysics."""
        parameters['model']['forcing_terms'] = ['neuralthreewayphysics']
        parameters['timestepping']['termlist'] = [['model'], ['neuralthreewayphysics']]
        parameters['neuralthreewayphysics'] = {'mode': 'rates', 'hidden': [4], 'L': L, 'gamma_r': gamma_r,
                                               'qprecip': qprecip, 'treat_as_coeffs': False}

    assert_same_trajectory(*final_states([write_cfg(directory, 'tests/mtswe-cf-physics.cfg', 'learned.cfg', learned),
                                          'tests/mtswe-cf-physics.cfg']))


def test_weight_gradient_in_parallel(tmp_path):
    """Taylor test of the gradient in the energy network's weights on 2 ranks (no coefficients)."""
    directory = shared_tmp(tmp_path)

    def learned(parameters):
        """tswe-nn, residual, weights as the only parameters."""
        parameters['model']['hamiltonian'] = 'tswe-nn'
        parameters['neural_hamiltonian'] = {'hidden': [8], 'seed': 3, 'residual_scale': 0.05,
                                            'treat_as_coeffs': False}

    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(directory, 'tests/mtswe-cf.cfg', 'weights.cfg', learned))
    model = setup.model
    rng = np.random.default_rng(9)  # the same on every rank, like the replicated weights
    x = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    assert np.allclose(COMM_WORLD.bcast(x, root=0), x), "the weights must be replicated"
    scale = np.abs(x) + 1.0e-2
    direction = rng.standard_normal(x.size)
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction, eps_list=eps_list)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


def test_weight_hessp_in_parallel(tmp_path):
    """Taylor test of the HVP in the energy network's weights on 2 ranks (no coefficients)."""
    directory = shared_tmp(tmp_path)

    def learned(parameters):
        """tswe-nn, residual, weights as the only parameters."""
        parameters['model']['hamiltonian'] = 'tswe-nn'
        parameters['neural_hamiltonian'] = {'hidden': [8], 'seed': 3, 'residual_scale': 0.05,
                                            'treat_as_coeffs': False}

    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(directory, 'tests/mtswe-cf.cfg', 'hvp.cfg', learned))
    model = setup.model
    rng = np.random.default_rng(10)  # the same on every rank, like the replicated weights
    x = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    direction = 0.1 * (np.abs(x) + 1.0e-2) * rng.standard_normal(x.size)
    full_jac = setup.optimizer.reduced_problem(x, opt_type='coeffs').full_jac
    full_hessp = setup.optimizer.full_hessp('coeffs')
    hv = full_hessp(x, direction)
    assert np.allclose(COMM_WORLD.bcast(hv, root=0), hv), "the weight HVP must be the same on every rank"
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))
    _, remainders, rates, change = assert_repeatable(
        lambda: hessian_taylor_test(full_jac, full_hessp, x, direction, eps_list=eps_list))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


def test_operator_cache_follows_weights_in_parallel():
    """Cached operator values follow weight changes on every rank.

    set_weights writes a Real-space Function only on the rank that owns its value, so the other
    ranks see no data-version change; the cache's collective decision must still recompute there.
    """
    import jax.numpy as jnp
    from firedrake import (Function, FunctionSpace, SpatialCoordinate, TestFunction, UnitSquareMesh,
                           VectorFunctionSpace, assemble, inner, sin)

    from dimswe.ml.point_spaces import point_space
    from dimswe.ml.pointwise_operator import pointwise_operator
    from dimswe.ml.weights import set_weights
    from dimswe.numpy_helpers import create_flattened_numpy_arr_from_mixed_function

    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 2)
    x, y = SpatialCoordinate(mesh)
    u = Function(V).interpolate(1.0 + 0.3 * sin(3 * x) * y)
    theta = Function(VectorFunctionSpace(mesh, "R", 0, dim=2))
    space = point_space(mesh, 6)
    N = pointwise_operator(lambda z, th: th[0] * jnp.sin(z[0]) + th[1] * z[0]**2, space, n_features=1)(u, theta)
    v = TestFunction(V)
    F = inner(N, v) * space.measure
    for values in ([0.5, -1.0], [0.5, -1.0], [2.0, 0.3], [-0.7, 1.1]):
        set_weights(theta, np.array(values))
        got = create_flattened_numpy_arr_from_mixed_function(assemble(F))
        reference = create_flattened_numpy_arr_from_mixed_function(
            assemble(inner(theta[0] * sin(u) + theta[1] * u**2, v) * space.measure))
        difference, scale = global_max_difference(got, reference)
        assert scale > 0 and difference <= 1e-11 * scale, (values, difference, scale)


def test_set_weights_keeps_halos_consistent_in_parallel():
    """set_weights, then reads of the weights in numpy and in a kernel, agree on every rank.

    Regression test: set_weights used to return early on ranks that own no Real-space value. Only
    the owning rank then marked its ghost copies stale, so only it updated them on the next read
    (a PETSc SF broadcast, set up collectively on first use): the run hung, or the other ranks kept
    stale weights in kernels.
    """
    from firedrake import Function, UnitSquareMesh, VectorFunctionSpace, assemble, dx

    from dimswe.ml.weights import get_weights, set_weights

    mesh = UnitSquareMesh(4, 4)
    theta = Function(VectorFunctionSpace(mesh, "R", 0, dim=3))
    for values in ([0.5, -1.0, 2.0], [3.0, 0.25, -0.75], [3.0, 0.25, -0.75]):
        set_weights(theta, np.array(values))
        assert np.array_equal(get_weights(theta), values)
        # a kernel reads the ghost copy on the ranks that do not own the value
        for k, value in enumerate(values):
            assert np.isclose(assemble(theta[k] * dx(domain=mesh)), value)
