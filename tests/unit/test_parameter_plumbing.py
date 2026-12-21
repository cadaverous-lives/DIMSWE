"""Tests for the parameter plumbing (plans/jax-nn-plan.md section 3).

The optimizer's parameter vector is [scalar coefficients, network weights]. Scalar coefficients
come from every parameter owner (the Hamiltonian first, then the forcing terms) and have UFL
gradients; network weights (vector Real-space Functions) have JAX vector-Jacobian-product
gradients, added in GeneralRK.take_adjoint_step.

The components are the test-only ones of tests/learned_components.py:
- ScaledPotentialHamiltonianCF, an analytic Hamiltonian with a coefficient (any Firedrake);
- LearnedRelaxation, a forcing term with a JAX MLP and a coefficient (Firedrake main only; those
  tests skip elsewhere with the reason).
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("firedrake")

from dimswe.dynamics import Dynamics  # noqa: E402
from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.optimize_common import ReducedProblem  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    build_model,
    flat,
    hessian_taylor_test,
    reduced_hessian_taylor_test,
    reduced_taylor_test,
    setup_problem,
)
from tests.learned_components import patched_model_factories, write_cfg  # noqa: E402
from workflows.opt_helpers import coefficient_paths  # noqa: E402

_PROBLEMS = learned_components_problems()
needs_learned_components = pytest.mark.skipif(
    bool(_PROBLEMS), reason="learned components unsupported here: "
    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))


# ---------------------------------------------------------------------------------------------
# Collection order and naming (fake owners, no mesh)
# ---------------------------------------------------------------------------------------------

class FakeOwner:
    """A parameter owner with named coefficients and network weights (shapes only)."""

    def __init__(self, name, coeffs=(), weights=()):
        """Store coefficient names and (weights name, size) pairs as shape-only stand-ins."""
        self.name = name
        self.coeffs = list(coeffs)
        self.weights = [(w, SimpleNamespace(ufl_shape=(n,))) for w, n in weights]

    def has_coeff(self):
        """True if the owner has scalar coefficients."""
        return bool(self.coeffs)

    def get_coeff(self):
        """The coefficient names, without function spaces."""
        return [[c, None] for c in self.coeffs]

    def get_network_weights(self):
        """The (name, weights stand-in) pairs."""
        return self.weights


def test_parameters_are_collected_in_owner_order():
    """Coefficients and weights follow owner order; non-operators are skipped."""
    dynamics = Dynamics.__new__(Dynamics)
    hamiltonian = FakeOwner('neural_hamiltonian', coeffs=['residual_scale'], weights=[('weights', 10)])
    physics = FakeOwner('physics', coeffs=['L', 'gamma_r'], weights=[('rates', 7)])
    dynamics._collect_parameters([hamiltonian, object(), None, physics])
    assert dynamics.coefflist == ['residual_scale', 'L', 'gamma_r']
    assert dynamics.network_weight_names == ['neural_hamiltonian.weights', 'physics.rates']
    assert dynamics.weights_size == 17
    assert dynamics.get_coefficient_owners() == [hamiltonian, physics]


def test_duplicate_coefficient_names_are_rejected():
    """Coefficients share one name-keyed dict, so names must be unique across owners."""
    dynamics = Dynamics.__new__(Dynamics)
    with pytest.raises(ValueError, match="already used"):
        dynamics._collect_parameters([FakeOwner('a', coeffs=['c0']), FakeOwner('b', coeffs=['c0'])])


# ---------------------------------------------------------------------------------------------
# Hamiltonian coefficients (analytic, any Firedrake)
# ---------------------------------------------------------------------------------------------

def test_hamiltonian_coefficients_come_first(tmp_path, monkeypatch):
    """A Hamiltonian's coefficients precede the forcing terms' in every parameter array."""
    patched_model_factories(monkeypatch, scaled_hamiltonian=True)
    setup = build_model(write_cfg(tmp_path / 'scaled.cfg', scaled_hamiltonian=True, potential_scale=1.2))
    model = setup.model
    # Hyperviscosity lists s before c0
    assert model.get_coeff_list() == ['potential_scale', 's', 'c0']
    assert np.allclose(flat(setup.coeff), [1.2, 3.2, 0.07])
    lb, ub = model.get_coeff_bounds()
    assert np.allclose(lb, [0.5, 2.0, 0.01]) and np.allclose(ub, [2.0, 4.0, 2.0])
    assert np.allclose(model.get_coeff_scaling_factors(), [1.0, 3.2, 0.07])
    assert coefficient_paths(model) == ['scaledpotential.potential_scale', 'hyperviscosity.s', 'hyperviscosity.c0']
    # without network weights the parameter vector is the coefficient vector
    assert not model.has_network_weights() and model.has_parameters()
    assert model.get_parameter_size() == model.get_coeff_size() == 3
    assert np.array_equal(model.get_parameter_bounds()[0], lb)


def test_hamiltonian_coefficient_gradient(tmp_path, monkeypatch):
    """Taylor test of the coefficient gradient, including the Hamiltonian's coefficient."""
    patched_model_factories(monkeypatch, scaled_hamiltonian=True)
    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(tmp_path / 'scaled.cfg', scaled_hamiltonian=True))
    coeffs = flat(setup.coeff)
    direction = np.random.default_rng(0).standard_normal(coeffs.size)

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(coeffs * 1.05, opt_type='coeffs',
                                                               scaling_factors=np.abs(coeffs))
        return reduced_taylor_test(make_problem, direction)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


# ---------------------------------------------------------------------------------------------
# Network weights (Firedrake main)
# ---------------------------------------------------------------------------------------------

def learned_setup(tmp_path, monkeypatch, nsteps=3, obs_steps=(1, 3), hidden=(4,)):
    """An optimization problem whose model has LearnedRelaxation (and hyperviscosity)."""
    patched_model_factories(monkeypatch)
    cfg = write_cfg(tmp_path / 'learned.cfg', learned=True, hidden=hidden)
    return setup_problem(nsteps, obs_steps=list(obs_steps), cfg=cfg)


def parameter_point(setup):
    """The current parameter vector [coefficients, weights], moved off the truth (optimum)."""
    coeffs = flat(setup.coeff) * 1.05
    weights = setup.model.get_numpy_weights() * 1.1 + 0.01
    return np.concatenate([coeffs, weights])


@needs_learned_components
@pytest.mark.jax
def test_network_weights_in_parameter_vector(tmp_path, monkeypatch):
    """About 10^3 weights: sizes, names, values, bounds and scaling, and a ReducedProblem over them."""
    patched_model_factories(monkeypatch)
    setup = build_model(write_cfg(tmp_path / 'learned.cfg', learned=True, hidden=(32, 32)))
    model = setup.model
    nweights = model.get_weights_size()
    assert nweights == 2 * 32 + 32 + 32 * 32 + 32 + 32 + 1  # MLP 2 -> 32 -> 32 -> 1
    assert model.has_network_weights() and model.get_network_weight_names() == ['learnedrelaxation.weights']
    # the network behind the weights, whose unravel gives the layer matrices (optax shampoo/soap)
    networks = model.get_networks()
    assert len(networks) == 1 and networks[0].n_params == nweights
    layers = networks[0].unravel(np.arange(nweights, dtype=float))
    assert [tuple(W.shape) for W, _ in layers] == [(32, 2), (32, 32), (1, 32)]
    assert model.get_coeff_list() == ['s', 'c0', 'relaxation_rate']
    assert model.get_parameter_size() == model.get_coeff_size() + nweights
    values = np.linspace(-1.0, 1.0, nweights)
    model.set_numpy_weights(values)
    assert np.array_equal(model.get_numpy_weights(), values)
    lb, ub = model.get_parameter_bounds()
    assert np.all(np.isinf(lb[-nweights:])) and np.all(np.isinf(ub[-nweights:]))
    scale = model.get_parameter_scaling_factors()
    assert np.array_equal(scale[-nweights:], np.ones(nweights))
    # a ReducedProblem with the coefficients fixed and the weights free
    x0 = np.concatenate([flat(setup.coeff), values])
    free = np.concatenate([np.zeros(model.get_coeff_size(), dtype=bool), np.ones(nweights, dtype=bool)])
    problem = ReducedProblem(lambda x: float(np.sum(x**2)), lambda x: 2 * x, x0, free_mask=free,
                             scaling_factors=scale, bounds=(lb, ub))
    assert problem.z0.shape == (nweights,)
    assert np.array_equal(problem.to_full(problem.z0), x0)
    from dimswe.optimize_scipy import scipy_bounds
    assert scipy_bounds(problem).lb.shape == (nweights,)
    # set_numpy_parameters splits the vector into the coefficients and the weights
    setup.timestepper.set_numpy_parameters(x0 * 0.5)
    assert np.allclose(model.get_numpy_weights(), values * 0.5)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("which", ["all", "weights"])
def test_gradient_with_network_weights(tmp_path, monkeypatch, which):
    """Taylor test of the gradient in [coefficients, weights], and in the weights alone."""
    setup = learned_setup(tmp_path, monkeypatch)
    x = parameter_point(setup)
    ncoeff = setup.model.get_coeff_size()
    scale = np.abs(x) + 1.0e-3
    free = np.ones(x.size, dtype=bool)
    if which == "weights":
        free[:ncoeff] = False
    direction = np.random.default_rng(1).standard_normal(int(np.count_nonzero(free)))

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale,
                                                               free_mask=free)
        return reduced_taylor_test(make_problem, direction)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


@needs_learned_components
@pytest.mark.jax
def test_weight_gradient_is_not_zero(tmp_path, monkeypatch):
    """The weights part of the gradient is nonzero (the VJP path is actually used)."""
    setup = learned_setup(tmp_path, monkeypatch)
    x = parameter_point(setup)
    gradient = setup.optimizer.jac(x, None)
    assert gradient.shape == (setup.model.get_parameter_size(),)
    assert np.linalg.norm(gradient[setup.model.get_coeff_size():]) > 0


def parameter_direction(setup, x, seed, which="all"):
    """A seeded full-space direction scaled like the parameters (weights only with which="weights")."""
    rng = np.random.default_rng(seed)
    direction = 0.1 * (np.abs(x) + 1.0e-2) * rng.standard_normal(x.size)
    if which == "weights":
        direction[:setup.model.get_coeff_size()] = 0.0
    return direction


HVP_EPS = list(2.5e-3 * 0.5 ** np.arange(6))


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("which", ["all", "weights"])
def test_hessp_with_network_weights(tmp_path, monkeypatch, which):
    """Taylor test of the HVP in [coefficients, weights] (or weights alone) against gradient differences.

    The model is a LieSplit with the learned relaxation in the first sub-integrator only (with the
    model terms) and hyperviscosity in the second.
    """
    setup = learned_setup(tmp_path, monkeypatch)
    x = parameter_point(setup)
    full_jac = setup.optimizer.reduced_problem(x, opt_type='coeffs').full_jac
    full_hessp = setup.optimizer.full_hessp('coeffs')
    direction = parameter_direction(setup, x, 2, which)
    _, remainders, rates, change = assert_repeatable(
        lambda: hessian_taylor_test(full_jac, full_hessp, x, direction, eps_list=HVP_EPS))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
    # the weight block of H v is not zero (the VJP path is used)
    hv = full_hessp(x, direction)
    assert np.linalg.norm(hv[setup.model.get_coeff_size():]) > 0


@needs_learned_components
@pytest.mark.jax
def test_hessp_with_network_weights_is_symmetric(tmp_path, monkeypatch):
    """u . (H v) = v . (H u) for mixed coefficient and weight directions."""
    setup = learned_setup(tmp_path, monkeypatch)
    x = parameter_point(setup)
    full_hessp = setup.optimizer.full_hessp('coeffs')
    u, v = parameter_direction(setup, x, 3), parameter_direction(setup, x, 4)
    u_hv, v_hu = float(np.dot(u, full_hessp(x, v))), float(np.dot(v, full_hessp(x, u)))
    print(u_hv, v_hu)
    assert u_hv != 0
    assert np.isclose(u_hv, v_hu, rtol=1e-6, atol=0.0)


@needs_learned_components
@pytest.mark.jax
def test_hvp_sweep_gradient_with_network_weights_matches_jac(tmp_path, monkeypatch):
    """The gradient returned by the combined HVP sweep equals jac, weights included."""
    setup = learned_setup(tmp_path, monkeypatch)
    x = parameter_point(setup)
    expected = setup.optimizer.jac(x, None)
    grad, _, _, _ = setup.optimizer._hvp_sweep(x, None, parameter_direction(setup, x, 5), None)
    assert np.allclose(grad, expected, rtol=1e-10, atol=1e-10 * np.max(np.abs(expected)))


@needs_learned_components
@pytest.mark.jax
def test_reduced_problem_with_network_weights_has_hessp(tmp_path, monkeypatch):
    """ReducedProblem offers hessp with network weights, with scaling and a fixed coefficient."""
    setup = learned_setup(tmp_path, monkeypatch)
    x = parameter_point(setup)
    scale = np.abs(x) + 1.0e-2
    free = np.ones(x.size, dtype=bool)
    free[0] = False

    def make_problem():
        """The reduced problem, with the first coefficient fixed."""
        return setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale, free_mask=free)

    direction = np.random.default_rng(6).standard_normal(int(np.count_nonzero(free))) * 0.1
    _, remainders, rates, change = reduced_hessian_taylor_test(make_problem, direction, eps_list=HVP_EPS)
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
    # the workflow names the coefficients; the weights follow them in the parameter vector
    assert coefficient_paths(setup.model) == ['hyperviscosity.s', 'hyperviscosity.c0', 'learnedrelaxation.relaxation_rate']
