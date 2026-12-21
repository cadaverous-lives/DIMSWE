"""The steady Tikhonov term: an L2 norm on field parameters (TODO-optimization-backends.md section 8.4).

SteadyStateConstrainedOptimization's term 0.5 * regularization * ||m - m_ref||^2 is the L2 norm
int (m - m_ref)^2 dx on a DG0 field parameter (cell volumes as weights), and stays the plain
square on a constant (R) parameter. Checked on small elliptic problems: the value against the
assembled integral, its convergence under mesh refinement (it no longer grows with the number of
cells), the gradient and HVP terms against their closed forms, a Taylor test of the whole
objective, and the unchanged constant-parameter term.
"""

import math

import numpy
import pytest

pytest.importorskip("firedrake")

from firedrake import Function, SpatialCoordinate, assemble, dx, sin  # noqa: E402

from dimswe.elliptic import EllipticProblem  # noqa: E402
from dimswe.optimize_common import SteadyStateConstrainedOptimization, taylor_test  # noqa: E402
from tests.conftest import make_elliptic_parameters  # noqa: E402

REGULARIZATION = 2.0


def make_optimizer(coefficients, n=4):
    """A steady optimizer on its own solution (the data), with the given parameter coefficients."""
    parameters = make_elliptic_parameters(2, 'grad-curl', 0, 'essential', n=n, order=2, problem='sine')
    parameters['elliptic']['coefficients'] = coefficients
    model = EllipticProblem(parameters)
    model.solve()
    data = {'u': Function(model.Vk, name='u_data')}
    data['u'].dat.data[:] = model.sub['u'].dat.data_ro
    optimizer = SteadyStateConstrainedOptimization(model, data, fields=('u',), regularization=REGULARIZATION)
    optimizer.verbose = False
    return optimizer, model


KAPPA_FIELD = {'kappa': {'kind': 'field', 'space': 'DG0', 'value': 1.0, 'treat_as_coeff': True}}


def smooth_perturbation(model):
    """A smooth field interpolated into the DG0 parameter space, and the field's UFL expression."""
    x = SpatialCoordinate(model.mesh)
    expression = 0.3 * sin(2.0 * x[0] + 1.0) * sin(3.0 * x[1] + 0.5)
    space = model.coefficients.coeffspacelist[0]
    return Function(space).interpolate(expression), expression


def test_dg0_term_is_the_l2_norm_and_converges_under_refinement():
    values, exact = [], None
    for n in (4, 8, 16):
        optimizer, model = make_optimizer(KAPPA_FIELD, n=n)
        delta, expression = smooth_perturbation(model)
        m = optimizer.reference + delta.dat.data_ro
        value = optimizer._regularization_value(m)
        # DG0: the weighted sum is the integral of the piecewise-constant perturbation, exactly
        assert value == pytest.approx(0.5 * REGULARIZATION * assemble(delta * delta * dx), rel=1e-12)
        values.append(value)
        if exact is None:
            exact = 0.5 * REGULARIZATION * assemble(expression * expression * dx(model.mesh, degree=12))
    errors = [abs(value - exact) for value in values]
    # it converges to the term of the continuous perturbation (the old plain sum of squares grew
    # with the number of cells, about 4x per refinement here)
    assert errors[2] < errors[1] < errors[0], (values, exact)
    assert errors[2] < 0.05 * exact, (values, exact)


def test_dg0_gradient_and_hvp_terms_use_the_cell_volumes():
    optimizer, model = make_optimizer(KAPPA_FIELD)
    delta, _ = smooth_perturbation(model)
    m = optimizer.reference + delta.dat.data_ro
    volumes, gradient_weights = optimizer.regularization_weights()
    assert numpy.array_equal(volumes, gradient_weights)
    # on one rank the volumes add up to the domain's area
    assert numpy.sum(volumes) == pytest.approx(assemble(1.0 * dx(model.mesh)), rel=1e-12)
    direction = numpy.random.default_rng(5).standard_normal(m.size)
    with_term = optimizer.jac(m), optimizer.hessp(m, direction)
    optimizer.regularization = 0.0
    without = optimizer.jac(m), optimizer.hessp(m, direction)
    numpy.testing.assert_allclose(with_term[0] - without[0], REGULARIZATION * volumes * (m - optimizer.reference),
                                  rtol=1e-10, atol=1e-14)
    numpy.testing.assert_allclose(with_term[1] - without[1], REGULARIZATION * volumes * direction,
                                  rtol=1e-10, atol=1e-14)


def test_taylor_test_of_the_regularized_objective():
    optimizer, model = make_optimizer(KAPPA_FIELD)
    problem = optimizer.reduced_problem(optimizer.reference * 1.2)
    direction = numpy.random.default_rng(7).standard_normal(problem.z0.size)
    _, remainders, rates = taylor_test(problem, direction)
    finite = numpy.asarray(rates)[numpy.isfinite(rates)]
    assert numpy.max(remainders) > 0.0 and numpy.all(numpy.abs(finite[:3] - 2.0) < 0.2), rates


def test_constant_parameters_keep_the_plain_square():
    optimizer, model = make_optimizer({'kappa': {'value': 1.5, 'treat_as_coeff': True, 'log_parametrization': True}})
    value_weights, gradient_weights = optimizer.regularization_weights()
    assert numpy.array_equal(gradient_weights, numpy.ones_like(gradient_weights))
    theta = optimizer.reference + 0.25
    # on one rank, as for every R parameter before section 8.4: 0.5 * regularization * dtheta^2
    if model.mesh.comm.size == 1:
        assert numpy.array_equal(value_weights, numpy.ones_like(value_weights))
        assert optimizer._regularization_value(theta) == pytest.approx(0.5 * REGULARIZATION * 0.25 ** 2, rel=1e-14)
    with_term = optimizer.jac(theta)
    optimizer.regularization = 0.0
    numpy.testing.assert_allclose(with_term - optimizer.jac(theta), REGULARIZATION * 0.25, rtol=1e-12)
    assert math.isfinite(float(with_term[0]))
