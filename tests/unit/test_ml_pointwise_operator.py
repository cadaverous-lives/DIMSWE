"""Tests for dimswe/ml/pointwise_operator.py, the pointwise JAX operator with UFL derivatives.

Promoted from the spike (plans/jax-nn-plan.md section 1). Every check compares the operator with the
same model written directly in UFL (``scalar_model`` / ``vector_model`` against ``*_model_ufl``).
Both are evaluated at the same quadrature points, so the assembled values must agree to
round-off. The forms are those DIMSWE's time steppers build: residuals, derivatives (tangent,
Jacobian matrices, adjoint actions, second and third derivatives), replace() with RK stage
expressions, scalar R coefficients in a mixed space, and weight gradients (JAX VJP).

These need Firedrake main and UFL main (dimswe/ml/compat.py) and JAX, and skip elsewhere with
the reason. Point-space checks are in test_ml_point_spaces.py, networks in test_ml_networks.py.
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("firedrake")

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402

_PROBLEMS = learned_components_problems()
if _PROBLEMS:
    pytest.skip("learned components unsupported here: " + incompatibility_message(_PROBLEMS),
                allow_module_level=True)

import jax.numpy as jnp  # noqa: E402
from firedrake import (  # noqa: E402
    Function, FunctionSpace, MixedFunctionSpace, SpatialCoordinate, TestFunction, TrialFunction,
    UnitSquareMesh, VectorFunctionSpace, action, adjoint, as_vector, assemble, cos, derivative,
    dx, exp, inner, pi, replace, sin, split,
)
from ufl.algorithms import expand_derivatives  # noqa: E402
from ufl.algorithms.analysis import extract_type  # noqa: E402
from ufl.core.external_operator import ExternalOperator  # noqa: E402

from dimswe.assembly import PersistentAssembler  # noqa: E402
from dimswe.ml.networks import MLP  # noqa: E402
from dimswe.meshes import gauss_lobatto_legendre_cube_rule  # noqa: E402
from dimswe.ml.point_spaces import get_point_space, point_space  # noqa: E402
from dimswe.ml.pointwise_operator import (  # noqa: E402
    PointwiseJaxOperator, network_operator, parameter_gradient, pointwise_operator,
)
from dimswe.ml.weights import get_weights, set_weights, weights_function  # noqa: E402
from dimswe.numpy_helpers import create_flattened_numpy_arr_from_mixed_function  # noqa: E402
from dimswe.timestepping import directional_derivative  # noqa: E402

import jax  # noqa: E402

pytestmark = pytest.mark.jax

# Polynomial order of the finite element spaces, as spatial-discretization.order.
ORDER = 2
# Quadrature degree of the point space: the ThreeWayPhysics default, 2 * order + 2.
QUAD_DEGREE = 2 * ORDER + 2
# Default quadrature rule of that degree (what dx(degree=...) uses).
SCHEME = "default"
# Parameter vector of the test models (the "network weights").
THETA = np.array([0.7, -1.3, 0.4])
# Relative tolerance of all comparisons: both sides evaluate the same values at the same points.
RTOL = 1e-10


# ---------------------------------------------------------------------------------------------
# Test models: the same function in JAX (pointwise) and in UFL (reference)
# ---------------------------------------------------------------------------------------------

def scalar_model(z, th):
    """Smooth scalar test model of two features and three parameters (JAX, one point)."""
    return th[0] * z[0]**2 * z[1] + th[1] * jnp.sin(z[1]) + th[2] * z[0]


def scalar_model_ufl(f, th):
    """scalar_model written in UFL."""
    return th[0] * f[0]**2 * f[1] + th[1] * sin(f[1]) + th[2] * f[0]


def vector_model(z, th):
    """Smooth 2-vector test model, like the (dE/dh, dE/dS) operator of a learned energy."""
    return jnp.stack([scalar_model(z, th), th[0] * z[0] * jnp.exp(-z[1])])


def vector_model_ufl(f, th):
    """vector_model written in UFL."""
    return as_vector([scalar_model_ufl(f, th), th[0] * f[0] * exp(-f[1])])


MODELS = {
    'scalar': (scalar_model, scalar_model_ufl, ()),
    'vector': (vector_model, vector_model_ufl, (2,)),
}


# ---------------------------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------------------------

def values(tensor):
    """Return the owned values of an assembled (co)function, matrix or number as a numpy array."""
    if hasattr(tensor, 'petscmat'):
        return tensor.petscmat.convert('dense').getDenseArray().copy()
    if hasattr(tensor, 'dat'):
        return create_flattened_numpy_arr_from_mixed_function(tensor).copy()
    return np.atleast_1d(np.asarray(tensor, dtype=float))


def assert_same(form, reference):
    """Assemble form and reference and check that they agree to round-off."""
    a = values(assemble(form))
    b = values(assemble(reference))
    assert a.shape == b.shape
    scale = max(np.max(np.abs(b), initial=0.0), 1.0)
    assert np.allclose(a, b, rtol=RTOL, atol=RTOL * scale), np.max(np.abs(a - b)) / scale


def build_operator(s, kind, features, theta, degree=QUAD_DEGREE, scheme=SCHEME):
    """Return (operator, UFL reference expression) of the test model `kind` on these operands."""
    model, model_ufl, out_shape = MODELS[kind]
    N = pointwise_operator(model, point_space(s.mesh, degree, scheme), n_features=len(features),
                           out_shape=out_shape, name=kind)(*features, theta)
    return N, model_ufl(features, theta)


def residual_forms(s, kind, features=None, theta=None, measure=None):
    """Return the 1-forms inner(N, v) dx_q and inner(reference, v) dx_q, as an RK rhs would hold them."""
    features = (s.u + 1.0, s.u * s.w) if features is None else features
    theta = s.theta if theta is None else theta
    N, reference = build_operator(s, kind, features, theta)
    v = TestFunction(s.V if kind == 'scalar' else s.V2)
    measure = s.dxq if measure is None else measure
    return inner(N, v) * measure, inner(reference, v) * measure


@pytest.fixture(params=[False, True], ids=['triangles', 'quads'])
def s(request):
    """Small mesh with smooth fields u, w, directions, an adjoint-like mu, and theta in R^3."""
    quadrilateral = request.param
    mesh = UnitSquareMesh(3, 3, quadrilateral=quadrilateral)
    V = FunctionSpace(mesh, "CG", ORDER)
    V2 = VectorFunctionSpace(mesh, "CG", ORDER)
    x, y = SpatialCoordinate(mesh)
    u = Function(V).interpolate(1.0 + 0.3 * sin(2 * pi * x) * cos(pi * y))
    w = Function(V).interpolate(0.5 + 0.2 * x * y)
    du = Function(V).interpolate(cos(pi * x) * y)
    du2 = Function(V).interpolate(x - 0.5 * y**2)
    du3 = Function(V).interpolate(sin(pi * y) + x)
    mu = Function(V).interpolate(1.0 + x**2 - y)
    mu2 = Function(V2).interpolate(as_vector([x * y, 1.0 - x]))
    R = VectorFunctionSpace(mesh, "R", 0, dim=len(THETA))
    theta = Function(R)
    set_weights(theta, THETA)
    dtheta = Function(R)
    set_weights(dtheta, np.array([0.3, 0.5, -0.2]))
    return SimpleNamespace(mesh=mesh, quadrilateral=quadrilateral, V=V, V2=V2, u=u, w=w,
                           du=du, du2=du2, du3=du3, mu=mu, mu2=mu2, R=R, theta=theta,
                           dtheta=dtheta, dxq=dx(degree=QUAD_DEGREE, scheme=SCHEME))


def adjoint_direction(s, kind):
    """Function in the test space of residual_forms(kind), for adjoint actions (DIMSWE's mu)."""
    return s.mu if kind == 'scalar' else s.mu2


# ---------------------------------------------------------------------------------------------
# Forms, derivatives, adjoints and replace() (spike item 1)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", MODELS)
def test_forward_matches_ufl(s, kind):
    """The assembled residual equals the same model written in UFL."""
    F, F_ref = residual_forms(s, kind)
    assert_same(F, F_ref)


def test_energy_zero_form(s):
    """A 0-form (an energy integral) of the operator, and its first variation."""
    N, reference = build_operator(s, 'scalar', (s.u + 1.0, s.u * s.w), s.theta)
    assert_same(N * s.dxq, reference * s.dxq)
    assert_same(derivative(N * s.dxq, s.u, TestFunction(s.V)),
                derivative(reference * s.dxq, s.u, TestFunction(s.V)))


@pytest.mark.parametrize("kind", MODELS)
def test_derivative_is_plain_ufl(s, kind):
    """After expansion, every operator in a derivative form is an underived forward operator.

    This is the load-bearing assumption: UFL's chain rule goes through _ufl_expr_reconstruct_,
    so no Argument and no derivative multi-index ever reaches Firedrake's external-operator
    assembly.
    """
    F, _ = residual_forms(s, kind)
    for form in (derivative(F, s.u), derivative(F, s.theta, s.dtheta),
                 derivative(derivative(F, s.u, s.du), s.u)):
        expanded = expand_derivatives(form)
        operators = extract_type(expanded, ExternalOperator)
        assert operators, "the derivative should still contain (Jacobian) operators"
        for operator in operators:
            assert isinstance(operator, PointwiseJaxOperator)
            assert not any(operator.derivatives)
            assert len(operator.argument_slots()) == 1


@pytest.mark.parametrize("kind", MODELS)
def test_tangent_action(s, kind):
    """Tangent-linear directional derivative, also through DIMSWE's directional_derivative."""
    F, F_ref = residual_forms(s, kind)
    assert_same(derivative(F, s.u, s.du), derivative(F_ref, s.u, s.du))
    assert_same(directional_derivative(F, [(s.u, s.du), (s.theta, s.dtheta)]),
                directional_derivative(F_ref, [(s.u, s.du), (s.theta, s.dtheta)]))


@pytest.mark.parametrize("kind", MODELS)
def test_jacobian_matrix(s, kind):
    """Assembled Jacobian matrix (as implicit steppers and solver setup need): sparse UFL, not dense."""
    F, F_ref = residual_forms(s, kind)
    assert_same(derivative(F, s.u, TrialFunction(s.V)), derivative(F_ref, s.u, TrialFunction(s.V)))


@pytest.mark.parametrize("kind", MODELS)
def test_adjoint_action(s, kind):
    """DIMSWE's adjoint pattern action(adjoint(derivative(rhs, x, trial)), mu)."""
    F, F_ref = residual_forms(s, kind)
    mu = adjoint_direction(s, kind)
    trial = TrialFunction(s.V)
    assert_same(action(adjoint(derivative(F, s.u, trial)), mu),
                action(adjoint(derivative(F_ref, s.u, trial)), mu))


@pytest.mark.parametrize("kind", MODELS)
def test_theta_tangent(s, kind):
    """Directional derivative in the parameter vector (tangent-linear in the network weights)."""
    F, F_ref = residual_forms(s, kind)
    assert_same(derivative(F, s.theta, s.dtheta), derivative(F_ref, s.theta, s.dtheta))


@pytest.mark.parametrize("kind", MODELS)
def test_theta_gradient_by_vjp(s, kind):
    """The adjoint-weighted residual's gradient in theta, as DIMSWE's gradient step needs it.

    J = <mu, F(u, theta)>, with mu an adjoint-like Function. The reference is the UFL derivative
    of the same model written in UFL, in each unit direction of theta (Function directions).
    """
    features = (s.u + 1.0, s.u * s.w)
    N, reference = build_operator(s, kind, features, s.theta)
    mu = adjoint_direction(s, kind)
    J, J_ref = inner(N, mu) * s.dxq, inner(reference, mu) * s.dxq
    got = parameter_gradient(J, s.theta)
    expected = []
    for k in range(len(THETA)):
        unit = Function(s.R)
        set_weights(unit, np.eye(len(THETA))[k])
        expected.append(assemble(derivative(J_ref, s.theta, unit)))
    expected = np.array(expected, dtype=float)
    assert np.allclose(got, expected, rtol=RTOL, atol=RTOL * max(np.max(np.abs(expected)), 1.0))


def test_scalar_coefficients_in_mixed_space(s):
    """DIMSWE's scalar R coefficients (split of a mixed R space) inside the operator's features.

    This is how coefficients such as gamma_r or L enter a learned physics term. Their gradient
    uses DIMSWE's existing path, action(adjoint(derivative(rhs, coeff, trial)), mu).
    """
    W = MixedFunctionSpace([FunctionSpace(s.mesh, "R", 0), FunctionSpace(s.mesh, "R", 0)])
    coeff = Function(W)
    set_weights(coeff.subfunctions[0], 2.0)
    set_weights(coeff.subfunctions[1], 0.3)
    scale, offset = split(coeff)
    features = (scale * (s.u + 1.0), offset + s.u * s.w)
    F, F_ref = residual_forms(s, 'scalar', features=features)
    assert_same(F, F_ref)
    trial = TrialFunction(W)
    assert_same(action(adjoint(derivative(F, coeff, trial)), s.mu),
                action(adjoint(derivative(F_ref, coeff, trial)), s.mu))


@pytest.mark.parametrize("kind", MODELS)
def test_second_derivatives(s, kind):
    """Second derivatives (tangent of the adjoint, needed by the HVPs), state and parameters."""
    F, F_ref = residual_forms(s, kind)
    assert_same(derivative(derivative(F, s.u, s.du), s.u, s.du2),
                derivative(derivative(F_ref, s.u, s.du), s.u, s.du2))
    assert_same(derivative(derivative(F, s.u, s.du), s.theta, s.dtheta),
                derivative(derivative(F_ref, s.u, s.du), s.theta, s.dtheta))
    mu = adjoint_direction(s, kind)
    trial = TrialFunction(s.V)
    # second-order adjoint pattern: directional derivative of the adjoint action
    adjoint_form = action(adjoint(derivative(F, s.u, trial)), mu)
    adjoint_ref = action(adjoint(derivative(F_ref, s.u, trial)), mu)
    assert_same(directional_derivative(adjoint_form, [(s.u, s.du), (s.theta, s.dtheta)]),
                directional_derivative(adjoint_ref, [(s.u, s.du), (s.theta, s.dtheta)]))


def test_third_derivative(s):
    """Third derivative, which an HVP needs for a learned Hamiltonian (dH/dx is a network derivative)."""
    F, F_ref = residual_forms(s, 'scalar')
    form = derivative(derivative(derivative(F, s.u, s.du), s.u, s.du2), s.u, s.du3)
    reference = derivative(derivative(derivative(F_ref, s.u, s.du), s.u, s.du2), s.u, s.du3)
    assert_same(form, reference)


def test_replace_with_rk_stage_expressions(s):
    """replace() of split mixed-state components by RK stage expressions, then stage derivatives.

    Mirrors GeneralRK.build_stage_substitutions: x -> xk + dt * a * K, with features built from
    split(xk). Also differentiates the replaced form with respect to the stage variable K, as the
    adjoint steps do.
    """
    W = s.V * s.V
    xk = Function(W)
    xk.subfunctions[0].assign(s.u)
    xk.subfunctions[1].assign(s.w)
    K = Function(W)
    K.subfunctions[0].assign(s.du)
    K.subfunctions[1].assign(s.du2)
    xs, ks = split(xk), split(K)
    features = (xs[0] + 1.0, xs[0] * xs[1])
    F, F_ref = residual_forms(s, 'scalar', features=features)
    dt_a = 0.25
    mapping = {xs[0]: xs[0] + dt_a * ks[0], xs[1]: xs[1] + dt_a * ks[1]}
    F_stage, F_stage_ref = replace(F, mapping), replace(F_ref, mapping)
    assert_same(F_stage, F_stage_ref)
    dK = Function(W)
    dK.subfunctions[0].assign(s.du3)
    dK.subfunctions[1].assign(s.du)
    assert_same(derivative(F_stage, K, dK), derivative(F_stage_ref, K, dK))
    trial = TrialFunction(W)
    assert_same(action(adjoint(derivative(F_stage, K, trial)), s.mu),
                action(adjoint(derivative(F_stage_ref, K, trial)), s.mu))


# ---------------------------------------------------------------------------------------------
# Persistent assembly (spike item 2)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("which", ["residual", "adjoint_action"])
def test_persistent_assembler(s, which):
    """PersistentAssembler sees changing operand values and keeps its get_assembler strategy.

    Firedrake main's get_assembler sends forms with base-form operators to BaseFormAssembler,
    which should evaluate the operator on every call. The loop runs past the validated calls
    (validate_calls=2) so that the unchecked persistent path is compared too.
    """
    F, F_ref = residual_forms(s, 'scalar')
    if which == "adjoint_action":
        trial = TrialFunction(s.V)
        F = action(adjoint(derivative(F, s.u, trial)), s.mu)
        F_ref = action(adjoint(derivative(F_ref, s.u, trial)), s.mu)
    assembler = PersistentAssembler(F)
    x, y = SpatialCoordinate(s.mesh)
    for k in range(5):
        s.u.interpolate(1.0 + 0.1 * (k + 1) * sin(2 * pi * x) * cos(pi * y))
        set_weights(s.theta, THETA * (1.0 + 0.1 * k))
        got = assembler.assemble_flat().copy()
        expected = values(assemble(F_ref))
        scale = max(np.max(np.abs(expected), initial=0.0), 1.0)
        assert np.allclose(got, expected, rtol=RTOL, atol=RTOL * scale), (k, assembler.strategy)
    assert assembler.strategy == "get_assembler", assembler.strategy
    # the learned operators were replaced by value Functions: an ordinary form
    assert assembler._operator_values is not None
    assert not extract_type(assembler.form, ExternalOperator)


def test_replaced_operators_share_value_functions(s):
    """Forms with the same operators share their value Functions, which are rewritten only on change."""
    from dimswe.assembly import replace_learned_operators
    from dimswe.ml.operator_cache import operator_cache

    F, F_ref = residual_forms(s, 'scalar')
    first, first_values = replace_learned_operators(F)
    second, second_values = replace_learned_operators(2.0 * F)
    assert first_values is not None and second_values is not None
    (operator, value), = first_values.operators
    assert second_values.operators[0][1] is value
    first_values.refresh()
    written = value.source
    second_values.refresh()  # nothing changed: the same array, not written again
    assert value.source is written
    assert_same(first, F_ref)
    set_weights(s.theta, 1.5 * THETA)
    second_values.refresh()
    assert value.source is not written
    assert_same(second, 2.0 * F_ref)
    assert operator_cache(operator.point_space).statistics()["value_functions"] >= 1


def test_forms_without_learned_operators_are_unchanged(s):
    """replace_learned_operators leaves analytic forms and non-Forms alone."""
    from firedrake import interpolate

    from dimswe.assembly import replace_learned_operators

    analytic = s.u * s.u * dx
    assert replace_learned_operators(analytic) == (analytic, None)
    interpolation = interpolate(s.u, s.V)
    assert replace_learned_operators(interpolation)[1] is None


# ---------------------------------------------------------------------------------------------
# Structure of derivatives, kernel caching, weight gradients and networks
# ---------------------------------------------------------------------------------------------

def test_weight_tangent_is_a_jvp_operator(s):
    """A weight direction (a Function) gives a JVP operator, not a contraction with the full Jacobian."""
    F, F_ref = residual_forms(s, 'scalar')
    form = expand_derivatives(derivative(F, s.theta, s.dtheta))
    operators = extract_type(form, ExternalOperator)
    assert operators and all(op.kernels.name.endswith('_jvp0') for op in operators)
    assert all(op.vector_operands[-1] == s.dtheta for op in operators)
    assert_same(form, derivative(F_ref, s.theta, s.dtheta))


def test_derived_kernels_are_cached(s):
    """Differentiating twice reuses the same derived kernels, so JAX does not recompile."""
    F, _ = residual_forms(s, 'scalar')
    first = extract_type(expand_derivatives(derivative(F, s.u, s.du)), ExternalOperator)
    second = extract_type(expand_derivatives(derivative(F, s.u, s.du)), ExternalOperator)
    assert {id(op.kernels) for op in first} == {id(op.kernels) for op in second}


@pytest.mark.parametrize("kind", MODELS)
def test_gradient_of_a_derivative_form(s, kind):
    """parameter_gradient through derivative operators: J = <mu, dF/du[du]>, as in a tangent/HVP term."""
    F, F_ref = residual_forms(s, kind)
    mu = adjoint_direction(s, kind)
    J = action(derivative(F, s.u, s.du), mu)
    J_ref = action(derivative(F_ref, s.u, s.du), mu)
    got = parameter_gradient(J, s.theta)
    expected = []
    for k in range(len(THETA)):
        unit = Function(s.R)
        set_weights(unit, np.eye(len(THETA))[k])
        expected.append(assemble(derivative(J_ref, s.theta, unit)))
    expected = np.array(expected, dtype=float)
    assert np.allclose(got, expected, rtol=RTOL, atol=RTOL * max(np.max(np.abs(expected)), 1.0))


def test_gradient_rejects_weights_outside_operators(s):
    """The weights must enter only through operators (no Argument on a vector Real space)."""
    N, _ = build_operator(s, 'scalar', (s.u + 1.0, s.u * s.w), s.theta)
    with pytest.raises(ValueError, match="outside the network operators"):
        parameter_gradient(N * s.dxq + s.theta[0] * s.u * s.dxq, s.theta)
    with pytest.raises(ValueError, match="0-form"):
        parameter_gradient(inner(N, TestFunction(s.V)) * s.dxq, s.theta)


def test_weights_round_trip(s):
    """set_weights / get_weights on a vector Real Function."""
    weights = weights_function(s.mesh, 5)
    values = np.linspace(-1.0, 2.0, 5)
    set_weights(weights, values)
    assert np.array_equal(get_weights(weights), values)
    with pytest.raises(ValueError, match="dimension"):
        set_weights(weights, values[:-1])


def test_network_operator(s):
    """A network's operator equals the network evaluated at the interpolated features, and differentiates."""
    network = MLP(n_inputs=2, hidden=(4, 3), activation='tanh', input_scale=(2.0, 1.0))
    weights = weights_function(s.mesh, network.n_params)
    set_weights(weights, network.init_params(seed=0))
    features = (s.u + 1.0, s.u * s.w)
    N = network_operator(network, point_space(s.mesh, QUAD_DEGREE, SCHEME))(*features, weights)
    z, vectors, in_axes = N.point_inputs()
    expected = jax.vmap(network, in_axes=(0, None))(jnp.asarray(z), jnp.asarray(vectors[0]))
    assert in_axes == (None,)
    assert np.allclose(N.evaluate(), np.asarray(expected), rtol=RTOL)
    # first variation by UFL against a finite difference of the assembled functional
    J = N * s.dxq
    dJ = assemble(derivative(J, s.u, s.du))
    eps = 1e-6
    shifted = Function(s.V).assign(s.u + eps * s.du)
    J_shift = network_operator(network, point_space(s.mesh, QUAD_DEGREE, SCHEME))(
        shifted + 1.0, shifted * s.w, weights) * s.dxq
    assert abs((assemble(J_shift) - assemble(J)) / eps - dJ) < 1e-5 * max(abs(dJ), 1.0)


def test_network_operator_checks_operands(s):
    """Wrong numbers of features or a wrong weights size are rejected."""
    network = MLP(n_inputs=2, hidden=(3,))
    build = network_operator(network, point_space(s.mesh, QUAD_DEGREE, SCHEME))
    weights = weights_function(s.mesh, network.n_params)
    with pytest.raises(ValueError, match="features"):
        build(s.u, weights)
    with pytest.raises(ValueError, match="shape"):
        build(s.u, s.w, weights_function(s.mesh, network.n_params + 1))


def test_operator_on_lumped_mass_measure():
    """On the lumped-mass point space, the operator matches the UFL model on DIMSWE's GLL measure."""
    mesh = UnitSquareMesh(3, 3, quadrilateral=True)
    V = FunctionSpace(mesh, "Q", ORDER)
    x, y = SpatialCoordinate(mesh)
    u = Function(V).interpolate(1.0 + 0.3 * sin(2 * pi * x) * cos(pi * y))
    du = Function(V).interpolate(cos(pi * x) * y)
    theta = weights_function(mesh, len(THETA))
    set_weights(theta, THETA)
    space = get_point_space(SimpleNamespace(mesh=mesh, order=ORDER, family='Q', CG=V), lump_mass=True)
    dimswe_dx = dx(scheme=gauss_lobatto_legendre_cube_rule(dimension=2, degree=ORDER))
    features = (u + 1.0, u * u)
    N = pointwise_operator(scalar_model, space, n_features=2)(*features, theta)
    v = TestFunction(V)
    F, F_ref = inner(N, v) * dimswe_dx, inner(scalar_model_ufl(features, theta), v) * dimswe_dx
    assert_same(F, F_ref)
    assert_same(derivative(F, u, du), derivative(F_ref, u, du))
