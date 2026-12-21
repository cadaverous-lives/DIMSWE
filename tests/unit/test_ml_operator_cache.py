"""Tests for dimswe/ml/operator_cache.py: cached pointwise-operator inputs and values.

The cache must never return stale values: every way DIMSWE writes a Function, Constant or weights
Function an operator reads must make the next evaluation recompute. That is checked by comparing
the operator, assembled after each kind of write, with the same model written in UFL. The other
tests check that the cache does save work (unchanged inputs, features shared by derivative
operators, mixed partials as one operator) and that it can be switched off.

These need Firedrake main and UFL main (dimswe/ml/compat.py) and JAX, and skip elsewhere.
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
    Constant, Function, FunctionSpace, SpatialCoordinate, TestFunction, UnitSquareMesh,
    VectorFunctionSpace, assemble, cos, derivative, dx, inner, pi, sin,
)
from ufl.algorithms import expand_derivatives  # noqa: E402
from ufl.algorithms.analysis import extract_type  # noqa: E402
from ufl.core.external_operator import ExternalOperator  # noqa: E402

from dimswe.ml.kernels import PointwiseKernels  # noqa: E402
from dimswe.ml.operator_cache import CACHE_ENV, cache_statistics, operator_cache  # noqa: E402
from dimswe.ml.point_spaces import point_space  # noqa: E402
from dimswe.ml.pointwise_operator import operator_factory, parameter_gradient  # noqa: E402
from dimswe.ml.weights import set_weights  # noqa: E402
from dimswe.numpy_helpers import create_flattened_numpy_arr_from_mixed_function, write_owned_values  # noqa: E402

pytestmark = pytest.mark.jax

ORDER = 2
QUAD_DEGREE = 2 * ORDER + 2
THETA = np.array([0.7, -1.3, 0.4])
RTOL = 1e-10


def model(z, th):
    """Smooth scalar test model of two features and three parameters (JAX, one point)."""
    return th[0] * z[0]**2 * z[1] + th[1] * jnp.sin(z[1]) + th[2] * z[0]


def model_ufl(f, th):
    """model written in UFL."""
    return th[0] * f[0]**2 * f[1] + th[1] * sin(f[1]) + th[2] * f[0]


@pytest.fixture
def s():
    """Small mesh, smooth fields u and w, a Constant c, weights theta and the point space."""
    mesh = UnitSquareMesh(3, 3)
    V = FunctionSpace(mesh, "CG", ORDER)
    x, y = SpatialCoordinate(mesh)
    u = Function(V).interpolate(1.0 + 0.3 * sin(2 * pi * x) * cos(pi * y))
    w = Function(V).interpolate(0.5 + 0.2 * x * y)
    du = Function(V).interpolate(cos(pi * x) * y)
    du2 = Function(V).interpolate(x - 0.5 * y**2)
    theta = Function(VectorFunctionSpace(mesh, "R", 0, dim=len(THETA)))
    set_weights(theta, THETA)
    space = point_space(mesh, QUAD_DEGREE)
    kernels = PointwiseKernels(model, 2, (), "model")
    return SimpleNamespace(mesh=mesh, V=V, x=x, y=y, u=u, w=w, du=du, du2=du2, c=Constant(1.0),
                           theta=theta, space=space, kernels=kernels, dxq=space.measure)


def forms(s):
    """The residual inner(N, v) dx_q of the cached operator, and the same in UFL."""
    features = (s.u + s.c, s.u * s.w)
    N = operator_factory(s.kernels, s.space)(*features, s.theta)
    v = TestFunction(s.V)
    return inner(N, v) * s.dxq, inner(model_ufl(features, s.theta), v) * s.dxq


def assembled(form):
    """The assembled 1-form's owned values."""
    return create_flattened_numpy_arr_from_mixed_function(assemble(form)).copy()


def assert_matches(F, F_ref):
    """The operator's residual equals the UFL residual at the current data."""
    a, b = assembled(F), assembled(F_ref)
    assert np.allclose(a, b, rtol=RTOL, atol=RTOL * max(np.max(np.abs(b)), 1.0)), np.max(np.abs(a - b))


def write(s, how):
    """Change the data the operator reads, in one of the ways DIMSWE writes data."""
    if how == "interpolate":
        s.u.interpolate(1.0 + 0.2 * cos(pi * s.x) * s.y)
    elif how == "assign":
        s.u.assign(1.5 * s.u + 0.1)
    elif how == "owned values":
        write_owned_values(s.u.dat, 0.9 * np.asarray(s.u.dat.data_ro))
    elif how == "vec":
        with s.u.dat.vec as vec:
            vec.scale(1.25)
    elif how == "second field":
        s.w.interpolate(0.3 + s.x)
    elif how == "constant":
        s.c.assign(0.25)
    elif how == "weights":
        set_weights(s.theta, 1.3 * THETA)
    else:
        raise ValueError(how)


@pytest.mark.parametrize("how", ["interpolate", "assign", "owned values", "vec", "second field",
                                 "constant", "weights"])
def test_every_write_invalidates_the_cache(s, how):
    """After any kind of write, the operator is evaluated again and matches the UFL model."""
    F, F_ref = forms(s)
    assert_matches(F, F_ref)
    assert_matches(F, F_ref)  # answered from the cache
    write(s, how)
    assert_matches(F, F_ref)
    write(s, how)
    assert_matches(F, F_ref)


def test_unchanged_inputs_are_not_evaluated_again(s):
    """A second evaluation at the same data is a cache hit and returns the same values."""
    F, _ = forms(s)
    (N,) = extract_type(F, ExternalOperator)
    cache = operator_cache(s.space)
    first = N.evaluate()
    misses, hits = cache.misses, cache.hits
    second = N.evaluate()
    assert (cache.misses, cache.hits) == (misses, hits + 1)
    assert np.array_equal(first, second)
    assert not second.flags.writeable
    totals = cache_statistics()
    assert totals["hits"] >= cache.hits and totals["misses"] >= cache.misses


def test_derivative_operators_share_their_features(s):
    """The two feature-derivative operators of a tangent form interpolate their features once."""
    F, F_ref = forms(s)
    tangent = derivative(F, s.u, s.du)
    operators = extract_type(expand_derivatives(tangent), ExternalOperator)
    assert len(operators) == 2
    cache = operator_cache(s.space)
    before = cache.statistics()["feature_interpolations"]
    assert_matches(tangent, derivative(F_ref, s.u, s.du))
    assert cache.statistics()["feature_interpolations"] == before + 1
    hits, misses = cache.hits, cache.misses
    assembled(tangent)
    # nothing changed: both operators come from the cache
    assert cache.statistics()["feature_interpolations"] == before + 1
    assert cache.misses == misses and cache.hits >= hits + 2


def test_mixed_partials_are_one_operator(s):
    """d2f/dz0dz1 and d2f/dz1dz0 are the same kernels, so a second-derivative form has three operators."""
    F, F_ref = forms(s)
    second = derivative(derivative(F, s.u, s.du), s.u, s.du2)
    operators = extract_type(expand_derivatives(second), ExternalOperator)
    assert sorted(op.kernels.name for op in operators) == ["model_dz0_dz0", "model_dz0_dz1", "model_dz1_dz1"]
    assert_matches(second, derivative(derivative(F_ref, s.u, s.du), s.u, s.du2))


def test_equal_operators_hash_equal(s):
    """Operators of the same kernels and operands share operator_data, so they are equal and hash equal."""
    features = (s.u + s.c, s.u * s.w)
    first = operator_factory(s.kernels, s.space)(*features, s.theta)
    second = operator_factory(s.kernels, s.space)(*features, s.theta)
    assert first is not second
    assert first.operator_data is second.operator_data
    assert first == second and hash(first) == hash(second)


def test_weight_gradient_after_weight_changes(s):
    """parameter_gradient (cached values, persistent cotangents) follows the weights."""
    features = (s.u + s.c, s.u * s.w)
    N = operator_factory(s.kernels, s.space)(*features, s.theta)
    J = N * s.w * s.dxq
    for scale in (1.0, 0.5, 2.0):
        set_weights(s.theta, scale * THETA)
        got = parameter_gradient(J, s.theta)
        # the model is linear in theta: dJ/dtheta_k is J at the unit vector e_k
        expected = []
        for k in range(len(THETA)):
            set_weights(s.theta, np.eye(len(THETA))[k])
            expected.append(assemble(model_ufl(features, s.theta) * s.w * s.dxq))
        set_weights(s.theta, scale * THETA)
        assert np.allclose(got, expected, rtol=RTOL, atol=RTOL)


def test_cache_can_be_disabled(s, monkeypatch):
    """With DIMSWE_JAX_OPERATOR_CACHE=0, every evaluation recomputes."""
    monkeypatch.setenv(CACHE_ENV, "0")
    F, F_ref = forms(s)
    (N,) = extract_type(F, ExternalOperator)
    cache = operator_cache(s.space)
    hits, misses = cache.hits, cache.misses
    N.evaluate()
    N.evaluate()
    assert (cache.hits, cache.misses) == (hits, misses + 2)
    write(s, "weights")
    assert_matches(F, F_ref)


def test_measure_matches_point_space(s):
    """The fixture's measure is the point space's (a guard for the tests above)."""
    assert s.dxq == dx(degree=QUAD_DEGREE, scheme="default")


def test_check_mode_detects_a_stale_hit(s, monkeypatch):
    """DIMSWE_JAX_OPERATOR_CACHE=check passes on correct hits and raises on a stale one.

    A stale hit is forced by freezing the data versions, so a write goes unnoticed.
    """
    import dimswe.ml.operator_cache as operator_cache_module

    monkeypatch.setenv(CACHE_ENV, "check")
    F, F_ref = forms(s)
    (N,) = extract_type(F, ExternalOperator)
    N.evaluate()
    N.evaluate()  # a correct hit: checked, no error
    monkeypatch.setattr(operator_cache_module, "data_versions", lambda terminals: (0,))
    N.evaluate()  # stores the values under the frozen version
    write(s, "interpolate")
    with pytest.raises(operator_cache_module.StaleCacheError, match="stale cache hit"):
        N.evaluate()


def test_fused_evaluation_matches_single_operators(s):
    """FusedEvaluation gives every operator's own values, from one JAX call, and uses the cache."""
    from dimswe.ml.pointwise_operator import FusedEvaluation

    F, _ = forms(s)
    second = derivative(derivative(F, s.u, s.du), s.u, s.du2)
    operators = sorted(extract_type(expand_derivatives(second), ExternalOperator), key=lambda op: op.count())
    assert len(operators) == 3
    fused = FusedEvaluation(operators)
    values = fused.values()
    for operator, got in zip(operators, values):
        assert np.allclose(got, operator._compute_values(), rtol=1e-12, atol=1e-12)
    cache = operator_cache(s.space)
    hits = cache.hits
    again = fused.values()
    assert all(a is b for a, b in zip(again, values)) and cache.hits == hits + 3
    write(s, "weights")
    changed = fused.values()
    assert all(a is not b for a, b in zip(changed, values))
    for operator, got in zip(operators, changed):
        assert np.allclose(got, operator._compute_values(), rtol=1e-12, atol=1e-12)


def test_fused_evaluations_of_equal_structure_share_one_jitted_function(s):
    """The same form at different operands (as at every RK stage) compiles one JAX function."""
    from firedrake import replace

    from dimswe.ml.pointwise_operator import FusedEvaluation, ParameterGradient

    F, _ = forms(s)
    stage_residual = replace(F, {s.u: s.u + 0.1 * s.du})
    second, stage = (expand_derivatives(derivative(derivative(form, s.u, s.du), s.u, s.du2))
                     for form in (F, stage_residual))
    fused = []
    for form in (second, stage):
        operators = sorted(extract_type(form, ExternalOperator), key=lambda op: op.count())
        fused.append(FusedEvaluation(operators))
    assert fused[0]._jax_function() is fused[1]._jax_function()
    for evaluation in fused:
        for operator, got in zip(evaluation.operators, evaluation.values()):
            assert np.allclose(got, operator._compute_values(), rtol=1e-12, atol=1e-12)
    assert not np.allclose(fused[0].values()[0], fused[1].values()[0])
    # the weight pullbacks of the two functionals are shared in the same way
    v = Function(s.V).interpolate(s.x + s.y)
    gradients = [ParameterGradient(replace(form, {form.arguments()[0]: v}), [s.theta]) for form in (second, stage)]
    assert gradients[0]._pullback_function() is gradients[1]._pullback_function()


def test_compiled_functions_live_on_the_model_not_in_module_registries(s):
    """A network's kernels are kept on the network, the fused functions on the kernels.

    They used to sit in module-level registries for the whole process, so a pytest-xdist worker
    that built hundreds of learned models kept every compiled XLA program and was killed for lack
    of memory. Kept on the model's own objects, they are freed with the model.
    """
    import dimswe.ml.pointwise_operator as pointwise_operator
    from dimswe.ml.networks import MLP
    from dimswe.ml.pointwise_operator import FusedEvaluation, network_operator

    assert not hasattr(pointwise_operator, '_NETWORK_KERNELS')
    assert not hasattr(pointwise_operator, '_SHARED_JITS')
    network = MLP(n_inputs=2, hidden=(4,))
    weights = Function(VectorFunctionSpace(s.mesh, "R", 0, dim=network.n_params))
    set_weights(weights, network.init_params(0))
    build = network_operator(network, s.space)
    operator = build(s.u, s.u * s.w, weights)
    kernels = operator.kernels
    # one kernels object per network, kept on the network (a frozen dataclass)
    assert getattr(network, '_dimswe_kernels') is kernels
    assert build(s.u + 1.0, s.w, weights).kernels is kernels
    # an equal but separate network gets its own kernels
    assert network_operator(MLP(n_inputs=2, hidden=(4,)), s.space)(s.u, s.w, weights).kernels is not kernels
    fused = FusedEvaluation([operator])
    assert np.all(np.isfinite(fused.values()[0]))
    assert fused._jax_function() in getattr(kernels, '_dimswe_shared_jits').values()


def test_get_weights_is_cached_until_written(s, monkeypatch):
    """get_weights gathers the weights once per write (the gather is a collective)."""
    import dimswe.ml.weights as weights_module

    calls = []
    gather = weights_module._gather_weights
    monkeypatch.setattr(weights_module, "_gather_weights", lambda func: calls.append(1) or gather(func))
    first = weights_module.get_weights(s.theta)
    assert np.allclose(weights_module.get_weights(s.theta), first) and len(calls) <= 1
    set_weights(s.theta, 2.0 * THETA)
    assert np.allclose(weights_module.get_weights(s.theta), 2.0 * THETA)
    returned = weights_module.get_weights(s.theta)
    returned[:] = 0.0  # a copy: the cached values are not changed
    assert np.allclose(weights_module.get_weights(s.theta), 2.0 * THETA)
