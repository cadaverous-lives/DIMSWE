"""Tests for dimswe/ml/kernels.py: derived pointwise kernels (pure JAX).

The derived kernels are what PointwiseJaxOperator returns for UFL derivatives, so they are
checked against JAX's own derivatives of the original function, including for batches with
shared (weights) and per-point (expression) vector operands. Only JAX is needed, but the dimswe
package imports Firedrake, so these are skipped without it.
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")
pytest.importorskip("jax")

from dimswe.ml.kernels import PointwiseKernels  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

pytestmark = pytest.mark.jax


def model(z, theta, scale):
    """A smooth vector-valued test function of 2 features and two vector operands."""
    s = theta[0] * z[0]**2 * z[1] + theta[1] * jnp.sin(z[1]) * scale[0]
    return jnp.stack([s, theta[2] * z[0] * jnp.exp(-z[1]) + scale[1] * z[1]])


@pytest.fixture
def kernels():
    """Kernels of the test model."""
    return PointwiseKernels(model, n_features=2, out_shape=(2,), name='model')


@pytest.fixture
def point():
    """One point: features z and the two vector operands."""
    return jnp.array([0.4, -0.7]), jnp.array([0.7, -1.3, 0.4]), jnp.array([1.5, 0.2])


def test_feature_derivative(kernels, point):
    """df/dz_i equals column i of JAX's Jacobian in z."""
    z, theta, scale = point
    jacobian = jax.jacfwd(model, argnums=0)(z, theta, scale)
    for i in range(2):
        derived = kernels.feature_derivative(i)
        assert derived.out_shape == (2,) and derived.n_features == 2
        assert np.allclose(derived.pointwise(z, theta, scale), jacobian[:, i])


def test_vector_jvp_and_jacobian(kernels, point):
    """The JVP kernel takes the direction as an extra vector and equals Jacobian @ direction."""
    z, theta, scale = point
    direction = jnp.array([0.3, 0.5, -0.2])
    jacobian = kernels.vector_jacobian(0, 3)
    assert jacobian.out_shape == (2, 3)
    full = jacobian.pointwise(z, theta, scale)
    assert np.allclose(full, jax.jacfwd(model, argnums=1)(z, theta, scale))
    jvp = kernels.vector_jvp(0)
    assert np.allclose(jvp.pointwise(z, theta, scale, direction), full @ direction)


def test_higher_derivatives(kernels, point):
    """Derivatives of derived kernels (second and third order) match nested JAX derivatives."""
    z, theta, scale = point
    second = kernels.feature_derivative(0).feature_derivative(1)
    expected = jax.jacfwd(jax.jacfwd(model, argnums=0), argnums=0)(z, theta, scale)[:, 0, 1]
    assert np.allclose(second.pointwise(z, theta, scale), expected)
    direction = jnp.array([0.3, 0.5, -0.2])
    mixed = kernels.vector_jvp(0).feature_derivative(0).feature_derivative(0)
    expected = jax.jacfwd(jax.jacfwd(lambda zz: jax.jvp(lambda th: model(zz, th, scale), (theta,), (direction,))[1]))(z)
    assert np.allclose(mixed.pointwise(z, theta, scale, direction), expected[:, 0, 0])


def test_derived_kernels_are_cached(kernels):
    """Deriving twice returns the same object, so jitted batches are reused."""
    assert kernels.feature_derivative(1) is kernels.feature_derivative(1)
    assert kernels.vector_jvp(1) is kernels.vector_jvp(1)
    assert kernels.vector_jacobian(0, 3) is kernels.vector_jacobian(0, 3)
    assert kernels.batched((None, 0)) is kernels.batched((None, 0))
    assert kernels.batched((None, 0)) is not kernels.batched((None, None))


def test_mixed_partials_are_canonical(kernels, point):
    """Mixed partials in any order are one kernels object, with the right values (2nd and 3rd order)."""
    z, theta, scale = point
    first = kernels.feature_derivative(0).feature_derivative(1)
    assert first is kernels.feature_derivative(1).feature_derivative(0)
    assert first.name == 'model_dz0_dz1'
    third = kernels.feature_derivative(1).feature_derivative(0).feature_derivative(1)
    assert third is kernels.feature_derivative(0).feature_derivative(1).feature_derivative(1)
    expected = jax.jacfwd(jax.jacfwd(jax.jacfwd(model)))(z, theta, scale)[:, 0, 1, 1]
    assert np.allclose(third.pointwise(z, theta, scale), expected)
    # a JVP kernel starts its own chain of feature derivatives
    jvp = kernels.vector_jvp(0)
    assert jvp.feature_derivative(0).feature_derivative(1) is jvp.feature_derivative(1).feature_derivative(0)
    with pytest.raises(ValueError, match="no feature"):
        kernels.feature_derivative(2)


def test_batched_vjp(kernels, point):
    """The jitted batch VJP equals the gradient of the cotangent-weighted batch, and is cached."""
    z, theta, scale = point
    zs = jnp.stack([z, 2 * z, -z])
    scales = jnp.stack([scale, 2 * scale, 3 * scale])
    cotangent = jnp.arange(6.0).reshape(3, 2)
    got = kernels.batched_vjp(0, (None, 0))(cotangent, zs, theta, scales)
    expected = jax.grad(lambda th: jnp.sum(cotangent * jax.vmap(model, in_axes=(0, None, 0))(zs, th, scales)))(theta)
    assert np.allclose(got, expected)
    assert kernels.batched_vjp(0, (None, 0)) is kernels.batched_vjp(0, (None, 0))
    with pytest.raises(ValueError, match="shared by all points"):
        kernels.batched_vjp(1, (None, 0))


def test_batched_shared_and_per_point_vectors(kernels, point):
    """Batches over points with shared weights (in_axes None) and per-point vectors (in_axes 0)."""
    z, theta, scale = point
    zs = jnp.stack([z, 2 * z, -z])
    scales = jnp.stack([scale, 2 * scale, 3 * scale])
    batched = kernels.batched((None, 0))(zs, theta, scales)
    assert batched.shape == (3, 2)
    for p in range(3):
        assert np.allclose(batched[p], model(zs[p], theta, scales[p]))
