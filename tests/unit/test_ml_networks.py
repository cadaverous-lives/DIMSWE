"""Tests for dimswe/ml/networks.py: pure-JAX pointwise networks with flat parameters.

These need only JAX, not Firedrake main; the dimswe package itself imports Firedrake, so they
are skipped without it.
"""

import json

import numpy as np
import pytest

pytest.importorskip("firedrake")
pytest.importorskip("jax")

from dimswe.ml.networks import (  # noqa: E402
    ICNN, MLP, get_activation, load_params, network_from_config, save_params,
)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

pytestmark = pytest.mark.jax


def test_float64_enabled():
    """Importing the networks enables float64 (Firedrake's precision)."""
    assert jnp.zeros(1).dtype == jnp.float64


@pytest.mark.parametrize("network", [
    MLP(n_inputs=2, hidden=(5, 4)),
    MLP(n_inputs=3, hidden=(6,), n_outputs=2),
    MLP(n_inputs=2, hidden=(4,), n_outputs=1, scalar_output=False),
    ICNN(n_inputs=3, n_convex=2, hidden=(5, 4)),
    ICNN(n_inputs=2, n_convex=2, hidden=(3,)),
], ids=['mlp-scalar', 'mlp-vector', 'mlp-shape1', 'icnn-conditioned', 'icnn-convex-only'])
def test_shapes_and_flat_parameters(network):
    """n_params matches init_params, outputs have out_shape, and seeds are repeatable."""
    theta = network.init_params(seed=3)
    assert theta.dtype == np.float64 and theta.shape == (network.n_params,)
    assert np.array_equal(theta, network.init_params(seed=3))
    assert not np.array_equal(theta, network.init_params(seed=4))
    z = jnp.linspace(0.1, 0.9, network.n_inputs)
    assert network(z, theta).shape == network.out_shape
    # pointwise: vmap over points gives the same as a loop
    zs = jnp.stack([z, 2 * z, -z])
    batched = jax.vmap(network, in_axes=(0, None))(zs, theta)
    for i in range(3):
        assert np.allclose(batched[i], network(zs[i], theta))


def test_zero_last_layer_starts_at_zero_with_nonzero_gradient():
    """A residual MLP starts as the zero function but can still be trained."""
    network = MLP(n_inputs=2, hidden=(4, 4), zero_last_layer=True)
    theta = network.init_params(seed=0)
    z = jnp.array([0.3, -0.2])
    assert float(network(z, theta)) == 0.0
    gradient = jax.grad(lambda th: network(z, th))(jnp.asarray(theta))
    assert np.linalg.norm(gradient) > 0


def test_normalization():
    """Inputs are shifted and scaled, outputs scaled, as configured."""
    plain = MLP(n_inputs=2, hidden=(3,))
    normalized = MLP(n_inputs=2, hidden=(3,), input_shift=(1.0, -2.0), input_scale=(10.0, 0.5),
                     output_scale=3.0)
    theta = plain.init_params(seed=1)
    z = jnp.array([4.0, 1.0])
    expected = 3.0 * plain(jnp.array([(4.0 - 1.0) / 10.0, (1.0 + 2.0) / 0.5]), theta)
    assert np.allclose(normalized(z, theta), expected)


def test_icnn_is_convex_in_convex_inputs():
    """The Hessian in the convex inputs is positive semidefinite at random points and conditionings."""
    network = ICNN(n_inputs=3, n_convex=2, hidden=(8, 8), input_scale=(2.0, 0.5, 3.0))
    theta = network.init_params(seed=7)
    rng = np.random.default_rng(0)

    def f(x, y):
        """The network as a function of convex inputs x and conditioning y."""
        return network(jnp.concatenate([x, y]), theta)

    for _ in range(20):
        x, y = jnp.asarray(rng.normal(size=2) * 3), jnp.asarray(rng.normal(size=1) * 3)
        hessian = np.asarray(jax.hessian(f, argnums=0)(x, y))
        assert np.min(np.linalg.eigvalsh(0.5 * (hessian + hessian.T))) >= -1e-12


def test_networks_are_smooth_to_third_order():
    """Third derivatives exist and are finite (DIMSWE's HVPs of a learned Hamiltonian need them)."""
    for network in (MLP(n_inputs=2, hidden=(4,), activation='swish'), ICNN(n_inputs=2, n_convex=1, hidden=(4,))):
        theta = network.init_params(seed=0)
        third = jax.jacfwd(jax.jacfwd(jax.grad(lambda z: network(z, theta))))(jnp.array([0.2, 0.7]))
        assert np.all(np.isfinite(third)) and np.linalg.norm(third) > 0


def test_invalid_configurations():
    """Non-smooth activations and inconsistent settings are rejected with explanations."""
    with pytest.raises(ValueError, match="smooth"):
        get_activation('relu')
    with pytest.raises(ValueError, match="smooth"):
        MLP(n_inputs=2, activation='relu')
    with pytest.raises(ValueError, match="input_scale"):
        MLP(n_inputs=2, input_scale=(1.0,))
    with pytest.raises(ValueError, match="nonzero"):
        MLP(n_inputs=1, input_scale=(0.0,))
    with pytest.raises(ValueError, match="n_convex"):
        ICNN(n_inputs=2, n_convex=3)
    with pytest.raises(ValueError, match="concave"):
        ICNN(n_inputs=2, n_convex=1, output_scale=-1.0)


def test_config_round_trip():
    """network_from_config(network.config()) rebuilds an equal network."""
    for network in (MLP(n_inputs=2, hidden=(3, 2), input_scale=(2.0, 3.0), zero_last_layer=True),
                    ICNN(n_inputs=3, n_convex=2, hidden=(4,))):
        config = network.config()
        json.dumps(config)
        assert network_from_config(config) == network


def test_save_and_load(tmp_path):
    """Weights round-trip through .npz, and loading into another architecture fails."""
    network = MLP(n_inputs=2, hidden=(3,))
    theta = network.init_params(seed=2)
    path = tmp_path / "weights.npz"
    save_params(path, network, theta)
    assert np.array_equal(load_params(path, network), theta)
    with pytest.raises(ValueError, match="different network"):
        load_params(path, MLP(n_inputs=2, hidden=(4,)))
    with pytest.raises(ValueError, match="entries"):
        save_params(path, network, theta[:-1])
