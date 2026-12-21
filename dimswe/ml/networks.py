"""Pure-JAX pointwise networks with a flat parameter vector (plans/jax-nn-plan.md section 2).

A network here is a smooth function ``f(z, theta)`` of one point: ``z`` is the vector of input
features at that point and ``theta`` is a flat float64 parameter vector. The flat vector maps one
to one onto a DIMSWE weights Function (a vector Real-space Function, see ``dimswe.ml.weights``),
which is an operand of the network's ``PointwiseJaxOperator``. The parameter pytree is only used
inside the network (``jax.flatten_util.ravel_pytree``).

Networks are frozen dataclasses: their fields are their configuration, which is saved next to the
weights so that a weights file cannot be loaded into a different architecture.

Only smooth activations are offered. DIMSWE differentiates networks up to third order (a
learned Hamiltonian's dH/dx is already a network derivative, and HVPs differentiate the adjoint
of that twice more), and ReLU has zero second derivative almost everywhere.

This module needs only JAX (no Firedrake), so it can be used for offline pretraining anywhere.
"""

import dataclasses
import functools
import json

import numpy as np

from .jax_setup import import_jax

jax = import_jax()
import jax.numpy as jnp  # noqa: E402
from jax.flatten_util import ravel_pytree  # noqa: E402

# Smooth activations, by configuration name.
ACTIVATIONS = {
    'tanh': jnp.tanh,
    'softplus': jax.nn.softplus,
    'swish': jax.nn.silu,
    'sigmoid': jax.nn.sigmoid,
}


def get_activation(name):
    """Return the activation function called name, rejecting non-smooth ones with an explanation."""
    if name not in ACTIVATIONS:
        raise ValueError("activation " + repr(name) + " is not available; use one of " + str(sorted(ACTIVATIONS))
                         + " (only smooth activations: networks are differentiated up to third order)")
    return ACTIVATIONS[name]


def _as_tuple(values, length, default, name):
    """Return values as a float tuple of the given length (default if values is None)."""
    if values is None:
        return (float(default),) * length
    values = tuple(float(v) for v in np.ravel(values))
    if len(values) != length:
        raise ValueError(name + " has " + str(len(values)) + " entries, expected " + str(length))
    return values


@dataclasses.dataclass(frozen=True)
class PointwiseNetwork:
    """Base class: a network of one point with fixed input normalization and output scaling.

    Subclasses define ``_init_pytree(key)`` and ``_apply_pytree(params, x)`` on normalized inputs
    ``x = (z - input_shift) / input_scale``; the result is multiplied by ``output_scale``.

    Attributes:
        n_inputs: number of scalar input features.
        input_shift, input_scale: per-input affine normalization (fixed, not trained); default 0
            and 1. Reference scales such as H0, g or q0 go here.
        output_scale: fixed factor applied to the output.
    """

    n_inputs: int
    input_shift: tuple = None
    input_scale: tuple = None
    output_scale: float = 1.0

    def __post_init__(self):
        """Normalize the normalization fields to float tuples and check them."""
        if self.n_inputs < 0:
            raise ValueError("n_inputs must be nonnegative")
        object.__setattr__(self, 'input_shift', _as_tuple(self.input_shift, self.n_inputs, 0.0, 'input_shift'))
        object.__setattr__(self, 'input_scale', _as_tuple(self.input_scale, self.n_inputs, 1.0, 'input_scale'))
        if any(s == 0.0 for s in self.input_scale):
            raise ValueError("input_scale entries must be nonzero")
        object.__setattr__(self, 'output_scale', float(self.output_scale))

    # --- to be defined by subclasses ------------------------------------------------------

    @property
    def out_shape(self):
        """Value shape of the network output at one point (() for a scalar)."""
        raise NotImplementedError

    def _init_pytree(self, key):
        """Return freshly initialized parameters as a pytree."""
        raise NotImplementedError

    def _apply_pytree(self, params, x):
        """Evaluate the network on normalized inputs x (shape (n_inputs,)) with pytree params."""
        raise NotImplementedError

    # --- common interface -----------------------------------------------------------------

    @functools.cached_property
    def _unravel(self):
        """The function mapping a flat parameter vector to the parameter pytree."""
        _, unravel = ravel_pytree(self._init_pytree(jax.random.PRNGKey(0)))
        return unravel

    @property
    def unravel(self):
        """The function mapping a flat parameter vector to the parameter pytree (layer arrays).

        The inverse is jax.flatten_util.ravel_pytree. Optimizers that precondition per weight
        matrix (optax shampoo and soap, TODO-optimization-backends.md section 7.6) use it to see
        the network's layers instead of one flat vector.
        """
        return self._unravel

    @functools.cached_property
    def n_params(self):
        """Number of entries of the flat parameter vector."""
        flat, _ = ravel_pytree(self._init_pytree(jax.random.PRNGKey(0)))
        return int(flat.size)

    def init_params(self, seed):
        """Return freshly initialized parameters as a flat float64 numpy array.

        Args:
            seed: integer seed of the jax.random key (explicit, for reproducibility).
        """
        flat, _ = ravel_pytree(self._init_pytree(jax.random.PRNGKey(int(seed))))
        return np.asarray(flat, dtype=np.float64)

    def __call__(self, z, theta):
        """Evaluate the network at one point.

        Args:
            z: input features, shape (n_inputs,).
            theta: flat parameter vector, shape (n_params,).

        Returns:
            jax array of shape out_shape.
        """
        x = (z - jnp.asarray(self.input_shift)) / jnp.asarray(self.input_scale)
        y = self._apply_pytree(self._unravel(theta), x)
        return self.output_scale * jnp.reshape(y, self.out_shape)

    def config(self):
        """Return the configuration (type and fields) as a JSON-compatible dict."""
        fields = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        return json.loads(json.dumps({'type': type(self).__name__, **fields}))


def _dense_init(key, fan_in, fan_out, zero=False):
    """Return (W, b) of a dense layer: LeCun-normal weights (variance 1/fan_in), zero bias."""
    if zero:
        return jnp.zeros((fan_out, fan_in)), jnp.zeros(fan_out)
    scale = 1.0 / np.sqrt(max(fan_in, 1))
    return scale * jax.random.normal(key, (fan_out, fan_in)), jnp.zeros(fan_out)


@dataclasses.dataclass(frozen=True)
class MLP(PointwiseNetwork):
    """Fully connected network: dense layers with a smooth activation, linear last layer.

    Attributes:
        hidden: widths of the hidden layers.
        n_outputs: number of outputs.
        scalar_output: with n_outputs == 1, return a scalar (out_shape ()) instead of shape (1,).
        activation: name of a smooth activation (see ACTIVATIONS).
        zero_last_layer: initialize the last layer to zero, so that the network starts as the
            zero function. Used by the residual modes, which then start exactly at the analytic
            model; the gradient with respect to the last layer is not zero, so training moves.
    """

    hidden: tuple = (32, 32)
    n_outputs: int = 1
    scalar_output: bool = True
    activation: str = 'tanh'
    zero_last_layer: bool = False

    def __post_init__(self):
        """Check the configuration (and the base-class normalization)."""
        super().__post_init__()
        object.__setattr__(self, 'hidden', tuple(int(h) for h in self.hidden))
        if self.n_outputs < 1 or any(h < 1 for h in self.hidden):
            raise ValueError("MLP layer widths and n_outputs must be positive")
        get_activation(self.activation)

    @property
    def out_shape(self):
        """() for a scalar network, (n_outputs,) otherwise."""
        return () if (self.n_outputs == 1 and self.scalar_output) else (self.n_outputs,)

    def _init_pytree(self, key):
        """List of (W, b) per layer; the last layer is zero if zero_last_layer."""
        sizes = (self.n_inputs,) + self.hidden + (self.n_outputs,)
        keys = jax.random.split(key, len(sizes) - 1)
        last = len(sizes) - 2
        return [_dense_init(keys[i], sizes[i], sizes[i + 1], zero=(i == last and self.zero_last_layer))
                for i in range(len(sizes) - 1)]

    def _apply_pytree(self, params, x):
        """Hidden layers with the activation, then the linear output layer."""
        activation = get_activation(self.activation)
        h = x
        for W, b in params[:-1]:
            h = activation(W @ h + b)
        W, b = params[-1]
        return W @ h + b

    def with_random_output_layer(self, theta, seed, scale):
        """Return theta with the last layer replaced by seeded normal values of the given scale.

        A residual network (zero_last_layer) is the zero function at initialization; this gives a
        nonzero network of the same configuration, for example the "teacher" of a twin experiment
        (workflows/make_teacher_weights.py), whose weights load into the same network.

        Args:
            theta: flat parameter vector of this network.
            seed: integer seed of the jax.random key.
            scale: standard deviation of the last-layer weights and biases.

        Returns:
            flat float64 numpy array.
        """
        params = self._unravel(jnp.asarray(theta))
        W, b = params[-1]
        key_W, key_b = jax.random.split(jax.random.PRNGKey(int(seed)))
        params = list(params[:-1]) + [(float(scale) * jax.random.normal(key_W, W.shape),
                                       float(scale) * jax.random.normal(key_b, b.shape))]
        flat, _ = ravel_pytree(params)
        return np.asarray(flat, dtype=np.float64)


def _positive(raw):
    """Map unconstrained weights to positive ones (softplus), for the convexity constraint."""
    return jax.nn.softplus(raw)


def _inverse_positive(value):
    """Inverse of _positive for value > 0."""
    return np.log(np.expm1(value))


@dataclasses.dataclass(frozen=True)
class ICNN(PointwiseNetwork):
    """Partially input-convex network: convex in the first n_convex inputs, scalar output.

    The inputs are z = (x, y) with x the n_convex convex inputs and y the remaining conditioning
    inputs (for example the topography b of a learned potential energy). Layers::

        h_1     = softplus(A_0 x + C_0 y + c_0)
        h_{k+1} = softplus(P(U_k) h_k + A_k x + C_k y + c_k)
        out     = P(u) . h_L + a . x + c . y + c_L

    with P(.) = softplus(.) elementwise, so the weights on h are positive. softplus is convex and
    increasing, a positive combination of convex functions plus an affine function of x is convex,
    and y only enters additively, so out is convex in x for every y. The normalization is affine
    with nonzero scales, which preserves convexity; a negative output_scale would flip it to
    concave and is rejected.

    A zero-output initialization is not offered: positive weights cannot start at zero with a
    nonzero gradient. Use an MLP with zero_last_layer for residual corrections.

    Attributes:
        n_convex: number of convex inputs (the first ones).
        hidden: widths of the hidden layers (at least one).
    """

    n_convex: int = 1
    hidden: tuple = (32, 32)

    def __post_init__(self):
        """Check the configuration (and the base-class normalization)."""
        super().__post_init__()
        object.__setattr__(self, 'hidden', tuple(int(h) for h in self.hidden))
        if not 1 <= self.n_convex <= self.n_inputs:
            raise ValueError("ICNN needs 1 <= n_convex <= n_inputs")
        if not self.hidden or any(h < 1 for h in self.hidden):
            raise ValueError("ICNN needs at least one hidden layer of positive width")
        if self.output_scale < 0:
            raise ValueError("ICNN output_scale must be nonnegative (a negative scale makes it concave)")

    @property
    def out_shape(self):
        """ICNN outputs are scalars."""
        return ()

    @property
    def n_conditioning(self):
        """Number of non-convex conditioning inputs."""
        return self.n_inputs - self.n_convex

    def _init_pytree(self, key):
        """Dict of layer parameters; positive weights start near 1/fan_in."""
        nx, ny = self.n_convex, self.n_conditioning
        keys = iter(jax.random.split(key, 4 * len(self.hidden) + 4))
        layers = []
        previous = 0
        for width in self.hidden:
            layer = {
                'A': _dense_init(next(keys), nx, width)[0],
                'C': _dense_init(next(keys), ny, width)[0],
                'c': jnp.zeros(width),
            }
            if previous:
                raw = _inverse_positive(1.0 / previous)
                layer['U'] = raw + 0.1 * jax.random.normal(next(keys), (width, previous))
            layers.append(layer)
            previous = width
        output = {
            'u': _inverse_positive(1.0 / previous) + 0.1 * jax.random.normal(next(keys), (previous,)),
            'a': _dense_init(next(keys), nx, 1)[0][0],
            'cy': _dense_init(next(keys), ny, 1)[0][0],
            'c': jnp.zeros(()),
        }
        return {'layers': layers, 'output': output}

    def _apply_pytree(self, params, z):
        """Evaluate the network on normalized inputs z = (x, y)."""
        x, y = z[:self.n_convex], z[self.n_convex:]
        h = None
        for layer in params['layers']:
            pre = layer['A'] @ x + layer['C'] @ y + layer['c']
            if h is not None:
                pre = pre + _positive(layer['U']) @ h
            h = jax.nn.softplus(pre)
        out = params['output']
        return _positive(out['u']) @ h + out['a'] @ x + out['cy'] @ y + out['c']


NETWORK_TYPES = {'MLP': MLP, 'ICNN': ICNN}


def network_from_config(config):
    """Build a network from a configuration dict (as returned by PointwiseNetwork.config).

    Args:
        config: dict with 'type' ('MLP' or 'ICNN') and the dataclass fields.
    """
    config = dict(config)
    kind = config.pop('type')
    if kind not in NETWORK_TYPES:
        raise ValueError("unknown network type " + repr(kind) + "; use one of " + str(sorted(NETWORK_TYPES)))
    return NETWORK_TYPES[kind](**config)


def save_params(path, network, theta):
    """Save a flat parameter vector with the network configuration to an .npz file.

    Args:
        path: file path (numpy appends .npz if missing).
        network: the PointwiseNetwork the parameters belong to.
        theta: flat parameter vector of length network.n_params.
    """
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    if theta.size != network.n_params:
        raise ValueError("theta has " + str(theta.size) + " entries, the network has " + str(network.n_params))
    np.savez(path, theta=theta, network=json.dumps(network.config()))


def load_params(path, network):
    """Load a flat parameter vector saved by save_params, checking it belongs to network.

    Args:
        path: .npz file written by save_params.
        network: the PointwiseNetwork the parameters must belong to.

    Returns:
        flat float64 numpy array of length network.n_params.

    Raises:
        ValueError: if the saved configuration differs from network's.
    """
    with np.load(path, allow_pickle=False) as data:
        saved = json.loads(str(data['network']))
        theta = np.asarray(data['theta'], dtype=np.float64)
    if saved != network.config():
        raise ValueError("weights in " + str(path) + " belong to a different network: saved " + json.dumps(saved)
                         + ", expected " + json.dumps(network.config()))
    return theta
