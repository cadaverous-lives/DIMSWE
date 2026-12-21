"""Learned moist-physics rates (plans/jax-nn-plan.md section 5).

``PhysicsRate`` is one output of the network of ``NeuralThreeWayPhysics``
(dimswe.neural_physics): the condensation, evaporation or autoconversion rate (or its correction)
at one point, as a pointwise JAX function r_k(z, theta) of

    z = (qv, qc, qr, s, h, q_sat, b)

with qv, qc, qr the mixing ratios, s = S/h, h the depth, q_sat the analytic saturation mixing
ratio (computed in UFL and passed in, so the network learns a correction, not the
thermodynamics) and b the topography. The features are nondimensionalized with the fixed scales
q0, H0 and g: ``(qv/q0, qc/q0, qr/q0, s/g - 1, h/H0 - 1, q_sat/q0, b/H0)``.

The three rates share one network (one weights vector) with three outputs; each rate is its own
scalar pointwise function (and so its own operator), which keeps every operator scalar:

- mode 'residual': r_k is the raw output N_k; the physics multiplies the analytic rate by
  exp(N_k), so the rate stays nonnegative and starts at the analytic one with a zero last layer;
- mode 'rates': r_k = rate_scale * softplus(N_k), a nonnegative rate.
"""

import dataclasses

from .jax_setup import import_jax

jax = import_jax()
import jax.numpy as jnp  # noqa: E402

from .networks import MLP  # noqa: E402

RATE_NAMES = ('condensation', 'evaporation', 'autoconversion')
N_FEATURES = 7  # qv, qc, qr, s, h, q_sat, b
MODES = ('residual', 'rates')


@dataclasses.dataclass(frozen=True)
class PhysicsRate:
    """One rate of the physics network at one point, r_k(z, theta).

    Attributes:
        network: the MLP with N_FEATURES inputs and 3 outputs (shared by the three rates).
        component: index of the rate (see RATE_NAMES).
        mode: 'residual' (raw output, used as exp(N) by the physics) or 'rates' (nonnegative rate).
        rate_scale: scale of the 'rates' output (unused for 'residual').
        q0, H0, g: the fixed feature scales.
    """

    network: object
    component: int
    mode: str
    rate_scale: float
    q0: float
    H0: float
    g: float

    def __post_init__(self):
        """Check the mode, the component and the network signature."""
        if self.mode not in MODES:
            raise ValueError("mode must be one of " + str(MODES) + ", got " + repr(self.mode))
        if not 0 <= self.component < len(RATE_NAMES):
            raise ValueError("component must be 0, 1 or 2")
        if self.network.n_inputs != N_FEATURES or tuple(self.network.out_shape) != (len(RATE_NAMES),):
            raise ValueError("the physics network takes " + str(N_FEATURES) + " features and has 3 outputs")

    def features(self, z):
        """The nondimensional network inputs at one point."""
        qv, qc, qr, s, h, q_sat, b = (z[i] for i in range(N_FEATURES))
        return jnp.stack([qv / self.q0, qc / self.q0, qr / self.q0, s / self.g - 1.0, h / self.H0 - 1.0,
                          q_sat / self.q0, b / self.H0])

    def __call__(self, z, theta):
        """The rate (or the residual exponent) of this component at one point."""
        output = self.network(self.features(z), theta)[self.component]
        if self.mode == 'rates':
            return self.rate_scale * jax.nn.softplus(output)
        return output


def physics_network(mode, hidden=(32, 32), activation='tanh'):
    """The MLP of the physics rates: N_FEATURES inputs, 3 outputs, a zero last layer for 'residual'."""
    if mode not in MODES:
        raise ValueError("mode must be one of " + str(MODES) + ", got " + repr(mode))
    return MLP(n_inputs=N_FEATURES, hidden=tuple(hidden), n_outputs=len(RATE_NAMES), scalar_output=False,
               activation=activation, zero_last_layer=(mode == 'residual'))
