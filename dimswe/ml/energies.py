"""Learned energy densities of the thermal shallow-water layer (plans/jax-nn-plan.md section 4).

``LearnedEnergyDensity`` is the pointwise JAX function e_theta(h, S[, b]) evaluated by the learned
Hamiltonian (dimswe.neural_hamiltonians) at the quadrature points. It depends on the layer
depth h and the buoyancy-height S only (and on the topography b when the whole potential energy
is learned); it never sees the velocity or the momentum, so the kinetic energy and its
functional derivative stay analytic.

The density is ``energy_scale * network(features(h, S[, b]), theta)`` with fixed, untrained
features:

- MLP (residual or full): ``(h / H0, S / (g h)[, b / H0])``, the nondimensional depth, the
  buoyancy S/h in units of g and the nondimensional topography;
- ICNN: ``(h / H0, S / (g H0)[, b / H0])``. These are affine in (h, S), so a network that is
  convex in its first two inputs gives a density convex in (h, S), whose Hessian is then positive
  semidefinite (a hyperbolic linearization). b is a non-convex conditioning input.

The network's own (affine) normalization centres the first two features at 1 with the
configured spread. energy_scale is g H0^2, the scale of the analytic internal energy hS/2.

Functional derivatives are the feature derivatives of the same pointwise function
(``PointwiseKernels.feature_derivative``), so the learned B_h, B_S and the second derivatives used
by the adjoint are all exact derivatives of the learned energy.
"""

import dataclasses

from .jax_setup import import_jax

jax = import_jax()
import jax.numpy as jnp  # noqa: E402

from .networks import ICNN, MLP  # noqa: E402


@dataclasses.dataclass(frozen=True)
class LearnedEnergyDensity:
    """The pointwise learned energy density e(z, theta) with z = (h, S[, b]).

    Attributes:
        network: a dimswe.ml.networks.PointwiseNetwork with n_inputs = len(z) and a scalar
            output.
        reference_depth: H0, the depth scale.
        reference_buoyancy: g, the buoyancy scale (S/h for the MLP features, S/H0 for the ICNN).
        affine_features: use the ICNN features (affine in h and S) instead of the MLP features.
    """

    network: object
    reference_depth: float
    reference_buoyancy: float
    affine_features: bool = False

    def __post_init__(self):
        """Check the scales and the network signature."""
        if self.reference_depth <= 0 or self.reference_buoyancy <= 0:
            raise ValueError("reference_depth and reference_buoyancy must be positive")
        if self.network.n_inputs not in (2, 3):
            raise ValueError("the energy network takes (h, S) or (h, S, b), got " + str(self.network.n_inputs) + " inputs")
        if tuple(self.network.out_shape) != ():
            raise ValueError("the energy network must have a scalar output")

    @property
    def n_features(self):
        """Number of feature operands: 2 for (h, S), 3 for (h, S, b)."""
        return self.network.n_inputs

    @property
    def energy_scale(self):
        """g H0^2, the scale of the analytic internal energy hS/2."""
        return self.reference_buoyancy * self.reference_depth ** 2

    def features(self, z):
        """Return the nondimensional network inputs at one point (before the network's own normalization)."""
        h, S = z[0], z[1]
        H0, g = self.reference_depth, self.reference_buoyancy
        buoyancy = S / (g * H0) if self.affine_features else S / (g * h)
        features = [h / H0, buoyancy]
        if self.n_features == 3:
            features.append(z[2] / H0)
        return jnp.stack(features)

    def __call__(self, z, theta):
        """Return the learned energy density at one point.

        Args:
            z: (h, S) or (h, S, b), shape (n_features,).
            theta: flat network parameters.
        """
        return self.energy_scale * self.network(self.features(z), theta)


def energy_network(architecture, with_topography, hidden=(32, 32), activation='tanh', feature_scale=0.1):
    """Build the network of a learned energy density.

    Args:
        architecture: 'residual' (MLP with a zero last layer, so the correction starts at zero),
            'mlp' (MLP, random initialization) or 'icnn' (convex in the first two features).
        with_topography: add b / H0 as a third input (energy_part 'potential').
        hidden: hidden-layer widths.
        activation: MLP activation (the ICNN always uses softplus).
        feature_scale: spread of the first two features around 1 (the normalization divides
            feature - 1 by it); the topography feature is divided by it as well.

    Returns:
        (network, affine_features) for LearnedEnergyDensity.
    """
    n_inputs = 3 if with_topography else 2
    shift = (1.0, 1.0, 0.0)[:n_inputs]
    scale = (float(feature_scale),) * n_inputs
    if architecture == 'icnn':
        return ICNN(n_inputs=n_inputs, n_convex=2, hidden=tuple(hidden), input_shift=shift, input_scale=scale), True
    if architecture in ('residual', 'mlp'):
        network = MLP(n_inputs=n_inputs, hidden=tuple(hidden), n_outputs=1, scalar_output=True,
                      activation=activation, zero_last_layer=(architecture == 'residual'),
                      input_shift=shift, input_scale=scale)
        return network, False
    raise ValueError("unknown architecture " + repr(architecture))
