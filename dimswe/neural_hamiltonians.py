"""Thermal shallow-water Hamiltonians with a learned potential or internal energy (plans/jax-nn-plan.md section 4).

``NeuralThermalShallowWater_Hamiltonian_CF`` and ``_LP`` subclass the analytic CF and LP
Hamiltonians, reusing their variable sets, aux variables, spaces and topography. They are selected
with ``model.hamiltonian: tswe-nn`` (or ``mtswe-nn``) in a metriplectic model, configured by a
``neural_hamiltonian`` block.

Only the potential or the internal energy is learned, never the kinetic energy. With the
analytic density ``K + hS/2 + S b`` (``K = h|v|^2/2`` for CF, ``|m|^2/(2h)`` for LP):

- ``energy_part: internal``: the network replaces hS/2; S b stays analytic;
- ``energy_part: potential``: the network replaces hS/2 + S b, with b a fixed input feature.

The learned density e_theta (dimswe.ml.energies) depends on h and S (and b) only, so dH/dv = h v
(CF) and dH/dm = m/h (LP) are exactly analytic; only B_h and B_S get learned parts,
dE/dh and dE/dS, which are feature derivatives of the same pointwise function.

Architectures:

- ``residual`` (default): analytic part + eps * e_theta, with e_theta starting at zero (a zero
  last layer), so the model starts exactly at the analytic one. eps is ``residual_scale``, an
  optimizable coefficient with ``treat_as_coeffs``.
- ``mlp``: e_theta is the whole learned part.
- ``icnn``: like mlp, with e_theta convex in (h, S).

Measures: the learned terms are evaluated at the quadrature points of a point space (the
physics measure dx_P, as for ThreeWayPhysics) and integrated with dx_P, both in the energy and in
the projections of B_h and B_S, while the analytic terms keep spaces.dx. So the projected B is the
exact discrete variational derivative of the discrete energy, and the brackets conserve it.

Projected functional derivatives are required: the H1 model (advdens-cf-h1), which takes
gradients of the raw B expressions, cannot use these Hamiltonians.

Configuration parsing has no JAX dependency; building a Hamiltonian needs Firedrake main
(dimswe.ml.compat), and fails with IncompatibleFiredrakeError elsewhere.
"""

import dataclasses

import numpy as np
from firedrake import FunctionSpace, inner

from .hamiltonians import ThermalShallowWater_Hamiltonian_CF, ThermalShallowWater_Hamiltonian_LP

BLOCK_NAME = 'neural_hamiltonian'
ENERGY_PARTS = ('internal', 'potential')
ARCHITECTURES = ('residual', 'mlp', 'icnn')


@dataclasses.dataclass(frozen=True)
class NeuralHamiltonianConfig:
    """The parsed ``neural_hamiltonian`` block.

    Attributes:
        energy_part: 'internal' (learn hS/2) or 'potential' (learn hS/2 + S b).
        architecture: 'residual', 'mlp' or 'icnn'.
        hidden: hidden-layer widths.
        activation: MLP activation (see dimswe.ml.networks.ACTIVATIONS).
        seed: seed of the weight initialization (when weights_file is None).
        residual_scale: eps of the residual architecture.
        weights_file: .npz written by dimswe.ml.networks.save_params, or None.
        treat_as_coeffs: residual_scale is an optimizable coefficient (residual architecture).
        quadrature_degree: degree of the point space (None: as ThreeWayPhysics).
        reference_depth: H0 of the features and the energy scale.
        reference_buoyancy: g of the features and the energy scale.
        feature_scale: spread of the normalized features.
    """

    energy_part: str = 'internal'
    architecture: str = 'residual'
    hidden: tuple = (32, 32)
    activation: str = 'tanh'
    seed: int = 0
    residual_scale: float = 1.0e-2
    weights_file: str = None
    treat_as_coeffs: bool = True
    quadrature_degree: int = None
    reference_depth: float = None
    reference_buoyancy: float = None
    feature_scale: float = 0.1

    @property
    def is_residual(self):
        """True for the residual architecture (analytic part plus a scaled correction)."""
        return self.architecture == 'residual'

    @property
    def learns_topography(self):
        """True if the network replaces the topographic potential S b (and takes b as input)."""
        return self.energy_part == 'potential'

    @property
    def has_coeff(self):
        """True if residual_scale is an optimizable coefficient."""
        return self.is_residual and self.treat_as_coeffs


_FIELDS = tuple(field.name for field in dataclasses.fields(NeuralHamiltonianConfig))


def parse_neural_hamiltonian_config(parameters, initcond=None):
    """Parse and check the ``neural_hamiltonian`` block of a configuration.

    reference_depth and reference_buoyancy default to the initial condition's H0 and g when it
    has them (as DoubleVortex does); otherwise they must be given.

    Args:
        parameters: the nested configuration dict.
        initcond: the initial-condition object, for the reference scales.

    Returns:
        NeuralHamiltonianConfig.

    Raises:
        ValueError: missing block, unknown keys (the learned energy takes no velocity or momentum
            features, so there is no feature option), or invalid values.
    """
    if BLOCK_NAME not in parameters:
        raise ValueError("model.hamiltonian tswe-nn/mtswe-nn needs a '" + BLOCK_NAME + "' block")
    block = dict(parameters[BLOCK_NAME] or {})
    unknown = sorted(set(block) - set(_FIELDS))
    if unknown:
        raise ValueError("unknown " + BLOCK_NAME + " keys " + str(unknown) + "; allowed: " + str(list(_FIELDS))
                         + ". The learned energy depends on h and S (and b for energy_part potential) only; "
                         "the kinetic energy is never learned.")
    if block.get('energy_part', 'internal') not in ENERGY_PARTS:
        raise ValueError(BLOCK_NAME + ".energy_part must be one of " + str(ENERGY_PARTS) + ", got "
                         + repr(block.get('energy_part')))
    if block.get('architecture', 'residual') not in ARCHITECTURES:
        raise ValueError(BLOCK_NAME + ".architecture must be one of " + str(ARCHITECTURES) + ", got "
                         + repr(block.get('architecture')))
    for name, attribute in (('reference_depth', 'H0'), ('reference_buoyancy', 'g')):
        if block.get(name) is None:
            if initcond is None or not hasattr(initcond, attribute):
                raise ValueError(BLOCK_NAME + "." + name + " is needed (the initial condition has no " + attribute + ")")
            block[name] = getattr(initcond, attribute)
        block[name] = float(block[name])
        if block[name] <= 0:
            raise ValueError(BLOCK_NAME + "." + name + " must be positive")
    if 'hidden' in block:
        block['hidden'] = tuple(int(width) for width in block['hidden'])
        if not block['hidden'] or min(block['hidden']) < 1:
            raise ValueError(BLOCK_NAME + ".hidden must be a nonempty list of positive widths")
    for name, kind in (('seed', int), ('residual_scale', float), ('feature_scale', float), ('treat_as_coeffs', bool)):
        if name in block:
            block[name] = kind(block[name])
    if block.get('feature_scale', 0.1) <= 0:
        raise ValueError(BLOCK_NAME + ".feature_scale must be positive")
    if block.get('quadrature_degree') is not None:
        block['quadrature_degree'] = int(block['quadrature_degree'])
    return NeuralHamiltonianConfig(**block)


class _NeuralThermalShallowWaterHamiltonian:
    """Learned potential/internal energy shared by the CF and LP Hamiltonians (a mixin).

    Subclasses define the analytic kinetic parts: ``_kinetic_density(state)`` and
    ``_kinetic_derivatives(state)``, returning (flux name, flux expression, kinetic part of B_h).
    """

    def _setup_learned_energy(self, parameters, initcond):
        """Parse the configuration and, with spaces, build the network, weights and point space."""
        self.name = BLOCK_NAME
        self.config = parse_neural_hamiltonian_config(parameters, initcond)
        if self.spaces is None:
            return
        from .ml.compat import check_learned_components_support
        check_learned_components_support()
        from .ml.energies import LearnedEnergyDensity, energy_network
        from .ml.kernels import PointwiseKernels
        from .ml.networks import load_params
        from .ml.point_spaces import get_point_space
        from .ml.pointwise_operator import operator_factory
        from .ml.weights import set_weights, weights_function

        config = self.config
        network, affine = energy_network(config.architecture, config.learns_topography, hidden=config.hidden,
                                         activation=config.activation, feature_scale=config.feature_scale)
        self.network = network
        self.density = LearnedEnergyDensity(network, config.reference_depth, config.reference_buoyancy,
                                            affine_features=affine)
        mesh = self.spaces.mesh
        self.weights = weights_function(mesh, network.n_params, name=BLOCK_NAME + '_weights')
        if config.weights_file is not None:
            set_weights(self.weights, load_params(config.weights_file, network))
        else:
            set_weights(self.weights, network.init_params(config.seed))
        lump_mass = parameters['spatial-discretization'].get('lump_mass', False)
        self.point_space = get_point_space(self.spaces, lump_mass, config.quadrature_degree)
        # one set of kernels: the energy, and its h and S derivatives as feature derivatives of it,
        # so the chain rule through the energy operator gives exactly the B operators
        kernels = PointwiseKernels(self.density, self.density.n_features, (), 'learned_energy')
        self._energy_operator = operator_factory(kernels, self.point_space)
        self._dh_operator = operator_factory(kernels.feature_derivative(0), self.point_space)
        self._dS_operator = operator_factory(kernels.feature_derivative(1), self.point_space)
        self.scale_space = FunctionSpace(mesh, 'R', 0) if config.has_coeff else None

    # --- parameters -----------------------------------------------------------------------

    def has_coeff(self):
        """True if residual_scale is an optimizable coefficient."""
        return self.config.has_coeff

    def get_coeff(self):
        """[['residual_scale', R space]] when it is a coefficient, else []."""
        return [['residual_scale', self.scale_space]] if self.has_coeff() else []

    def set_coeffs(self, parameters, coeff):
        """Assign residual_scale from the neural_hamiltonian block (or its default)."""
        if self.has_coeff():
            coeff['residual_scale'].assign(float(parameters.get('residual_scale', self.config.residual_scale)))

    def get_coeff_bounds(self):
        """residual_scale is unbounded (the network's sign is arbitrary)."""
        if not self.has_coeff():
            return np.array([]), np.array([])
        return np.array([-np.inf]), np.array([np.inf])

    def get_coeff_scaling_factors(self):
        """The absolute value of the configured residual_scale (1 if it is zero)."""
        if not self.has_coeff():
            return np.array([])
        return np.array([abs(self.config.residual_scale) or 1.0])

    def get_network_weights(self):
        """The energy network's weights."""
        return [('weights', self.weights)]

    def save_weights(self, path):
        """Save the current weights with the network configuration (dimswe.ml.networks.save_params)."""
        from .ml.networks import save_params
        from .ml.weights import get_weights
        save_params(path, self.network, get_weights(self.weights))

    # --- the learned part -----------------------------------------------------------------

    def _features(self, state):
        """The feature operands (h, S[, b]) of the learned operators."""
        features = (state['h'], state['S'])
        if self.config.learns_topography:
            features = features + (self.bottom_topography,)
        return features

    def _scale(self, coeff):
        """eps for the residual architecture (the coefficient, or the configured value), else 1."""
        if not self.config.is_residual:
            return 1.0
        if self.config.treat_as_coeffs and coeff is not None:
            return coeff['residual_scale']
        return self.config.residual_scale

    def learned_density(self, state, coeff):
        """The learned energy density term, eps * e_theta (an operator on the point space)."""
        return self._scale(coeff) * self._energy_operator(*self._features(state), self.weights)

    def learned_derivatives(self, state, coeff):
        """The learned parts of (B_h, B_S): eps * de/dh and eps * de/dS (point-space operators)."""
        operands = self._features(state) + (self.weights,)
        scale = self._scale(coeff)
        return scale * self._dh_operator(*operands), scale * self._dS_operator(*operands)

    # --- the analytic part of the modelled energy -----------------------------------------

    def _analytic_modelled_density(self, h, S):
        """The analytic part of the modelled energy (hS/2, + S b for potential) kept by residual, else None."""
        if not self.config.is_residual:
            return None
        density = inner(h, S) / 2.
        if self.config.learns_topography:
            density = density + inner(S, self.bottom_topography)
        return density

    def _analytic_potential_density(self, h, S):
        """All analytic potential terms: the kept modelled part and, for internal, S b."""
        density = self._analytic_modelled_density(h, S)
        if not self.config.learns_topography:
            topographic = inner(S, self.bottom_topography)
            density = topographic if density is None else density + topographic
        return density

    def _analytic_potential_derivatives(self, h, S):
        """Analytic potential parts of (B_h, B_S); either may be None (no analytic term)."""
        B_h = S / 2. if self.config.is_residual else None
        B_S = h / 2. if self.config.is_residual else None
        if self.config.is_residual or not self.config.learns_topography:
            B_S = self.bottom_topography if B_S is None else B_S + self.bottom_topography
        return B_h, B_S

    # --- Hamiltonian interface ------------------------------------------------------------

    def compute_total_energy(self, state, coeff=None):
        """Not available as one density: the learned part lives on another measure (use total_energy_form)."""
        raise NotImplementedError("the learned Hamiltonian's energy has parts on two measures; use total_energy_form")

    def total_energy_form(self, state, coeff, dx):
        """Total energy: analytic kinetic and potential terms on dx plus the learned term on dx_P."""
        density = self._kinetic_density(state)
        analytic = self._analytic_potential_density(state['h'], state['S'])
        if analytic is not None:
            density = density + analytic
        return density * dx + self.learned_density(state, coeff) * self.point_space.measure

    def energy_statistic_names(self):
        """The modelled energy part as an extra statistic ('internal_energy' or 'potential_energy')."""
        return [self.config.energy_part + '_energy']

    def energy_statistic_forms(self, state, coeff, dx):
        """The modelled energy part (analytic part kept by residual plus the learned term) as a 0-form."""
        form = self.learned_density(state, coeff) * self.point_space.measure
        analytic = self._analytic_modelled_density(state['h'], state['S'])
        if analytic is not None:
            form = analytic * dx + form
        return {self.config.energy_part + '_energy': form}

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """Projections of the flux and of B_h, B_S, with the learned terms on dx_P.

        For a test function q of the B_h space, the rhs is
        (q, kinetic part + analytic potential part)_dx + (q, eps de/dh)_dx_P = dH[q] in the h
        direction, so the projected B_h is the discrete variational derivative (same for B_S).
        """
        dx, dxP = self.spaces.dx, self.point_space.measure
        h, S = xvars['h'], xvars['S']
        flux_name, flux, B_h_kinetic = self._kinetic_derivatives(xvars)
        B_h_analytic, B_S_analytic = self._analytic_potential_derivatives(h, S)
        B_h_learned, B_S_learned = self.learned_derivatives(xvars, coeff)
        if B_h_analytic is not None:
            B_h_kinetic = B_h_kinetic + B_h_analytic
        flux_hat, B_h_hat, B_S_hat = xhats[flux_name], xhats['B_h'], xhats['B_S']
        B_h_rhs = inner(B_h_hat, B_h_kinetic) * dx + inner(B_h_hat, B_h_learned) * dxP
        B_S_rhs = inner(B_S_hat, B_S_learned) * dxP
        if B_S_analytic is not None:
            B_S_rhs = inner(B_S_hat, B_S_analytic) * dx + B_S_rhs
        expressions[flux_name] = [inner(flux_hat, xvars[flux_name]) * dx, inner(flux_hat, flux) * dx]
        expressions['B_h'] = [inner(B_h_hat, xvars['B_h']) * dx, B_h_rhs]
        expressions['B_S'] = [inner(B_S_hat, xvars['B_S']) * dx, B_S_rhs]

    def compute_raw_dfdx_expressions(self, xvars, t, coeff, expressions):
        """Store the raw flux (CF ``F = h v``) or velocity (LP ``u = m / h``) only.

        The kinetic energy is never learned, so the momentum derivative is the analytic one and
        is available pointwise; the natural boundary conditions of dimswe.metriplectic_bcs read
        only this entry. ``B_h`` and ``B_S`` are not stored: their learned parts live at
        quadrature points and exist only as projections (compute_dfdx_expressions), so a caller
        that needs raw density derivatives gets a KeyError for them; the H1 model, which needs
        them, rejects learned Hamiltonians when it is built.
        """
        flux_name, flux, _ = self._kinetic_derivatives(xvars)
        expressions[flux_name] = flux


class NeuralThermalShallowWater_Hamiltonian_CF(_NeuralThermalShallowWaterHamiltonian, ThermalShallowWater_Hamiltonian_CF):
    """Curl-form TSWE Hamiltonian with a learned potential or internal energy.

    Kinetic energy ``h|v|^2/2`` with ``F = h v`` and the kinetic part ``|v|^2/2`` of B_h, all analytic.

    Args:
        vars: CF variable set.
        spaces: the DIMSWE spaces (or None during symbolic tracing).
        parameters: the configuration (reads 'neural_hamiltonian' and 'spatial-discretization').
        initcond: initial-condition object (default reference scales).
    """

    def __init__(self, vars, spaces, parameters, initcond=None):
        """Build the analytic CF Hamiltonian, then the learned energy."""
        ThermalShallowWater_Hamiltonian_CF.__init__(self, vars, spaces)
        self._setup_learned_energy(parameters, initcond)

    def _kinetic_density(self, state):
        """The kinetic energy density ``h|v|^2/2``."""
        return state['h'] * inner(state['v'], state['v']) / 2.

    def _kinetic_derivatives(self, state):
        """The flux and kinetic part of B_h: ``('F', h v, |v|^2/2)``."""
        v = state['v']
        return 'F', state['h'] * v, inner(v, v) / 2.


class NeuralThermalShallowWater_Hamiltonian_LP(_NeuralThermalShallowWaterHamiltonian, ThermalShallowWater_Hamiltonian_LP):
    """Lie-Poisson TSWE Hamiltonian with a learned potential or internal energy.

    Kinetic energy ``|m|^2/(2h)`` with ``u = m/h`` and the kinetic part ``-|m|^2/(2h^2)`` of B_h, all analytic.

    Args:
        vars: LP variable set.
        spaces: the DIMSWE spaces (or None during symbolic tracing).
        parameters: the configuration (reads 'neural_hamiltonian' and 'spatial-discretization').
        initcond: initial-condition object (default reference scales).
    """

    def __init__(self, vars, spaces, parameters, initcond=None):
        """Build the analytic LP Hamiltonian, then the learned energy."""
        ThermalShallowWater_Hamiltonian_LP.__init__(self, vars, spaces)
        self._setup_learned_energy(parameters, initcond)

    def _kinetic_density(self, state):
        """The kinetic energy density ``|m|^2/(2h)``."""
        return inner(state['m'], state['m']) / (2. * state['h'])

    def _kinetic_derivatives(self, state):
        """The velocity and kinetic part of B_h: ``('u', m/h, -|m|^2/(2h^2))``."""
        m, h = state['m'], state['h']
        return 'u', m / h, -inner(m, m) / (2. * inner(h, h))
