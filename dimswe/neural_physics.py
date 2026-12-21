"""Three-way moist physics with learned rates (plans/jax-nn-plan.md section 5).

``NeuralThreeWayPhysics`` is the forcing term ``neuralthreewayphysics``, configured by the block of
the same name. It keeps the structure of ``ThreeWayPhysics`` exactly; a network only supplies the
three nonnegative rates, condensation C, evaporation E and autoconversion A:

- ``mode: residual`` (default): the analytic rates times exp(N_k), with N the network output
  (zero last layer, so the model starts at the analytic physics). The scalar coefficients
  gamma_r, qprecip and L stay available (``treat_as_coeffs``).
- ``mode: rates``: the network gives the rates directly, ``rate_scale * softplus(N_k)``; L is the
  only scalar coefficient (gamma_r and qprecip are not used).

The network's features are qv, qc, qr, s = S/h, h, the analytic q_sat and b (dimswe.ml.rates).
Then, in UFL and outside the network:

- caps: ``C <- min(C, max(0, qv/dt))``, ``E <- min(E, qc/dt)``, ``A <- min(A, max(0, qc/dt - E))``, so one
  Euler step of length dt keeps qv >= 0 and qc >= 0 (the evaporation and autoconversion caps are
  those of ThreeWayPhysics; the analytic condensation, ``gamma_v (qv - q_sat)/dt`` with
  ``0 < gamma_v <= 1``, is always below its cap, so that cap only bounds learned rates);
- the antisymmetric sources ``Sv = E - C``, ``Sc = C - E - A``, ``Sr = A``, ``Sb = E - C`` and the S
  source ``h beta2 Sb``, as one integrand on one measure (the point space's), so Sv + Sc + Sr = 0
  pointwise and total water is conserved discretely.

Configuration parsing has no JAX dependency; building the term needs Firedrake main
(dimswe.ml.compat), and fails with IncompatibleFiredrakeError elsewhere.
"""

import dataclasses

import numpy as np
import ufl
from firedrake import Function, FunctionSpace, exp, inner

from .physics import ThreeWayPhysics, qsat

BLOCK_NAME = 'neuralthreewayphysics'
MODES = ('residual', 'rates')
# coefficient order, bounds and scales as in ThreeWayPhysics
_COEFFS = ('gamma_r', 'qprecip', 'L')
_COEFF_LOWER = {'gamma_r': 1e-6, 'qprecip': 1e-6, 'L': 1e-6}
_COEFF_SCALE = {'gamma_r': .001, 'qprecip': .0001, 'L': 10.}


@dataclasses.dataclass(frozen=True)
class NeuralPhysicsConfig:
    """The parsed ``neuralthreewayphysics`` block.

    Attributes:
        mode: 'residual' or 'rates'.
        hidden: hidden-layer widths.
        activation: MLP activation.
        seed: seed of the weight initialization (when weights_file is None).
        weights_file: .npz written by dimswe.ml.networks.save_params, or None.
        treat_as_coeffs: the scalar coefficients (gamma_r, qprecip, L in residual mode; L in rates
            mode) are optimizable.
        gamma_r: rain conversion rate (residual mode).
        qprecip: rain threshold (residual mode).
        L: latent-heat parameter.
        quadrature_degree: degree of the physics quadrature (None: 2 * order + 2).
        rate_scale: scale of the rates in rates mode (None: q0 / dt).
    """

    L: float
    mode: str = 'residual'
    hidden: tuple = (32, 32)
    activation: str = 'tanh'
    seed: int = 0
    weights_file: str = None
    treat_as_coeffs: bool = True
    gamma_r: float = None
    qprecip: float = None
    quadrature_degree: int = None
    rate_scale: float = None

    @property
    def coeff_names(self):
        """The scalar coefficients this mode uses, in ThreeWayPhysics order."""
        return _COEFFS if self.mode == 'residual' else ('L',)


_FIELDS = tuple(field.name for field in dataclasses.fields(NeuralPhysicsConfig))


def parse_neural_physics_config(parameters):
    """Parse and check the ``neuralthreewayphysics`` block of a configuration.

    Args:
        parameters: the nested configuration dict.

    Returns:
        NeuralPhysicsConfig.

    Raises:
        ValueError: missing block or values, unknown keys, or invalid values.
    """
    if BLOCK_NAME not in parameters:
        raise ValueError("the forcing term " + BLOCK_NAME + " needs a '" + BLOCK_NAME + "' block")
    block = dict(parameters[BLOCK_NAME] or {})
    unknown = sorted(set(block) - set(_FIELDS))
    if unknown:
        raise ValueError("unknown " + BLOCK_NAME + " keys " + str(unknown) + "; allowed: " + str(list(_FIELDS)))
    mode = block.get('mode', 'residual')
    if mode not in MODES:
        raise ValueError(BLOCK_NAME + ".mode must be one of " + str(MODES) + ", got " + repr(mode))
    required = ('gamma_r', 'qprecip', 'L') if mode == 'residual' else ('L',)
    missing = [name for name in required if block.get(name) is None]
    if missing:
        raise ValueError(BLOCK_NAME + " needs " + str(missing) + " in mode " + mode)
    for name in ('gamma_r', 'qprecip', 'L', 'rate_scale'):
        if block.get(name) is not None:
            block[name] = float(block[name])
    if block.get('rate_scale') is not None and block['rate_scale'] <= 0:
        raise ValueError(BLOCK_NAME + ".rate_scale must be positive")
    if 'hidden' in block:
        block['hidden'] = tuple(int(width) for width in block['hidden'])
        if not block['hidden'] or min(block['hidden']) < 1:
            raise ValueError(BLOCK_NAME + ".hidden must be a nonempty list of positive widths")
    for name, kind in (('seed', int), ('treat_as_coeffs', bool)):
        if name in block:
            block[name] = kind(block[name])
    if block.get('quadrature_degree') is not None:
        block['quadrature_degree'] = int(block['quadrature_degree'])
    return NeuralPhysicsConfig(**block)


class NeuralThreeWayPhysics(ThreeWayPhysics):
    """ThreeWayPhysics with rates from a network (forcing term ``neuralthreewayphysics``).

    Reuses qsat, the topography B (``initialize``), tau_v, tau_r and dt of ThreeWayPhysics; the
    physics measure is the point space's (the same rule as ThreeWayPhysics.get_physics_measure:
    the GLL rule with lumped mass, else degree ``quadrature_degree``, default 2 * order + 2).

    Args:
        parameters: nested config dict; reads ``timestepping.dt``, ``neuralthreewayphysics.*`` and
            ``spatial-discretization.lump_mass``.
        vars: variable-set object (must expose 'h', 'S', 'Qv', 'Qc', 'Qr').
        spaces: Firedrake spaces object (may be None).
        initcond: initial-condition object; provides g, q0, H0.
    """

    def __init__(self, parameters, vars, spaces, initcond):
        """Parse the block, then (with spaces) build the network, weights, point space and operators."""
        self.vars = vars
        self.spaces = spaces
        self.name = BLOCK_NAME
        self.config = config = parse_neural_physics_config(parameters)
        self.g = initcond.g
        self.q0 = initcond.q0
        self.H0 = initcond.H0
        self.dt = parameters['timestepping']['dt']
        self.tau_v = self.dt
        self.tau_r = self.dt
        self.treat_as_coeffs = config.treat_as_coeffs
        # fixed values (used when the coefficients are not optimizable)
        self.gamma_r, self.qprecip, self.L = config.gamma_r, config.qprecip, config.L
        self.rate_scale = config.rate_scale if config.rate_scale is not None else self.q0 / self.dt
        if spaces is None:
            return

        from .ml.compat import check_learned_components_support
        check_learned_components_support()
        from .ml.kernels import PointwiseKernels
        from .ml.networks import load_params
        from .ml.point_spaces import get_point_space
        from .ml.pointwise_operator import operator_factory
        from .ml.rates import N_FEATURES, RATE_NAMES, PhysicsRate, physics_network
        from .ml.weights import set_weights, weights_function

        mesh = spaces.mesh
        self.dx = spaces.dx
        self.B = Function(FunctionSpace(mesh, 'CG', spaces.order, variant="spectral"), name='topo')
        lump_mass = parameters['spatial-discretization']['lump_mass']
        self.point_space = get_point_space(spaces, lump_mass, config.quadrature_degree)
        self.physics_dx = self.point_space.measure
        self.coeff_spaces = {name: FunctionSpace(mesh, 'R', 0) for name in config.coeff_names} \
            if self.treat_as_coeffs else {}

        self.network = physics_network(config.mode, hidden=config.hidden, activation=config.activation)
        self.weights = weights_function(mesh, self.network.n_params, name=BLOCK_NAME + '_weights')
        if config.weights_file is not None:
            set_weights(self.weights, load_params(config.weights_file, self.network))
        else:
            set_weights(self.weights, self.network.init_params(config.seed))
        # one scalar operator per rate, all on the same weights
        self.rate_operators = []
        for k, rate_name in enumerate(RATE_NAMES):
            rate = PhysicsRate(self.network, k, config.mode, self.rate_scale, self.q0, self.H0, self.g)
            kernels = PointwiseKernels(rate, N_FEATURES, (), 'physics_' + rate_name)
            self.rate_operators.append(operator_factory(kernels, self.point_space))

    # --- parameters -----------------------------------------------------------------------

    def has_coeff(self):
        """True when the mode's scalar coefficients are optimizable."""
        return self.treat_as_coeffs

    def set_timestep(self, dt):
        """Use the time step actually taken (dt_type: cfl) for the relaxation times and the caps.

        As in ThreeWayPhysics, tau_v, tau_r and the positivity caps (qv/dt, qc/dt) follow dt; the
        rhs forms are built later, so they see it. The rates-mode ``rate_scale`` does not: it is
        part of the network's definition (its outputs are rates in units of rate_scale), fixed
        when the network was built, so that a weights file means the same rates whatever step a
        later run takes.

        Args:
            dt: the time step (a positive float).
        """
        super().set_timestep(dt)

    def get_coeff(self):
        """[name, R space] for each coefficient of the mode (gamma_r, qprecip, L or L)."""
        if not self.treat_as_coeffs:
            return []
        return [[name, self.coeff_spaces[name]] for name in self.config.coeff_names]

    def set_coeffs(self, parameters, coeff):
        """Assign the mode's coefficients from the neuralthreewayphysics block."""
        for name in self.config.coeff_names:
            coeff[name].assign(float(parameters[name]))

    def get_coeff_bounds(self):
        """Bounds of the mode's coefficients (as ThreeWayPhysics)."""
        names = self.config.coeff_names
        return np.array([_COEFF_LOWER[n] for n in names]), np.full(len(names), np.inf)

    def get_coeff_scaling_factors(self):
        """Scaling factors of the mode's coefficients (as ThreeWayPhysics)."""
        return np.array([_COEFF_SCALE[n] for n in self.config.coeff_names])

    def get_network_weights(self):
        """The rate network's weights."""
        return [('weights', self.weights)]

    def save_weights(self, path):
        """Save the current weights with the network configuration (dimswe.ml.networks.save_params)."""
        from .ml.networks import save_params
        from .ml.weights import get_weights
        save_params(path, self.network, get_weights(self.weights))

    def _coefficient(self, name, coeff):
        """A scalar coefficient: the coefficient Function when optimizable, else its fixed value."""
        return coeff[name] if self.treat_as_coeffs else getattr(self, name)

    # --- rates and sources ----------------------------------------------------------------

    def rates(self, xvars, coeff):
        """Return the capped rates (C, E, A) and beta2 as UFL expressions.

        Residual mode: the analytic rates of ThreeWayPhysics (before its caps) times exp(N_k);
        rates mode: the network rates. Then the caps C <= max(0, qv/dt), E <= qc/dt and
        A <= max(0, qc/dt - E).
        """
        h, S = xvars['h'], xvars['S']
        qv, qc, qr = xvars['Qv'] / h, xvars['Qc'] / h, xvars['Qr'] / h
        sl = S / h
        beta2 = self.g * self._coefficient('L', coeff)
        q_sat = qsat(h, sl, self.B, self.q0, self.H0, self.g)
        outputs = [operator(qv, qc, qr, sl, h, q_sat, self.B, self.weights) for operator in self.rate_operators]
        if self.config.mode == 'residual':
            gamma_v = 1. / (1. + q_sat * 20. * beta2 / self.g)
            condensation = ufl.max_value(0.0, gamma_v * (qv - q_sat) / self.tau_v)
            evaporation = ufl.max_value(0.0, gamma_v * (q_sat - qv) / self.tau_v)
            gamma_r, qprecip = self._coefficient('gamma_r', coeff), self._coefficient('qprecip', coeff)
            autoconversion = ufl.max_value(0.0, gamma_r * (qc - qprecip) / self.tau_r)
            C, E, A = (rate * exp(output) for rate, output in
                       zip((condensation, evaporation, autoconversion), outputs))
        else:
            C, E, A = outputs
        # one Euler step keeps qv >= 0 and qc >= 0 (see the module docstring and ThreeWayPhysics.rhs)
        C = ufl.min_value(C, ufl.max_value(0.0, qv / self.dt))
        E = ufl.min_value(qc / self.dt, E)
        A = ufl.min_value(A, ufl.max_value(0.0, qc / self.dt - E))
        return C, E, A, beta2

    def rhs(self, xvars, t, coeff, xhats):
        """The moist-physics sources with the learned rates, as in ThreeWayPhysics.rhs.

        Sv = E - C, Sc = C - E - A, Sr = A, Sb = E - C, as one integrand on the point-space
        measure (negated, as in ThreeWayPhysics).
        """
        h = xvars['h']
        C, E, A, beta2 = self.rates(xvars, coeff)
        Sv = E - C
        Sr = A
        Sc = C - E - A
        Sb = E - C
        integrand = (inner(xhats['Qv'], h * Sv) + inner(xhats['Qr'], h * Sr) + inner(xhats['Qc'], h * Sc)
                     + inner(xhats['S'], h * beta2 * Sb))
        return -integrand * self.physics_dx
