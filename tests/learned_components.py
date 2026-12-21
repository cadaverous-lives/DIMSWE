"""Test-only model components with trainable parameters, for the parameter-plumbing tests.

The real learned components (a learned Hamiltonian and learned physics, plans/jax-nn-plan.md sections
4 and 5) come later; these small components exercise the plumbing of section 3:

- ``ScaledPotentialHamiltonianCF``: the CF thermal shallow-water Hamiltonian with its internal
  energy hS/2 scaled by a scalar coefficient ``potential_scale``. Analytic (no JAX), so its tests
  run on any Firedrake. It is a Hamiltonian that owns a coefficient, which must come first in
  the coefficient vector.
- ``LearnedRelaxation``: a forcing term -rate * N_theta(h, S) on the S equation, with a small JAX
  MLP N_theta (network weights) and a scalar coefficient ``relaxation_rate``. Needs Firedrake
  main (dimswe.ml).

``patched_model_factories`` installs them into dimswe.models with pytest's monkeypatch, so the
library itself knows nothing about them, and ``write_cfg`` writes a variant of a test cfg that
selects them.
"""

import numpy as np
from firedrake import FunctionSpace, inner

from dimswe.hamiltonians import ThermalShallowWater_Hamiltonian_CF
from dimswe.operators import ForcingBase

# double vortex reference values (dimswe.initial_conditions.DoubleVortex)
H0 = 750.0
G = 9.80616


class ScaledPotentialHamiltonianCF(ThermalShallowWater_Hamiltonian_CF):
    """CF Hamiltonian h|v|^2/2 + a hS/2 + S b with the scalar coefficient a = potential_scale.

    Functional derivatives: F = h v, B_h = |v|^2/2 + a S/2, B_S = a h/2 + b. Its parameter block
    is parameters['scaledpotential'] = {'potential_scale': ...}.
    """

    def __init__(self, vars, spaces):
        """Build the CF Hamiltonian and the Real space of its coefficient."""
        super().__init__(vars, spaces)
        self.name = 'scaledpotential'
        self.scale_space = FunctionSpace(spaces.mesh, 'R', 0) if spaces is not None else None

    def has_coeff(self):
        """The potential scale is a coefficient."""
        return True

    def get_coeff(self):
        """One R-space coefficient, potential_scale."""
        return [['potential_scale', self.scale_space]]

    def set_coeffs(self, parameters, coeff):
        """Assign potential_scale from parameters['scaledpotential']."""
        coeff['potential_scale'].assign(parameters['potential_scale'])

    def get_coeff_bounds(self):
        """Bounds of potential_scale."""
        return np.array([0.5]), np.array([2.0])

    def get_coeff_scaling_factors(self):
        """Scale of potential_scale (order 1)."""
        return np.array([1.0])

    def _scale(self, coeff):
        """The potential scale from coeff, or 1 without coefficients (as in plain CF)."""
        return 1.0 if coeff is None else coeff['potential_scale']

    def compute_total_energy(self, state, coeff=None):
        """Energy density h|v|^2/2 + a hS/2 + S b."""
        v, h, S = state['v'], state['h'], state['S']
        return h * inner(v, v) / 2. + self._scale(coeff) * inner(h, S) / 2. + inner(S, self.bottom_topography)

    def compute_raw_dfdx_expressions(self, xvars, t, coeff, expressions):
        """F = h v, B_h = |v|^2/2 + a S/2, B_S = a h/2 + b."""
        v, h, S = xvars['v'], xvars['h'], xvars['S']
        a = self._scale(coeff)
        expressions['F'] = h * v
        expressions['B_h'] = inner(v, v) / 2. + a * S / 2.
        expressions['B_S'] = a * h / 2. + self.bottom_topography


class LearnedRelaxation(ForcingBase):
    """Forcing -rate * N_theta(h, S) on the S equation, with a JAX MLP N_theta (test only).

    The network is evaluated at the quadrature points of DIMSWE's physics measure
    (get_point_space); its weights are a network-weights parameter and rate is a scalar
    coefficient. Parameter block parameters['learnedrelaxation'] = {'relaxation_rate': ...,
    'hidden': [...], 'seed': ...}.
    """

    def __init__(self, parameters, vars, spaces):
        """Build the network, its weights Function (seeded init) and the point space."""
        from dimswe.ml.compat import check_learned_components_support
        check_learned_components_support()
        from dimswe.ml.networks import MLP
        from dimswe.ml.point_spaces import get_point_space
        from dimswe.ml.pointwise_operator import network_operator
        from dimswe.ml.weights import set_weights, weights_function

        block = parameters['learnedrelaxation']
        self.name = 'learnedrelaxation'
        self.network = MLP(n_inputs=2, hidden=tuple(block.get('hidden', (4,))), activation='tanh',
                           input_shift=(H0, G * H0), input_scale=(0.1 * H0, 0.1 * G * H0))
        self.weights = weights_function(spaces.mesh, self.network.n_params, name='learnedrelaxation_weights')
        set_weights(self.weights, self.network.init_params(seed=block.get('seed', 0)))
        self.point_space = get_point_space(spaces, parameters['spatial-discretization'].get('lump_mass', False))
        self.build = network_operator(self.network, self.point_space)
        self.rate_space = FunctionSpace(spaces.mesh, 'R', 0)

    def has_coeff(self):
        """The relaxation rate is a coefficient."""
        return True

    def get_coeff(self):
        """One R-space coefficient, relaxation_rate."""
        return [['relaxation_rate', self.rate_space]]

    def set_coeffs(self, parameters, coeff):
        """Assign relaxation_rate from parameters['learnedrelaxation']."""
        coeff['relaxation_rate'].assign(parameters['relaxation_rate'])

    def get_coeff_bounds(self):
        """Bounds of the relaxation rate."""
        return np.array([0.0]), np.array([1.0])

    def get_coeff_scaling_factors(self):
        """Scale of the relaxation rate."""
        return np.array([1.0e-3])

    def get_network_weights(self):
        """The MLP weights."""
        return [('weights', self.weights)]

    def rhs(self, xvars, t, coeff, xhats):
        """-rate * N_theta(h, S) tested with the S test function, on the point-space measure."""
        N = self.build(xvars['h'], xvars['S'], self.weights)
        return -coeff['relaxation_rate'] * N * xhats['S'] * self.point_space.measure


def patched_model_factories(monkeypatch, scaled_hamiltonian=False):
    """Install the test components into dimswe.models (undone by monkeypatch after the test).

    The forcing term name 'learnedrelaxation' builds a LearnedRelaxation; other names go to the
    original get_forcing_terms. With scaled_hamiltonian, the CF Hamiltonian is replaced by
    ScaledPotentialHamiltonianCF.
    """
    import dimswe.models as models

    original = models.get_forcing_terms

    def get_forcing_terms(parameters, vars, spaces, initcond):
        """Build the forcing terms in config order, adding LearnedRelaxation."""
        terms = []
        for name in parameters['model']['forcing_terms']:
            if name == 'learnedrelaxation':
                terms.append(LearnedRelaxation(parameters, vars, spaces))
            else:
                single = dict(parameters, model=dict(parameters['model'], forcing_terms=[name]))
                terms.extend(original(single, vars, spaces, initcond))
        return terms

    monkeypatch.setattr(models, 'get_forcing_terms', get_forcing_terms)
    if scaled_hamiltonian:
        monkeypatch.setattr(models, 'ThermalShallowWater_Hamiltonian_CF', ScaledPotentialHamiltonianCF)


def write_cfg(path, base='tests/tswe_small.cfg', scaled_hamiltonian=False, learned=False, hidden=(4,),
              potential_scale=1.0, relaxation_rate=1.0e-3, seed=0):
    """Write a variant of a test cfg that selects the test components; return its path.

    learned adds the learnedrelaxation forcing term to model.forcing_terms and to the first
    LieSplit term group (with the model terms). scaled_hamiltonian adds the scaledpotential block.
    """
    text = open(base).read()
    if learned:
        old_terms = " forcing_terms: [hyperviscosity,]"
        old_list = " termlist : [[model],  [hyperviscosity]]"
        assert old_terms in text and old_list in text, "unexpected base cfg layout"
        text = text.replace(old_terms, " forcing_terms: [hyperviscosity, learnedrelaxation]")
        text = text.replace(old_list, " termlist : [[model, learnedrelaxation],  [hyperviscosity]]")
        text += ("\nlearnedrelaxation:\n relaxation_rate: " + repr(float(relaxation_rate))
                 + "\n hidden: " + repr(list(hidden)) + "\n seed: " + str(int(seed)) + "\n")
    if scaled_hamiltonian:
        text += "\nscaledpotential:\n potential_scale: " + repr(float(potential_scale)) + "\n"
    with open(path, 'w') as file:
        file.write(text)
    return str(path)
