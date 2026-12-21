"""Thermodynamics helpers and Hamiltonian functionals for shallow-water systems.

This module provides two layers of objects:

**Thermodynamics** – ``IdealGasThermo_Entropy`` and ``IdealGasThermo_PotTemp`` compute
internal-energy density, its partial derivatives with respect to density and specific
entropy, and derived quantities (pressure, temperature).  The factory ``get_thermo``
selects the appropriate class from a configuration string.

**Hamiltonians** – ``Hamiltonian_Base`` extends ``FunctionalBase`` with space and
variable-set bookkeeping.  ``ThermalShallowWater_Hamiltonian_LP`` and
``ThermalShallowWater_Hamiltonian_CF`` implement the total energy for the LP and CF
formulations respectively, together with the nonlinear functional derivatives
``dH/dm`` (or ``dH/dF``), ``dH/dh``, and ``dH/dS`` (Bernoulli potential and
equivalent-potential temperature terms).  Both ``compute_dfdx_linear`` methods
raise ``NotImplementedError``.
"""

from firedrake import Function, exp, ln, TestFunction, dx, inner, derivative, TrialFunction, Constant
import scipy as sp
from .operators import FunctionalBase

#THIS IS THE ABGRALL VERSION!
class IdealGasThermo_Entropy():
    """Ideal-gas thermodynamics using specific entropy ``eta`` as the thermodynamic variable.

    Implements the Abgrall parameterization where the internal energy density is
    ``u(rho, eta) = rho^(gamma-1) * exp(eta/Cv) / (gamma-1)``.

    Call ``set_thermo_const`` with an initial-condition object before using the
    derivative methods.
    """

    def __init__(self):
        pass

    def set_thermo_const(self, ic):
        """Read thermodynamic constants from an initial-condition object.

        Args:
            ic: object with attributes ``gamma`` (ratio of specific heats) and
                ``Cv`` (specific heat at constant volume).
        """
        self.gamma = ic.gamma
        self.Cv = ic.Cv

    def compute_dudrho(self, rho, eta):
        """Return the partial derivative of internal energy density with respect to density.

        Args:
            rho: density (UFL expression or Firedrake Function).
            eta: specific entropy (UFL expression or Firedrake Function).

        Returns:
            UFL expression for ``du/drho = rho^(gamma-2) * exp(eta/Cv)``.
        """
        return pow(rho, self.gamma - 2.0) * exp(eta / self.Cv)

    def compute_dudeta(self, rho, eta):
        """Return the partial derivative of internal energy density with respect to specific entropy.

        Args:
            rho: density (UFL expression or Firedrake Function).
            eta: specific entropy (UFL expression or Firedrake Function).

        Returns:
            UFL expression for ``du/deta = rho^(gamma-1) * exp(eta/Cv) / (gamma-1) / Cv``.
        """
        return pow(rho, self.gamma - 1.0) * exp(eta / self.Cv) / (self.gamma - 1.0) / self.Cv

    def compute_u(self, rho, eta):
        """Return the internal energy density.

        Args:
            rho: density (UFL expression or Firedrake Function).
            eta: specific entropy (UFL expression or Firedrake Function).

        Returns:
            UFL expression for ``u = rho^(gamma-1) * exp(eta/Cv) / (gamma-1)``.
        """
        return pow(rho, self.gamma - 1.0) * exp(eta / self.Cv) / (self.gamma - 1.0)

    def get_eta(self, rho, p):
        """Compute specific entropy from density and pressure.

        Args:
            rho: density (UFL expression or Firedrake Function).
            p: pressure (UFL expression or Firedrake Function).

        Returns:
            UFL expression for ``eta = Cv * ln(p / rho^gamma)``.
        """
        return self.Cv * ln(p / pow(rho, self.gamma))

    def get_p(self, rho, eta):
        """Compute pressure from density and specific entropy.

        Args:
            rho: density (UFL expression or Firedrake Function).
            eta: specific entropy (UFL expression or Firedrake Function).

        Returns:
            UFL expression for ``p = rho^gamma * exp(eta/Cv)``.
        """
        return pow(rho, self.gamma) * exp(eta / self.Cv)

    def get_T(self, rho, eta):
        """Compute temperature from density and specific entropy.

        Args:
            rho: density (UFL expression or Firedrake Function).
            eta: specific entropy (UFL expression or Firedrake Function).

        Returns:
            UFL expression for temperature ``T = rho^(gamma-1) * exp(eta/Cv) / (gamma-1) / Cv``.
        """
        return pow(rho, self.gamma - 1.0) * exp(eta / self.Cv) / (self.gamma - 1.0) / self.Cv

class IdealGasThermo_PotTemp():
    """Ideal-gas thermodynamics stub using potential temperature as the thermodynamic variable.

    Not yet implemented: ``set_thermo_const`` is a no-op and ``get_eta`` returns 0.
    """

    def __init__(self):
        pass

    def set_thermo_const(self):
        """No-op placeholder; potential-temperature constants are not yet needed."""
        pass

    def get_eta(self, rho, p):
        """Return a placeholder specific entropy of zero (not yet implemented).

        Args:
            rho: density; not used.
            p: pressure; not used.

        Returns:
            ``0`` (integer literal placeholder).
        """
        return 0


def get_thermo(thermochoice):
    """Return a thermodynamics object for the given configuration string.

    Args:
        thermochoice: string selecting the thermodynamics variant.
            ``'idealgas-entropy'`` returns ``IdealGasThermo_Entropy``;
            ``'idealgas-pottemp'`` returns ``IdealGasThermo_PotTemp``.

    Returns:
        An instance of the requested thermodynamics class.

    Raises:
        ValueError: if ``thermochoice`` is not a recognized string.
    """

    if thermochoice == 'idealgas-entropy':
        return IdealGasThermo_Entropy()
    elif thermochoice == 'idealgas-pottemp':
        return IdealGasThermo_PotTemp()
    else:
        raise ValueError("thermo " + thermochoice + " is unknown")

class Hamiltonian_Base(FunctionalBase):
    """Base class for Hamiltonian functionals.

    Stores references to the variable set and the Firedrake spaces, and provides
    ``get_aux_vars_list`` / ``get_spacelist`` implementations that expose the
    functional-derivative auxiliary variables (``dH/dx``) defined by the variable set.

    Args:
        vars: variable-set object providing ``get_dhdx_var_list`` and ``get_spacelist``.
        spaces: Firedrake spaces object (or ``None`` during symbolic tracing).
    """

    def __init__(self, vars, spaces):
        self.spaces = spaces
        self.vars = vars
    #def get_aux_vars_list(self):
    #    return self.vars.dhdx_var_list

    def total_energy_form(self, state, coeff, dx):
        """Return the total energy as a 0-form (the integral of the energy density).

        The default integrates ``compute_total_energy`` with dx. Hamiltonians whose energy has
        parts on other measures (a learned energy density on its quadrature point space,
        plans/jax-nn-plan.md section 4) override this; statistics use it in preference to
        ``compute_total_energy(state) * dx``.

        Args:
            state: dict of state UFL functions.
            coeff: coefficient dict (may be None).
            dx: the model's cell measure.
        """
        return self.compute_total_energy(state, coeff) * dx

    def energy_statistic_names(self):
        """Names of extra energy statistics (for example a learned energy part); none by default."""
        return []

    def energy_statistic_forms(self, state, coeff, dx):
        """The 0-forms of the extra energy statistics, keyed by energy_statistic_names (none by default)."""
        return {}

    def get_spacelist(self):
        """Return the spaces of the functional derivatives dH/dx (one per get_aux_vars_list entry).

        dH/dx of each variable lives in that variable's space. Variable sets built from
        differential forms (dimswe.variables.FormVariableSet, the CF and LP models) list these
        spaces explicitly (dfdx_spacelist). For the other variable sets (the H1 model) the
        derivatives belong to the leading variables (the velocity, then the active densities), so
        the spaces are the first len(dhdx_var_list) variable spaces. Returning all variable spaces
        would add aux blocks without equations (singular aux systems, for example with LU solvers).
        """
        if hasattr(self.vars, 'dfdx_spacelist'):
            return self.vars.dfdx_spacelist()
        return self.vars.get_spacelist()[:len(self.vars.get_dhdx_var_list())]

    def get_aux_vars_list(self):
        """Return the list of functional-derivative auxiliary variable names.

        Returns:
            The list returned by ``vars.get_dhdx_var_list()``, which names the
            projected functional derivatives (e.g. ``'u'``, ``'B_h'``, ``'B_S'``).
        """
        return self.vars.get_dhdx_var_list()

# class AdvDensHamiltonian_AdvectionOnly(Hamiltonian_Base):
#     def __init__(self, vars, values):
#         Hamiltonian_Base.__init__(self, vars)
#         self.values = values
#
#     def compute_dfdx_expressions(self, xvars, t, coeff, expressions):
#         m = xvars['m']
#         expressions['u'] = make_a_L(self.values['u'], mtrial, mhat)
#         for dens_name in self.vars.density_names:
#             denshat = self.testvars[dens_name]
#             denstrial = self.trialvars[dens_name]
#             expressions['B_' + dens_name] = make_a_L(Constant(0), denstrial, denshat)
#
# #WHAT DO WE ACTUALLY DO HERE?
#     def compute_dfdx_linear(self, const_state, xstar, dfdx_linear_vars):
#         pass

class ThermalShallowWater_Hamiltonian_Base(Hamiltonian_Base):
    """Shared base for the thermal shallow-water Hamiltonian.

    The energy and its derivatives are written in the stored proxies (h v . v, m . m / h, ...).
    This is correct because the proxies of the CF/LP variables are the physical fields: the
    velocity and momentum components, and the densities themselves (the interior product of
    dimswe.differential_forms keeps rho u as the flux of a density proxy rho in both 2D
    complexes, TODO-diff-forms §1.2).

    Extends ``Hamiltonian_Base`` with a CG bottom-topography field that is
    interpolated during ``initialize``.  Subclasses provide formulation-specific
    energy expressions and functional derivatives.

    Args:
        vars: variable-set object (passed to ``Hamiltonian_Base``).
        spaces: Firedrake spaces object; ``vars.spaces.CG`` is used for the
            topography field.
    """

    def __init__(self, vars, spaces):
        Hamiltonian_Base.__init__(self, vars, spaces)
        if not spaces is None:
            self.bottom_topography = Function(vars.spaces.CG, name='topo')
        # set by initialize; the well-balanced initial state refers to the discrete topography
        self.topography_initialized = False

    def initialize(self, varexpr):
        """Interpolate the bottom topography b (in H and B_S = h/2 + b) from ``varexpr``.

        Called by the dynamics' ``initialize`` (``MetriplecticDynamics``, ``AdvDensCF_H1_Dynamics``),
        so Model.initialize sets it from the model's initial condition.

        Args:
            varexpr: dict of UFL expressions; reads ``varexpr['bottom_topography']``, which defaults
                to 0 when absent (the 1D initial conditions do not set it).
        """
        self.bottom_topography.interpolate(varexpr.get('bottom_topography', 0.0))
        self.topography_initialized = True

class ThermalShallowWater_Hamiltonian_LP(ThermalShallowWater_Hamiltonian_Base):
    """Lie-Poisson Hamiltonian for the thermal shallow-water equations.

    State variables are momentum ``m``, layer depth ``h``, and buoyancy ``S``.
    The total energy is ``|m|^2 / (2h) + hS/2 + S*b`` where ``b`` is the
    bottom topography.  Functional derivatives are velocity ``u = m/h``,
    Bernoulli potential ``B_h``, and buoyancy-height potential ``B_S``.

    ``compute_dfdx_linear`` raises ``NotImplementedError``.
    """

    def compute_total_energy(self, state, coeff=None):
        """Return the pointwise total energy density expression.

        Args:
            state: dict of state UFL functions; reads ``'m'``, ``'h'``, ``'S'``.
            coeff: coefficient dict; not used (Hamiltonians with coefficients use it).

        Returns:
            UFL expression for the integrand of the LP total energy.
        """
        m = state['m']
        h = state['h']
        S = state['S']
        return inner(m,m)/(2. * h) + inner(h,S)/2. + inner(S,self.bottom_topography)

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """Build the weak-form linear systems for ``u``, ``B_h``, and ``B_S``.

        Each auxiliary variable is projected via an ``L^2`` mass-matrix solve:
        the lhs is the mass form ``inner(hat, var)*dx`` and the rhs is the mass form
        against the raw functional-derivative expression from
        ``compute_raw_dfdx_expressions``.

        Args:
            xvars: dict of state UFL functions; reads ``'u'``, ``'B_h'``, ``'B_S'``,
                ``'m'``, ``'h'``, ``'S'``.
            t: current time; not used.
            coeff: coefficient dict; not used.
            xhats: dict of test functions; reads ``'u'``, ``'B_h'``, ``'B_S'``.
            expressions: dict updated in-place with ``[lhs_form, rhs_form]`` pairs.
        """
        u = xvars['u']
        B_h = xvars['B_h']
        B_S = xvars['B_S']
        uhat = xhats['u']
        B_h_hat = xhats['B_h']
        B_S_hat = xhats['B_S']
        dfdx_expressions = {}
        self.compute_raw_dfdx_expressions(xvars, t, coeff, dfdx_expressions)
        expressions['u'] = [inner(uhat, u)*self.spaces.dx, inner(uhat, dfdx_expressions['u'])*self.spaces.dx]
        expressions['B_h'] = [inner(B_h_hat, B_h)*self.spaces.dx, inner(B_h_hat, dfdx_expressions['B_h'])*self.spaces.dx]
        expressions['B_S'] = [inner(B_S_hat, B_S)*self.spaces.dx, inner(B_S_hat, dfdx_expressions['B_S'])*self.spaces.dx]

    def compute_raw_dfdx_expressions(self, xvars, t, coeff, expressions):
        """Compute the pointwise LP functional-derivative expressions without projection.

        Stores ``u = m/h``, ``B_h = -|m|^2/(2h^2) + S/2``, and
        ``B_S = h/2 + b`` directly in ``expressions``.

        Args:
            xvars: dict of state UFL functions; reads ``'m'``, ``'h'``, ``'S'``.
            t: current time; not used.
            coeff: coefficient dict; not used.
            expressions: dict updated in-place with ``'u'``, ``'B_h'``, ``'B_S'``.
        """

        m = xvars['m']
        h = xvars['h']
        S = xvars['S']
        expressions['u'] = m / h
        expressions['B_h'] = -inner(m,m)/(2.*inner(h,h)) + S/2.
        expressions['B_S'] = h/2. + self.bottom_topography
        # # for tracer_name in self.vars.tracer_names:
        # #     tracerhat = self.testvars['B_' + tracer_name]
        # #     tracertrial = self.trialvars['B_' + tracer_name]
        # #     expressions['B_' + tracer_name] = make_a_L(Constant(0), tracertrial, tracerhat)

    def compute_dfdx_linear(self, const_state, xstar, dfdx_linear_vars):
        """Not implemented: raises NotImplementedError.

        Args:
            const_state: linearization-point state dict.
            xstar: perturbation state dict.
            dfdx_linear_vars: dict to populate with linearized derivatives.
        """
        raise NotImplementedError

        # H0 = const_state['h']
        # S0 = const_state['S']
        # m = xstar['m']
        # h = xstar['h']
        # S = xstar['S']
        #
        # dfdx_linear_vars['u'] = m / H0
        # dfdx_linear_vars['B_h'] = (S0 + S)/2. + self.bottom_topography
        # dfdx_linear_vars['B_S'] = (H0 + H)/2.
        # #for tracer_name in self.vars.tracer_names:
        # #    dfdx_linear_vars['B_' + tracer_name] = 0.0

class ThermalShallowWater_Hamiltonian_CF(ThermalShallowWater_Hamiltonian_Base):
    """Curl-form Hamiltonian for the thermal shallow-water equations.

    State variables are velocity ``v``, layer depth ``h``, and buoyancy ``S``.
    The total energy is ``h|v|^2/2 + hS/2 + S*b`` where ``b`` is the bottom
    topography.  Functional derivatives are mass flux ``F = hv``,
    Bernoulli potential ``B_h``, and buoyancy-height potential ``B_S``.

    ``compute_dfdx_linear`` raises ``NotImplementedError``.
    """


    def compute_total_energy(self, state, coeff=None):
        """Return the pointwise total energy density expression.

        Args:
            state: dict of state UFL functions; reads ``'v'``, ``'h'``, ``'S'``.
            coeff: coefficient dict; not used (Hamiltonians with coefficients use it).

        Returns:
            UFL expression for the integrand of the CF total energy.
        """
        v = state['v']
        h = state['h']
        S = state['S']
        return h*inner(v,v)/2. + inner(h,S)/2. + inner(S,self.bottom_topography)

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """Build the weak-form linear systems for ``F``, ``B_h``, and ``B_S``.

        Each auxiliary variable is projected via an ``L^2`` mass-matrix solve using
        the pointwise expressions from ``compute_raw_dfdx_expressions``.

        Args:
            xvars: dict of state UFL functions; reads ``'F'``, ``'B_h'``, ``'B_S'``,
                ``'v'``, ``'h'``, ``'S'``.
            t: current time; not used.
            coeff: coefficient dict; not used.
            xhats: dict of test functions; reads ``'F'``, ``'B_h'``, ``'B_S'``.
            expressions: dict updated in-place with ``[lhs_form, rhs_form]`` pairs.
        """
        F = xvars['F']
        B_h = xvars['B_h']
        B_S = xvars['B_S']
        Fhat = xhats['F']
        B_h_hat = xhats['B_h']
        B_S_hat = xhats['B_S']
        dfdx_expressions = {}
        self.compute_raw_dfdx_expressions(xvars, t, coeff, dfdx_expressions)
        expressions['F'] = [inner(Fhat, F)*self.spaces.dx, inner(Fhat, dfdx_expressions['F'])*self.spaces.dx]
        expressions['B_h'] = [inner(B_h_hat, B_h)*self.spaces.dx, inner(B_h_hat, dfdx_expressions['B_h'])*self.spaces.dx]
        expressions['B_S'] = [inner(B_S_hat, B_S)*self.spaces.dx, inner(B_S_hat, dfdx_expressions['B_S'])*self.spaces.dx]

    def compute_raw_dfdx_expressions(self, xvars, t, coeff, expressions):
        """Compute the pointwise CF functional-derivative expressions without projection.

        Stores ``F = hv``, ``B_h = |v|^2/2 + S/2``, and ``B_S = h/2 + b``
        directly in ``expressions``.

        Args:
            xvars: dict of state UFL functions; reads ``'v'``, ``'h'``, ``'S'``.
            t: current time; not used.
            coeff: coefficient dict; not used.
            expressions: dict updated in-place with ``'F'``, ``'B_h'``, ``'B_S'``.
        """
        v = xvars['v']
        h = xvars['h']
        S = xvars['S']
        expressions['F'] = h*v
        expressions['B_h'] = inner(v,v)/2. + S/2.
        expressions['B_S'] = h/2. + self.bottom_topography
        #for tracer_name in self.vars.tracer_names:
        #    tracerhat = self.testvars['B_' + tracer_name]
        #    tracertrial = self.trialvars['B_' + tracer_name]
        #    expressions['B_' + tracer_name] = make_a_L(Constant(0), tracertrial, tracerhat)

    def compute_dfdx_linear(self, const_state, xstar, dfdx_linear_vars):
        """Not implemented: raises NotImplementedError.

        Args:
            const_state: linearization-point state dict.
            xstar: perturbation state dict.
            dfdx_linear_vars: dict to populate with linearized derivatives.
        """
        raise NotImplementedError
        # H0 = const_state['h']
        # S0 = const_state['S']
        # v = xstar['v']
        # h = xstar['h']
        # S = xstar['S']
        #
        # dfdx_linear_vars['F'] = H0 * v
        # dfdx_linear_vars['B_h'] = (S0 + S)/2.
        # dfdx_linear_vars['B_S'] = (H0 + h)/2. + self.bottom_topography
        #for tracer_name in self.vars.tracer_names:
        #    dfdx_linear_vars['B_' + tracer_name] = 0.0

#
#
# class CompressibleEuler_Hamiltonian_Base(Hamiltonian_Base):
#
#     def __init__(self, vars, thermo):
#         Hamiltonian_Base.__init__(self, vars)
#         self.thermo = thermo
#         if not vars.spaces is None:
#             self.geopotential = Function(vars.spaces.CG)
#
#     def initialize(self, varexpr):
#         self.geopotential.interpolate(varexpr['geopotential'])
#
# class CompressibleEuler_Hamiltonian_LP(CompressibleEuler_Hamiltonian_Base):
#
# #ADD POTENTIAL PART!
# #EVENTUALLY MAKE TOTAL DENSITY AND ETA COMPUTATIONS PART OF VARIABLESET I THINK?
#     def compute_total_energy(self, state):
#         m = state['m']
#         rho = state['rho']
#         S = state['S']
#         eta = S / rho
#         int_energy = self.thermo.compute_u(rho, eta)
#         return inner(m,m)/(2. * rho) + rho * int_energy
#
# #ADD POTENTIAL PART!
# #EVENTUALLY MAKE TOTAL DENSITY AND ETA COMPUTATIONS PART OF VARIABLESET I THINK?
#     def compute_dfdx_expressions(self, xvars, t, coeff, expressions):
#         m = xvars['m']
#         rho = xvars['rho']
#         S = xvars['S']
#         mhat = self.testvars['m']
#         hhat = self.testvars['h']
#         Shat = self.testvars['S']
#         eta = S / rho
#         int_energy = self.thermo.compute_u(rho, eta)
#         dudeta = self.thermo.compute_dudeta(rho, eta)
#         dudrho = self.thermo.compute_dudrho(rho, eta)
# #FIX THESE!
#         expressions['u'] = m / rho
#         expressions['B_rho'] = -inner(m,m)/(2. * inner(rho,rho)) + + u + SOMETHING *dudrho + SOMETHING * dudeta
#         expressions['B_S'] = SOMETHING * dudeta
#         for tracer in self.vars.tracer_names:
#             expressions['B_' + tracer] = 0.0
#
#
#
#
# class CompressibleEuler_Hamiltonian_CF(CompressibleEuler_Hamiltonian_Base):
#
# #ADD POTENTIAL PART!
# #EVENTUALLY MAKE TOTAL DENSITY AND ETA COMPUTATIONS PART OF VARIABLESET I THINK?
#     def compute_total_energy(self, state):
#         v = state['v']
#         rho = state['rho']
#         S = state['S']
#         eta = S / rho
#         int_energy = self.thermo.compute_u(rho, eta)
#         return rho*inner(v,v)/2. + rho * int_energy
#
# #ADD POTENTIAL PART!
# #EVENTUALLY MAKE TOTAL DENSITY AND ETA COMPUTATIONS PART OF VARIABLESET I THINK?
#     def compute_dfdx_expressions(self, xvars, t, coeff, expressions):
#         v = xvars['v']
#         rho = xvars['rho']
#         S = xvars['S']
#         vhat = self.testvars['v']
#         hhat = self.testvars['h']
#         Shat = self.testvars['S']
#         eta = S / rho
#         int_energy = self.thermo.compute_u(rho, eta)
#         dudeta = self.thermo.compute_dudeta(rho, eta)
#         dudrho = self.thermo.compute_dudrho(rho, eta)
# #FIX THESE!
#         expressions['F'] = rho*v
#         expressions['B_rho'] = inner(v,v)/2. + u + SOMETHING *dudrho + SOMETHING * dudeta
#         expressions['B_S'] = SOMETHING * dudeta
#         for tracer in self.vars.tracer_names:
#             expressions['B_' + tracer] = 0.0
#
#
#
#
# class MHD_Hamiltonian_LP(CompressibleEuler_Hamiltonian_Base):
#
#     def compute_total_energy(self, state):
#         pass
#
#     def compute_dfdx_expressions(self, vars, expressions):
#         pass
#
#     def solve_for_aux_vars(self, vars, aux_vars):
#         pass
#
# class Maxwell_Hamiltonian(Hamiltonian_Base):
#
#     def __init__(self, vars):
#         Hamiltonian_Base.__init__(self, vars)
#         self.epsilon0 = sp.constants.epsilon_0
#         self.mu0 = sp.constants.mu_0
#
#     def compute_total_energy(self, state):
#         D, B = state['D'], state['B']
#         return 1./2./self.epsilon0 * inner(D,D) + 1./2./self.mu0 * inner(B,B)
#
#     def compute_dfdx_expressions(self, xvars, t, coeff, expressions):
#         D, B = xvars['D'], xvars['B']
#         Etrial, Ehat = self.trialvars['E'], self.testvars['E']
#         Htrial, Hhat = self.trialvars['H'], self.testvars['H']
#         expressions['E'] = [1./self.epsilon0 * D, Etrial, Ehat]
#         expressions['H'] = [1./self.mu0 * B, Htrial, Hhat]
#
#     def compute_dfdx_linear(self, const_state, xstar, dfdx_linear_vars):
#         D, B = xstar['D'], xstar['B']
#         dfdx_linear_vars['E'] = 1./self.epsilon0 * D
#         dfdx_linear_vars['H'] = 1./self.mu0 * B
#
# class ScalarWave_Hamiltonian(Hamiltonian_Base):
#
#     def compute_total_energy(self, state):
#         pass
#
#     def compute_dfdx_expressions(self, xvars, t, coeff, expressions):
#         pass
#
#     def solve_for_aux_vars(self, vars, aux_vars):
#         pass
#
# class EulerMaxwell_Hamiltonian_LP(CompressibleEuler_Hamiltonian_Base):
#
#     def compute_total_energy(self, state):
#         pass
#
#     def compute_dfdx_expressions(self, xvars, t, coeff, expressions):
#         pass
#
#     def solve_for_aux_vars(self, vars, aux_vars):
#         pass
