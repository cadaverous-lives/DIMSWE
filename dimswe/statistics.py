"""Scalar statistics for advected-density models.

This module computes conserved and diagnostic scalar quantities—total energy, total
density, per-density totals, total water (moist models), and cell-positivity extrema—
accumulated into NumPy arrays over the course of a simulation run.

The main class is ``AdvDensStatistics``.  Three thin subclasses,
``AdvDensStatistics_LP``, ``AdvDensStatistics_CF``, and ``AdvDensStatistics_CF_H1``,
exist as formulation-specific hooks but currently add no extra behaviour.
"""
import numpy as np
from firedrake import assemble, Function, TrialFunction, TestFunction, grad, inner
from firedrake import LinearVariationalProblem, LinearVariationalSolver
from .parameters import overall_solver_parameters
from .positivity import CellPositivity
from .transport_operators import boundary_transport_terms
#Advected density statistics

#nD: total densities, total energy, total momenta (per component)

#2D/3D: total "PV"

#hamiltonian/bracket specific: total entropy, various energy comparments, likely some magnetic ones
#2D swe specific: total potential enstrophy


class AdvDensStatistics():
    """Accumulates scalar statistics for an advected-density model run.

    At construction the statistic name list and storage arrays are built.  Before
    time-stepping, call ``create_statistics`` to assemble the UFL integral expressions
    once.  Then call ``compute_statistics`` at every statistics output step to evaluate
    those integrals and store the results.

    Args:
        spaces: the ``Spaces`` object containing the mesh measures ``dx`` and ``ds``.
        hamiltonian: the ``Hamiltonian`` instance used to compute total energy and
            to access the variable set for the density sum expression.
        vars: the ``VariableSet`` instance providing ``density_names`` and ``varlist``.
        initcond: the initial-condition object (not used directly, stored for subclasses).
        nstat: total number of statistics output steps; each statistic is a NumPy array
            of length ``nstat``.

    Attributes:
        statistic_names: list of string keys; one entry per tracked scalar.
        statistics: dict mapping each name to a ``numpy.ndarray`` of length ``nstat``.
    """
    def __init__(self, spaces, hamiltonian, vars, initcond, nstat, boundary=None, alpha_s=1.0):
        """Build statistic arrays and configure positivity tracking.

        Args:
            spaces: the ``Spaces`` object containing the mesh measures ``dx`` and ``ds``.
            hamiltonian: the ``Hamiltonian`` instance.
            vars: the ``VariableSet`` instance.
            initcond: the initial-condition object.
            nstat: total number of statistics output steps.
            boundary: optional ``dimswe.metriplectic_bcs.BoundaryData`` of the natural boundary
                faces; adds ``boundary_flux_<dens>``, the outward flux of every density through
                them (the rate at which ``total_<dens>`` decreases), with the bracket's upwinding
                ``alpha_s``. It is computed by the brackets' own boundary terms and equals the
                bracket's mass rate to round-off. Only form-based variable sets (CF, LP) support it.
            alpha_s: upwind weight of the boundary fluxes: a ``dimswe.dg_forms.UpwindSwitch``
                (the brackets' switch, as built by the model) or a number (sign switch).
        """
        self.spaces = spaces
        self.hamiltonian = hamiltonian
        self.vars = vars
        self.density_names = vars.density_names
        self.initcond = initcond

        self.nstat = nstat
        self.statistics = {}
        self.statistics['total_energy'] = np.zeros(nstat)
        self.statistics['total_density'] = np.zeros(nstat)
        self.statistic_names = ['total_energy', 'total_density']
        # extra energy parts of the Hamiltonian (a learned internal or potential energy), so the
        # energy exchange with the rest of the total energy can be checked
        self.energy_statistic_names = list(getattr(hamiltonian, 'energy_statistic_names', lambda: [])())
        for name in self.energy_statistic_names:
            self.statistic_names.append(name)
            self.statistics[name] = np.zeros(nstat)
        for dens in self.density_names:
            self.statistic_names.append('total_' + dens)
            self.statistics['total_' + dens] = np.zeros(nstat)
        # Advected quantities that are not densities (k-form tracers with k < dim, TODO-diff-forms
        # step 5) have no total mass or positivity; their L2 norm is tracked instead. Only the
        # form-based variable sets (CF, LP) have them.
        self.form_tracer_names = [var.name for var in getattr(vars, 'variables', [])
                                  if var.role != 'momentum' and not var.is_density]
        for name in self.form_tracer_names:
            self.statistic_names.append('l2norm_' + name)
            self.statistics['l2norm_' + name] = np.zeros(nstat)
        self.boundary = boundary
        self.alpha_s = alpha_s
        if boundary is not None and boundary.has_natural:
            for dens in self.density_names:
                self.statistic_names.append('boundary_flux_' + dens)
                self.statistics['boundary_flux_' + dens] = np.zeros(nstat)

        if 'Qv' in vars.varlist:
            self.statistic_names.append('total_water')
            self.statistics['total_water'] = np.zeros(nstat)

        # positivity statistics: domain min and max of the cell means and whole-cell lower bounds
        # of every density (an own CellPositivity, since statistics are computed every stat step)
        self.positivity = CellPositivity(spaces, vars, self.density_names, spaces.dx if spaces is not None else None)
        for name in self.positivity.statistic_names():
            self.statistic_names.append(name)
            self.statistics[name] = np.zeros(nstat)

        if not self.spaces is None:
            self.dx = spaces.dx
            self.ds = spaces.ds

    def get_statistics_list(self):
        """Return the list of statistic names.

        Returns:
            List of string keys identifying each tracked scalar statistic.
        """
        return self.statistic_names

    def get_statistics(self):
        """Return the statistics dict.

        Returns:
            Dict mapping each statistic name to its ``numpy.ndarray`` of values.
        """
        return self.statistics

    def initialize(self, varexpr):
        """Perform any initialization that requires the initial variable expressions.

        This base implementation is a no-op; subclasses may override it.

        Args:
            varexpr: dict of initial UFL expressions keyed by variable name.
        """
        pass

    def create_statistics(self, xn, t, coeff):
        """Assemble the UFL integral expressions for all statistics.

        Must be called once before the first ``compute_statistics`` call.  Builds
        ``total_energy_expression``, ``total_density_expression``, per-density
        integrals, and (for moist models) the total water integral.

        Args:
            xn: dict of current state ``Function`` objects keyed by variable name.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of model coefficient ``Function`` objects.
        """
        # total_energy_form lets a Hamiltonian integrate parts of its energy on other measures
        # (a learned energy on its quadrature point space); older Hamiltonian classes lack it
        if hasattr(self.hamiltonian, 'total_energy_form'):
            self.total_energy_expression = self.hamiltonian.total_energy_form(xn, coeff, self.dx)
        else:
            self.total_energy_expression = self.hamiltonian.compute_total_energy(xn)*self.dx
        self.energy_statistic_expressions = (self.hamiltonian.energy_statistic_forms(xn, coeff, self.dx)
                                             if self.energy_statistic_names else {})
        self.total_density_expression = self.hamiltonian.vars.get_total_density_expr(xn)*self.dx
        self.total_density_expressions = {}
        for dens in self.density_names:
            self.total_density_expressions[dens] = xn[dens]*self.dx
        self.squared_norm_expressions = {name: inner(xn[name], xn[name])*self.dx for name in self.form_tracer_names}
        self.boundary_flux_expressions = {}
        if self.boundary is not None and self.boundary.has_natural:
            # The outward flux of a density is the boundary term of its weak Lie derivative tested
            # with 1, built by the same code as in the brackets (boundary_transport_terms) and with
            # 1 as a Function of the density's own space, so that the integrand, and hence the
            # quadrature, are those of the bracket's mass rate (they agree to round-off).
            state = self.boundary.evaluate(xn, t)
            for dens in self.density_names:
                variable = self.vars.get_variable(dens)
                one = Function(variable.space(self.spaces)).assign(1.0)
                terms = boundary_transport_terms(variable.form, state.trace(dens), xn[dens], one,
                                                 self.alpha_s, self.spaces.n)
                # zero data (a wall velocity given as 0) give no boundary term: no flux
                self.boundary_flux_expressions[dens] = None if isinstance(terms, int) else terms
        if 'Qv' in self.vars.varlist:
            self.water_expression = (xn['Qv'] + xn['Qr'] + xn['Qc'])*self.dx
        self.positivity.create(xn)

    def compute_statistics(self, step, stat_step):
        """Evaluate all statistics integrals and store results at ``stat_step``.

        Args:
            step: current time-step index (not stored; available for subclasses).
            stat_step: index into the statistics arrays at which to store results.
        """
        self.statistics['total_energy'][stat_step] = assemble(self.total_energy_expression)
        for name, form in self.energy_statistic_expressions.items():
            self.statistics[name][stat_step] = assemble(form)
        self.statistics['total_density'][stat_step] = assemble(self.total_density_expression)
        for dens in self.density_names:
            self.statistics['total_' + dens][stat_step] = assemble(self.total_density_expressions[dens])
        for name in self.form_tracer_names:
            self.statistics['l2norm_' + name][stat_step] = np.sqrt(assemble(self.squared_norm_expressions[name]))
        for dens, expression in self.boundary_flux_expressions.items():
            self.statistics['boundary_flux_' + dens][stat_step] = 0.0 if expression is None else assemble(expression)
        if 'Qv' in self.vars.varlist:
            self.statistics['total_water'][stat_step] = assemble(self.water_expression)
        self.positivity.compute()
        for name, value in self.positivity.domain_extrema().items():
            self.statistics[name][stat_step] = value
#Unclear if there is anything that differs here
#probably for computing PV, etc. there will be
class AdvDensStatistics_LP(AdvDensStatistics):
    """Statistics for the Lie-Poisson (LP) formulation.

    Currently identical to ``AdvDensStatistics``; reserved for future LP-specific
    statistics such as potential-vorticity diagnostics.
    """
    pass
#ADD MOMENTUM CONS CHECK HERE!

class AdvDensStatistics_CF(AdvDensStatistics):
    """Statistics for the curl-form (CF) formulation.

    Currently identical to ``AdvDensStatistics``; reserved for future CF-specific
    statistics.
    """
    pass

class AdvDensStatistics_CF_H1(AdvDensStatistics):
    """Statistics for the H1 curl-form formulation.

    Currently identical to ``AdvDensStatistics``; reserved for future H1-specific
    statistics.
    """
    pass

# #add maxwell energy
# class MaxwellStatistics():
#     def __init__(self, spaces, hamiltonian, nstat):
#         self.spaces = spaces
#         self.statistic_names = ['total_energy', 'total_charge']
#         self.hamiltonian = hamiltonian
#         self.nstat = nstat
#
#
#         self.nstat = nstat
#         self.statistics = {}
#         self.statistics['total_charge'] = np.zeros(nstat)
#         self.statistics['total_energy'] = np.zeros(nstat)
#
#         if not self.spaces is None:
#             self.dx = spaces.dx
#             self.ds = spaces.ds
#             self.dD = Function(self.spaces.CG)
#
#     def initialize(self, varexpr):
#         pass
#
#     def create(self, xn, t, coeff):
# #THIS ENERGY EXPRESSION IS WRONG FOR STAGGERED INTEGRATORS!!!
#         self.total_energy_expression = self.hamiltonian.compute_total_energy(xn)*self.dx
#
#         D = xn['D']
#         Qhat = TestFunction(self.spaces.CG)
#         Qtrial = TrialFunction(self.spaces.CG)
# #ADD BOUNDARY EXPRESSION
#         dD_expression = -inner(grad(Qhat), D)*self.dx
#         a = inner(Qhat, Qtrial)*self.dx
#         dD_problem = LinearVariationalProblem(a, dD_expression, self.dD)
#         self.dD_solver = LinearVariationalSolver(dD_problem, solver_parameters=overall_solver_parameters['dD'], options_prefix='dD')
#         self.total_charge_expression = self.dD*self.dx
#
#     def compute(self, step, stat_step):
#         self.dD_solver.solve()
#         self.statistics['total_energy'][stat_step] = assemble(self.total_energy_expression)
#         self.statistics['total_charge'][stat_step] = assemble(self.total_charge_expression)

# class EulerMaxwellStatistics():
#     def __init__(self, spaces, nstat):
#         self.spaces = spaces
#         self.statistic_names = []
#
#     def initialize(self, varexpr):
#         pass
#
#     def create(self, xn, t, coeff):
#         pass
#
#     def compute(self, step, stat_step):
#         pass
#
#
#
# class ScalarWaveStatistics():
#     def __init__(self, spaces, nstat):
#         self.spaces = spaces
#         self.statistic_names = []
#
#     def initialize(self, varexpr):
#         pass
#
#     def create(self, xn, t, coeff):
#         pass
#
#     def compute(self, step, stat_step):
#         pass
#
# class MHDStatistics():
#     def __init__(self, spaces, nstat):
#         self.spaces = spaces
#         self.statistic_names = []
#
#     def initialize(self, varexpr):
#         pass
#
#     def create(self, xn, t, coeff):
#         pass
#
#     def compute(self, step, stat_step):
#         pass
