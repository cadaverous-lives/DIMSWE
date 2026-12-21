"""The advection model (``model.type: advection``, TODO-advection-model.md).

The model solves d a/dt + L_u a = 0 for the advected quantities of ``model.quantities`` with a
prescribed velocity u from the initial condition:

- AdvectedQuantitySet: the state variables (one FormVariable per quantity);
- AdvectionDynamics: the weak right-hand side sum_a (ahat, L_u a), built with
  dimswe.transport_operators.lie_derivative and the upwind switch of the cfg;
- AdvectionModel: the Model that run_model, the time steppers and the optimization use;
- AdvectionDiagnostics, AdvectionStatistics: the velocity and its divergence, exact solutions and
  errors, and the positivity fields; the energy norms, totals, dof extrema, L2 errors and
  positivity extrema (TODO-advection-model §4.5, §4.6).

The velocity is the L2 projection of the initial condition's velocity into its space ('hdiv' or
'dgv', model.velocity_space), in one of two modes (model.velocity_mode, TODO-advection-model §1.3):

- 'fixed': one Function, projected once in initialize (steady velocities);
- 'aux': an auxiliary variable 'u' with the data-only equation (uhat, u) = (uhat, u_ic(t)). The
  explicit RK stage substitution maps t to the stage times, so every stage is transported by the
  velocity at its own time, and the adjoint, tangent-linear and second-order solves treat it like
  any other aux variable (its right-hand side does not depend on the state).
- 'auto' (default) picks 'fixed' for a steady velocity and 'aux' otherwise (ufl.diff in t).

Both modes use the same L2 projection, so they agree to round-off for steady velocities.

Boundaries (TODO-advection-model §1.4): on non-periodic meshes every face must be natural
(model.boundary_conditions; essential faces are rejected). The transport terms get the
exterior-facet terms of dimswe.transport_operators (BoundaryTrace): the boundary velocity is the
initial condition's velocity at the current (stage) time, and the exterior value of every quantity
the initial condition's value at that time (exact inflow data for the ICs with an exact solution),
or the interior value with model.boundary_data: homogeneous. The densities' outward fluxes are the
statistics boundary_flux_<dens>, built by the same code.

The cfg is validated by dimswe.advection_config, and the initial conditions are in
dimswe.advection_initial_conditions.
"""
import numpy as np
from firedrake import Function, MixedFunctionSpace, assemble, div, dx, inner, sqrt

from .advection_config import AdvectionConfig, mesh_dimension
from .dg_forms import BoundaryTrace, UpwindSwitch
from .dynamics import Dynamics
from .models import Model
from .transport_operators import TransportVelocity, boundary_transport_terms, lie_derivative
from .variables import FormVariable, VariablesBase

# Name of the aux velocity variable (model.quantities may not use it, see advection_config).
VELOCITY_NAME = 'u'
# Number of sample times over one period of a time-dependent velocity for get_max_wavespeed.
WAVESPEED_SAMPLES = 9


class AdvectedQuantitySet(VariablesBase):
    """The state variables of the advection model: one FormVariable per advected quantity.

    Every quantity is an 'inactive' FormVariable (it is only transported; the advection model has
    no Hamiltonian). It does not subclass FormVariableSet, which requires a momentum variable.

    Args:
        spaces: DeRhamComplex (or None during symbolic tracing; then spacelist is not set).
        config: the AdvectionConfig.

    Attributes:
        config: the AdvectionConfig.
        dim: spatial dimension.
        specs: the QuantitySpecs, in state order.
        variables: the FormVariables, in state order.
        varlist: the quantity names.
        spacelist: the conforming space of every quantity (only with spaces).
        dhdx_var_list: empty (no Hamiltonian).
    """

    def __init__(self, spaces, config):
        if not isinstance(config, AdvectionConfig):
            raise TypeError("AdvectedQuantitySet needs an AdvectionConfig, got " + type(config).__name__)
        self.spaces = spaces
        self.config = config
        self.dim = config.dim
        self.specs = list(config.quantities)
        self.variables = [FormVariable(spec.name, spec.form, 'inactive') for spec in self.specs]
        self.varlist = [spec.name for spec in self.specs]
        self.dhdx_var_list = []
        if spaces is not None:
            self.spacelist = [var.space(spaces) for var in self.variables]

    def get_variable(self, name):
        """The FormVariable of name (KeyError if there is none)."""
        for var in self.variables:
            if var.name == name:
                return var
        raise KeyError(name)

    def get_spec(self, name):
        """The QuantitySpec of name (KeyError if there is none)."""
        return self.config.get(name)

    @property
    def density_names(self):
        """Names of the densities (scalar top forms): they get the positivity measures."""
        return [spec.name for spec in self.specs if spec.proxy_kind == 'density']

    @property
    def scalar_names(self):
        """Names of the scalar-valued quantities (0-forms and densities): totals and min/max."""
        return [spec.name for spec in self.specs if spec.is_scalar_valued]

    @property
    def vector_names(self):
        """Names of the quantities with a vector proxy (intermediate degrees and CV forms in 2D/3D)."""
        return [spec.name for spec in self.specs if spec.has_vector_proxy]

    def initialize(self, varexpr, vars):
        """Put the initial value of every quantity into its state Function.

        Interpolated where the element supports it and L2-projected otherwise
        (harmonic_forms.interpolate_or_project), since the Q-family Hcurl/Hdiv elements cannot be
        interpolated into.

        Args:
            varexpr: dict name -> UFL expression (from the initial condition's get_value).
            vars: dict name -> state sub-Function.
        """
        from .harmonic_forms import interpolate_or_project
        for name in self.varlist:
            target = vars[name]
            interpolate_or_project(varexpr[name], target.function_space(), target=target)


class AdvectionDynamics(Dynamics):
    """Dynamics of the advection model: d a/dt + L_u a = 0 for every quantity a.

    The state space is the mixed space of the quantities. There are no coefficients and no forcing
    terms. The aux space holds the velocity 'u' in the aux mode and is empty in the fixed mode.

    Args:
        parameters: the cfg dict; reads spatial-discretization (alpha_s, upwind_switch,
            upwind_width).
        mesh: the mesh.
        spaces: the DeRhamComplex.
        quantities: the AdvectedQuantitySet.
        initcond: the AdvectionIC (provides the velocity).
        velocity_mode: 'fixed' or 'aux'.
        logger: the logger.
        boundary: the MetriplecticBCConfig of the mesh (natural faces only), or None for a fully
            periodic mesh.

    Attributes:
        velocity_space: the space of the velocity (Hdiv or DGV, see AdvectionConfig).
        velocity: the velocity Function projected at t0 in initialize. In the fixed mode it
            transports the quantities; in the aux mode it is only the initial guess of the aux
            variable.
        switch: the UpwindSwitch of every upwinded trace.
    """

    def __init__(self, parameters, mesh, spaces, quantities, initcond, velocity_mode, logger, boundary=None):
        if velocity_mode not in ('fixed', 'aux'):
            raise ValueError("the velocity mode must be 'fixed' or 'aux' (resolved from 'auto'), got " + repr(velocity_mode))
        self.mesh = mesh
        self.spaces = spaces
        self.vars = quantities
        self.variableset = quantities
        self.initcond = initcond
        self.logger = logger
        self.velocity_mode = velocity_mode
        self.switch = UpwindSwitch.from_parameters(parameters['spatial-discretization'])
        self.boundary = boundary
        # facet measure of the natural faces (fixed quadrature degree, as for CF/LP), or None
        self.boundary_measure = None if boundary is None else boundary.natural_measure()
        self.homogeneous_data = boundary is not None and boundary.boundary_data == 'homogeneous'
        self.forcing_terms = []
        # no trainable parameters: no coefficients and no network weights (sets coeffspacelist,
        # coefflist, network_weights, ... as the other dynamics do, so the parameter-vector API of
        # Dynamics works unchanged)
        self._collect_parameters([])
        self.xvarlist = list(quantities.varlist)
        self.xspacelist = list(quantities.spacelist)
        self.dx = spaces.dx
        self.velocity_space = quantities.config.velocity_function_space(spaces)
        self.velocity = Function(self.velocity_space, name=VELOCITY_NAME)
        self.auxvarlist = [VELOCITY_NAME] if velocity_mode == 'aux' else []
        self.auxspacelist = [self.velocity_space] if velocity_mode == 'aux' else []
        self.fullvarlist = self.xvarlist + self.auxvarlist
        self.fullspacelist = self.xspacelist + self.auxspacelist
        self.has_aux = velocity_mode == 'aux'
        self.has_coeff = False
        self.xspace = MixedFunctionSpace(self.xspacelist)
        self.x_size = self.xspace.dim()
        if self.has_aux:
            self.auxspace = MixedFunctionSpace(self.auxspacelist)
            self.aux_size = self.auxspace.dim()
        else:
            self.auxspace = None
            self.aux_size = 0
        self.coeffspace = None
        self.coeff_size = 0
        self.fullspace = MixedFunctionSpace(self.fullspacelist)
        self.fullsize = self.fullspace.dim()

    # --- variables and spaces ------------------------------------------------------------------

    @staticmethod
    def _model_terms(terms):
        """True if terms selects the model (the only term of the advection model)."""
        return terms == 'all' or 'model' in terms

    def get_aux_var_list(self, terms='all'):
        """The aux variable names: ['u'] in the aux velocity mode (for the model terms), else none."""
        return list(self.auxvarlist) if self._model_terms(terms) else []

    def get_q_aux_var_list(self, terms='all'):
        """No bracket aux variables."""
        return []

    def get_dfdx_aux_var_list(self, terms='all'):
        """The aux velocity (aux mode), listed with the 'functional derivative' aux variables."""
        return self.get_aux_var_list(terms)

    def prescribed_velocity(self, t):
        """The initial condition's velocity at the time t (a UFL expression in t)."""
        from firedrake import SpatialCoordinate
        return self.initcond.velocity(list(SpatialCoordinate(self.mesh)), t)

    def compute_aux_expressions(self, x, t, coeff, xhats, terms='all'):
        """The aux velocity equation (uhat, u) = (uhat, u_ic(t)) in the aux mode, else none.

        t is the time stepper's time Constant, which the stage substitution maps to the stage
        times; the right-hand side does not depend on the state.
        """
        if not (self.has_aux and self._model_terms(terms)):
            return {}
        uhat, u = xhats[VELOCITY_NAME], x[VELOCITY_NAME]
        return {VELOCITY_NAME: [inner(uhat, u) * self.dx, inner(uhat, self.prescribed_velocity(t)) * self.dx]}

    def compute_q_expressions(self, x, t, coeff, xhats, terms='all'):
        """No bracket aux equations."""
        return {}

    def compute_dfdx_expressions(self, x, t, coeff, xhats, terms='all'):
        """The aux velocity equation (see compute_aux_expressions)."""
        return self.compute_aux_expressions(x, t, coeff, xhats, terms)

    def project_velocity(self, t, target):
        """L2-project the initial condition's velocity at time t into target (a Function in the velocity space).

        The same projection as the aux solve, with the same measure (self.dx, the model's fixed
        quadrature degree), so the fixed and aux modes agree for steady velocities and the stage
        aux values are exactly these projections.
        """
        from firedrake import Constant
        from .harmonic_forms import l2_project
        time = t if hasattr(t, 'ufl_shape') else Constant(_time_value(t))
        return l2_project(self.prescribed_velocity(time), target, self.dx)

    def _max_speed(self, u):
        """max abs(u) at the nodes of a DG space (all ranks); H(div) dofs are fluxes, not velocities."""
        from firedrake import FunctionSpace
        speed = abs(u) if self.vars.dim == 1 else sqrt(inner(u, u))
        degree = max(self.spaces.order, 1)
        sample = Function(FunctionSpace(self.mesh, 'DG', degree)).interpolate(speed)
        values = np.asarray(sample.dat.data_ro).reshape(-1)
        local = float(values.max()) if values.size else 0.0
        return self.mesh.comm.allreduce(local, op=_mpi_max())

    def get_max_wavespeed(self, name=None):
        """The maximum speed abs(u) of the velocity, sampled at the nodes of a DG space (all ranks).

        H(div) degrees of freedom are fluxes, not velocities, so abs(u) is interpolated into a DG
        space of the velocity's degree first (a nodal sample, a lower bound of the true maximum).
        A time-dependent velocity is sampled at the initial condition's velocity_sample_times
        (WAVESPEED_SAMPLES times over one period, where the IC has one), since it may vanish at
        t0 (the ramp amplitude).
        """
        if not self.has_aux:
            return self._max_speed(self.velocity)
        sample = Function(self.velocity_space)
        speeds = [self._max_speed(self.project_velocity(time, sample))
                  for time in self.initcond.velocity_sample_times(WAVESPEED_SAMPLES)]
        return max(speeds)

    def set_coeffs(self, parameters, coeff):
        """No coefficients."""
        return None

    def get_coeff_bounds(self):
        """No coefficients: empty bounds."""
        return np.zeros(0), np.zeros(0)

    def get_coeff_scaling_factors(self):
        """No coefficients: no scaling factors."""
        return np.zeros(0)

    # --- the equations -------------------------------------------------------------------------

    def transport_velocity(self, xvars):
        """The velocity that transports the quantities, as a TransportVelocity.

        The aux variable xvars['u'] in the aux mode (stage-substituted by the time steppers), the
        fixed Function otherwise.
        """
        if self.has_aux:
            return TransportVelocity.from_field(xvars[VELOCITY_NAME])
        return TransportVelocity.from_field(self.velocity)

    def initialize(self, x, varexpr):
        """Put the initial values into the state and project the velocity at t0.

        In the aux mode the projected velocity is also written into the aux sub-Function 'u' of
        x, if present (the initial guess, and the value written at output step 0).

        Args:
            x: dict name -> state (and aux) sub-Function.
            varexpr: the initial condition's get_value(mesh, t0) (quantities and 'u').
        """
        from .harmonic_forms import l2_project
        self.vars.initialize(varexpr, x)
        # the model's measure, as for the aux solve and project_velocity
        l2_project(varexpr[VELOCITY_NAME], self.velocity, self.dx)
        if self.has_aux and VELOCITY_NAME in x:
            x[VELOCITY_NAME].assign(self.velocity)

    def boundary_trace(self, name, a, t):
        """The BoundaryTrace of quantity name on the natural faces at the time t, or None without boundary.

        The boundary velocity is the initial condition's velocity at t (also in the aux mode: the
        same values as the projected aux velocity, without its projection error); the exterior value
        is the initial condition's value of the quantity at t, or None (the interior value a) with
        boundary_data: homogeneous.
        """
        if self.boundary_measure is None:
            return None
        values = self.initcond.get_value(self.mesh, t)
        exterior = None if self.homogeneous_data else values[name]
        return BoundaryTrace(self.boundary_measure, values[VELOCITY_NAME], exterior)

    def boundary_flux(self, name, a, t):
        """The outward flux form of the density name through the natural faces at t (0 without boundary).

        The boundary terms of its weak Lie derivative tested with 1, built by the same code as the
        right-hand side (boundary_transport_terms), so the flux equals the rate of loss of its total
        to round-off.
        """
        trace = self.boundary_trace(name, a, t)
        if trace is None:
            return 0
        var = self.vars.get_variable(name)
        one = Function(var.space(self.spaces)).assign(1.0)
        return boundary_transport_terms(var.form, trace, a, one, self.switch, self.spaces.n)

    def rhs(self, xvars, t, coeff, xhats, terms='all'):
        """sum over the quantities of (ahat, L_u a), with the time steppers' convention M dx/dt = -rhs.

        Args:
            xvars: dict name -> state expression.
            t: the time Constant.
            coeff: unused (no coefficients).
            xhats: dict name -> test function.
            terms: 'all' or a list containing 'model' (the advection has no other terms).

        Returns:
            A UFL form, or 0 when 'model' is not among terms.
        """
        if not (terms == 'all' or 'model' in terms):
            return 0
        velocity = self.transport_velocity(xvars)
        rhs = 0
        for var in self.vars.variables:
            a = xvars[var.name]
            term = lie_derivative(var.form, velocity, a, xhats[var.name], self.switch, self.spaces.n,
                                  self.spaces.dx, self.spaces.dS, boundary=self.boundary_trace(var.name, a, t))
            rhs = term if isinstance(rhs, int) else rhs + term
        return rhs

    def linear_rhs(self, const_state, xstar, xhats, terms='all'):
        """Not implemented (as for the other dynamics)."""
        raise NotImplementedError


def _mpi_max():
    """The mpi4py MAX operation."""
    from mpi4py import MPI
    return MPI.MAX


class _Projector:
    """L2 projection of a fixed UFL expression into a Function, with a solver built once.

    The diagnostics project the same expressions (in the time Constant and the state) at every
    output step; a LinearVariationalSolver built once reassembles the right-hand side at the current
    values.
    """

    def __init__(self, expr, target, measure=None):
        """Build the projection of expr into target.

        Args:
            expr: UFL expression (may depend on the time Constant and the state).
            target: Function receiving the projection.
            measure: cell measure of the mass matrix and right-hand side; default plain dx
                (estimated degree). The velocity diagnostic passes the model's spaces.dx, so it is
                exactly the projection of the aux solve and project_velocity.
        """
        from firedrake import LinearVariationalProblem, LinearVariationalSolver, TestFunction, TrialFunction
        from .parameters import overall_solver_parameters
        V = target.function_space()
        measure = dx(domain=V.mesh()) if measure is None else measure
        trial, test = TrialFunction(V), TestFunction(V)
        problem = LinearVariationalProblem(inner(trial, test) * measure, inner(expr, test) * measure,
                                           target, constant_jacobian=True)
        self.solver = LinearVariationalSolver(problem, solver_parameters=overall_solver_parameters['advdiag'],
                                              options_prefix='advdiag')

    def project(self):
        """Project the expression at the current values of its coefficients."""
        self.solver.solve()


def _exact_solution(initcond, mesh, t):
    """The initial condition's exact solution {quantity: UFL expression in t}, or None if it has none."""
    return initcond.exact(mesh, t)


def _time_value(t):
    """The value of a time Constant (or number) as a float."""
    if hasattr(t, 'dat'):
        return float(np.asarray(t.dat.data_ro).reshape(-1)[0])
    return float(t)


def exact_at(initcond, t, rtol=1e-9):
    """True if the initial condition's exact() is the exact solution at the time t (a float).

    exact_times() is None for every time (or no exact solution at all, then exact() is None); a
    tuple lists the only times at which it is (advection-deformation: t0 and t0 + T).
    """
    times = initcond.exact_times()
    if times is None:
        return True
    return any(abs(t - time) <= rtol * max(1.0, abs(time)) for time in times)


class AdvectionDiagnostics:
    """Diagnostics of the advection model (TODO-advection-model §4.6).

    Fields (written to the checkpoint and VTK):

    - 'velocity': the velocity at the output time, in the velocity space (the fixed Function, or
      in the aux mode the projection of u_ic at the current time, since the aux variable of the
      state holds the last stage's value);
    - 'div_velocity': its divergence, projected into DG;
    - '<a>_exact', '<a>_error' for every quantity, when the initial condition has an exact
      solution: its projection into the quantity's space at the output time, and the difference
      state - exact (zero fields at times where the exact solution is not known, see exact_at);
    - the CellPositivity fields of the densities ('<dens>_cellmean', '<dens>_cellmin').

    Args:
        spaces: the DeRhamComplex.
        dynamics: the AdvectionDynamics.
        initcond: the AdvectionIC.
    """

    def __init__(self, spaces, dynamics, initcond):
        from .positivity import CellPositivity
        self.spaces = spaces
        self.dynamics = dynamics
        self.initcond = initcond
        quantities = dynamics.vars
        self.var_list = ['velocity', 'div_velocity']
        self.vars = {'velocity': Function(dynamics.velocity_space, name='velocity'),
                     'div_velocity': Function(spaces.DG, name='div_velocity')}
        self.has_exact = bool(getattr(initcond, 'has_exact_solution', False)) or initcond.exact_times() is not None
        self.exact_names = list(quantities.varlist) if self.has_exact else []
        for name, V in zip(quantities.varlist, quantities.spacelist):
            if name in self.exact_names:
                for suffix in ('_exact', '_error'):
                    self.var_list.append(name + suffix)
                    self.vars[name + suffix] = Function(V, name=name + suffix)
        self.positivity = CellPositivity(spaces, quantities, quantities.density_names, spaces.dx)
        self.var_list += self.positivity.field_names()
        self.vars.update(self.positivity.fields)

    def get_diagnostics_list(self):
        """The diagnostic field names."""
        return self.var_list

    def get_diagnostics(self):
        """Dict name -> diagnostic Function."""
        return self.vars

    def initialize(self, varexpr):
        """Nothing to initialize (the fields are computed from the state and the dynamics' velocity)."""
        return None

    def create_diagnostics(self, xn, t, coeff):
        """Remember the state and the time Constant, and build the projections and positivity solvers once."""
        self.xn = xn
        self.t = t
        dynamics = self.dynamics
        # the velocity: in the aux mode the projection of u_ic(t); in the fixed mode a copy
        # (with the model's measure: exactly the aux solve's and project_velocity's projection)
        self.velocity_projector = (_Projector(dynamics.prescribed_velocity(t), self.vars['velocity'], dynamics.dx)
                                   if dynamics.has_aux else None)
        u = self.vars['velocity']
        divergence = u.dx(0) if dynamics.vars.dim == 1 else div(u)
        self.divergence_projector = _Projector(divergence, self.vars['div_velocity'])
        exact = _exact_solution(self.initcond, dynamics.mesh, t) if self.exact_names else None
        self.exact_projectors = {} if exact is None else {name: _Projector(exact[name], self.vars[name + '_exact'])
                                                          for name in self.exact_names}
        self.positivity.create(xn)

    def compute_diagnostics(self):
        """Compute every field at the current state and time."""
        if self.velocity_projector is not None:
            self.velocity_projector.project()
        else:
            self.vars['velocity'].assign(self.dynamics.velocity)
        self.divergence_projector.project()
        if self.exact_projectors:
            known = exact_at(self.initcond, _time_value(self.t))
            for name, projector in self.exact_projectors.items():
                exact, error = self.vars[name + '_exact'], self.vars[name + '_error']
                if known:
                    projector.project()
                    error.assign(self.xn[name] - exact)
                else:
                    exact.assign(0.0)
                    error.assign(0.0)
        self.positivity.compute()


class AdvectionStatistics:
    """Statistics of the advection model (TODO-advection-model §4.5).

    Per quantity a:

    - energy_<a> = 1/2 int a . a (every quantity);
    - total_<a> = int a, min_<a>, max_<a> (0-forms and densities): the extrema are over the
      degrees of freedom of the quantity on all ranks, which for the Lagrange CG/DG elements are
      its nodal values (not the pointwise extrema of the polynomial);
    - l2error_<a> = || a - a_exact(t) || when the initial condition has an exact solution, NaN at
      times where it is not known (advection-deformation: only at t0 and t0 + T);
    - <dens>_cellmean_min/max, <dens>_cellmin_min/max (densities), from CellPositivity;
    - boundary_flux_<dens> (densities, natural faces): the outward flux through the natural faces,
      equal to the rate of loss of total_<dens> (AdvectionDynamics.boundary_flux).

    Args:
        spaces: the DeRhamComplex.
        quantities: the AdvectedQuantitySet.
        initcond: the AdvectionIC.
        nstat: number of statistics samples.
        dynamics: the AdvectionDynamics (for the boundary fluxes); None: no boundary fluxes.
    """

    def __init__(self, spaces, quantities, initcond, nstat, dynamics=None):
        from .positivity import CellPositivity
        self.spaces = spaces
        self.quantities = quantities
        self.initcond = initcond
        self.mesh = spaces.mesh
        self.has_exact = bool(getattr(initcond, 'has_exact_solution', False)) or initcond.exact_times() is not None
        names = []
        for name in quantities.varlist:
            names.append('energy_' + name)
            if name in quantities.scalar_names:
                names += ['total_' + name, 'min_' + name, 'max_' + name]
            if self.has_exact:
                names.append('l2error_' + name)
        self.dynamics = dynamics
        self.has_boundary = dynamics is not None and dynamics.boundary_measure is not None
        if self.has_boundary:
            names += ['boundary_flux_' + name for name in quantities.density_names]
        self.positivity = CellPositivity(spaces, quantities, quantities.density_names, spaces.dx)
        names += self.positivity.statistic_names()
        self.statistic_names = names
        self.statistics = {name: np.zeros(nstat) for name in names}

    def get_statistics_list(self):
        """The statistic names."""
        return self.statistic_names

    def get_statistics(self):
        """Dict name -> numpy array of the samples."""
        return self.statistics

    def initialize(self, varexpr):
        """Nothing to initialize."""
        return None

    def create_statistics(self, xn, t, coeff):
        """Build the integral forms of the state xn once (assembled at the current values of xn and t)."""
        self.xn = xn
        self.t = t
        dx = self.spaces.dx
        self.forms = {}
        for name in self.quantities.varlist:
            self.forms['energy_' + name] = 0.5 * inner(xn[name], xn[name]) * dx
            if name in self.quantities.scalar_names:
                self.forms['total_' + name] = xn[name] * dx
        self.error_forms = {}
        if self.has_exact:
            exact = _exact_solution(self.initcond, self.mesh, t)
            for name in self.quantities.varlist:
                difference = xn[name] - exact[name]
                self.error_forms['l2error_' + name] = inner(difference, difference) * dx
        self.flux_forms = {}
        if self.has_boundary:
            for name in self.quantities.density_names:
                # 0 for zero boundary data (no flux)
                self.flux_forms['boundary_flux_' + name] = self.dynamics.boundary_flux(name, xn[name], t)
        self.positivity.create(xn)

    def _dof_extrema(self, name):
        """(min, max) of the degrees of freedom of the quantity name, over all ranks."""
        from mpi4py import MPI
        values = np.asarray(self.xn[name].dat.data_ro).reshape(-1)
        comm = self.mesh.comm
        local_min = float(values.min()) if values.size else np.inf
        local_max = float(values.max()) if values.size else -np.inf
        return comm.allreduce(local_min, op=MPI.MIN), comm.allreduce(local_max, op=MPI.MAX)

    def compute_statistics(self, step, stat_step):
        """Assemble every statistic into sample stat_step."""
        for name, form in self.forms.items():
            self.statistics[name][stat_step] = assemble(form)
        for name in self.quantities.scalar_names:
            low, high = self._dof_extrema(name)
            self.statistics['min_' + name][stat_step] = low
            self.statistics['max_' + name][stat_step] = high
        for name, form in self.flux_forms.items():
            self.statistics[name][stat_step] = 0.0 if isinstance(form, int) else assemble(form)
        if self.error_forms:
            known = exact_at(self.initcond, _time_value(self.t))
            for name, form in self.error_forms.items():
                self.statistics[name][stat_step] = np.sqrt(max(assemble(form), 0.0)) if known else np.nan
        self.positivity.compute()
        for name, value in self.positivity.domain_extrema().items():
            self.statistics[name][stat_step] = value


class AdvectionModel(Model):
    """The advection model (``model.type: advection``): d a/dt + L_u a = 0 with a prescribed velocity.

    Args:
        parameters: the cfg dict.
        logger: the logger.
        has_dynamics_statistics: build the diagnostics and statistics.
        mesh: optional existing mesh (for example loaded from a checkpoint).

    Raises:
        ValueError: invalid cfg (see AdvectionConfig and the initial conditions), invalid boundary
            conditions (missing faces, essential faces), or velocity_mode: fixed with a
            time-dependent velocity.
    """

    def create_initcond(self, parameters):
        """The advection initial condition of parameters (dimswe.advection_initial_conditions)."""
        from .advection_initial_conditions import get_advection_initcond
        return get_advection_initcond(parameters, mesh=getattr(self, 'mesh', None))

    def __init__(self, parameters, logger, has_dynamics_statistics=True, mesh=None):
        from .meshes import get_mesh_and_spaces
        if mesh is not None:
            # the dimension of a loaded mesh decides the quantity forms
            parameters['mesh']['dim'] = mesh_dimension(parameters, mesh)
        self.mesh = mesh
        self.initcond = self.create_initcond(parameters)
        self.mesh, self.spaces = get_mesh_and_spaces(parameters, self.initcond, mesh=mesh)
        self.config = self.initcond.config
        self.boundary = self._boundary_config(parameters)
        self.velocity_mode = self._resolve_velocity_mode()
        self.quantities = AdvectedQuantitySet(self.spaces, self.config)
        self.dynamics = AdvectionDynamics(parameters, self.mesh, self.spaces, self.quantities, self.initcond,
                                          self.velocity_mode, logger, boundary=self.boundary)
        self.has_dynamics_statistics = has_dynamics_statistics
        if has_dynamics_statistics:
            nstat = parameters['timestepping']['num_steps'] // parameters['output']['stat_freq'] + 1
            self.statistics = AdvectionStatistics(self.spaces, self.quantities, self.initcond, nstat,
                                                  dynamics=self.dynamics)
            self.diagnostics = AdvectionDiagnostics(self.spaces, self.dynamics, self.initcond)

    def _boundary_config(self, parameters):
        """The boundary-condition config of the mesh (natural faces only), or None for a mesh without faces.

        Reuses the CF/LP parser (MetriplecticBCConfig): every face of the mesh needs a type, and
        essential faces are rejected (also by AdvectionConfig).

        Raises:
            ValueError: missing or unknown faces, essential faces, or boundary conditions on a
                fully periodic mesh.
        """
        from .metriplectic_bcs import MetriplecticBCConfig
        config = MetriplecticBCConfig.from_parameters(parameters, self.mesh, None)
        if not config.natural_faces:
            return None
        return config

    def _resolve_velocity_mode(self):
        """The velocity mode: 'auto' is 'fixed' for a steady velocity and 'aux' otherwise.

        Raises:
            ValueError: 'fixed' for a time-dependent velocity (it would be frozen at t0).
        """
        mode = self.config.velocity_mode
        steady = self.initcond.velocity_is_steady(self.mesh)
        if mode == 'auto':
            mode = 'fixed' if steady else 'aux'
        if mode == 'fixed' and not steady:
            raise ValueError("model.velocity_mode: fixed needs a steady velocity, but the velocity of "
                             + type(self.initcond).__name__ + " depends on time; use 'aux' or 'auto'")
        return mode

    def get_max_wavespeed(self):
        """The maximum speed of the velocity, for dt_type: cfl (see AdvectionDynamics.get_max_wavespeed).

        Raises:
            ValueError: a zero velocity (no CFL time step).
        """
        speed = self.dynamics.get_max_wavespeed()
        if not speed > 0:
            raise ValueError("dt_type: cfl needs a nonzero velocity; the advection velocity vanishes at its sample times")
        return speed

    def get_vector_variable_names(self):
        """Names of the fields with vector proxies, for plotting and workflows.

        The vector-proxy quantities and their exact-solution and error diagnostics
        ('<a>_exact', '<a>_error'), the aux velocity 'u' and the 'velocity' diagnostic.
        """
        names = list(self.quantities.vector_names)
        names += [name + suffix for name in self.quantities.vector_names for suffix in ('_exact', '_error')]
        return names + ['u', 'velocity']

    def initialize(self, xn, t, new_params=None):
        """Initialize the state from the initial condition at t0 and project the fixed velocity.

        Args:
            xn: dict name -> state (and aux) sub-Function.
            t: the time Constant (set to t0).
            new_params: optional new initial-condition parameters (profiles only).
        """
        if new_params is not None:
            self.initcond.set_params(new_params)
        t.assign(self.initcond.get_t0())
        varexpr = self.initcond.get_value(self.mesh, t)
        self.dynamics.initialize(xn, varexpr)
        if self.has_dynamics_statistics:
            self.diagnostics.initialize(varexpr)
            self.statistics.initialize(varexpr)
