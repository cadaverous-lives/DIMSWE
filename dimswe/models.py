"""Model factory and top-level model classes for DIMSWE.

This module provides ``get_model`` (the main entry point), the abstract ``Model``
base class, and two concrete subclasses:

- ``AdvDensH1Model``: the H1 curl-form advected-density model (CG velocity, mixed
  CG/DG densities, ``advdens-cf-h1`` type).
- ``MetriplecticModel``: metriplectic (Poisson + metric bracket) advected-density
  model for the CF and LP formulations (``metriplectic`` type).

``get_forcing_terms`` assembles the list of ``ForcingBase`` objects requested in
``model.forcing_terms``.
"""
from .hamiltonians import ThermalShallowWater_Hamiltonian_CF, ThermalShallowWater_Hamiltonian_LP
from .neural_hamiltonians import NeuralThermalShallowWater_Hamiltonian_CF, NeuralThermalShallowWater_Hamiltonian_LP
from .neural_physics import NeuralThreeWayPhysics
from .variables import ThermalShallowWaterVariables_CF_H1, MoistThermalShallowWaterVariables_CF_H1
from .variables import ThermalShallowWaterVariables_CF, MoistThermalShallowWaterVariables_CF
from .variables import ThermalShallowWaterVariables_LP, MoistThermalShallowWaterVariables_LP
from .statistics import AdvDensStatistics_CF_H1, AdvDensStatistics_CF, AdvDensStatistics_LP
from .diagnostics import AdvDensDiagnostics_CF_H1, AdvDensDiagnostics_CF, AdvDensDiagnostics_LP
from .dynamics import AdvDensCF_H1_Dynamics, MetriplecticDynamics
from .initial_conditions import get_advdens_initcond
from .meshes import get_mesh_and_spaces
from .poisson_brackets import CurlForm_AdvectedQuantities_Bracket, LiePoisson_AdvectedQuantities_Bracket
from .entropies import EmptyEntropy
from .dissipation import Hyperviscosity
from .physics import ThreeWayPhysics
from .transport_operators import DG1LimiterTransport
from .metriplectic_bcs import build_boundary_data
from .assembly import zero_bc_rows
from .dg_forms import UpwindSwitch

from firedrake import Constant, inner, assemble

LEARNED_HAMILTONIAN_SUFFIX = '-nn'


def split_hamiltonian_name(name):
    """Split model.hamiltonian into (analytic name, learned).

    'tswe-nn' and 'mtswe-nn' select the analytic 'tswe'/'mtswe' variables with a learned potential
    or internal energy (dimswe.neural_hamiltonians, plans/jax-nn-plan.md section 4).
    """
    if name.endswith(LEARNED_HAMILTONIAN_SUFFIX):
        return name[:-len(LEARNED_HAMILTONIAN_SUFFIX)], True
    return name, False


def thermal_shallow_water_hamiltonian(form, vars, spaces, parameters, initcond, learned):
    """Build the CF or LP thermal shallow-water Hamiltonian, analytic or with a learned energy.

    Args:
        form: 'cf' or 'lp'.
        vars: the variable set.
        spaces: the DIMSWE spaces.
        parameters: the configuration (the learned Hamiltonian reads its 'neural_hamiltonian' block).
        initcond: the initial condition (default reference scales of the learned Hamiltonian).
        learned: build ``NeuralThermalShallowWater_Hamiltonian_CF`` or ``_LP`` instead of the analytic class.
    """
    if form == 'cf':
        if learned:
            return NeuralThermalShallowWater_Hamiltonian_CF(vars, spaces, parameters, initcond)
        return ThermalShallowWater_Hamiltonian_CF(vars, spaces)
    if learned:
        return NeuralThermalShallowWater_Hamiltonian_LP(vars, spaces, parameters, initcond)
    return ThermalShallowWater_Hamiltonian_LP(vars, spaces)


def get_forcing_terms(parameters, vars, spaces, initcond):
    """Instantiate and return the list of forcing-term objects requested in ``model.forcing_terms``.

    Supported names are ``'hyperviscosity'``, ``'threewayphysics'``, ``'neuralthreewayphysics'``
    (learned rates, Firedrake main) and ``'dg1limiter'``.
    (The former ``'cgtransport'`` term is gone: the H1 dynamics transport the CG tracers of
    ``model.tracer_names`` themselves, and the CF/LP brackets transport all tracers.)

    Args:
        parameters: nested config dict.
        vars: variable-set object for the model.
        spaces: Firedrake spaces object.
        initcond: initial-condition object (passed to ``ThreeWayPhysics``).

    Returns:
        List of ``ForcingBase`` instances in the order given by ``model.forcing_terms``.
    """
    forcing_terms = []
    for forcing_term in parameters['model']['forcing_terms']:
        if forcing_term == 'hyperviscosity':
            forcing_terms.append(Hyperviscosity(parameters, vars, spaces))
        elif forcing_term == 'threewayphysics':
            forcing_terms.append(ThreeWayPhysics(parameters, vars, spaces, initcond))
        elif forcing_term == 'neuralthreewayphysics':
            forcing_terms.append(NeuralThreeWayPhysics(parameters, vars, spaces, initcond))
        elif forcing_term == 'dg1limiter':
            forcing_terms.append(DG1LimiterTransport(parameters, vars, spaces))
        else:
            raise ValueError("forcing term " + forcing_term + " is unknown")
    return forcing_terms

class Model():
    """Abstract base class for all DIMSWE time-dependent models.

    Thin delegation layer: every public method forwards to ``self.dynamics``
    (a ``Dynamics`` subclass), ``self.diagnostics`` or ``self.statistics``.
    Concrete subclasses (``AdvDensH1Model``, ``MetriplecticModel`` and
    ``dimswe.advection.AdvectionModel``) build those objects in their ``__init__``
    and may override ``create_initcond``.
    """

    def get_max_wavespeed(self):
        """Return the maximum wavespeed estimate from the dynamics object (used by dt_type: cfl).

        Raises:
            NotImplementedError: the model's dynamics provide no wave speed, so dt_type: cfl is
                not available for it.
        """
        if not hasattr(self.dynamics, 'get_max_wavespeed'):
            raise NotImplementedError("dt_type: cfl is not available for " + type(self).__name__
                                      + " (no maximum wave speed); use dt_type: direct")
        return self.dynamics.get_max_wavespeed()

    def set_timestep(self, dt):
        """Pass the time step to the forcing terms that depend on it (for example ThreeWayPhysics).

        run_model calls this after dt_type: cfl has computed the step, before the time stepper
        builds any rhs form; forcing terms without a ``set_timestep`` method are left unchanged.

        Args:
            dt: the time step (a positive float).
        """
        for term in getattr(self.dynamics, 'forcing_terms', []):
            if hasattr(term, 'set_timestep'):
                term.set_timestep(dt)

    def get_cfl_spacing(self, cell_spacing):
        """The length scale of dt_type: cfl, from the smallest cell spacing of the mesh.

        The default is the cell spacing itself (the convention of the advection model);
        high-order models may use a node spacing instead (see AdvDensModel).

        Args:
            cell_spacing: the smallest cell spacing (run_model.minimum_cell_spacing).

        Returns:
            The spacing in dt = cfl_const * spacing / max_wavespeed.
        """
        return cell_spacing

    def get_x_var(self, name):
        """Allocate and return a new state (x) variable Function and its sub/split views."""
        return self.dynamics.get_x_var(name)

    def get_full_var(self, name, split_x_and_aux=False):
        """Allocate and return a new full (state + auxiliary) variable Function and its views."""
        return self.dynamics.get_full_var(name, split_x_and_aux=split_x_and_aux)

    def get_aux_var(self, name):
        """Allocate and return a new auxiliary variable Function and its sub/split views."""
        return self.dynamics.get_aux_var(name)

    def get_coeff_var(self, name):
        """Allocate and return a new coefficient variable Function and its sub/split views."""
        return self.dynamics.get_coeff_var(name)

    def get_coeff_test_trial_vars(self):
        """Return test and trial functions for the coefficient space."""
        return self.dynamics.get_coeff_test_trial_vars()

    def get_x_spaces(self,):
        """Return the MixedFunctionSpace for the state variables."""
        return self.dynamics.get_x_spaces()

    def get_full_spaces(self):
        """Return the MixedFunctionSpace for the full (state + auxiliary) variables."""
        return self.dynamics.get_full_spaces()

    def get_aux_spaces(self):
        """Return the MixedFunctionSpace for the auxiliary variables."""
        return self.dynamics.get_aux_spaces()

    def get_coeff_spaces(self):
        """Return the MixedFunctionSpace for the model coefficients."""
        return self.dynamics.get_coeff_spaces()

    def get_t_var(self):
        """Return a new Firedrake Constant initialized to zero for the simulation time."""
        return Constant(0.)

    def has_aux(self):
        """Return True if the dynamics has auxiliary variables."""
        return self.dynamics.has_aux

    def has_coeff(self):
        """Return True if the dynamics has optimizable model coefficients."""
        return self.dynamics.has_coeff

    def get_x_test_vars(self):
        """Return a dict of test functions for the state variables."""
        return self.dynamics.get_x_test_vars()

    def get_x_trial_vars(self):
        """Return a dict of trial functions for the state variables."""
        return self.dynamics.get_x_trial_vars()

    def get_full_test_vars(self, split_x_and_aux=False):
        """Return a dict of test functions for the full (state + auxiliary) variables."""
        return self.dynamics.get_full_test_vars(split_x_and_aux=split_x_and_aux)

    def get_full_trial_vars(self, split_x_and_aux=False):
        """Return a dict of trial functions for the full (state + auxiliary) variables."""
        return self.dynamics.get_full_trial_vars(split_x_and_aux=split_x_and_aux)

    def get_aux_test_vars(self):
        """Return a dict of test functions for the auxiliary variables."""
        return self.dynamics.get_aux_test_vars()

    def get_aux_trial_vars(self):
        """Return a dict of trial functions for the auxiliary variables."""
        return self.dynamics.get_aux_trial_vars()

    def compute_aux_expressions(self, xk_sub, t, coeff_sub, xhats, terms='all'):
        """Populate auxiliary-variable weak-form expressions via the dynamics object."""
        return self.dynamics.compute_aux_expressions(xk_sub, t, coeff_sub, xhats, terms=terms)

    def compute_q_expressions(self, xk_sub, aux, t, coeff_sub, xhats, terms='all'):
        """Populate Hamiltonian-flux (q) weak-form expressions via the dynamics object."""
        return self.dynamics.compute_q_expressions(xk_sub, t, coeff_sub, xhats, terms=terms)

    def compute_dfdx_expressions(self, xk_sub, aux, t, coeff_sub, xhats, terms='all'):
        """Populate Hamiltonian-derivative (dH/dx) weak-form expressions via the dynamics object."""
        return self.dynamics.compute_dfdx_expressions(xk_sub, t, coeff_sub, xhats, terms=terms)

    def rhs(self, xk_split, t, coeff_split, xhat_subs, terms='all'):
        """Assemble and return the right-hand-side UFL form via the dynamics object."""
        return self.dynamics.rhs(xk_split, t, coeff_split, xhat_subs, terms=terms)

    def get_x_var_list(self):
        """Return the list of state variable names."""
        return self.dynamics.get_x_var_list()

    def get_full_var_list(self):
        """Return the list of full (state + auxiliary) variable names."""
        return self.dynamics.get_full_var_list()

    def get_coeff_list(self):
        """Return the list of coefficient variable names."""
        return self.dynamics.get_coeff_list()

    def get_q_aux_var_list(self, terms='all'):
        """Return the list of Hamiltonian-flux auxiliary variable names."""
        return self.dynamics.get_q_aux_var_list(terms=terms)

    def get_dfdx_aux_var_list(self, terms='all'):
        """Return the list of Hamiltonian-derivative auxiliary variable names."""
        return self.dynamics.get_dfdx_aux_var_list(terms=terms)

    def get_aux_var_list(self, terms='all'):
        """Return the combined list of all auxiliary variable names."""
        return self.dynamics.get_aux_var_list(terms=terms)

    def set_coeffs(self, parameters, coeff_sub):
        """Set coefficient values from parameters into the coefficient Functions."""
        self.dynamics.set_coeffs(parameters, coeff_sub)

    def create_diagnostics(self, xn_sub, t, coeff):
        """Create the diagnostic forms from the current state."""
        self.diagnostics.create_diagnostics(xn_sub, t, coeff)

    def create_statistics(self, xn_sub, t, coeff):
        """Create the statistics forms from the current state."""
        self.statistics.create_statistics(xn_sub, t, coeff)

    def compute_diagnostics(self):
        """Assemble and store all diagnostic values."""
        self.diagnostics.compute_diagnostics()

    def compute_statistics(self, step, stat_step):
        """Assemble and store statistics at the given time step index."""
        self.statistics.compute_statistics(step, stat_step)

    def get_diagnostics_list(self):
        """Return the list of diagnostic variable names."""
        return self.diagnostics.get_diagnostics_list()

    def get_statistics_list(self):
        """Return the list of statistics variable names."""
        return self.statistics.get_statistics_list()

    def get_statistics(self):
        """Return the assembled statistics values."""
        return self.statistics.get_statistics()

    def get_diagnostics(self):
        """Return the assembled diagnostics values."""
        return self.diagnostics.get_diagnostics()

    def create_initcond(self, parameters):
        """Create the initial condition object this model uses for the given parameters.

        Each model class chooses the family of initial conditions it supports. This is also used to
        rebuild the initial condition with different parameters, for example symbolic parameter
        values in dimswe.optimize_common.ParametricInitialCondition.
        """
        raise NotImplementedError

    def get_initial_expressions(self, parameters, t):
        """Return the initial-condition expressions for the given parameters, and set t to t0.

        A fresh initial condition is created from parameters, so the model's own initial condition
        (and the forcing-term data it was initialized with) is left unchanged.
        """
        initcond = self.create_initcond(parameters)
        t.assign(initcond.get_t0())
        return initcond.get_value(self.mesh, t)

    def initial_state_expressions(self, varexpr):
        """The expressions the prognostic state is projected from, given initial-condition ones.

        For the CF and LP models with ``spatial-discretization.well_balanced_init`` (the default)
        and a topography, h and the densities S, Qv, Qc, Qr are rebalanced against the model's
        discrete topography (``variables.well_balanced_expressions``), as in ``initialize``; the
        other models return varexpr unchanged. Paths that project initial-condition expressions
        themselves (``ParametricInitialCondition``, ``workflows.opt_helpers.project_initial_state``)
        use this so they match ``initialize``. The model must be initialized first.

        Args:
            varexpr: dict of initial-condition expressions (``get_initial_expressions``).

        Returns:
            dict of expressions.
        """
        if hasattr(self.dynamics, 'initial_expressions'):
            return self.dynamics.initial_expressions(varexpr)
        return varexpr

    def initial_projection_parameters(self, varexpr):
        """PETSc options per state variable for the initial projections of varexpr (as in
        ``initialize``); empty unless the initialization is rebalanced, when h and the rescaled
        densities are solved directly.

        Args:
            varexpr: dict of initial-condition expressions (``get_initial_expressions``).
        """
        if hasattr(self.dynamics, 'initial_projection_parameters'):
            return self.dynamics.initial_projection_parameters(varexpr)
        return {}

    def initialize(self, xn, t, new_params=None):
        """Initialize the model state from the initial condition.

        Args:
            xn: list of Firedrake Functions to initialize (state vector).
            t: Firedrake Constant for the simulation time; set to ``t0``.
            new_params: optional dict of new initial-condition parameters; if given,
                the initial condition is updated before projecting the values.
        """
        if not(new_params is None):
            self.initcond.set_params(new_params)
        t.assign(self.initcond.get_t0())
        varexpr = self.initcond.get_value(self.mesh, t)
        self.dynamics.initialize(xn, varexpr)
        self.apply_essential_bcs(xn)
        if self.has_dynamics_statistics:
            self.diagnostics.initialize(varexpr)
            self.statistics.initialize(varexpr)

    def get_essential_bcs(self):
        """Homogeneous DirichletBCs of the essential walls on the x space (empty list without them).

        The time steppers impose them on the stage solves (TODO-diff-forms step 8). Models without
        essential faces (all but CF with walls) return an empty list.
        """
        return list(getattr(self, '_essential_bcs', []))

    def get_essential_aux_bcs(self):
        """Homogeneous DirichletBCs of the essential walls on the aux space (empty list without them).

        For CF walls these constrain the mass flux F = dH/dv (F . n = 0); the time steppers impose
        them on the aux solves.
        """
        return list(getattr(self, '_essential_aux_bcs', []))

    def apply_essential_bcs(self, xn):
        """Set the constrained (wall) entries of the state xn to zero (no-op without essential walls).

        xn is a dict of state sub-functions (as passed to initialize) or a list whose first entry
        is the x-space Function. The initial state then satisfies v . n = 0 on the walls exactly,
        which the constrained stage increments preserve.
        """
        bcs = self.get_essential_bcs()
        if not bcs:
            return
        if isinstance(xn, dict):
            # the sub-function of the constrained variable shares its values with the mixed
            # Function, and the BC nodes index into it (the BCs are homogeneous, so zeroing the
            # nodes is the same as applying them)
            target = xn[self._essential_variable]
            for bc in bcs:
                target.dat.data_with_halos[bc.nodes] = 0.0
        else:
            zero_bc_rows(xn[0], bcs)

    def norm(self, v):
        """Return the ``L^2`` norm of a Firedrake Function ``v`` using ``spaces.dx``."""
        expr = inner(v,v)*self.spaces.dx
        return assemble(expr)**(1./2.)

    #def restart(self, xn, x0, t, t0):
    #    t.assign(t0)
    #    xn[0].assign(x0[0])
        #if len(xn) > 1:
        #    xn[1].assign(x0[1])
#DIAGNOSTICS AND STATISTICS NEED TO BE RESET ALSO
#ALONG WITH ANY MODEL CONSTANTS/COEFFICIENTS...

    def get_x_size(self):
        """Return the total number of degrees of freedom in the state vector."""
        return self.dynamics.get_x_size()

    def get_coeff_size(self):
        """Return the total number of optimizable coefficient degrees of freedom."""
        return self.dynamics.get_coeff_size()

    def get_coeff_bounds(self):
        """Return lower and upper bounds for the optimizable coefficients as numpy arrays."""
        return self.dynamics.get_coeff_bounds()

    def get_ic_bounds(self):
        """Return lower and upper bounds for the initial-condition parameters as numpy arrays."""
        return self.dynamics.get_ic_bounds()

    def get_coeff_scaling_factors(self):
        """Return characteristic scaling factors for the optimizable coefficients."""
        return self.dynamics.get_coeff_scaling_factors()

    # --- network weights and the parameter vector [scalar coefficients, network weights] ---

    def has_network_weights(self):
        """Return True if any component trains network weights (dimswe.ml)."""
        return self.dynamics.has_network_weights()

    def has_parameters(self):
        """Return True if there are scalar coefficients or network weights to optimize."""
        return self.dynamics.has_parameters()

    def get_network_weights(self):
        """Return the network weights Functions (vector Real spaces), in parameter order."""
        return self.dynamics.get_network_weights()

    def get_network_weight_names(self):
        """Return '<owner>.<name>' labels of the network weights, in parameter order."""
        return self.dynamics.get_network_weight_names()

    def get_networks(self):
        """Return the network of each weights Function (None if unknown), in parameter order."""
        return self.dynamics.get_networks()

    def get_network_weight_directions(self):
        """Return the tangent / Hessian direction Functions of the network weights."""
        return self.dynamics.get_network_weight_directions()

    def set_numpy_weight_directions(self, values):
        """Set the weight directions from one 1-D array (None zeroes them)."""
        self.dynamics.set_numpy_weight_directions(values)

    def get_weights_size(self):
        """Return the total number of network weights."""
        return self.dynamics.get_weights_size()

    def get_numpy_weights(self):
        """Return all network weights as one 1-D numpy array (the same on every rank)."""
        return self.dynamics.get_numpy_weights()

    def set_numpy_weights(self, values):
        """Set all network weights from one 1-D numpy array (layout of get_numpy_weights)."""
        self.dynamics.set_numpy_weights(values)

    def get_parameter_size(self):
        """Return the length of the parameter vector (scalar coefficients, then network weights)."""
        return self.dynamics.get_parameter_size()

    def get_parameter_bounds(self):
        """Return (lb, ub) for the parameter vector; network weights are unbounded."""
        return self.dynamics.get_parameter_bounds()

    def get_parameter_scaling_factors(self):
        """Return scaling factors for the parameter vector; network weights use 1."""
        return self.dynamics.get_parameter_scaling_factors()

class AdvDensModel(Model):
    """Shared base of the thermal shallow-water models (H1, CF and LP; dry and moist).

    Provides the time-step scale of ``timestepping.dt_type: cfl``: the fastest characteristic
    speed ``|v| + sqrt(S)`` of the initial condition (dimswe.wavespeeds) and the node spacing
    ``cell spacing / order`` of the order-r spaces. Subclasses set ``initcond``, ``mesh`` and
    ``spaces``.
    """

    def get_max_wavespeed(self):
        """The maximum of ``|v| + sqrt(S)`` of the initial condition at t0, sampled at DG nodes (all ranks).

        run_model calls this before the model is initialized, so the wave speed is evaluated from
        the initial-condition expressions (as for the advection model), not from the state. The
        time step is fixed for the whole run, so cfl_const should leave room for faster flow later.

        Returns:
            The maximum wave speed (a float).

        Raises:
            ValueError: the initial condition has no thermal shallow-water fields (the
                compressible-Euler Riemann problems), or the speed is not positive.
        """
        from .wavespeeds import max_thermal_shallow_water_wavespeed
        state = self.initcond.get_value(self.mesh, Constant(self.initcond.get_t0()))
        return max_thermal_shallow_water_wavespeed(state, self.mesh, self.spaces.dim, self.spaces.order)

    def get_cfl_spacing(self, cell_spacing):
        """The node spacing cell_spacing / spatial-discretization.order (the hyperviscosity's delta).

        Args:
            cell_spacing: the smallest cell spacing (run_model.minimum_cell_spacing).

        Returns:
            The spacing in dt = cfl_const * spacing / max_wavespeed.
        """
        from .wavespeeds import node_spacing
        return node_spacing(cell_spacing, self.spaces.order)


class AdvDensH1Model(AdvDensModel):
    """H1 curl-form advected-density model (``model.type: advdens-cf-h1``).

    Builds a model with a CG velocity and CG/DG density fields using
    ``AdvDensCF_H1_Dynamics``.  Supports the ``tswe`` and ``mtswe`` Hamiltonians.

    Args:
        parameters: nested config dict.
        logger: Python logger for the dynamics object.
        has_dynamics_statistics: if True, create diagnostics and statistics objects.
        mesh: optional existing Firedrake mesh to reuse instead of building a new one.
    """
    def create_initcond(self, parameters):
        """Advected-density initial conditions (shallow water and moist shallow water)."""
        return get_advdens_initcond(parameters)

    def __init__(self, parameters, logger, has_dynamics_statistics=True, mesh=None):
        """Initialize the H1 curl-form advected-density model from parameters."""
        if split_hamiltonian_name(parameters['model']['hamiltonian'])[1]:
            raise ValueError("hamiltonian " + parameters['model']['hamiltonian'] + " needs projected functional "
                             "derivatives, which model.type advdens-cf-h1 does not have; use model.type metriplectic")
        for key in ('tracer_degrees', 'tracer_complexes', 'boundary_conditions'):
            if parameters['model'].get(key):
                raise ValueError("model." + key + " is only supported by the metriplectic (CF/LP) models, "
                                 "not by advdens-cf-h1")
        if (parameters.get('spatial-discretization') or {}).get('well_balanced_init'):
            # the H1 dynamics keeps its own CG topography and continuous densities; the
            # well-balanced initialization is derived for the DG densities of the CF/LP models
            raise ValueError("spatial-discretization.well_balanced_init is only supported by the "
                             "metriplectic (CF/LP) models, not by advdens-cf-h1")
        self.initcond = self.create_initcond(parameters)
        self.mesh, self.spaces = get_mesh_and_spaces(parameters, self.initcond, mesh=mesh)

        if parameters['model']['hamiltonian'] == 'tswe':
            vars = ThermalShallowWaterVariables_CF_H1(self.spaces, parameters['model']['tracer_names'], parameters['model']['dg_tracer_names'])
            hamiltonian = ThermalShallowWater_Hamiltonian_CF(vars, self.spaces)
        elif parameters['model']['hamiltonian'] == 'mtswe':
            vars = MoistThermalShallowWaterVariables_CF_H1(self.spaces, parameters['model']['tracer_names'], parameters['model']['dg_tracer_names'])
            hamiltonian = ThermalShallowWater_Hamiltonian_CF(vars, self.spaces)
        else:
            raise ValueError("hamiltonian " + parameters['model']['hamiltonian'] + " is unknown")

        self.has_dynamics_statistics=has_dynamics_statistics
        if has_dynamics_statistics:
            self.statistics = AdvDensStatistics_CF_H1(self.spaces, hamiltonian, vars, self.initcond, parameters['timestepping']['num_steps'] // parameters['output']['stat_freq'] + 1)
            self.diagnostics = AdvDensDiagnostics_CF_H1(self.spaces, hamiltonian, vars, self.initcond, parameters['mesh']['dim'])
        forcing_terms = get_forcing_terms(parameters, vars, self.spaces, self.initcond)
        self.dynamics = AdvDensCF_H1_Dynamics(parameters, self.mesh, self.spaces, vars, hamiltonian, forcing_terms, logger)

class MetriplecticModel(AdvDensModel):
    """Metriplectic advected-density model (``model.type: metriplectic``).

    Builds a model with a Poisson bracket (CF or LP, chosen by ``model.poisson_bracket``)
    and an empty metric bracket via ``MetriplecticDynamics``.  Supports the ``tswe``
    and ``mtswe`` Hamiltonians with either ``cf`` or ``lp`` Poisson brackets, and their
    learned-energy versions ``tswe-nn`` and ``mtswe-nn`` (``neural_hamiltonian`` block).

    Args:
        parameters: nested config dict.
        logger: Python logger for the dynamics object.
        has_dynamics_statistics: if True, create diagnostics and statistics objects.
        mesh: optional existing Firedrake mesh to reuse instead of building a new one.
    """
    def create_initcond(self, parameters):
        """Advected-density initial conditions for the advected-density Hamiltonians."""
        if split_hamiltonian_name(parameters['model']['hamiltonian'])[0] in ['tswe', 'mtswe', 'ce']:
            return get_advdens_initcond(parameters)
        raise ValueError("no initial conditions for hamiltonian " + parameters['model']['hamiltonian'])

    def __init__(self, parameters, logger, has_dynamics_statistics=True, mesh=None):
        """Initialize the metriplectic advected-density model from parameters."""
        self.initcond = self.create_initcond(parameters)
        self.mesh, self.spaces = get_mesh_and_spaces(parameters, self.initcond, mesh=mesh)

#EVENTUALLY GENERALIZE THIS TO CF OR LP VARIABLES WITH ARBITRARY ADVECTED QUANTITIES
#THEN ADVS DENS IS JUST A SPECIAL CASE
#BUT FOR NOW THIS WORKS

        # Optional form degrees and 2D complexes of the tracers (TODO-diff-forms §3), and the
        # dimension of the mesh (1D, 2D or 3D; set by get_mesh_and_spaces).
        tracer_forms = {'tracer_degrees': parameters['model'].get('tracer_degrees') or {},
                        'tracer_complexes': parameters['model'].get('tracer_complexes') or {},
                        'dim': parameters['mesh']['dim']}
        # tswe-nn / mtswe-nn: the same variables, with a learned potential or internal energy
        hamiltonian_name, learned = split_hamiltonian_name(parameters['model']['hamiltonian'])
        if parameters['model']['poisson_bracket'] == 'cf':
            if hamiltonian_name == 'tswe':
                vars = ThermalShallowWaterVariables_CF(self.spaces, parameters['model']['tracer_names'], **tracer_forms)
            elif hamiltonian_name == 'mtswe':
                vars = MoistThermalShallowWaterVariables_CF(self.spaces, parameters['model']['tracer_names'], **tracer_forms)
            else:
                raise ValueError("hamiltonian " + parameters['model']['hamiltonian'] + " is unknown")
            hamiltonian = thermal_shallow_water_hamiltonian('cf', vars, self.spaces, parameters, self.initcond, learned)
            bracket_cls = CurlForm_AdvectedQuantities_Bracket
        elif parameters['model']['poisson_bracket'] == 'lp':
            if hamiltonian_name == 'tswe':
                vars = ThermalShallowWaterVariables_LP(self.spaces, parameters['model']['tracer_names'], **tracer_forms)
            elif hamiltonian_name == 'mtswe':
                vars = MoistThermalShallowWaterVariables_LP(self.spaces, parameters['model']['tracer_names'], **tracer_forms)
            else:
                raise ValueError("hamiltonian " + parameters['model']['hamiltonian'] + " is unknown")
            hamiltonian = thermal_shallow_water_hamiltonian('lp', vars, self.spaces, parameters, self.initcond, learned)
            bracket_cls = LiePoisson_AdvectedQuantities_Bracket
        else:
            raise ValueError("poisson bracket " + parameters['model']['poisson_bracket'] + " is unknown")
        # Natural boundary conditions on non-periodic meshes (None when fully periodic), with data
        # from the model's initial condition (TODO-diff-forms §1.6).
        self.boundary = build_boundary_data(parameters, self.mesh, self.initcond, vars, hamiltonian)
        poisson_brackets = [bracket_cls(self.spaces, vars, parameters, boundary=self.boundary), ]

#ADD METRIC BRACKET STUFF
        entropy = EmptyEntropy()
        metric_brackets = []

        self.has_dynamics_statistics=has_dynamics_statistics
        if has_dynamics_statistics:
            if parameters['model']['poisson_bracket'] == 'cf' and hamiltonian_name in ['tswe', 'mtswe', 'ce']:
                self.statistics = AdvDensStatistics_CF(self.spaces, hamiltonian, vars, self.initcond, parameters['timestepping']['num_steps'] // parameters['output']['stat_freq'] + 1,
                                                       boundary=self.boundary, alpha_s=UpwindSwitch.from_parameters(parameters['spatial-discretization']))
                self.diagnostics = AdvDensDiagnostics_CF(self.spaces, hamiltonian, vars, self.initcond, parameters['mesh']['dim'], boundary=self.boundary)
            elif parameters['model']['poisson_bracket'] == 'lp' and hamiltonian_name in ['tswe', 'mtswe', 'ce']:
                self.statistics = AdvDensStatistics_LP(self.spaces, hamiltonian, vars, self.initcond, parameters['timestepping']['num_steps'] // parameters['output']['stat_freq'] + 1,
                                                       boundary=self.boundary, alpha_s=UpwindSwitch.from_parameters(parameters['spatial-discretization']))
                self.diagnostics = AdvDensDiagnostics_LP(self.spaces, hamiltonian, vars, self.initcond, parameters['mesh']['dim'], boundary=self.boundary)
        forcing_terms = get_forcing_terms(parameters, vars, self.spaces, self.initcond)
        self.dynamics = MetriplecticDynamics(parameters, self.mesh, self.spaces, vars, poisson_brackets, metric_brackets, hamiltonian, entropy, forcing_terms, logger)
        # Essential walls (CF only, TODO-diff-forms step 8): v . n = 0 on the x space and
        # F . n = 0 on the aux space (F = dH/dv), both homogeneous, imposed by the time steppers.
        if self.boundary is not None and self.boundary.has_essential:
            momentum = vars.momentum
            self._essential_variable = momentum.name
            self._essential_bcs = self.boundary.essential_bcs(self.dynamics.xspace, self.dynamics.xvarlist.index(momentum.name))
            self._essential_aux_bcs = []
            if momentum.dfdx_name in self.dynamics.auxvarlist:
                self._essential_aux_bcs = self.boundary.essential_bcs(self.dynamics.auxspace,
                                                                      self.dynamics.auxvarlist.index(momentum.dfdx_name))


def get_model(parameters, logger, has_dynamics_statistics=True, mesh=None):
    """Construct a model from parameters.

    If mesh is given it is reused instead of building a new mesh (for example the mesh loaded from a
    truth checkpoint), which makes functions loaded from that checkpoint directly usable by the model.
    model.type 'elliptic' returns a time-invariant dimswe.elliptic.EllipticProblem (see run_model.py).
    """
    if parameters['model']['type'] == 'advdens-cf-h1':
        return AdvDensH1Model(parameters, logger, has_dynamics_statistics=has_dynamics_statistics, mesh=mesh)
    elif parameters['model']['type'] == 'metriplectic':
        return MetriplecticModel(parameters, logger, has_dynamics_statistics=has_dynamics_statistics, mesh=mesh)
    elif parameters['model']['type'] == 'advection':
        # Linear advection of k-forms with a prescribed velocity (TODO-advection-model.md).
        # Imported here: dimswe.advection imports this module (for Model).
        from .advection import AdvectionModel
        return AdvectionModel(parameters, logger, has_dynamics_statistics=has_dynamics_statistics, mesh=mesh)
    elif parameters['model']['type'] == 'elliptic':
        # Time-invariant Hodge Laplacian problem (TODO-elliptic); has_dynamics_statistics does not
        # apply. Imported here so the time-dependent models do not depend on the elliptic modules.
        from .elliptic import EllipticProblem
        return EllipticProblem(parameters, logger, mesh=mesh)
    elif parameters['model']['type'] == 'elliptic-eigen':
        # Time-invariant Hodge Laplacian eigenproblem (TODO-elliptic §4.11).
        from .elliptic_eigen import HodgeLaplacianEigenproblem
        return HodgeLaplacianEigenproblem(parameters, logger, mesh=mesh)
    else:
        raise ValueError("model type" + parameters['model']['type'] + " is unknown")

#THESE ARE ALL JUST EXAMPLES OF METRIPLECTIC MODEL
#MERGE THEM IN EVENTUALLY


# class MaxwellModel(Model):
#     def __init__(self, parameters, logger):
#         self.initcond = get_maxwell_initcond(parameters)
#         self.mesh, self.spaces = get_mesh_and_spaces(parameters, self.initcond)
#
#         vars = MaxwellVariables(self.spaces)
#         poisson_brackets = [MaxwellBracket(self.spaces),]
#         metric_brackets = []
#         entropy = SimpleEntropy(self.spaces, vars)
#         hamiltonian = Maxwell_Hamiltonian(vars)
#         forcing_terms = get_forcing_terms(parameters, vars, self.spaces, self.initcond)
#
#         self.statistics = MaxwellStatistics(self.spaces, hamiltonian, parameters['num_steps'] // parameters['stat_freq'] + 1)
#         self.diagnostics = MaxwellDiagnostics(self.spaces)
#         self.dynamics =  MetriplecticDynamics(self.mesh, self.spaces, vars, poisson_brackets, metric_brackets, hamiltonian, entropy, forcing_terms, logger)

# class ScalarWaveModel(Model):
#     def __init__(self, parameters, logger):
#         self.initcond = get_maxwell_initcond(parameters)
#         self.mesh, self.spaces = get_mesh_and_spaces(parameters, self.initcond)
#
#         vars = ScalarWaveVariables(self.spaces)
#         poisson_brackets = [ScalarWaveBracket(self.spaces),]
#         metric_brackets = []
#         entropy = SimpleEntropy(self.spaces, vars)
#         hamiltonian = ScalarWave_Hamiltonian(vars)
#         forcing_terms = get_forcing_terms(parameters, vars, self.spaces, self.initcond)
#
#         self.statistics = ScalarWaveStatistics(self.spaces, hamiltonian, parameters['num_steps'] // parameters['stat_freq'] + 1)
#         self.diagnostics = ScalarWaveDiagnostics(self.spaces)
#         self.dynamics =  MetriplecticDynamics(self.mesh, self.spaces, vars, poisson_brackets, metric_brackets, hamiltonian, entropy, forcing_terms, logger)
#
# class EulerMaxwellModel(Model):
#     def __init__(self, parameters, logger):
#         self.initcond = get_maxwell_initcond(parameters)
#         self.mesh, self.spaces = get_mesh_and_spaces(parameters, self.initcond)
#
#         vars = EulerMaxwellVariables(self.spaces)
#         #MORE ARGUMENTS HERE LIKELY!
#         poisson_brackets = [LiePoisson_Bracket(self.spaces), MaxwellBracket(self.spaces),]
#         metric_brackets = []
#         entropy = SimpleEntropy(self.spaces, vars)
#         hamiltonian = EulerMaxwell_Hamiltonian(vars)
#         forcing_terms = get_forcing_terms(parameters, vars, self.spaces, self.initcond)
#
#         self.statistics = EulerMaxwellStatistics(self.spaces, hamiltonian, parameters['num_steps'] // parameters['stat_freq'] + 1)
#         self.diagnostics = EulerMaxwellDiagnostics(self.spaces)
#         self.dynamics =  MetriplecticDynamics(self.mesh, self.spaces, vars, poisson_brackets, metric_brackets, hamiltonian, entropy, forcing_terms, logger)
