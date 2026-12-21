"""Dynamics classes that assemble brackets, Hamiltonians, and forcings into evolution equations.

This module provides the top-level objects consumed by the time-stepping layer.  A
dynamics object owns the full mixed function space (state variables plus auxiliary
variables), handles coefficient management, and exposes ``rhs`` / ``linear_rhs``
methods that the time stepper calls at each stage.

``Dynamics`` – abstract base class providing space and variable bookkeeping:
mixed-space construction, test/trial function factories, coefficient accessors, and
helpers consumed by the time stepper (``get_x_var``, ``get_full_var``, etc.).

``AdvDensCF_H1_Dynamics`` – the H1 (CG velocity) curl-form formulation for advected
densities.  Assembles the vorticity/rotation flux term directly (without a Poisson
bracket object) and delegates to a list of forcing terms.  ``linear_rhs`` raises
``NotImplementedError``.

``MetriplecticDynamics`` – the metriplectic (CF or LP) formulation.  Holds lists of
Poisson brackets, metric brackets, a Hamiltonian, and an entropy functional, plus
forcing terms.  Auxiliary variables from all components are merged into a single mixed
auxiliary space.  ``linear_rhs`` raises ``NotImplementedError``.
"""
from .hamiltonians import ThermalShallowWater_Hamiltonian_CF
from firedrake import Function, inner, div, grad, dot, Constant, split, TrialFunction, TrialFunctions, TestFunction, TestFunctions, MixedFunctionSpace
from .ufl_helpers import skewgrad, curl2D, rot2D
from .variables import (WELL_BALANCED_DENSITIES, WELL_BALANCED_PROJECTION, changes_with_balancing,
                        well_balanced_expressions)

import numpy as np
import scipy as sp

def _owner_has_coeff(owner):
    """Return True if a parameter owner has scalar coefficients (False for non-operators)."""
    has_coeff = getattr(owner, 'has_coeff', None)
    return bool(has_coeff()) if callable(has_coeff) else False


def _owner_network_weights(owner):
    """Return the (name, Function) network weights of a parameter owner ([] for non-operators)."""
    get_network_weights = getattr(owner, 'get_network_weights', None)
    return list(get_network_weights()) if callable(get_network_weights) else []


def _owner_networks(owner):
    """Return {weights name: network} of a parameter owner ({} if it does not say).

    An owner can list them with get_networks(); an owner with a single weights Function and a
    ``network`` attribute (the learned components) is understood without it.
    """
    get_networks = getattr(owner, 'get_networks', None)
    if callable(get_networks):
        return dict(get_networks())
    weights = _owner_network_weights(owner)
    network = getattr(owner, 'network', None)
    if len(weights) == 1 and network is not None:
        return {weights[0][0]: network}
    return {}


def _owner_label(owner):
    """A label for a parameter owner: its parameter-block name, or its class name."""
    return getattr(owner, 'name', None) or type(owner).__name__


def _real_size(weights):
    """Number of entries of a (vector) Real-space weights Function."""
    return int(np.prod(weights.ufl_shape, dtype=int))


class Dynamics():
    """Abstract base providing function-space and variable bookkeeping for dynamics objects.

    Concrete subclasses must populate the following attributes before any accessor is
    called (typically in ``__init__``):

    Attributes:
        xspacelist: list of Firedrake ``FunctionSpace`` objects for the state variables.
        xvarlist: list of state variable name strings.
        auxspacelist: list of Firedrake ``FunctionSpace`` objects for auxiliary variables.
        auxvarlist: list of auxiliary variable name strings.
        fullspacelist: ``xspacelist + auxspacelist``.
        fullvarlist: ``xvarlist + auxvarlist``.
        coeffspacelist: list of Firedrake ``FunctionSpace`` objects for optimizable
            coefficients.
        coefflist: list of coefficient name strings.
        has_aux: ``True`` if ``auxspacelist`` is non-empty.
        has_coeff: ``True`` if ``coeffspacelist`` is non-empty.
        xspace: ``MixedFunctionSpace`` over ``xspacelist`` (or ``None``).
        auxspace: ``MixedFunctionSpace`` over ``auxspacelist`` (or ``None``).
        fullspace: ``MixedFunctionSpace`` over ``fullspacelist`` (or ``None``).
        coeffspace: ``MixedFunctionSpace`` over ``coeffspacelist`` (or ``None``).
        x_size: dimension of ``xspace``.
        forcing_terms: list of ``ForcingBase`` objects used by ``set_coeffs`` and
            ``get_coeff_bounds`` / ``get_coeff_scaling_factors``.
    """

    def get_x_var(self, varname):
        """Allocate a new state Function and return split sub-functions.

        Args:
            varname: string label passed to the Firedrake ``Function`` constructor.

        Returns:
            A tuple ``(x, x_sub, x_split)`` where ``x`` is the monolithic
            ``MixedFunctionSpace`` Function, ``x_sub`` maps variable names to
            ``x.sub(i)`` (for assignment), and ``x_split`` maps variable names to
            UFL ``split(x)[i]`` (for form assembly).  Returns ``(None, {}, {})``
            when ``xspace`` is ``None``.
        """

        if not (self.xspace is None):
            x = Function(self.xspace, name=varname)
            x_sub = {}
            x_split = {}
            splitx = split(x)
            for i,var in enumerate(self.xvarlist):
                x_sub[var] = x.sub(i)
                x_split[var] = splitx[i]

            return x, x_sub, x_split

        else:
            return None, {}, {}



    def get_full_var(self, varname, split_x_and_aux=False):
        """Allocate a new full (state + aux) Function and return split sub-functions.

        Args:
            varname: string label for the Firedrake Function.
            split_x_and_aux: if ``True``, allocate separate Functions for the state
                and auxiliary blocks and return them as a two-element list; if
                ``False`` (default), allocate a single monolithic Function over the
                full space.

        Returns:
            A tuple ``(funcs, sub, split_vars)`` where ``funcs`` is a list of one
            or two Firedrake Functions, ``sub`` maps all variable names to
            ``.sub(i)`` views, and ``split_vars`` maps all variable names to UFL
            split components.  Returns ``(None, {}, {})`` when ``fullspace`` is
            ``None``.
        """

        if not (self.fullspace is None):
            if split_x_and_aux:
                x = Function(self.xspace, name=varname)
                x_sub = {}
                x_split = {}
                splitx = split(x)
                for i,var in enumerate(self.xvarlist):
                    x_sub[var] = x.sub(i)
                    x_split[var] = splitx[i]
                if self.has_aux:
                    aux = Function(self.auxspace, name=varname)
                    aux_sub = {}
                    aux_split = {}
                    splitaux = split(aux)
                    for i,var in enumerate(self.auxvarlist):
                        aux_sub[var] = aux.sub(i)
                        aux_split[var] = splitaux[i]
                else:
                    aux = None
                    aux_sub = {}
                    aux_split = {}
                return [x,aux], x_sub | aux_sub, x_split | aux_split
            else:
                full = Function(self.fullspace, name=varname)
                full_sub = {}
                full_split = {}
                splitfull = split(full)
                for i,var in enumerate(self.fullvarlist):
                    full_sub[var] = full.sub(i)
                    full_split[var] = splitfull[i]
                return [full,], full_sub, full_split

        else:
            return None, {}, {}

    def get_aux_var(self, varname):
        """Allocate a new auxiliary-variable Function and return split sub-functions.

        Args:
            varname: string label for the Firedrake Function.

        Returns:
            A tuple ``(aux, aux_sub, aux_split)`` analogous to ``get_x_var``.
            Returns ``(None, {}, {})`` when ``auxspace`` is ``None``.
        """
        if not (self.auxspace is None):
            aux = Function(self.auxspace, name=varname)
            aux_sub = {}
            aux_split = {}
            splitaux = split(aux)
            for i,var in enumerate(self.auxvarlist):
                aux_sub[var] = aux.sub(i)
                aux_split[var] = splitaux[i]

            return aux, aux_sub, aux_split

        else:
            return None, {}, {}


    def _collect_parameters(self, owners):
        """Collect the scalar coefficients and network weights of the parameter owners, in order.

        owners is the ordered list of components that may own trainable parameters (the
        Hamiltonian first, then for metriplectic models the entropy, then the forcing terms in
        config order). That order is the order of the coefficient space and of the parameter
        vector. Components that are not OperatorBase subclasses (some thermodynamic
        Hamiltonians) own no parameters. Sets parameter_owners, coeffspacelist, coefflist,
        network_weights and network_weight_names.

        Raises:
            ValueError: if two owners use the same coefficient name (coefficients are keyed by
                name in one shared dict).
        """
        self.parameter_owners = [owner for owner in owners if owner is not None]
        self.coeffspacelist = []
        self.coefflist = []
        self.network_weights = []
        self.network_weight_names = []
        self.networks = []
        for owner in self.parameter_owners:
            if _owner_has_coeff(owner):
                for name, space in owner.get_coeff():
                    if name in self.coefflist:
                        raise ValueError("coefficient name " + repr(name) + " of " + _owner_label(owner)
                                         + " is already used by another component; coefficient names must be unique")
                    self.coeffspacelist.append(space)
                    self.coefflist.append(name)
        for owner in self.parameter_owners:
            networks = _owner_networks(owner)
            for name, weights in _owner_network_weights(owner):
                self.network_weights.append(weights)
                self.network_weight_names.append(_owner_label(owner) + '.' + name)
                self.networks.append(networks.get(name))
        self.weights_size = sum(_real_size(weights) for weights in self.network_weights)
        # tangent / Hessian directions of the weights, created on first use
        self._weight_directions = None

    def get_coefficient_owners(self):
        """Return the parameter owners that own scalar coefficients, in coefficient order."""
        return [owner for owner in self.parameter_owners if _owner_has_coeff(owner)]

    def get_coeff_var(self, varname):
        """Allocate a new coefficient Function and return split sub-functions.

        Args:
            varname: string label for the Firedrake Function.

        Returns:
            A tuple ``(coeff, coeff_sub, coeff_split)`` analogous to ``get_x_var``.
            Returns ``(None, {}, {})`` when ``coeffspace`` is ``None``.
        """

        if not (self.coeffspace is None):
            coeff = Function(self.coeffspace, name=varname)
            coeff_sub = {}
            coeff_split = {}
            splitcoeff = split(coeff)
            for i,var in enumerate(self.coefflist):
                coeff_sub[var] = coeff.sub(i)
                coeff_split[var] = splitcoeff[i]

            return coeff, coeff_sub, coeff_split

        else:
            return None, {}, {}

    def get_coeff_test_trial_vars(self):
        """Return test and trial functions for the coefficient space.

        Returns:
            A tuple ``(coeff_test, coeff_test_subs, coeff_trial, coeff_trial_subs)``
            where ``coeff_test_subs`` and ``coeff_trial_subs`` map coefficient names
            to individual ``TestFunctions`` / ``TrialFunctions`` components.
            Returns ``(None, {}, None, {})`` when ``coeffspace`` is ``None``.
        """
        if not (self.coeffspace is None):
            coeff_trial = TrialFunction(self.coeffspace)
            coeff_trials = TrialFunctions(self.coeffspace)
            coeff_test = TestFunction(self.coeffspace)
            coeff_tests = TestFunctions(self.coeffspace)
            coeff_trial_subs = {}
            coeff_test_subs = {}
            for i,var in enumerate(self.coefflist):
                coeff_trial_subs[var] = coeff_trials[i]
                coeff_test_subs[var] = coeff_tests[i]
            return coeff_test, coeff_test_subs, coeff_trial, coeff_trial_subs
        else:
            return None, {}, None, {}

    def get_x_spaces(self,):
        """Return the list of state-variable function spaces."""
        return self.xspacelist

    def get_full_spaces(self,):
        """Return the list of full (state + aux) function spaces."""
        return self.fullspacelist

    def get_aux_spaces(self):
        """Return the list of auxiliary-variable function spaces."""
        return self.auxspacelist

    def get_coeff_spaces(self):
        """Return the list of optimizable coefficient function spaces."""
        return self.coeffspacelist

    def get_x_var_list(self):
        """Return the ordered list of state variable name strings."""
        return self.xvarlist

    def get_full_var_list(self):
        """Return the ordered list of full (state + aux) variable name strings."""
        return self.fullvarlist

    def get_coeff_list(self):
        """Return the ordered list of optimizable coefficient name strings."""
        return self.coefflist

    def get_x_test_vars(self):
        """Return a ``TestFunction`` and a dict of per-component test functions for the state space.

        Returns:
            A tuple ``(xhat, xhat_subs)`` where ``xhat`` is a single ``TestFunction``
            over the full mixed state space and ``xhat_subs`` maps variable names to
            the corresponding ``TestFunctions`` components.
        """
        xhat = TestFunction(self.xspace)
        xhats = TestFunctions(self.xspace)
        xhat_subs = {}
        for i,var in enumerate(self.xvarlist):
            xhat_subs[var] = xhats[i]
        return xhat, xhat_subs

    def get_x_trial_vars(self):
        """Return a ``TrialFunction`` and a dict of per-component trial functions for the state space.

        Returns:
            A tuple ``(xtrial, xtrial_subs)`` where ``xtrial`` is a single
            ``TrialFunction`` and ``xtrial_subs`` maps variable names to
            ``TrialFunctions`` components.
        """
        xtrial = TrialFunction(self.xspace)
        xtrials = TrialFunctions(self.xspace)
        xtrial_subs = {}
        for i,var in enumerate(self.xvarlist):
            xtrial_subs[var] = xtrials[i]
        return xtrial, xtrial_subs

    def get_full_test_vars(self, split_x_and_aux=False):
        """Return test functions for the full (state + aux) space.

        Args:
            split_x_and_aux: if ``True``, return separate ``TestFunction`` objects
                for the state and auxiliary blocks; if ``False`` (default), return a
                single ``TestFunction`` over the full mixed space.

        Returns:
            A tuple ``(hats, hat_subs)`` where ``hats`` is a list of one or two
            Firedrake ``TestFunction`` objects and ``hat_subs`` maps all variable
            names to their individual test-function components.
        """
        if split_x_and_aux:
            xhat = TestFunction(self.xspace)
            xhats = TestFunctions(self.xspace)
            xhat_subs = {}
            for i,var in enumerate(self.xvarlist):
                xhat_subs[var] = xhats[i]
            if self.has_aux:
                auxhat = TestFunction(self.auxspace)
                auxhats = TestFunctions(self.auxspace)
                auxhat_subs = {}
                for i,var in enumerate(self.auxvarlist):
                    auxhat_subs[var] = auxhats[i]
            else:
                auxhat = None
                auxhat_subs = {}
            return [xhat, auxhat], xhat_subs | auxhat_subs
        else:
            xhat = TestFunction(self.fullspace)
            xhats = TestFunctions(self.fullspace)
            xhat_subs = {}
            for i,var in enumerate(self.fullvarlist):
                xhat_subs[var] = xhats[i]
            return [xhat,], xhat_subs

    def get_full_trial_vars(self, split_x_and_aux=False):
        """Return trial functions for the full (state + aux) space.

        Args:
            split_x_and_aux: if ``True``, return separate ``TrialFunction`` objects
                for the state and auxiliary blocks; if ``False`` (default), return a
                single ``TrialFunction`` over the full mixed space.

        Returns:
            A tuple ``(trials, trial_subs)`` analogous to ``get_full_test_vars``.
        """
        if split_x_and_aux:
            xtrial = TrialFunction(self.xspace)
            xtrials = TrialFunctions(self.xspace)
            xtrial_subs = {}
            for i,var in enumerate(self.xvarlist):
                xtrial_subs[var] = xtrials[i]
            if self.has_aux:
                auxtrial = TrialFunction(self.auxspace)
                auxtrials = TrialFunctions(self.auxspace)
                auxtrial_subs = {}
                for i,var in enumerate(self.auxvarlist):
                    auxtrial_subs[var] = auxtrials[i]
            else:
                auxtrial = None
                auxtrial_subs = {}
            return [xtrial,auxtrial], xtrial_subs | auxtrial_subs
        else:
            xtrial = TrialFunction(self.fullspace)
            xtrials = TrialFunctions(self.fullspace)
            xtrial_subs = {}
            for i,var in enumerate(self.fullvarlist):
                xtrial_subs[var] = xtrials[i]
            return [xtrial,], xtrial_subs

    def get_aux_test_vars(self):
        """Return a ``TestFunction`` and per-component dict for the auxiliary space.

        Returns:
            A tuple ``(auxhat, auxhat_subs)``; returns ``(None, {})`` when there
            are no auxiliary variables.
        """
        if self.has_aux:
            auxhat = TestFunction(self.auxspace)
            auxhats = TestFunctions(self.auxspace)
            auxhat_subs = {}
            for i,var in enumerate(self.auxvarlist):
                auxhat_subs[var] = auxhats[i]
            return auxhat, auxhat_subs
        else:
            return None, {}

    def get_aux_trial_vars(self):
        """Return a ``TrialFunction`` and per-component dict for the auxiliary space.

        Returns:
            A tuple ``(auxtrial, auxtrial_subs)``; returns ``(None, {})`` when there
            are no auxiliary variables.
        """
        if self.has_aux:
            auxtrial = TrialFunction(self.auxspace)
            auxtrials = TrialFunctions(self.auxspace)
            auxtrial_subs = {}
            for i,var in enumerate(self.auxvarlist):
                auxtrial_subs[var] = auxtrials[i]
            return auxtrial, auxtrial_subs
        else:
            return None, {}

    def set_coeffs(self, parameters, coeff):
        """Distribute parameter values to every component that owns scalar coefficients.

        Each owner reads its own parameter block, parameters[owner.name] (for example
        parameters['hyperviscosity'] or parameters['neural_hamiltonian']).

        Args:
            parameters: dict of parameter dicts, keyed by the owners' names.
            coeff: dict of Firedrake coefficient Functions updated in-place.
        """
        if self.has_coeff:
            for owner in self.get_coefficient_owners():
                name = getattr(owner, 'name', None)
                if name is None:
                    raise ValueError(type(owner).__name__ + " owns coefficients but has no name for its parameter block")
                owner.set_coeffs(parameters[name], coeff)

    def get_x_size(self):
        """Return the total number of degrees of freedom in the state space."""
        return self.x_size

    def get_coeff_size(self):
        """Return the total number of degrees of freedom in the (scalar) coefficient space."""
        return self.coeff_size

    def get_coeff_bounds(self):
        """Return concatenated lower and upper bounds for all scalar coefficients.

        Collects bounds from every owner of scalar coefficients, in coefficient order.

        Returns:
            A tuple ``(lbs, ubs)`` of 1-D numpy arrays (empty without coefficients).
        """
        lbs = []
        ubs = []
        for owner in self.get_coefficient_owners():
            lb, ub = owner.get_coeff_bounds()
            lbs.append(np.ravel(lb))
            ubs.append(np.ravel(ub))
        if not lbs:
            return np.zeros(0), np.zeros(0)
        return np.hstack(lbs), np.hstack(ubs)

    def get_coeff_scaling_factors(self):
        """Return concatenated scaling factors for all scalar coefficients.

        Returns:
            A 1-D numpy array of scaling factors, one per coefficient degree of freedom,
            collected from all owners of scalar coefficients (empty without coefficients).
        """
        scales = [np.ravel(owner.get_coeff_scaling_factors()) for owner in self.get_coefficient_owners()]
        return np.hstack(scales) if scales else np.zeros(0)

    # --- network weights and the parameter vector -----------------------------------------
    #
    # The optimizer's parameter vector is [scalar coefficients, network weights]: the global
    # values of the coefficient Function (numpy_helpers.create_global_numpy_arr_from_mixed_function;
    # on Firedrake main each coefficient lives on one rank) followed by every weights Function in
    # parameter-owner order. The whole vector is the same on every rank. Scalar coefficients get UFL gradients; the weights
    # get JAX vector-Jacobian products (plans/jax-nn-plan.md section 3).

    def has_network_weights(self):
        """Return True if any component trains network weights."""
        return bool(self.network_weights)

    def has_parameters(self):
        """Return True if there are scalar coefficients or network weights to optimize."""
        return self.has_coeff or self.has_network_weights()

    def get_network_weights(self):
        """Return the network weights Functions (vector Real spaces), in parameter order."""
        return list(self.network_weights)

    def get_network_weight_names(self):
        """Return '<owner>.<name>' labels of the network weights, in parameter order."""
        return list(self.network_weight_names)

    def get_networks(self):
        """Return the network of each weights Function (None if unknown), in parameter order.

        Aligned with get_network_weights(); a network's unravel maps its flat weights to layer
        arrays (TODO-optimization-backends.md section 7.6).
        """
        return list(self.networks)

    def get_weights_size(self):
        """Return the total number of network weights."""
        return self.weights_size

    def get_numpy_weights(self):
        """Return all network weights as one 1-D numpy array (the same on every rank)."""
        if not self.network_weights:
            return np.zeros(0)
        from .ml.weights import get_weights
        return np.hstack([get_weights(weights) for weights in self.network_weights])

    def set_numpy_weights(self, values):
        """Set all network weights from one 1-D numpy array (layout of get_numpy_weights)."""
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.size != self.weights_size:
            raise ValueError("got " + str(values.size) + " weight values, the model has " + str(self.weights_size))
        if not self.network_weights:
            return
        from .ml.weights import set_weights
        offset = 0
        for weights in self.network_weights:
            size = _real_size(weights)
            set_weights(weights, values[offset:offset + size])
            offset += size

    def get_network_weight_directions(self):
        """Return one direction Function per network weights Function (created on first use).

        The directions live in the weights' vector Real spaces and are shared by every time
        integrator, like the weights. They hold the weight part of a tangent / Hessian-vector
        product direction (TimeStepper.set_numpy_parameters_direction).
        """
        if self._weight_directions is None:
            from firedrake import Function
            self._weight_directions = [Function(weights.function_space(), name=weights.name() + '_direction')
                                       for weights in self.network_weights]
        return list(self._weight_directions)

    def set_numpy_weight_directions(self, values):
        """Set the weight directions from one 1-D array (layout of get_numpy_weights); None zeroes them."""
        if not self.network_weights:
            return
        directions = self.get_network_weight_directions()
        if values is None:
            for direction in directions:
                direction.assign(0)
            return
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.size != self.weights_size:
            raise ValueError("got " + str(values.size) + " weight direction values, the model has " + str(self.weights_size))
        from .ml.weights import set_weights
        offset = 0
        for direction in directions:
            size = _real_size(direction)
            set_weights(direction, values[offset:offset + size])
            offset += size

    def get_parameter_size(self):
        """Return the length of the parameter vector: scalar coefficients plus network weights."""
        return self.coeff_size + self.weights_size

    def get_parameter_bounds(self):
        """Return (lb, ub) for the parameter vector; network weights are unbounded."""
        lb, ub = self.get_coeff_bounds()
        return (np.concatenate([lb, np.full(self.weights_size, -np.inf)]),
                np.concatenate([ub, np.full(self.weights_size, np.inf)]))

    def get_parameter_scaling_factors(self):
        """Return scaling factors for the parameter vector; network weights use 1."""
        return np.concatenate([self.get_coeff_scaling_factors(), np.ones(self.weights_size)])

#FIGURE OUT SOMETHING BETTER HERE...
    def get_ic_bounds(self):
        """Return initial-condition bounds for PDE-constrained optimization.

        Returns:
            ``None`` (not yet implemented; a future version will return
            ``scipy.optimize.Bounds`` objects).
        """
        return None
        #SOMETHING LIKE THIS, WITH LB/RB AS DENSE ARRAYS!
        #sp.optimize.Bounds(lb=-inf,rb=inf,keep_feasible=True)

#This is basically going to be LP brackets (or CF, etc.) with prescribed u or F
#instead of diagnostic
#can basically do it as a modified Hamiltonian, actually!!!
#although maybe interaction with q for CF is a little tricky?
# class AdvectionDynamics(Dynamics):
#     def __init__(self, mesh, spaces, initcond, vars, statistics, diagnostics, logger):
#         self.mesh = mesh
#         self.spaces = spaces
#         self.variableset = vars
#         self.diagnostics = diagnostics
#         self.statistics = statistics
#         self.logger = logger
#         self.initcond = initcond
#
#         self.advected_quantities = parameters['advected_quantities']
#         self.form_degrees = parameters['form_degrees'] #0,1,2,3 in 3D, 0,1,2 in 2D (MAYBE NEED TO DISTINGUISH 1-FORMS AND N-1 FORMS HERE?)
#         self.form_bundle = parameters['form_bundles'] #S, VV, CV
#         self.advection_type = parameters['advection_type'] #'CF' 'LP' 'CF-H1'
# #ALSO ADD IN VARIOUS CHOICES OF SPLIT FORM, UPWINDING, ETC.
# #basically here we want to be able to test a large variety of advection choices for different types of initial conditions, ex. gaussian and square, probably the slotted cylinder, etc.
#
# #WITH THESE WE CAN BASICALLY BUILD ALL THE POISSON BRACKETS
# #For Euler-Maxwell there are coupling terms that also need to be added, they are just various interior products though!
#         self.total_dens_func = self.variableset.get_total_density_expr()
#
#     def get_dfdx_aux_var_list(self, terms='all'):
#         if self.advection_type in ['CF', 'CF-H1']:
#             return ['F',]
#         elif self.advection_type == 'LP':
#             return ['u', ]
#
#
#     def get_dfdx_aux_vars(self, terms='all'):
#         if self.advection_type == 'CF':
#             return {'F' : Function(self.spaces.Hdiv, name='F')}
#         elif self.advection_type == 'CF-H1':
#             return {'F' : Function(self.spaces.CGV, name='F')}
#         elif self.advection_type == 'LP':
#             return {'u' : Function(self.spaces.DGV, name='u')}
#
#     def initialize(self, vars, t):
#         varexpr = SOMETHING
#         t.assign(SOMETHING)
#         self.variableset.initialize(varexpr, vars)
#
# #FIX THIS
# #THIS IS A GREAT WAY TO TEST t dependence!
#     def compute_dfdx_expressions(self, x, t, terms='all'):
#         if self.advection_type in ['CF', 'CF-H1']:
#             Fexpr = SOMETHING
#             return {'F' : Fexpr}
#         elif self.advection_type == 'LP':
#             uexrp = SOMETHING
#             return {'u' : uexrp}
#
#     def rhs(self, qvars, dfdx_vars, xhats, t, terms='all'):
#         rhs = 0.0
#         if self.advection_type == 'CF':
#             total_dens = self.total_dens_func(qvars)
#             for quantity, bundle, degree in zip(self.advected_quantities, self.form_bundles, self.form_degrees):
#                 if bundle == 'S':
#                     rhs = rhs + SVLieDerivative(degree, dim, dfdx_vars['F'] / total_dens, qvars[quantity], xhats[quantity])
#                 elif bundle == 'VV':
#                     rhs = rhs + VVLieDerivative(degree, dim, dfdx_vars['F'] / total_dens, qvars[quantity], xhats[quantity])
#                 elif bundle == 'LP':
#                     rhs = rhs + VVLieDerivative(degree, dim, dfdx_vars['F'] / total_dens, qvars[quantity], xhats[quantity])
#         elif self.advection_type == 'CF-H1':
# #FIX THIS- ALL THESE LIE DERIVATIVES ARE GOING TO BE DIFFERENT...
# #ALSO HERE WE HAVE SPLIT FORM VS NON SPLIT FORM CHOICE
#             pass
#         elif self.advection_type == 'LP':
#             for quantity, bundle, degree in zip(self.advected_quantities, self.form_bundles, self.form_degrees):
#                 if bundle == 'S':
#                     rhs = rhs + SVLieDerivative(degree, dim, dfdx_vars['u'], qvars[quantity], xhats[quantity])
#                 elif bundle == 'VV':
#                     rhs = rhs + VVLieDerivative(degree, dim, dfdx_vars['u'], qvars[quantity], xhats[quantity])
#                 elif bundle == 'LP':
#                     rhs = rhs + VVLieDerivative(degree, dim, dfdx_vars['u'], qvars[quantity], xhats[quantity])
#         return rhs
#
#
# #FIX THISTHESE ARE ALL GOING TO BE DIFFERENT...
# #Might actually just be rhs? UNCLEAR!
#     def linear_rhs(self, const_state, xstar, xhats, t, terms='all'):
#         if self.advection_type == 'CF':
#             return 0.0
#         elif self.advection_type == 'LP':
#             return 0.0




class AdvDensCF_H1_Dynamics(Dynamics):
    """H1 (CG velocity) curl-form dynamics for advected densities.

    Implements the curl-form formulation for advected-density shallow-water models
    using continuous-Galerkin velocity ``v`` (the H1 formulation).  The momentum
    equation uses a vorticity-flux term assembled directly from the Hamiltonian
    functional derivatives (no Poisson bracket object), and each density is
    advected via a divergence form with an optional split-form stabilization.
    The active densities (``h``, ``S``) and the passive CG tracers
    (``model.tracer_names``) are all transported by the mass flux ``F``; only the
    active densities enter the momentum equation. DG tracers are transported by
    the ``dg1limiter`` forcing term.

    Auxiliary variables are collected from the ``forcing_terms`` list; the
    Hamiltonian's functional derivatives are computed on the fly in ``_rhs``
    rather than stored as auxiliary variables.

    ``linear_rhs`` raises ``NotImplementedError``.

    Args:
        parameters: configuration dict; reads ``mesh.dim`` and
            ``spatial-discretization.use_split_form`` (one bool per active density and
            CG tracer; a missing entry raises ``ValueError``).
        mesh: Firedrake ``Mesh`` object.
        spaces: Firedrake spaces object.
        vars: variable-set object providing the active density names, variable
            list, and ``get_total_density_expr``.
        hamiltonian: a ``ThermalShallowWater_Hamiltonian_CF`` instance used to
            compute ``F``, ``B_h``, and ``B_S`` via ``compute_raw_dfdx_expressions``.
        forcing_terms: list of ``ForcingBase`` instances (e.g. ``Hyperviscosity``).
        logger: logging object with an ``output(message, level)`` method.
    """

    def __init__(self, parameters, mesh, spaces, vars, hamiltonian, forcing_terms, logger):
        self.mesh = mesh
        self.spaces = spaces
        self.variableset = vars
        self.hamiltonian = hamiltonian
        self.logger = logger
        self.forcing_terms = forcing_terms


        self.density_names = self.variableset.active_density_names
        # Passive CG tracers (model.tracer_names), transported by the model's own rhs; the DG
        # tracers are transported by the dg1limiter forcing term instead.
        self.cg_tracer_names = list(getattr(self.variableset, 'cg_inactive_density_names', []))
        self.dim = parameters['mesh']['dim']
        self.total_density_func = self.variableset.get_total_density_expr
        self.use_split_form = parameters['spatial-discretization']['use_split_form']
        missing = [name for name in self.density_names + self.cg_tracer_names
                   if name not in (self.use_split_form or {})]
        if missing:
            raise ValueError("spatial-discretization.use_split_form needs an entry (true or false) for "
                             "every CG density of advdens-cf-h1; missing: " + str(missing))

        # trainable parameters: Hamiltonian first, then the forcing terms in config order
        self._collect_parameters([self.hamiltonian] + list(self.forcing_terms))

        self.xspacelist = []
        self.xvarlist = []
        self.auxspacelist = []
        self.auxvarlist = []

        self.xvarlist += self.variableset.get_varlist()
        self.xspacelist += self.variableset.get_spacelist()
        for term in self.forcing_terms:
            self.auxvarlist += term.get_aux_vars_list()
            self.auxspacelist += term.get_spacelist()

        self.fullspacelist = self.xspacelist + self.auxspacelist
        self.fullvarlist = self.xvarlist + self.auxvarlist

        self.has_aux = not (len(self.auxspacelist) == 0)
        self.has_coeff = not (len(self.coeffspacelist) == 0)

        if not spaces is None:
            self.coriolis = Function(spaces.CG, name='coriolis')
            self.bottom_topography = Function(spaces.CG, name='topo')
            #dimension = self.spaces.CG.V.mesh().geometric_dimension()

            self.dx = spaces.dx

            self.xspace = MixedFunctionSpace(self.xspacelist)
            self.x_size = self.xspace.dim()
            if self.has_coeff:
                self.coeffspace = MixedFunctionSpace(self.coeffspacelist)
                self.coeff_size = self.coeffspace.dim()
            else:
                self.coeffspace = None
                self.coeff_size = 0
            if self.has_aux:
                self.auxspace = MixedFunctionSpace(self.auxspacelist)
                self.aux_size = self.auxspace.dim()
            else:
                self.auxspace = None
                self.aux_size = 0
            self.fullspace = MixedFunctionSpace(self.fullspacelist)
            self.fullsize = self.fullspace.dim()

    def initialize(self, x, varexpr):
        """Initialize all state variables, forcing terms, coriolis, and bottom topography.

        Args:
            x: dict of Firedrake Functions for the state variables, passed to
                ``variableset.initialize``.
            varexpr: dict of UFL expressions; reads ``'coriolis'`` and
                ``'bottom_topography'`` directly, and passes everything to
                ``variableset.initialize`` and each forcing term's ``initialize``.
        """
        self.variableset.initialize(varexpr, x)
        # the Hamiltonian's bottom topography (in H and B_S); it used to be left at zero
        self.hamiltonian.initialize(varexpr)
        for term in self.forcing_terms:
            term.initialize(varexpr)
        self.coriolis.interpolate(varexpr['coriolis'])
        self.bottom_topography.interpolate(varexpr['bottom_topography'])



    def get_aux_var_list(self, terms='all'):
        """Return auxiliary variable names from the selected forcing terms.

        Args:
            terms: ``'all'`` to collect from every forcing term, or a list of term
                name strings to restrict the query.

        Returns:
            A flat list of auxiliary variable name strings.
        """
        aux_var_list = []
        for term in self.forcing_terms:
            if terms == 'all' or term.name in terms:
                aux_var_list = aux_var_list + term.get_aux_vars_list()
        return aux_var_list


    def compute_aux_expressions(self, x, t, coeff, xhats, terms='all'):
        """Collect auxiliary-variable weak-form pairs from the selected forcing terms.

        Args:
            x: dict of current state variables.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            terms: ``'all'`` or a list of forcing term name strings.

        Returns:
            A dict mapping auxiliary variable names to ``[lhs_form, rhs_form]`` pairs.
        """
        expressions = {}
        for term in self.forcing_terms:
            if terms == 'all' or term.name in terms:
                term.compute_aux_expressions(x, t, coeff, xhats, expressions)
        return expressions




    def _rhs(self, xvars, t, coeff, xhats):
        """Assemble the core H1 curl-form model RHS (without forcing terms).

        Computes the vorticity/rotation flux term for the velocity equation and the
        advection terms of the active densities and of the passive CG tracers (the
        latter without a momentum term).  For 1-D and 3-D meshes this raises
        ``NotImplementedError``.  Uses ``hamiltonian.compute_raw_dfdx_expressions``
        to obtain ``F``, ``B_h``, and ``B_S`` without a separate auxiliary-variable
        solve.

        Args:
            xvars: dict of state UFL functions; reads ``'v'``, the density fields,
                and quantities needed by ``total_density_func``.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions keyed like ``xvars``.

        Returns:
            A UFL form for the H1 model contribution to the evolution equations.
        """

        v = xvars['v']
        total_dens = self.total_density_func(xvars)
        vtest = xhats['v']

        dfdx_expressions = {}
        self.hamiltonian.compute_raw_dfdx_expressions(xvars, t, coeff, dfdx_expressions)
        F = dfdx_expressions['F']

        if self.dim == 1:
            raise NotImplementedError
        elif self.dim == 2:
            rhs_expr = inner(vtest, self.coriolis / total_dens * rot2D(F))*self.dx
            rhs_expr = rhs_expr + inner(vtest, curl2D(v) / total_dens * rot2D(F))*self.dx
        elif self.dim == 3:
            raise NotImplementedError

        # Active densities (h, S): transported by the mass flux F, and coupled back into the
        # momentum equation through their Bernoulli potentials B_a.
        for dens_name in self.density_names:
            denstest = xhats[dens_name]
            Bdens = dfdx_expressions['B_' + dens_name]
            dens = xvars[dens_name]
            rhs_expr = rhs_expr + self._density_transport(dens_name, dens, denstest, total_dens, F)
            if self.use_split_form[dens_name]:
                rhs_expr = rhs_expr + inner(vtest, 0.5 *( dens/total_dens*grad(Bdens) + grad(Bdens*dens/total_dens)))*self.dx + 0.5 * inner(dens/total_dens, div(vtest*Bdens))*self.dx
            else:
                rhs_expr = rhs_expr + inner(vtest, dens/total_dens*grad(Bdens))*self.dx

        # Passive CG tracers (model.tracer_names): transported by the same mass flux F as the
        # active densities, but with no momentum term (they do not enter the Hamiltonian).
        # Using F (not v) makes the tracer equation the discrete continuity equation times the
        # mixing ratio a/h, so a tracer with a/h constant stays constant (consistency).
        for dens_name in self.cg_tracer_names:
            rhs_expr = rhs_expr + self._density_transport(dens_name, xvars[dens_name], xhats[dens_name], total_dens, F)

        return rhs_expr

    def _density_transport(self, dens_name, dens, denstest, total_dens, F):
        """Weak form of the transport of one CG density by the mass flux, div((a/h) F).

        This is equation (h1-density) of docs/sphinx/theory/advdens_h1.md, in the plain form or,
        when ``spatial-discretization.use_split_form[dens_name]`` is true, in the split form
        0.5 * (div(chi F) + grad(chi) . F + chi div(F)) with chi = a/h. The two are identical in
        the continuum; the split form averages the conservative and advective forms.

        Args:
            dens_name: the density's name (the key into ``use_split_form``).
            dens: the density a (a UFL function).
            denstest: its test function.
            total_dens: the total density h.
            F: the mass flux dH/dv = h v.

        Returns:
            The UFL form <denstest, div(a/h F)> (or its split version).
        """
        chi = dens/total_dens
        if self.use_split_form[dens_name]:
            return inner(denstest, 0.5 *( div(chi*F) + dot(grad(chi),F) + chi * div(F)))*self.dx
        return inner(denstest, div(chi*F))*self.dx

    def rhs(self, xvars, t, coeff, xhats, terms='all'):
        """Assemble the full H1 dynamics RHS, including all selected forcing terms.

        Calls ``_rhs`` for the core model contribution, then accumulates ``term.rhs``
        for each selected forcing term.

        Args:
            xvars: dict of state UFL functions.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            terms: ``'all'`` or a list of term name strings to include.

        Returns:
            A UFL form: the sum of the model and selected forcing contributions.
        """
        self.logger.output('computing rhs', 1)
        rhs = 0
        if terms == 'all' or 'model' in terms:
            rhs = rhs + self._rhs(xvars, t, coeff, xhats)
        for term in self.forcing_terms:
            if terms == 'all' or term.name in terms:
                rhs = rhs + term.rhs(xvars, t, coeff, xhats)
        return rhs

    def linear_rhs(self, const_state, xstar, xhats, terms='all'):
        """Not implemented: raises NotImplementedError.

        Args:
            const_state: linearization-point state dict.
            xstar: perturbation state dict.
            xhats: dict of test functions.
            terms: term filter (not used).
        """
        raise NotImplementedError


class MetriplecticDynamics(Dynamics):
    """Metriplectic dynamics assembling Poisson brackets, metric brackets, Hamiltonian, entropy, and forcings.

    This is the main dynamics class for the CF and LP formulations.  It holds:

    - ``poisson_brackets`` – list of ``PoissonBracket`` instances contributing the
      Hamiltonian (conservative) part of the RHS.
    - ``metric_brackets`` – list of ``BracketBase`` instances contributing the
      dissipative (entropy-producing) part.
    - ``hamiltonian`` – a ``FunctionalBase`` instance whose functional derivatives
      are computed as auxiliary variables before each RHS assembly.
    - ``entropy`` – a ``FunctionalBase`` instance (typically ``EmptyEntropy``);
      its derivatives are also auxiliary variables.
    - ``forcing_terms`` – list of ``ForcingBase`` instances for physics outside the
      geometric-mechanics framework.

    Auxiliary variables from all components are merged into a single mixed space.
    ``linear_rhs`` raises ``NotImplementedError``.

    Args:
        parameters: configuration dict; not used directly in ``__init__`` beyond
            coefficient/space setup.
        mesh: Firedrake ``Mesh`` object.
        spaces: Firedrake spaces object (or ``None`` during symbolic tracing).
        vars: variable-set object.
        poisson_brackets: list of ``PoissonBracket`` instances.
        metric_brackets: list of metric ``BracketBase`` instances.
        hamiltonian: Hamiltonian ``FunctionalBase`` instance.
        entropy: entropy ``FunctionalBase`` instance.
        forcing_terms: list of ``ForcingBase`` instances.
        logger: logging object with an ``output(message, level)`` method.
    """

    def __init__(self, parameters, mesh, spaces, vars, poisson_brackets, metric_brackets, hamiltonian, entropy, forcing_terms, logger):

        self.mesh = mesh
        self.spaces = spaces
        self.vars = vars
        self.poisson_brackets = poisson_brackets
        self.metric_brackets = metric_brackets
        self.hamiltonian = hamiltonian
        self.entropy = entropy
        self.logger = logger
        self.forcing_terms = forcing_terms
        self.well_balanced_init = well_balanced_init_enabled(parameters, default=True)

        # trainable parameters: Hamiltonian, entropy, then the forcing terms in config order
#THIS ASSUMES NO COEFFS IN BRACKETS!
#THIS SHOULD BE FIXED AT SOME POINT
        self._collect_parameters([self.hamiltonian, self.entropy] + list(self.forcing_terms))

        self.xspacelist = []
        self.xvarlist = []
        self.auxspacelist = []
        self.auxvarlist = []

        self.xvarlist += self.vars.get_varlist()
        self.xspacelist += self.vars.get_spacelist()
        for term in self.forcing_terms:
            self.auxvarlist += term.get_aux_vars_list()
            self.auxspacelist += term.get_spacelist()
        for bracket in self.poisson_brackets:
            self.auxvarlist += bracket.get_aux_vars_list()
            self.auxspacelist += bracket.get_spacelist()
        for metric_bracket in self.metric_brackets:
            self.auxvarlist += metric_bracket.get_aux_vars_list()
            self.auxspacelist += metric_bracket.get_spacelist()
        self.auxvarlist += self.hamiltonian.get_aux_vars_list()
        self.auxspacelist += self.hamiltonian.get_spacelist()
        self.auxvarlist += self.entropy.get_aux_vars_list()
        self.auxspacelist += self.entropy.get_spacelist()

        self.fullspacelist = self.xspacelist + self.auxspacelist
        self.fullvarlist = self.xvarlist + self.auxvarlist

        self.has_aux = not (len(self.auxspacelist) == 0)
        self.has_coeff = not (len(self.coeffspacelist) == 0)

        if not spaces is None:

            self.xspace = MixedFunctionSpace(self.xspacelist)
            self.x_size = self.xspace.dim()
            if self.has_coeff:
                self.coeffspace = MixedFunctionSpace(self.coeffspacelist)
                self.coeff_size = self.coeffspace.dim()
            else:
                self.coeffspace = None
                self.coeff_size = 0
            if self.has_aux:
                self.auxspace = MixedFunctionSpace(self.auxspacelist)
                self.aux_size = self.auxspace.dim()
            else:
                self.auxspace = None
                self.aux_size = 0
            self.fullspace = MixedFunctionSpace(self.fullspacelist)
            self.fullsize = self.fullspace.dim()

    # The maximum wave speed of dt_type: cfl is model specific and is provided by the model
    # (dimswe.models.AdvDensModel for the shallow-water Hamiltonians), not by these generic
    # dynamics; the former placeholder here returned the speed of light.

    def uses_well_balanced_init(self):
        """True if the state is initialized well balanced (``spatial-discretization.well_balanced_init``).

        It applies to Hamiltonians with a bottom topography (``tswe``, ``mtswe``) whose variable set
        has the densities ``h`` and ``S``; other models are initialized as before.
        """
        varlist = self.vars.get_varlist()
        return (self.well_balanced_init and hasattr(self.hamiltonian, 'bottom_topography')
                and 'h' in varlist and 'S' in varlist)

    def initial_expressions(self, varexpr):
        """The expressions the state is projected from: ``well_balanced_expressions`` when enabled.

        The Hamiltonian's topography must be initialized first (``initialize`` does that), since
        the balanced depth refers to it. ``ParametricInitialCondition`` and the workflows'
        initial-state projections use the same expressions, so they match ``Model.initialize``.

        Args:
            varexpr: dict of initial-condition expressions.

        Returns:
            dict of expressions.
        """
        if not self.uses_well_balanced_init():
            return varexpr
        if not getattr(self.hamiltonian, 'topography_initialized', False):
            raise RuntimeError("the well-balanced initial state refers to the model's discrete "
                               "topography: call Model.initialize first")
        return well_balanced_expressions(varexpr, self.hamiltonian.bottom_topography)

    def initial_projection_parameters(self, varexpr):
        """PETSc options per state variable for its initial projection: direct for h and the
        rescaled densities (S, Qv, Qc, Qr) when the initialization of varexpr is rebalanced (their
        balance must hold to round-off), else none (the default solvers, as before).

        Args:
            varexpr: dict of initial-condition expressions (before ``initial_expressions``).
        """
        if not (self.uses_well_balanced_init() and changes_with_balancing(varexpr)):
            return {}
        varlist = self.vars.get_varlist()
        return {name: WELL_BALANCED_PROJECTION for name in ('h',) + WELL_BALANCED_DENSITIES if name in varlist}

    def initialize(self, x, varexpr):
        """Initialize the Hamiltonian, the variable set, all brackets, and all forcing terms.

        The Hamiltonian goes first: its bottom topography b is fixed model data, and the
        well-balanced initialization of h and S refers to the discrete b (``initial_expressions``,
        TODO-thermal-sw-initial-conditions.md §11).

        Args:
            x: dict of Firedrake Functions for the state variables.
            varexpr: dict of UFL initialization expressions passed to the Hamiltonian's
                ``initialize`` (bottom topography), ``vars.initialize`` (through
                ``initial_expressions``), each bracket's ``initialize``, and each forcing term's
                ``initialize``.
        """
        # the Hamiltonian's bottom topography (in H and B_S); it used to be left at zero
        self.hamiltonian.initialize(varexpr)
        self.vars.initialize(self.initial_expressions(varexpr), x,
                             solver_parameters=self.initial_projection_parameters(varexpr))
        for bracket in self.poisson_brackets:
            bracket.initialize(varexpr)
        for metric_bracket in self.metric_brackets:
            metric_bracket.initialize(varexpr)
        for term in self.forcing_terms:
            term.initialize(varexpr)

    def get_aux_var_list(self, terms='all'):
        """Return all auxiliary variable names for the selected terms.

        Combines the ``q``-type auxiliary variables from brackets (via
        ``get_q_aux_var_list``) with the functional-derivative auxiliary variables
        from the Hamiltonian and entropy (via ``get_dfdx_aux_var_list``), plus
        variables from any selected forcing terms.

        Args:
            terms: ``'all'`` or a list of term name strings.

        Returns:
            A flat list of auxiliary variable name strings.
        """
        aux_var_list = []
        if terms == 'all' or 'model' in terms:
            aux_var_list += self.get_q_aux_var_list()
            aux_var_list += self.get_dfdx_aux_var_list()
        for term in self.forcing_terms:
            if terms == 'all' or term.name in terms:
                aux_var_list += term.get_aux_vars_list()
        return aux_var_list


    def compute_aux_expressions(self, x, t, coeff, xhats, terms='all'):
        """Collect all auxiliary-variable weak-form pairs from selected model components.

        Calls ``compute_q_expressions`` and ``compute_dfdx_expressions`` for the
        model (when ``'model' in terms``), then each selected forcing term's
        ``compute_aux_expressions``.

        Args:
            x: dict of current state variables.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            terms: ``'all'`` or a list of term name strings.

        Returns:
            A dict mapping auxiliary variable names to ``[lhs_form, rhs_form]`` pairs.
        """
        expressions = {}
        if terms == 'all' or 'model' in terms:
            self.compute_q_expressions(x, t, coeff, xhats, expressions)
            self.compute_dfdx_expressions(x, t, coeff, xhats, expressions)
        for term in self.forcing_terms:
            if terms == 'all' or term.name in terms:
                term.compute_aux_expressions(x, t, coeff, xhats, expressions)
        return expressions

    def get_q_aux_var_list(self):
        """Return auxiliary variable names owned by the Poisson and metric brackets.

        Returns:
            A flat list of name strings from all Poisson and metric bracket
            ``get_aux_vars_list()`` calls (e.g. ``['q']`` for the CF bracket).
        """
        q_aux_var_list = []
        for bracket in self.poisson_brackets:
            q_aux_var_list = q_aux_var_list + bracket.get_aux_vars_list()
        for metric_bracket in self.metric_brackets:
            q_aux_var_list = q_aux_var_list + metric_bracket.get_aux_vars_list()
        return q_aux_var_list

    def get_dfdx_aux_var_list(self):
        """Return auxiliary variable names owned by the Hamiltonian and entropy.

        Returns:
            A flat list of name strings from the Hamiltonian's and entropy's
            ``get_aux_vars_list()`` calls (e.g. ``['u', 'B_h', 'B_S']`` for the
            LP Hamiltonian).
        """
        dfdx_aux_var_list = []
        dfdx_aux_var_list = dfdx_aux_var_list + self.hamiltonian.get_aux_vars_list()
        dfdx_aux_var_list = dfdx_aux_var_list + self.entropy.get_aux_vars_list()
        return dfdx_aux_var_list

    def compute_dfdx_expressions(self, x, t, coeff, xhats, expressions):
        """Compute functional-derivative auxiliary expressions for the Hamiltonian and entropy.

        Args:
            x: dict of current state variables.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            expressions: dict updated in-place with ``[lhs_form, rhs_form]`` pairs.
        """
        self.hamiltonian.compute_dfdx_expressions(x, t, coeff, xhats, expressions)
        self.entropy.compute_dfdx_expressions(x, t, coeff, xhats, expressions)

    def compute_q_expressions(self, x, t, coeff, xhats, expressions):
        """Compute auxiliary expressions for all Poisson and metric bracket auxiliary variables.

        Delegates to ``bracket.compute_q_expressions`` for each bracket in
        ``poisson_brackets`` and ``metric_brackets``.

        Args:
            x: dict of current state variables.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            expressions: dict updated in-place with ``[lhs_form, rhs_form]`` pairs.
        """
        for bracket in self.poisson_brackets:
            bracket.compute_q_expressions(x, t, coeff, xhats, expressions)
        for metric_bracket in self.metric_brackets:
            metric_bracket.compute_q_expressions(x, t, coeff, xhats, expressions)

#MIGHT NEED SOME GENERALIZATION FOR HIGHER ORDER EC INTEGRATORS?

    def rhs(self, xvars, t, coeff, xhats, terms='all'):
        """Assemble the full metriplectic RHS, including brackets and forcing terms.

        Sums contributions from all selected Poisson brackets, metric brackets, and
        forcing terms.  The functional-derivative auxiliary variables (``u``, ``B_h``,
        etc.) must already have been solved for before this method is called.

        Args:
            xvars: dict of state and auxiliary UFL functions.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            terms: ``'all'`` or a list of term name strings.

        Returns:
            A UFL form: the sum of all selected bracket and forcing contributions.
        """
        self.logger.output('computing rhs', 1)
        rhs = 0
        if terms == 'all' or 'model' in terms:
            for bracket in self.poisson_brackets:
                rhs = rhs + bracket.rhs(xvars, t, coeff, xhats)
            for metric_bracket in self.metric_brackets:
                rhs = rhs + metric_bracket.rhs(xvars, t, coeff, xhats)
        for term in self.forcing_terms:
            if terms == 'all' or term.name in terms:
                rhs = rhs + term.rhs(xvars, t, coeff, xhats)
        return rhs

#FIX THIS
    def linear_rhs(self, const_state, xstar, xhats, terms='all'):
        """Not implemented: raises NotImplementedError.

        Args:
            const_state: linearization-point state dict.
            xstar: perturbation state dict.
            xhats: dict of test functions.
            terms: term filter (not used).
        """
        raise NotImplementedError
#         self.logger.output('computing linear rhs', 1)
#         linear_rhs = 0
#         if terms == 'all' or 'model' in terms:
#             dfdx_linear_vars = {}
#             self.hamiltonian.compute_dfdx_linear(const_state, xstar, dfdx_linear_vars)
#             self.entropy.compute_dfdx_linear(const_state, xstar, dfdx_linear_vars)
#             for bracket in self.poisson_brackets:
#                 linear_rhs = linear_rhs + bracket.linear_rhs(const_state, dfdx_linear_vars, xhats)
#             for metric_bracket in self.metric_brackets:
#                 linear_rhs = linear_rhs + metric_bracket.linear_rhs(const_state, dfdx_linear_vars, xhats)
# #NOT SURE EXACTLY HOW TO HANDLE THIS YET
#         for term in self.forcing_terms:
#             if terms == 'all' or term.name in terms:
#                 linear_rhs = linear_rhs + term.linear_rhs(const_state, xstar, xhats)
#         self.logger.output('computed linear rhs', 1)
#         return linear_rhs


def well_balanced_init_enabled(parameters, default):
    """Read ``spatial-discretization.well_balanced_init`` (a bool; ``null`` or absent = default).

    Args:
        parameters: the cfg dict.
        default: the model's default (true for the CF and LP models).

    Returns:
        bool.

    Raises:
        ValueError: the value is not a bool or null.
    """
    value = ((parameters or {}).get("spatial-discretization") or {}).get("well_balanced_init")
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError("spatial-discretization.well_balanced_init must be true, false or null, got " + repr(value))
    return value

