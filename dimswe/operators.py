"""Abstract base classes for the geometric-mechanics operators in DIMSWE.

This module defines the operator hierarchy used throughout DIMSWE.
``OperatorBase`` is the common root; it provides no-op default implementations for
initialization, auxiliary-variable bookkeeping, coefficient handling, and right-hand-side
assembly.  Three subclasses refine it for specific roles:

- ``BracketBase`` – base for both Poisson (skew-symmetric) and metric (symmetric)
  brackets; adds ``linear_rhs`` and ``compute_q_expressions``.
- ``FunctionalBase`` – base for Hamiltonians and entropy functionals; adds methods to
  compute functional derivatives and their linearizations.
- ``ForcingBase`` – base for forcing/dissipation terms that fall outside the
  geometric-mechanics bracket structure; adds a forcing-specific ``linear_rhs``.
"""

class OperatorBase():
    """Common root for all bracket, functional, and forcing operators.

    Provides no-op default implementations so concrete subclasses only override
    the methods relevant to them.
    """

    def initialize(self, varexpr):
        """Initialize operator state from a dict of UFL expressions.

        Args:
            varexpr: dict mapping expression names (e.g. ``'coriolis'``,
                ``'bottom_topography'``) to UFL expressions or Firedrake Functions
                used to set up internal state before time-stepping begins.
        """
        pass

    def get_aux_vars_list(self):
        """Return the list of auxiliary variable names owned by this operator.

        Returns:
            A list of strings naming the auxiliary variables whose equations are
            provided by ``compute_aux_expressions``.  Returns an empty list by default.
        """
        return []

    def compute_aux_expressions(self, x, t, coeff, xhats, expressions):
        """Populate ``expressions`` with weak-form pairs for each owned auxiliary variable.

        Args:
            x: dict of current state variables (UFL functions) keyed by name.
            t: current simulation time (a Firedrake ``Constant``).
            coeff: dict of optimizable coefficient functions.
            xhats: dict of test functions keyed like ``x``.
            expressions: dict to update in-place; each entry is a list
                ``[lhs_form, rhs_form]`` for the auxiliary-variable linear system.
        """
        pass

    def has_coeff(self):
        """Return True if this operator owns optimizable coefficients, False otherwise.

        Returns:
            bool: ``False`` by default.
        """
        return False

    def get_coeff_scaling_factors(self):
        """Return scaling factors for each owned optimizable coefficient.

        Returns:
            A 1-D numpy array of scaling factors (one per coefficient), used by the
            optimizer to normalize coefficient magnitudes.  Returns an empty list by default.
        """
        return []

    def set_coeffs(self, parameters, coeff):
        """Copy parameter values into the Firedrake coefficient Functions in ``coeff``.

        Args:
            parameters: dict of parameter values for this operator (taken from the
                relevant section of the configuration).
            coeff: dict of Firedrake Functions keyed by coefficient name; updated in-place.
        """
        pass

    def get_coeff(self):
        """Return a list of ``[name, space]`` pairs for every owned coefficient.

        Returns:
            A list of ``[str, FunctionSpace]`` pairs describing each coefficient's
            name and the Firedrake function space it lives in.  Returns an empty list
            by default.
        """
        return []

    def get_coeff_bounds(self):
        """Return lower and upper bounds for the owned coefficients.

        Returns:
            A tuple ``(lbs, ubs)`` of empty lists by default; concrete subclasses
            return numpy arrays of length equal to ``len(get_coeff())``.
        """
        return [], []

    def get_network_weights(self):
        """Return ``(name, Function)`` pairs for the network weights this operator trains.

        Each Function lives on a vector Real space (dimswe.ml.weights) and is a vector operand of
        the operator's ``PointwiseJaxOperator`` instances. The weights are optimized together with the
        scalar coefficients (Dynamics.get_parameter_size), but their gradient comes from a JAX
        vector-Jacobian product rather than a UFL derivative, since Firedrake has no Argument on a
        vector Real space (plans/jax-nn-plan.md section 3). Returns an empty list by default.
        """
        return []

    def get_spacelist(self):
        """Return the function spaces corresponding to ``get_aux_vars_list()``.

        Returns:
            A list of Firedrake ``FunctionSpace`` objects, one per auxiliary variable.
            Returns an empty list by default.
        """
        return []

    def rhs(self, xvars, t, coeff, xhats):
        """Assemble this operator's contribution to the evolution-equation right-hand side.

        Args:
            xvars: dict of state variables (UFL functions) keyed by name.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions keyed like ``xvars``.

        Returns:
            A UFL form representing the contribution, or ``0.0`` if none.
        """
        return 0.0

#POSSIBLY FIX UP LINEAR RHS CALLING FORMAT?
class BracketBase(OperatorBase):
    """Base class for Poisson (skew-symmetric) and metric (symmetric) bracket operators.

    Extends ``OperatorBase`` with a linearized right-hand-side method and a method to
    compute auxiliary potential-vorticity-type expressions needed by some brackets.
    """

    def linear_rhs(self, const_state, dfdx_linear_vars, xhats):
        """Assemble the bracket's linearized right-hand-side contribution.

        Args:
            const_state: dict of state variables at the linearization point.
            dfdx_linear_vars: dict of linearized functional-derivative expressions.
            xhats: dict of test functions.

        Returns:
            A UFL form, or ``0.0`` if not implemented by this bracket.
        """
        return 0.0

    def compute_q_expressions(self, xvars, t, coeff, xhats, expressions):
        """Populate ``expressions`` with weak-form pairs for auxiliary bracket variables.

        Used to build the linear system for auxiliary quantities such as potential
        vorticity ``q`` that some brackets require before assembling ``rhs``.

        Args:
            xvars: dict of current state variables.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions keyed like ``xvars``.
            expressions: dict to update in-place with ``[lhs_form, rhs_form]`` pairs.
        """
        pass

class FunctionalBase(OperatorBase):
    """Base class for Hamiltonian and entropy functionals.

    Extends ``OperatorBase`` with methods to compute functional derivatives
    ``dF/dx`` and their linearizations, which are needed by both the nonlinear
    and tangent-linear time-stepping algorithms.
    """

    def compute_dfdx_expressions(self, xvars, t, coeff, xhats, expressions):
        """Populate ``expressions`` with weak-form pairs for each functional-derivative variable.

        Args:
            xvars: dict of current state variables.
            t: current time (a Firedrake ``Constant``).
            coeff: dict of coefficient functions.
            xhats: dict of test functions.
            expressions: dict to update in-place with ``[mass_lhs, derivative_rhs]`` pairs.
        """
        pass

    def compute_dfdx_linear(self, const_state, xstar, dfdx_linear_vars):
        """Compute linearized functional derivatives and store them in ``dfdx_linear_vars``.

        Args:
            const_state: dict of state variables at the linearization point.
            xstar: dict of perturbation state variables for the tangent-linear solve.
            dfdx_linear_vars: dict updated in-place with the linearized derivative
                UFL expressions keyed by variable name.
        """
        pass

class ForcingBase(OperatorBase):
    """Base class for forcing and dissipation terms outside the bracket framework.

    Forcing terms can carry both a nonlinear right-hand side (``rhs``) and a linearized
    right-hand side (``linear_rhs``) for use in tangent-linear time steps.
    """

    def linear_rhs(self, const_state, xvars, xhats):
        """Assemble the linearized forcing contribution about ``const_state``.

        Args:
            const_state: dict of state variables at the linearization point.
            xvars: dict of perturbation state variables.
            xhats: dict of test functions.

        Returns:
            A UFL form, or ``0.0`` if not implemented.
        """
        return 0.0
