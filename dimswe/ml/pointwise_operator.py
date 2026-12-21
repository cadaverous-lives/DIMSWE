"""Pointwise JAX operators in UFL forms, differentiated symbolically (plans/jax-nn-plan.md section 2).

``PointwiseJaxOperator`` is a Firedrake ``JaxOperator`` (an ``MLOperator`` external operator) that
evaluates a JAX function of one point, ``f(z, *vectors)``, at every quadrature point of a
``PointSpace``:

- ``z`` holds the values of the scalar *feature* operands, arbitrary scalar UFL expressions (also
  the RK stage expressions that ``replace()`` puts in), interpolated into the point space;
- each *vector* operand is either a Function on a vector Real space, such as the network weights,
  which is shared by all points, or a vector-valued expression, which is evaluated per point.

Derivatives never reach Firedrake's external-operator assembly. UFL main differentiates an
external operator by the chain rule, calling ``_ufl_expr_reconstruct_`` with a raised derivative
index and the operand's direction. This class returns an ordinary UFL expression there:

- feature i: ``D_i(operands) * direction``, with ``D_i`` the operator of df/dz_i;
- vector k with an argument-free direction (a tangent such as a weight direction): the operator
  of the JVP ``D_k f[direction]``, with the direction as an extra vector operand, so the
  ``npoints x n`` Jacobian is never formed;
- vector k with a direction that contains an Argument: ``dot(J_k(operands), direction)``.

The derived operators are of the same class, so derivatives of any order are plain UFL. Only the
forward evaluation is ever assembled, no Argument ever enters an operator, and Jacobian matrices
are ordinary sparse UFL matrices. This needs Firedrake main and UFL main: importing this module
runs the compatibility check, which raises ``IncompatibleFiredrakeError`` on other installs.

Gradients with respect to a weights Function come from ``parameter_gradient``, a JAX
vector-Jacobian product of the cotangent at the points, since Firedrake has no Argument on a
vector Real space (plans/jax-nn-plan.md section 3).

Evaluations go through the point space's OperatorCache (dimswe.ml.operator_cache): features
shared by several operators are interpolated once, and an operator whose inputs have not changed
is not evaluated again. They are timed as the profiling regions "jax operator inputs" (feature
interpolation), "jax operator evaluation" (the JAX batch) and "jax operator vjp".
"""

import functools

import numpy as np

from .compat import check_learned_components_support

check_learned_components_support()

from .jax_setup import import_jax  # noqa: E402

jax = import_jax()
import jax.numpy as jnp  # noqa: E402
from firedrake import Function, MixedFunctionSpace, derivative, dot, replace, split  # noqa: E402
from firedrake.ml.jax.ml_operator import JaxOperator  # noqa: E402
from mpi4py import MPI  # noqa: E402
from ufl.algorithms import expand_derivatives  # noqa: E402
from ufl.algorithms.analysis import extract_arguments, extract_coefficients, extract_type  # noqa: E402
from ufl.core.external_operator import ExternalOperator  # noqa: E402

from ufl.utils.sorting import sorted_by_count  # noqa: E402

from ..assembly import PersistentAssembler  # noqa: E402
from ..numpy_helpers import component_dats, write_owned_values  # noqa: E402
from ..profiling import region  # noqa: E402
from .kernels import PointwiseKernels  # noqa: E402
from .operator_cache import (OperatorCache, changed_on_any_rank, check_hit, checking_enabled,  # noqa: E402
                             operator_cache)
from .weights import get_weights, is_real_function  # noqa: E402


def operator_factory(kernels, point_space):
    """Return a constructor of PointwiseJaxOperator for these kernels on this point space.

    Mirrors Firedrake's ml_operator (a two-stage functools.partial): call the result with the
    operands ``(*features, *vectors)`` to get the operator. All operators of the same kernels on
    the same point space share one operator_data dict. Firedrake hashes an operator by the
    identity of its operator_data, so equal operators then hash equal, and an operator that
    appears twice in a form (for example from two derivatives) is evaluated once.
    """
    def make():
        """The operator_data of these kernels on this point space."""
        return {
            'kernels': kernels,
            'point_space': point_space,
            # JaxOperator's own fields: the model is pointwise (inputs_format 1); this class
            # evaluates it itself (_forward), batched over the points by the kernels.
            'model': kernels.pointwise,
            'inputs_format': 1,
        }

    operator_data = operator_cache(point_space).operator_data(kernels, make)
    return functools.partial(PointwiseJaxOperator, function_space=point_space.space(kernels.out_shape),
                             operator_data=operator_data)


def pointwise_operator(pointwise, point_space, n_features, out_shape=(), name="pointwise"):
    """Return a constructor of the operator of a pointwise JAX function.

    Args:
        pointwise: ``f(z, *vectors)`` of one point; z has shape (n_features,).
        point_space: the PointSpace to evaluate on (dimswe.ml.point_spaces).
        n_features: number of scalar feature operands.
        out_shape: value shape of f.
        name: label for logs and errors.

    Returns:
        callable taking the operands ``(*features, *vectors)`` and returning a PointwiseJaxOperator.
    """
    return operator_factory(PointwiseKernels(pointwise, n_features, out_shape, name), point_space)


#: Attribute holding a network's PointwiseKernels on the network object itself (see network_operator).
_NETWORK_KERNELS_ATTRIBUTE = '_dimswe_kernels'


def network_operator(network, point_space, name=None):
    """Return a constructor of the operator of a network, network(z, theta).

    Args:
        network: a dimswe.ml.networks.PointwiseNetwork.
        point_space: the PointSpace to evaluate on.
        name: label; defaults to the network type.

    Returns:
        callable taking ``(*features, weights)``, with network.n_inputs scalar features and a weights
        Function of shape (network.n_params,), and returning a PointwiseJaxOperator.
    """
    # One kernels object per network instance, on every point space, so all operators of a model's
    # network share compiled functions. It is kept on the network (a frozen dataclass, hence
    # object.__setattr__), not in a module-level dict: a dict kept every network's kernels and their
    # compiled XLA programs alive for the whole process, which ran test workers out of memory.
    kernels = getattr(network, _NETWORK_KERNELS_ATTRIBUTE, None)
    if kernels is None:
        kernels = PointwiseKernels(network, network.n_inputs, network.out_shape, name or type(network).__name__)
        object.__setattr__(network, _NETWORK_KERNELS_ATTRIBUTE, kernels)
    factory = operator_factory(kernels, point_space)

    def build(*operands):
        """Check the operands against the network, then build the operator."""
        if len(operands) != network.n_inputs + 1:
            raise ValueError("the network takes " + str(network.n_inputs) + " features and one weights "
                             "Function, got " + str(len(operands)) + " operands")
        if tuple(operands[-1].ufl_shape) != (network.n_params,):
            raise ValueError("the weights must have shape (" + str(network.n_params) + ",), got "
                             + str(operands[-1].ufl_shape))
        return factory(*operands)

    return build


class PointwiseJaxOperator(JaxOperator):
    """A JAX function of one point, evaluated at every quadrature point, with UFL derivatives.

    See the module docstring. Operands are ``(*features, *vectors)``: kernels.n_features scalar UFL
    expressions, then rank-1 operands (weights Functions on vector Real spaces, tangent
    directions, or vector-valued expressions).
    """

    def __init__(self, *operands, function_space, derivatives=None, argument_slots=(), operator_data):
        """Build the operator (as JaxOperator) and check the operand shapes against the kernels."""
        super().__init__(*operands, function_space=function_space, derivatives=derivatives,
                         argument_slots=argument_slots, operator_data=operator_data)
        kernels = operator_data['kernels']
        if len(operands) < kernels.n_features:
            raise ValueError(repr(kernels) + " needs " + str(kernels.n_features) + " features, got "
                             + str(len(operands)) + " operands")
        for feature in operands[:kernels.n_features]:
            if feature.ufl_shape != ():
                raise ValueError("features must be scalar expressions, got shape " + str(feature.ufl_shape))
        for vector in operands[kernels.n_features:]:
            if len(vector.ufl_shape) != 1:
                raise ValueError("vector operands must have rank 1, got shape " + str(vector.ufl_shape))

    # --- structure ------------------------------------------------------------------------

    @property
    def kernels(self):
        """The PointwiseKernels of this operator."""
        return self.operator_data['kernels']

    @property
    def point_space(self):
        """The PointSpace this operator is evaluated on."""
        return self.operator_data['point_space']

    @property
    def features(self):
        """The scalar feature operands."""
        return self.ufl_operands[:self.kernels.n_features]

    @property
    def vector_operands(self):
        """The rank-1 operands (weights, directions, vector expressions)."""
        return self.ufl_operands[self.kernels.n_features:]

    # --- evaluation -----------------------------------------------------------------------

    @functools.cached_property
    def _vector_functions(self):
        """One point-space Function per vector operand that is not a Real Function (else None)."""
        return [None if is_real_function(v) else Function(self.point_space.space(v.ufl_shape))
                for v in self.vector_operands]

    @property
    def _cache(self):
        """The OperatorCache of this operator's point space."""
        return operator_cache(self.point_space)

    def point_inputs(self):
        """Return the inputs at this rank's quadrature points: (z, vectors, in_axes).

        z has shape (npoints, n_features); it comes from the point space's cache, shared by all
        operators of the same features, and must not be modified. Each vector is the full vector
        of a Real Function (in_axes None, shared by all points) or one row per point of a vector
        expression (in_axes 0). Collective (see dimswe.ml.operator_cache).
        """
        z = self._cache.features(self.features).values()
        vectors, in_axes = self.vector_inputs(z.shape[0])
        return z, vectors, in_axes

    @functools.cached_property
    def vector_in_axes(self):
        """The vmap in_axes of the vector operands: None for a Real Function, 0 for a per-point one."""
        return tuple(None if function is None else 0 for function in self._vector_functions)

    def vector_inputs(self, n_points):
        """Return (vectors, in_axes) of the vector operands at this rank's points (see point_inputs)."""
        vectors, in_axes = [], []
        for function, vector in zip(self._vector_functions, self.vector_operands):
            if function is None:
                vectors.append(get_weights(vector))
                in_axes.append(None)
            else:
                with region("jax operator inputs"):
                    function.interpolate(vector)
                vectors.append(np.asarray(function.dat.data_ro).reshape(n_points, -1))
                in_axes.append(0)
        return vectors, tuple(in_axes)

    def _compute_values(self):
        """Evaluate the JAX batch at the current inputs (no cache)."""
        z, vectors, in_axes = self.point_inputs()
        with region("jax operator evaluation"):
            values = self.kernels.batched(in_axes)(jnp.asarray(z), *[jnp.asarray(v) for v in vectors])
            return np.asarray(values)

    def evaluate(self):
        """Return the values at this rank's quadrature points, shape ``(npoints, *out_shape)``.

        The values come from the point space's cache when no input has changed since the last
        evaluation of this operator (or of an equal one); the array is read-only. Collective.
        """
        return self._cache.values(self.kernels, self.ufl_operands, self._compute_values)

    def _forward(self):
        """Evaluate the operator into a new Function of its point space (MLOperator's forward)."""
        result = Function(self.function_space())
        write_owned_values(result.dat, self.evaluate())
        return result

    def vector_vjp(self, cotangent, k):
        """Pull a cotangent at the points back to vector operand k (this rank's contribution).

        Args:
            cotangent: Cofunction on the dual of this operator's point space (dJ/dN at the points),
                or its rank-local flattened values.
            k: index of a vector operand that is a Real Function (shared by all points).

        Returns:
            numpy array of the shape of vector operand k; sum it over the ranks.
        """
        z, vectors, in_axes = self.point_inputs()
        if in_axes[k] is not None:
            raise NotImplementedError("gradients are only available for Real-Function vector operands")
        values = cotangent if isinstance(cotangent, np.ndarray) else np.asarray(cotangent.dat.data_ro)
        weights = values.reshape((z.shape[0],) + self.kernels.out_shape)
        with region("jax operator vjp"):
            # one jitted pullback per (k, in_axes), compiled once
            gradient = self.kernels.batched_vjp(k, in_axes)(jnp.asarray(weights), jnp.asarray(z),
                                                          *[jnp.asarray(v) for v in vectors])
            return np.asarray(gradient)

    # --- derivatives ----------------------------------------------------------------------

    def _ufl_expr_reconstruct_(self, *operands, function_space=None, derivatives=None,
                               argument_slots=None, operator_data=None, add_kwargs={}):
        """Reconstruct the operator, or return its derivative as a UFL expression.

        A reconstruction with unchanged derivatives (from replace() or Firedrake's assembly) goes
        to JaxOperator. One with a raised derivative index is UFL's chain rule (ufl main,
        apply_derivatives, ExternalOperator handler), which appends the direction of operand i to
        the argument slots; the derivative is returned as ordinary UFL (see _derivative).
        """
        if derivatives is None or tuple(derivatives) == tuple(self.derivatives):
            return super()._ufl_expr_reconstruct_(
                *operands, function_space=function_space, derivatives=derivatives,
                argument_slots=argument_slots, operator_data=operator_data, add_kwargs=add_kwargs)
        increments = tuple(d - d0 for d, d0 in zip(derivatives, self.derivatives))
        if any(self.derivatives) or sorted(increments) != [0] * (len(increments) - 1) + [1]:
            raise NotImplementedError("expected one first derivative of an underived operator, got "
                                      + str(derivatives))
        return self._derivative(operands, increments.index(1), argument_slots[-1])

    def _derivative(self, operands, i, direction):
        """Return the derivative in operand i along direction as a UFL expression."""
        kernels = self.kernels
        if i < kernels.n_features:
            jacobian = operator_factory(kernels.feature_derivative(i), self.point_space)(*operands)
            return jacobian * direction
        k = i - kernels.n_features
        if not extract_arguments(direction):
            # tangent direction: a JVP operator, without forming the Jacobian
            return operator_factory(kernels.vector_jvp(k), self.point_space)(*operands, direction)
        dim = operands[i].ufl_shape[0]
        jacobian = operator_factory(kernels.vector_jacobian(k, dim), self.point_space)(*operands)
        return dot(jacobian, direction)


#: Attribute holding the shared jitted functions on the first kernels of their signature (shared_jit).
_SHARED_JITS_ATTRIBUTE = '_dimswe_shared_jits'


def shared_jit(specs, kind, make):
    """Return the jitted function of a fused evaluation or pullback, created by make() on first use.

    specs lists, per operator, its PointwiseKernels (canonical objects, cached by the kernels that
    derive them, so equal operators have the same one), its vmap in_axes and how the function uses
    it; kind is 'fused' or 'pullback'. Forms that differ only in their operands, such as the same
    residual at every RK stage or in every LieSplit substep, then share one jitted function, which
    JAX traces and compiles once per input shape instead of once per form. Each compilation takes
    0.1-0.5 s (plans/jax-nn-plan.md section 10). Kernels are compared by identity.

    The functions are kept on the first operator's kernels, so they live as long as the model's
    kernels do and are freed with them (a module-level registry kept every model's compiled
    programs alive and ran test workers out of memory).

    Args:
        specs: tuple of (kernels, in_axes, use) per operator, at least one.
        kind: 'fused' or 'pullback'.
        make: builds the jitted function.
    """
    owner = specs[0][0]
    registry = getattr(owner, _SHARED_JITS_ATTRIBUTE, None)
    if registry is None:
        registry = {}
        setattr(owner, _SHARED_JITS_ATTRIBUTE, registry)
    signature = (kind, specs)
    function = registry.get(signature)
    if function is None:
        function = registry[signature] = make()
    return function


class FusedEvaluation:
    """Evaluate a fixed list of operators together: one cache check and one jitted JAX call.

    The operators of a form (a network's value, its feature derivatives, its JVPs in the weights)
    usually share their features and become stale together. Evaluating them one by one costs a
    collective cache check, the JAX dispatch and the network's forward pass per operator. Here:

    - the cache entries of all operators are checked with one collective (any stale operator on
      any rank recomputes all of them, the same on every rank);
    - the features of each distinct feature tuple are interpolated once (dimswe.ml.operator_cache);
    - all operators are evaluated in one jitted function, one jax.vmap per operator, compiled once
      per list. XLA can share common subexpressions, such as the network's forward pass, between
      the outputs.

    The values are stored in the cache entries, so other forms with the same operators reuse
    them. Collective: every rank evaluates the same list in the same order.
    """

    def __init__(self, operators):
        """Group the operators by their features; the JAX function is built on first use."""
        self.operators = list(operators)
        # one z per distinct (point space, features); each operator reads its group's z
        groups, self.group_of = [], []
        for operator in self.operators:
            key = (operator.point_space, operator.features)
            if key not in groups:
                groups.append(key)
            self.group_of.append(groups.index(key))
        self.groups = groups
        self._function = None

    def _jax_function(self):
        """The jitted function (zs, vectors) -> tuple of every operator's values at the points.

        Shared by every FusedEvaluation with the same signature (see shared_jit), such as the same
        form at every RK stage, so that it is traced and compiled once per run.
        """
        if self._function is None:
            specs = tuple((operator.kernels, (0,) + operator.vector_in_axes, group)
                          for operator, group in zip(self.operators, self.group_of))

            def make():
                """Jit the fused evaluation of these specs."""
                def fused(zs, vectors):
                    """All operators at the points, one vmap each."""
                    return tuple(jax.vmap(kernels.pointwise, in_axes=in_axes)(zs[group], *vector)
                                 for (kernels, in_axes, group), vector in zip(specs, vectors))
                return jax.jit(fused)

            self._function = shared_jit(specs, 'fused', make)
        return self._function

    def compute(self):
        """Evaluate every operator at the current inputs, without the cache (collective)."""
        zs = [operator_cache(point_space).features(features).values() for point_space, features in self.groups]
        vectors = []
        for operator, group in zip(self.operators, self.group_of):
            vector, _ = operator.vector_inputs(zs[group].shape[0])
            vectors.append(tuple(jnp.asarray(v) for v in vector))
        with region("jax operator evaluation"):
            outputs = self._jax_function()(tuple(jnp.asarray(z) for z in zs), tuple(vectors))
            return [np.asarray(output) for output in outputs]

    def values(self):
        """Return the values of every operator (read-only arrays), from the cache where possible."""
        if not self.operators:
            return []
        caches = [operator._cache for operator in self.operators]
        entries = [cache.entry(operator.kernels, operator.ufl_operands)
                   for cache, operator in zip(caches, self.operators)]
        states = [OperatorCache.local_state(entry) for entry in entries]
        mesh = self.operators[0].point_space.mesh
        if not changed_on_any_rank(mesh, any(stale for _, stale in states)):
            for cache in caches:
                cache.hits += 1
            current = [entry.values for entry in entries]
            if checking_enabled():
                for operator, cached, fresh in zip(self.operators, current, self.compute()):
                    check_hit(mesh, cached, fresh, "the operator " + operator.kernels.name)
            return current
        fresh = self.compute()
        for cache in caches:
            cache.misses += 1
        return [OperatorCache.store(entry, version, values)
                for entry, (version, _), values in zip(entries, states, fresh)]


class FormOperatorValues:
    """A form with its pointwise operators replaced by value Functions that are refreshed on demand.

    Firedrake assembles a form with external operators through its BaseFormAssembler, which on
    every call evaluates the operators, builds a new form with their values substituted and
    assembles that, repeating symbolic work that DIMSWE's persistent assemblers otherwise avoid.
    Here the derivatives are expanded once (so the derived operators of the chain rule appear),
    and each operator is replaced once by its point space cache's ValueFunction. The resulting
    form is ordinary: it compiles to one kernel and is assembled like an analytic form.
    refresh() brings the value Functions up to date before an assembly; operators whose inputs
    have not changed cost a version check (dimswe.ml.operator_cache).

    Attributes:
        form: the replaced form.
        operators: [(operator, ValueFunction)] in creation order (sorted by count, the same on
            every rank, since evaluating operators is collective).
    """

    def __init__(self, form, operators):
        """Store the replaced form and its (operator, ValueFunction) pairs; use from_form."""
        self.form = form
        self.operators = operators
        self.fused = FusedEvaluation([operator for operator, _ in operators])

    @classmethod
    def from_form(cls, form):
        """Return the FormOperatorValues of a UFL Form, or None if the form must stay as it is.

        None means: no external operators, or one that is not a PointwiseJaxOperator, or one with
        an Argument or another external operator among its operands. Firedrake's own path then
        assembles the form.
        """
        if not extract_type(form, ExternalOperator):
            return None
        expanded = expand_derivatives(form)
        operators = sorted_by_count(extract_type(expanded, ExternalOperator))
        for operator in operators:
            if not isinstance(operator, PointwiseJaxOperator):
                return None
            for operand in operator.ufl_operands:
                if extract_arguments(operand) or extract_type(operand, ExternalOperator):
                    return None
        pairs = [(operator, operator_cache(operator.point_space).value_function(
                    operator.kernels, operator.ufl_operands, operator.function_space()))
                 for operator in operators]
        replaced = replace(expanded, {operator: value.function for operator, value in pairs})
        return cls(replaced, pairs)

    def refresh(self):
        """Write the current operator values into the value Functions (collective; one fused evaluation)."""
        for (_, value), values in zip(self.operators, self.fused.values()):
            value.update(values)


class ParameterGradient:
    """Gradients of a 0-form with respect to weights Functions, by one JAX gradient per call.

    Built once for a form whose structure does not change (such as a time stepper's
    adjoint-weighted stage residuals, evaluated at every step with new state and adjoint
    values), so that the form analysis is not repeated:

    - the PointwiseJaxOperators of the form are replaced by the components of one mixed Function
      of their values (one point space per operator);
    - the cotangent d(form)/d(values) is one 1-form on that mixed space, assembled by one
      PersistentAssembler: one assembly per call, whatever the number of operators;
    - the pullback of all cotangents to all weights is one jitted JAX function: the gradient of
      sum_i <cotangent_i, N_i(z_i, ..., weights, ...)> with respect to the weights, with one
      vmap per operator that has a weights operand.

    compute() then evaluates the operators (FusedEvaluation, through the cache: operators whose
    inputs have not changed since the stage solves are not evaluated again), assembles the
    cotangents and runs the pullback. The result is summed over the ranks. The operators are kept
    in creation order (sorted by count), the same on every rank, since evaluating them is
    collective.

    The form must depend on the weights only through the operators, as Real-Function vector
    operands (Firedrake has no Argument on a vector Real space, so a UFL gradient is not
    available there).

    Args:
        form: a UFL 0-form (a functional).
        weights_list: the weights Functions (vector Real spaces) to differentiate with respect to.
    """

    def __init__(self, form, weights_list):
        """Analyse the form once: operators, the mixed value Function and the cotangent form."""
        form = expand_derivatives(form)
        if form.arguments():
            raise ValueError("parameter gradients need a 0-form (a functional)")
        self.weights_list = list(weights_list)
        self.operators = sorted_by_count(extract_type(form, ExternalOperator))
        for operator in self.operators:
            if not isinstance(operator, PointwiseJaxOperator):
                raise NotImplementedError("only PointwiseJaxOperators are supported, got " + type(operator).__name__)
            for operand in operator.ufl_operands:
                if extract_type(operand, ExternalOperator):
                    raise NotImplementedError("operators inside operator operands are not supported")
        self.fused = FusedEvaluation(self.operators)
        # (operator index, [(index in weights_list, vector operand position)]) for the operators
        # that have a weights operand; only these contribute to the gradient
        self.terms = []
        for index, operator in enumerate(self.operators):
            uses = [(w, k) for w, weights in enumerate(self.weights_list)
                    for k, vector in enumerate(operator.vector_operands) if vector == weights]
            for _, k in uses:
                if operator.vector_in_axes[k] is not None:
                    raise NotImplementedError("gradients are only available for Real-Function vector operands")
            if uses:
                self.terms.append((index, uses))
        self.values = None
        self.cotangent = None
        if self.operators:
            space = MixedFunctionSpace([operator.function_space() for operator in self.operators])
            self.values = Function(space)
            parts = split(self.values)
            replaced = replace(form, {operator: part for operator, part in zip(self.operators, parts)})
            coefficients = extract_coefficients(replaced)
            for weights in self.weights_list:
                if weights in coefficients:
                    raise ValueError("the weights appear outside the network operators; their gradient there is "
                                     "not available (Firedrake has no Argument on a vector Real space)")
            if self.terms:
                self.cotangent = PersistentAssembler(derivative(replaced, self.values))
        self._pullback = None

    def _pullback_function(self):
        """The jitted gradient of sum_i <cotangent_i, N_i> with respect to every weights vector."""
        if self._pullback is None:
            specs = tuple((self.operators[index].kernels, (0,) + self.operators[index].vector_in_axes,
                           tuple(uses)) for index, uses in self.terms)

            def make():
                """Jit the gradient of the cotangent-weighted sum of these specs."""
                def total(weights, data):
                    """sum over the terms of the cotangent-weighted operator values."""
                    result = 0.0
                    for (kernels, in_axes, uses), (cotangent, z, vector) in zip(specs, data):
                        vector = list(vector)
                        for w, k in uses:
                            vector[k] = weights[w]
                        values = jax.vmap(kernels.pointwise, in_axes=in_axes)(z, *vector)
                        result = result + jnp.sum(cotangent * values)
                    return result
                return jax.jit(jax.grad(total))

            self._pullback = shared_jit(specs, 'pullback', make)
        return self._pullback

    def compute(self):
        """Return [d(form)/d(weights) for each weights Function] as numpy arrays (same on all ranks)."""
        gradients = [np.zeros(int(np.prod(weights.ufl_shape, dtype=int))) for weights in self.weights_list]
        if self.terms:
            # every operator's current values (the cotangents depend on all of them)
            values = self.fused.values()
            for dat, operator_values in zip(component_dats(self.values), values):
                write_owned_values(dat, operator_values)
            flat = self.cotangent.assemble_flat()
            # the cotangent of operator i is the i-th component's block of the flat array
            offsets = np.cumsum([0] + [operator_values.size for operator_values in values])
            data = []
            for index, uses in self.terms:
                operator = self.operators[index]
                z = operator._cache.features(operator.features).values()
                vector, _ = operator.vector_inputs(z.shape[0])
                vector = [None if any(k == position for _, position in uses) else jnp.asarray(v)
                          for k, v in enumerate(vector)]
                cotangent = flat[offsets[index]:offsets[index + 1]].reshape(values[index].shape)
                data.append((jnp.asarray(cotangent), jnp.asarray(z), tuple(vector)))
            weights = tuple(jnp.asarray(get_weights(w)) for w in self.weights_list)
            with region("jax operator vjp"):
                pulled = self._pullback_function()(weights, tuple(data))
                gradients = [np.asarray(gradient, dtype=float).reshape(-1) for gradient in pulled]
        if self.weights_list:
            comm = self.weights_list[0].function_space().mesh().comm
            gradients = [comm.allreduce(gradient, op=MPI.SUM) for gradient in gradients]
        return gradients


def parameter_gradient(form, weights):
    """Return d(form)/d(weights) for a 0-form, by JAX vector-Jacobian products.

    One-shot use of ParameterGradient: the form may contain any number of PointwiseJaxOperators
    (including derivative operators, for example from a derivative form), and must depend on
    weights only through them, as a vector operand.

    Args:
        form: a UFL 0-form (a functional, such as the adjoint-weighted residual).
        weights: a Function on a vector Real space.

    Returns:
        numpy array of shape (n,) with n the dimension of weights, the same on every rank.
    """
    return ParameterGradient(form, [weights]).compute()[0]
