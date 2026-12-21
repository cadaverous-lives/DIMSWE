"""Shared caches of pointwise-operator inputs and values, checked by data version (plans/jax-nn-plan.md section 10).

Firedrake evaluates an external operator on every assembly of a form that contains it, and
DIMSWE assembles many forms per stage that contain the same operators, or operators of the same
features:

- the projections of B_h and B_S evaluate two derivative operators of one network at the same
  features, and the adjoint and second-order forms contain its second and third derivatives;
- the three rates of the learned physics share their seven features;
- the validation assemblies (PersistentAssembler, AffineSolver's residual check) and the weight
  gradients (ParameterGradient) evaluate operators again at states that have not changed.

So each PointSpace has one OperatorCache with two levels:

- FeatureValues, per tuple of feature expressions: the features interpolated at the points, the
  array ``z`` of shape (npoints, n_features);
- operator values, per (kernels, operands): the values at the points.

The features of one tuple are interpolated together, as one vector-valued expression into a
vector point space, by a PersistentAssembler: one kernel per evaluation, with no per-call setup,
instead of one Firedrake interpolate() per feature.

The cache also keeps one value Function per (kernels, operands) (value_function). DIMSWE's
persistent assemblers put these in place of the operators in their forms
(dimswe.ml.pointwise_operator.FormOperatorValues), so a form with learned operators assembles as
an ordinary form, and the Functions are rewritten only when the operator values change.

Both are recomputed only when the data they read have changed. That is checked with Firedrake's
data versions (``dat.dat_version``; pyop3 increments a buffer's state on every write: data
accessors with write intent, kernels that write the Dat, and PETSc Vec contexts) of every
Function and Constant in the expressions, and of the mesh coordinates, which fix the points. An
expression whose terminals cannot all be versioned, or which contains an external operator, is
never cached.

The decision to recompute is collective: a rank recomputes if the data changed on any rank of the
mesh communicator. Recomputing interpolates the features and reads the weights, which
communicate, so all ranks must take the same branch, also if some write only bumped the version
on some ranks. Every rank calls the caches in the same order, since operators are evaluated in
assembly order (and ParameterGradient sorts them by count).

Set ``DIMSWE_JAX_OPERATOR_CACHE=0`` to disable caching, so that every evaluation recomputes, for
example to rule the cache out when debugging. ``DIMSWE_JAX_OPERATOR_CACHE=check`` keeps the
cache but also recomputes on every hit, and raises StaleCacheError on every rank if the cached
features or values differ from the recomputed ones, naming the operator.

The cache also holds one ``operator_data`` dict per kernels object. Firedrake hashes an external
operator by the identity of its operator_data, so sharing it makes equal operators hash equal,
and Firedrake then evaluates an operator that appears twice in one form only once.

Entries keep their expressions (and so their Functions) alive. Each level keeps at most
MAX_ENTRIES entries, dropping the least recently used.
"""

import collections
import os
import weakref

import numpy as np
from firedrake import Constant, Function, interpolate
from mpi4py import MPI
from ufl import as_vector
from ufl.algorithms.analysis import extract_coefficients, extract_type
from ufl.core.external_operator import ExternalOperator

from ..assembly import PersistentAssembler
from ..numpy_helpers import write_owned_values
from ..profiling import region

# environment variable that disables caching when set to 0/false/no/off
CACHE_ENV = "DIMSWE_JAX_OPERATOR_CACHE"
# entries per cache level (feature tuples, operator values) before the oldest are dropped
MAX_ENTRIES = 4096

# every live OperatorCache, for cache_statistics()
_CACHES = weakref.WeakSet()


class StaleCacheError(RuntimeError):
    """A cache hit returned features or values that differ from a fresh evaluation (check mode)."""


def checking_enabled():
    """Return True if DIMSWE_JAX_OPERATOR_CACHE is check (read on every call)."""
    return os.environ.get(CACHE_ENV, "1").strip().lower() == "check"


def check_hit(mesh, cached, fresh, what):
    """Raise StaleCacheError on every rank if cached differs from fresh on any rank (collective)."""
    cached, fresh = np.asarray(cached), np.asarray(fresh)
    if cached.shape == fresh.shape:
        scale = max(float(np.max(np.abs(fresh), initial=0.0)), 1e-300)
        error = float(np.max(np.abs(cached - fresh), initial=0.0)) / scale
    else:
        error = float("inf")
    if changed_on_any_rank(mesh, not error <= 1e-12):
        raise StaleCacheError(f"stale cache hit for {what} (rank {mesh.comm.rank}: relative difference {error:.3e})")


def caching_enabled():
    """Return False if DIMSWE_JAX_OPERATOR_CACHE is 0, false, no or off (read on every call)."""
    return os.environ.get(CACHE_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def data_versions(terminals):
    """Return the data versions of the terminals as a tuple, or None if one has none.

    Args:
        terminals: Functions and Constants (anything with ``dat.dat_version``).
    """
    try:
        return tuple(int(terminal.dat.dat_version) for terminal in terminals)
    except (AttributeError, TypeError):
        return None


def changed_on_any_rank(mesh, changed):
    """Return True if changed is True on any rank of the mesh communicator (collective)."""
    comm = mesh.comm
    if comm.size == 1:
        return bool(changed)
    return bool(comm.allreduce(bool(changed), op=MPI.LOR))


def versioned_terminals(exprs, mesh):
    """Return the Functions and Constants whose data the expressions read, or None if not cacheable.

    The mesh coordinates are included, since they fix the quadrature points. None is returned if
    an expression contains an external operator (whose own inputs are not tracked here) or if a
    terminal has no data version.

    Args:
        exprs: UFL expressions.
        mesh: the mesh of the point space.
    """
    terminals = {}
    for expr in exprs:
        if extract_type(expr, ExternalOperator):
            return None
        for terminal in list(extract_coefficients(expr)) + list(extract_type(expr, Constant)):
            terminals.setdefault(id(terminal), terminal)
    coordinates = mesh.coordinates
    terminals.setdefault(id(coordinates), coordinates)
    result = list(terminals.values())
    return result if data_versions(result) is not None else None


class FeatureValues:
    """The features of one tuple of expressions at the points of a point space, recomputed when needed.

    Attributes:
        features: the scalar feature expressions.
        terminals: the versioned Functions and Constants the features read, or None if the
            values are recomputed on every call.
        evaluations: number of times the features were interpolated.
    """

    def __init__(self, point_space, features):
        """Set up the interpolation; nothing is interpolated before the first values() call."""
        space = point_space.space()
        self.features = tuple(features)
        self.mesh = point_space.mesh
        # all features at once, into a vector point space; None without features
        self._assembler = None
        if self.features:
            target = point_space.space((len(self.features),))
            self._assembler = PersistentAssembler(interpolate(as_vector(self.features), target))
        self.terminals = versioned_terminals(self.features, point_space.mesh) if caching_enabled() else None
        self.evaluations = 0
        self._n_points = int(np.asarray(Function(space).dat.data_ro).shape[0])
        self._version = None
        self._z = None

    def values(self):
        """Return z, shape (npoints, n_features), at the current data (read-only; do not modify).

        Collective: every rank of the mesh communicator must call it.
        """
        version = data_versions(self.terminals) if self.terminals is not None else None
        stale = self._z is None or version is None or version != self._version
        if not changed_on_any_rank(self.mesh, stale):
            if checking_enabled():
                check_hit(self.mesh, self._z, self._interpolate(), "the features " + repr(self.features))
            return self._z
        z = self._interpolate()
        self.evaluations += 1
        self._z, self._version = z, version
        return z

    def _interpolate(self):
        """Interpolate the features at the points; return z (read-only).

        The owned values of the vector point-space Function are (npoints, n_features) in C order,
        so its flattened copy reshapes to z directly.
        """
        with region("jax operator inputs"):
            if self._assembler is None:
                z = np.zeros((self._n_points, 0))
            else:
                z = self._assembler.assemble_flat().reshape(self._n_points, len(self.features))
        z.setflags(write=False)
        return z


class ValueFunction:
    """A point-space Function holding an operator's values, rewritten only when they change.

    Attributes:
        function: the Function (it stands in for the operator in forms).
        source: the values array last written (the cache returns the same array object until it
            recomputes, so an identical object means the Function is up to date).
    """

    def __init__(self, function):
        """Wrap a point-space Function; nothing is written yet."""
        self.function = function
        self.source = None

    def update(self, values):
        """Write values into the Function unless they are the array written last.

        The decision is the same on every rank: the cache recomputes (a new array) collectively.
        """
        if values is not self.source:
            write_owned_values(self.function.dat, values)
            self.source = values


class _ValueEntry:
    """Cached values of one operator: the terminals it reads, their versions and the values."""

    def __init__(self, terminals):
        """Start empty; terminals is None for an operator that is never cached."""
        self.terminals = terminals
        self.version = None
        self.values = None


class OperatorCache:
    """Feature and value caches of the pointwise operators on one point space (see the module docstring).

    Attributes:
        point_space: the PointSpace the cached operators are evaluated on.
        hits, misses: operator-value lookups answered from the cache, and recomputed.
    """

    def __init__(self, point_space):
        """Empty caches for this point space."""
        self.point_space = point_space
        self.hits = 0
        self.misses = 0
        self._features = collections.OrderedDict()
        self._values = collections.OrderedDict()
        self._functions = {}
        self._operator_data = {}
        _CACHES.add(self)

    def operator_data(self, kernels, make):
        """Return the shared operator_data dict of kernels on this point space, made by make() once."""
        if kernels not in self._operator_data:
            self._operator_data[kernels] = make()
        return self._operator_data[kernels]

    @staticmethod
    def _lookup(table, key, make):
        """Return table[key], creating it with make(); keep the table to MAX_ENTRIES (LRU)."""
        if key in table:
            table.move_to_end(key)
            return table[key]
        entry = table[key] = make()
        while len(table) > MAX_ENTRIES:
            table.popitem(last=False)
        return entry

    def features(self, features):
        """Return the FeatureValues of a tuple of feature expressions (shared by all its operators)."""
        features = tuple(features)
        return self._lookup(self._features, features, lambda: FeatureValues(self.point_space, features))

    def entry(self, kernels, operands):
        """Return the cache entry of the operator (kernels, operands), created on first use (LRU)."""
        operands = tuple(operands)

        def make():
            """A new entry, with the terminals of the operands (None if caching is disabled)."""
            terminals = versioned_terminals(operands, self.point_space.mesh) if caching_enabled() else None
            return _ValueEntry(terminals)

        return self._lookup(self._values, (kernels, operands), make)

    @staticmethod
    def local_state(entry):
        """Return (version, stale) of an entry on this rank: its current data version, and whether
        its cached values are missing or older (local; combine over the ranks before acting)."""
        version = data_versions(entry.terminals) if entry.terminals is not None else None
        return version, entry.values is None or version is None or version != entry.version

    @staticmethod
    def store(entry, version, values):
        """Keep freshly computed values in an entry (if they can be versioned); return them read-only."""
        values = np.array(values)
        values.setflags(write=False)
        if version is not None:
            entry.version, entry.values = version, values
        return values

    def values(self, kernels, operands, compute):
        """Return the values of the operator (kernels, operands), calling compute() only if needed.

        Args:
            kernels: the operator's PointwiseKernels.
            operands: the operator's operands (features, then vector operands).
            compute: returns the values at the points as a numpy array.

        Returns:
            read-only numpy array; do not modify it.

        Collective: every rank of the mesh communicator must call it, in the same order. Groups of
        operators are evaluated together by dimswe.ml.pointwise_operator.FusedEvaluation, with
        entry, local_state and store.
        """
        entry = self.entry(kernels, operands)
        version, stale = self.local_state(entry)
        if not changed_on_any_rank(self.point_space.mesh, stale):
            self.hits += 1
            if checking_enabled():
                check_hit(self.point_space.mesh, entry.values, np.array(compute()), "the operator " + kernels.name)
            return entry.values
        self.misses += 1
        return self.store(entry, version, compute())

    def value_function(self, kernels, operands, space):
        """Return the ValueFunction of the operator (kernels, operands), created on first use.

        One per operator, shared by every form that contains it, and never evicted, since forms
        keep using their Functions (the number of distinct operators in a model's forms is fixed).

        Args:
            kernels: the operator's PointwiseKernels.
            operands: the operator's operands.
            space: the operator's point-space function space.
        """
        key = (kernels, tuple(operands))
        if key not in self._functions:
            self._functions[key] = ValueFunction(Function(space))
        return self._functions[key]

    def statistics(self):
        """Return hits, misses and entry counts of this cache."""
        return {"hits": self.hits, "misses": self.misses, "operators": len(self._values),
                "feature_sets": len(self._features), "value_functions": len(self._functions),
                "feature_interpolations": sum(entry.evaluations for entry in self._features.values())}


def operator_cache(point_space):
    """Return the OperatorCache of a point space, created on first use."""
    cache = getattr(point_space, "operator_cache", None)
    if cache is None:
        cache = OperatorCache(point_space)
        point_space.operator_cache = cache
    return cache


def cache_statistics():
    """Return the statistics of all live operator caches, summed (zeros if there are none)."""
    total = {"hits": 0, "misses": 0, "operators": 0, "feature_sets": 0, "value_functions": 0,
             "feature_interpolations": 0}
    for cache in list(_CACHES):
        for name, value in cache.statistics().items():
            total[name] += value
    return total
