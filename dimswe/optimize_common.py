"""Backend-neutral layer of DIMSWE's PDE-constrained optimization.

The main entry points are ``Lagrangian_ODEConstrainedOptimization`` (discrete adjoint gradient
and Hessian-vector products for time-dependent problems) and
``SteadyStateConstrainedOptimization`` (second-order-adjoint Hessian-vector products for
elliptic problems). Both wrap their objective/gradient/HVP in a ``ReducedProblem`` that
handles scaling, free masks and bounds. Also here: the trajectory helpers, the objectives,
``ParametricInitialCondition`` (initial-condition parameters to initial state),
``taylor_test`` and the checkpoint modes.

Nothing in this module depends on an optimizer library. The optimizer backends live in their
own modules (today ``dimswe.optimize_scipy``, for ``scipy.optimize.minimize``); the drivers'
``optimize`` methods import the backend lazily (TODO-optimization-backends.md section 2).
"""
import dataclasses
import importlib
import math
import os
import time

from firedrake import assemble, inner, norm, LinearVariationalProblem, LinearVariationalSolver, Constant, derivative, split
import numpy as np
from .numpy_helpers import (set_mixed_function_from_flattened_array, create_flattened_numpy_arr_from_mixed_function,
                            create_global_numpy_arr_from_mixed_function)
from .profiling import region, timed
def create_states(model, nsteps):
    """Allocate storage for a discrete trajectory of nsteps+1 states and their time levels.

    Returns (xns, xn_subs, tns): lists of Firedrake Functions and time Constants indexed
    0..nsteps, in the layout used by compute_states and the adjoint/HVP sweeps.
    """
    xns = []
    xn_subs = []
    tns = []
    for i in range(nsteps+1):
        t = model.get_t_var()
        xn, xn_sub, x_split = model.get_full_var('x'+str(i), split_x_and_aux=True)
        xns.append(xn)
        xn_subs.append(xn_sub)
        tns.append(t)
    return xns, xn_subs, tns

def compute_states(xns, xn_subs, tns, model, timestepper, nsteps, dt, x0, t0, store_prefix=None):
    """Integrate x0 from t0 over nsteps steps, storing every state in xns.

    With store_prefix, step n also stores its stage values in the timestepper under the slot
    (store_prefix, n), for the trajectory stage checkpoint.
    """
    xns[0][0].assign(x0[0])
#DO WE NEED TO DO SOMETHING LIKE THIS?
#    xns[0][1].assign(x0[1])
    tns[0].assign(t0)
    for n in range(nsteps):
#WHY DO WE NEED TO DO?
#THERE IS SOME SORT OF DATA BEING CARRIED BETWEEN STEPS...
        timestepper.reset_internal_vars()
        slots = {} if store_prefix is None else {'store_slot': (store_prefix, n)}
        timestepper.take_forward_step(xns[n+1], xn_subs[n+1], xns[n], tns[n], dt, **slots)
        tns[n+1].assign(tns[n] + dt)

def create_tangent_states(model, nsteps):
    """Create storage for a tangent-linear trajectory w_0..w_nsteps.

    Each entry is a one-element list [w_n] holding an x-space Function, matching the [x, aux] list
    convention of create_states for the entries take_tangent_step reads (only index 0). Tangents of
    the aux variables are never stored, since the aux variables are recomputed in every stage.
    """
    wns = []
    for i in range(nsteps+1):
        w, _, _ = model.get_x_var('w'+str(i))
        wns.append([w])
    return wns

def compute_states_and_tangents(xns, tns, wns, timestepper, nsteps, dt, x0, w0, t0, checkpoint_prefix=None):
    """Integrate the state and its tangent-linear perturbation together, storing every step.

    x0 is the [x, aux] start state as for compute_states, w0 the x-space start tangent (a
    Function, or None for zero, as for coefficient-only directions), and t0 the start time. The
    parameter direction must already be set on the timestepper with set_numpy_parameters_direction.
    take_tangent_step also writes the forward update, so the states cost no extra forward solves.
    With checkpoint_prefix, step n restores its stage values from the slot
    (checkpoint_prefix, n) stored by compute_states instead of solving them,
    and stores its tangent stages there.
    """
    xns[0][0].assign(x0[0])
    if w0 is None:
        wns[0][0].assign(0)
    else:
        wns[0][0].assign(w0)
    tns[0].assign(t0)
    for n in range(nsteps):
        # same reset per step as compute_states, so the stage solvers see the same initial guesses
        timestepper.reset_internal_vars()
        slots = {} if checkpoint_prefix is None else {'checkpoint_slot': (checkpoint_prefix, n)}
        timestepper.take_tangent_step(wns[n+1], wns[n], xns[n], tns[n], dt, xnp1=xns[n+1], **slots)
        tns[n+1].assign(tns[n] + dt)

def compute_state_block(model, timestepper, nblocks, nsteps, dt, x0, t0):
    """Integrate nblocks consecutive blocks of nsteps steps from x0 and t0, storing boundary states.

    Each block starts from the last state of the previous one (or x0 for the first). Returns
    (xns, xn_subs, steps, tns) where each list has nblocks entries containing the boundary
    states (start and end of each block).
    """
    xns = []
    xn_subs = []
    tns = []
    steps = []
    for k in range(nblocks):
        xn, xn_sub, tn = create_states(model, nsteps)
        if (k==0):
            compute_states(xn, xn_sub, tn, model, timestepper, nsteps, dt, x0, t0)
        else:
            compute_states(xn, xn_sub, tn, model, timestepper, nsteps, dt, xns[k-1][-1], tns[k-1][-1])
        xns.append(xn[::nsteps])
        xn_subs.append(xn_sub[::nsteps])
        tns.append(tn[::nsteps])
        steps.append(nsteps)
    return xns, xn_subs, steps, tns


class _Objective:
    """Base class for objectives that compare model states against data at observation steps.

    An objective is made of data blocks. Each block is integrated from its own start state for
    nsteps steps, and the model state is compared with data at the steps in
    get_observation_steps(). Subclasses supply the data and the UFL forms used for the loss and
    for the adjoint source term.
    """

    def get_observation_steps(self):
        """Return the sorted step indices (within a block, in 1..nsteps) where data is compared."""
        raise NotImplementedError

    def get_observation(self, block_id, obs_index):
        """Return the data state ([x, aux] list) for observation obs_index of block block_id."""
        raise NotImplementedError

    def build_forms(self, mismatch, mismatch_split, xtest, xtest_subs, dx):
        """Return (loss_form, source_form) for a mismatch Function (model state minus data).

        loss_form is the 0-form contribution of one observation to the loss, and source_form is
        its derivative with respect to the state, as a 1-form in the test function xtest.
        """
        raise NotImplementedError

#EVENTUALLY ADD REGULARIZED OBJECTIVE ALSO
class L2Objective(_Objective):
    """Simple L2 misfit objective comparing the final state of each block to target data.

    Args:
        data_blocks: list of [start_state, final_data] pairs (each an [x, aux] list).
        t_blocks: list of start times for each block.
        nsteps: number of time steps per block.
        dx: integration measure for the loss.
    """

    def __init__(self, data_blocks, t_blocks, nsteps, dx):
        """Store data blocks, start times, number of steps and integration measure."""
        self.data_blocks = data_blocks
        self.t_blocks = t_blocks
        self.num_data_blocks = len(self.data_blocks)
        self.nsteps = nsteps
        self.dx = dx

#THIS IS A LITTLE WRONG, AND SHOULD REALLY BE PART OF ConstrainedOptimizer...
####
    def jac_x(self, x, coeffs):
        """Return x (identity Jacobian action with respect to the state)."""
        return x

    def jacT_x(self, x, coeffs):
        """Return x (identity transpose Jacobian action with respect to the state)."""
        return x
###

    def jac_coeffs(self, x, coeffs):
        """Return zero (this objective has no coefficient dependence)."""
        return 0


    def jacT_coeffs(self, x, coeffs):
        """Return zero (this objective has no coefficient dependence)."""
        return 0

    def evaluate(self, block_id, soln, tns):
        """Evaluate ``0.5 * ||soln - data||^2`` for block block_id at the final observation step."""
#THIS INCLUDES AUX VARIABLES FOR DIRK AND IRK CASES- PROBABLY TRY TO AVOID THOSE IF POSSIBLE?
        residual = soln[0] - self.data_blocks[block_id][1][0]
        return assemble(0.5*inner(residual,residual)*self.dx)

    def get_observation_steps(self):
        """Only the final state of each block is compared."""
        return [self.nsteps]

    def get_observation(self, block_id, obs_index):
        """The data for the final state of a block is the second entry of the block."""
        return self.data_blocks[block_id][1]

    def build_forms(self, mismatch, mismatch_split, xtest, xtest_subs, dx):
        """Unweighted 0.5*||mismatch||^2 loss and its state derivative."""
        return 0.5*inner(mismatch, mismatch)*dx, inner(xtest, mismatch)*dx


class ObservationL2Objective(_Objective):
    """Weighted L2 misfit at an arbitrary set of observation steps within each block.

    This covers the three loss types used by the optimization workflow:

    - final state only: one block, obs_steps = [nsteps]
    - windowed: several blocks restarted from data, obs_steps = [nsteps]
    - trajectory: one block, obs_steps = [K, 2K, ..., nsteps]

    data_blocks[i][0] is the start state of block i, and data_blocks[i][k+1] is the data at step
    obs_steps[k]. Each entry is an [x, aux] list as returned by get_full_var(split_x_and_aux=True).
    t_blocks[i][0] is the start time of block i.

    The loss for one observation is loss_scale * 0.5 * sum_var w_var * ||x_var - d_var||^2. When
    var_weights is None, the unweighted mixed inner product is used instead.
    """

    def __init__(self, data_blocks, t_blocks, nsteps, obs_steps, dx, var_weights=None, loss_scale=1.0):
        self.data_blocks = data_blocks
        self.t_blocks = t_blocks
        self.num_data_blocks = len(self.data_blocks)
        self.nsteps = nsteps
        self.obs_steps = sorted(obs_steps)
        self.dx = dx
        self.var_weights = var_weights
        self.loss_scale = loss_scale

        if len(self.obs_steps) == 0:
            raise ValueError('at least one observation step is required')
        if len(set(self.obs_steps)) != len(self.obs_steps):
            raise ValueError('observation steps must be unique')
        if self.obs_steps[0] < 1 or self.obs_steps[-1] > nsteps:
            raise ValueError('observation steps must lie in 1..nsteps')
        for i, block in enumerate(self.data_blocks):
            if len(block) != len(self.obs_steps) + 1:
                raise ValueError('data block ' + str(i) + ' has ' + str(len(block)) + ' states, expected start state plus ' + str(len(self.obs_steps)) + ' observations')

    def get_observation_steps(self):
        """Return the sorted list of observation step indices (obs_steps)."""
        return self.obs_steps

    def get_observation(self, block_id, obs_index):
        """Return the data state at observation obs_index of block block_id.

        data_blocks[block_id][0] is the start state, so the observation at index obs_index
        is data_blocks[block_id][obs_index + 1].
        """
        return self.data_blocks[block_id][obs_index+1]

    def build_forms(self, mismatch, mismatch_split, xtest, xtest_subs, dx):
        """Build the (optionally per-variable weighted) loss and adjoint source forms."""
        scale = Constant(self.loss_scale)
        if self.var_weights is None:
            return scale*0.5*inner(mismatch, mismatch)*dx, scale*inner(xtest, mismatch)*dx
        loss_form = 0
        source_form = 0
        for var, residual in mismatch_split.items():
            weight = Constant(self.var_weights.get(var, 1.0))
            loss_form = loss_form + scale*weight*0.5*inner(residual, residual)*dx
            source_form = source_form + scale*weight*inner(xtest_subs[var], residual)*dx
        return loss_form, source_form


@dataclasses.dataclass(frozen=True)
class Segment:
    """One part of a ReducedProblem's full parameter vector, for layout and reporting.

    The full vector is the concatenation of its segments, in order (TODO-optimization-backends.md
    section 3.2). A replicated segment holds the same values on every rank (scalar coefficients,
    network weights, initial-condition parameters); a distributed segment holds this rank's share
    of a field (initial states, steady DG0 fields), so its size differs between ranks.

    Attributes:
        name: unique label, for example 'coeffs', 'weights:<owner>.<name>', 'ic:0', 'ic-params'.
        kind: what the values are: 'coeffs', 'weights', 'ic', 'ic-params', 'steady-R',
            'steady-field' or 'parameters' (unspecified).
        size: number of entries of the full vector on this rank.
        distributed: True if the entries are this rank's share of a distributed vector.
        unravel: for a network's weights, the function mapping its flat weights to the layer
            arrays (PointwiseNetwork.unravel), or None; used by optimizers that precondition
            per weight matrix (optax shampoo and soap, section 7.6).
    """
    name: str
    kind: str
    size: int
    distributed: bool = False
    unravel: object = dataclasses.field(default=None, compare=False)


def _env_flag(name):
    """True if the environment variable name is set to 1/true/yes (case-insensitive)."""
    return os.environ.get(name, '').strip().lower() in ('1', 'true', 'yes')


class ReducedProblem():
    """Wrap a full-space objective/gradient pair into the reduced, scaled space seen by an optimizer.

    The optimizer variables are z = x[free] / scale[free]; entries of x outside free_mask stay at
    their initial values. fun and jac are memoized on the last evaluated point, so evaluating the
    initial point (or the point reported to a callback) does not trigger extra model runs.

    If full_hessp(x_full, v_full) is given, hessp(z, p) provides reduced Hessian-vector products
    for second-order methods. With x = P S z + x_fixed (P scatters free entries, S the free
    scaling), the reduced Hessian is S P^T H_full P S, so hessp maps p to the full direction
    v_full = P S p (zero on fixed entries) and returns (H_full v_full)[free] * scale[free]. HVP
    calls are counted in nhvp, separately from nfev and njev, and are not memoized, since
    optimizers call hessp with a new direction each time.

    Parallel layout (TODO-optimization-backends.md section 3.2): the full vector is a list of
    Segments, each replicated (the same on every rank) or distributed (this rank's share). With an
    MPI communicator comm of more than one rank, global_dot, global_norm, global_max_abs and
    segment_norms count every replicated entry once and sum the distributed ones over the ranks.
    When some segment is distributed, the memo's "same point?" test is also reduced over the
    ranks (collective memo, section 3.3), so all ranks take the same, collective, path. Without
    comm (or on one rank) every reduction is local, which is the serial behaviour.

    Args:
        full_fun: full-space objective, x_full -> float.
        full_jac: full-space gradient, x_full -> array like x_full.
        x0_full: initial full parameter vector (this rank's entries).
        free_mask: boolean array, True for optimized entries (default: all).
        scaling_factors: positive array; z = x / scale on free entries (default: ones).
        bounds: (lb, ub) pair of full-length arrays, or None.
        full_hessp: optional full-space Hessian-vector product, (x_full, v_full) -> array.
        comm: optional mpi4py communicator of the mesh; None means serial.
        segments: optional list of Segment, whose sizes add up to len(x0_full); default one
            replicated segment named 'parameters'.
    """

    def __init__(self, full_fun, full_jac, x0_full, free_mask=None, scaling_factors=None, bounds=None, full_hessp=None,
                 comm=None, segments=None):
        self.full_fun = full_fun
        self.full_jac = full_jac
        self.full_hessp = full_hessp
        self.x0_full = np.array(x0_full, dtype=float).copy()
        n = self.x0_full.size
        self.free_mask = np.ones(n, dtype=bool) if free_mask is None else np.array(free_mask, dtype=bool)
        self.scale = np.ones(n) if scaling_factors is None else np.array(scaling_factors, dtype=float)
        if self.free_mask.shape != (n,) or self.scale.shape != (n,):
            raise ValueError('free_mask and scaling_factors must match the size of the initial guess')
        self._set_layout(comm, segments)
        # a distributed segment may have no free entry on some rank, so count free entries globally
        free_somewhere = bool(np.any(self.free_mask))
        if self.is_distributed:
            free_somewhere = any(self.comm.allgather(free_somewhere))
        if not free_somewhere:
            raise ValueError('at least one parameter must be free')
        if np.any(self.scale[self.free_mask] <= 0):
            raise ValueError('scaling factors must be positive')
        self.bounds = bounds
        self.z0 = self.to_reduced(self.x0_full)
        self.nfev = 0
        self.njev = 0
        self.nhvp = 0
        self._fun_cache = None
        self._jac_cache = None
        # debug check of replicated values (check_replicated), off unless asked for
        self.check_replicated_values = _env_flag('DIMSWE_CHECK_REPLICATED')

    # --- layout ------------------------------------------------------------------------------

    def _set_layout(self, comm, segments):
        """Store comm and segments, and index the reduced vector z by segment.

        Sets segments, comm, rank, is_parallel, is_distributed, the slice of z belonging to
        each segment (_reduced_slices) and a mask of the z entries in distributed segments.
        """
        n = self.x0_full.size
        if segments is None:
            segments = [Segment('parameters', 'parameters', n, False)]
        segments = tuple(segments)
        if sum(int(seg.size) for seg in segments) != n:
            raise ValueError('segment sizes ' + str([seg.size for seg in segments]) + ' do not add up to the '
                             + str(n) + ' entries of the initial guess')
        names = [seg.name for seg in segments]
        if len(set(names)) != len(names):
            raise ValueError('segment names must be unique, got ' + str(names))
        self.segments = segments
        self.comm = comm
        self.rank = 0 if comm is None else int(comm.rank)
        self.is_parallel = comm is not None and comm.size > 1
        # reductions and the collective memo are needed only when ranks hold different values
        self.is_distributed = self.is_parallel and any(seg.distributed for seg in segments)
        # z holds the free entries in full-vector order, so each segment is a contiguous slice of z
        self._reduced_slices = {}
        self._distributed_z = np.zeros(int(np.count_nonzero(self.free_mask)), dtype=bool)
        start_full = start_z = 0
        for seg in segments:
            nfree = int(np.count_nonzero(self.free_mask[start_full:start_full + seg.size]))
            self._reduced_slices[seg.name] = slice(start_z, start_z + nfree)
            self._distributed_z[start_z:start_z + nfree] = seg.distributed
            start_full += seg.size
            start_z += nfree

    def segment_slices(self):
        """Return {segment name: slice of the reduced vector z} for this rank's entries."""
        return dict(self._reduced_slices)

    def global_dot(self, a, b):
        """Dot product of two reduced vectors over all ranks (replicated entries counted once)."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if not self.is_distributed:
            return float(np.dot(a, b))
        dist = self._distributed_z
        local = float(np.dot(a[dist], b[dist]))
        return float(np.dot(a[~dist], b[~dist])) + float(self.comm.allreduce(local))

    def global_norm(self, a):
        """2-norm of a reduced vector over all ranks (replicated entries counted once)."""
        return math.sqrt(max(self.global_dot(a, a), 0.0))

    def global_max_abs(self, a):
        """Largest absolute entry of a reduced vector over all ranks (0 for an empty vector)."""
        a = np.abs(np.asarray(a, dtype=float))
        if not self.is_distributed:
            return float(a.max()) if a.size else 0.0
        dist = self._distributed_z
        local = float(a[dist].max()) if np.any(dist) else 0.0
        replicated = float(a[~dist].max()) if np.any(~dist) else 0.0
        return max(replicated, max(self.comm.allgather(local)))

    def segment_norms(self, a):
        """Return {segment name: global 2-norm of the segment's part of the reduced vector a}.

        Collective when the problem is distributed: one reduction for all distributed segments.
        Segments without free entries get 0.
        """
        a = np.asarray(a, dtype=float)
        squares = np.array([float(np.dot(a[sl], a[sl])) for sl in self._reduced_slices.values()])
        if self.is_distributed:
            dist = np.array([seg.distributed for seg in self.segments])
            if np.any(dist):
                # gather each rank's list of squared norms and add them entry by entry (an
                # allreduce of a Python list would concatenate the lists instead of summing)
                gathered = np.array(self.comm.allgather(squares[dist].tolist()), dtype=float)
                squares[dist] = gathered.sum(axis=0)
        return {seg.name: math.sqrt(value) for seg, value in zip(self.segments, squares)}

    def check_replicated(self, a):
        """Return the largest difference between ranks in the replicated entries of a (collective).

        Replicated entries must agree on every rank; a difference means a missed reduction (for
        example a weight gradient that is not summed over the ranks). Returns 0.0 in serial.
        """
        if not self.is_parallel:
            return 0.0
        a = np.asarray(a, dtype=float)
        replicated = a[~self._distributed_z]
        reference = self.comm.bcast(replicated if self.rank == 0 else None, root=0)
        local = float(np.max(np.abs(replicated - reference))) if replicated.size else 0.0
        return max(self.comm.allgather(local))

    def _assert_replicated(self, a, what):
        """Raise RuntimeError if check_replicated_values is on and a's replicated entries differ."""
        if self.check_replicated_values and self.is_parallel:
            difference = self.check_replicated(a)
            if difference > 0.0:
                raise RuntimeError('replicated entries of the ' + what + ' differ between ranks by up to '
                                   + str(difference) + ' (DIMSWE_CHECK_REPLICATED)')

    def _same_point(self, cache, z):
        """True if cache holds the point z; reduced over the ranks when the problem is distributed.

        The collective form makes every rank agree on a cache hit, so no rank skips a collective
        model evaluation that another rank enters (TODO-optimization-backends.md section 3.3).
        """
        local = cache is not None and np.array_equal(cache[0], z)
        if self.is_distributed:
            return all(self.comm.allgather(bool(local)))
        return local

    # --- maps between full and reduced variables -----------------------------------------------

    def to_full(self, z):
        """Map reduced, scaled variables back to the full parameter vector."""
        x = self.x0_full.copy()
        x[self.free_mask] = np.asarray(z) * self.scale[self.free_mask]
        return x

    def to_reduced(self, x):
        """Map a full parameter vector to reduced, scaled variables."""
        return np.asarray(x)[self.free_mask] / self.scale[self.free_mask]

    def restart(self, z):
        """Make the reduced point z the start of the next optimization (multi-stage runs, section 8.1).

        Every backend starts from z0, so this is all a new stage needs. The memo is kept: when z is
        the point the previous stage evaluated last, the next stage's first evaluation is free.
        """
        z = np.array(z, dtype=float)
        if z.shape != self.z0.shape:
            raise ValueError('restart point has ' + str(z.size) + ' entries, the problem has ' + str(self.z0.size))
        self.z0 = z

    # --- objective, gradient and Hessian-vector products ---------------------------------------

    def fun(self, z):
        """Objective in reduced variables (memoized on the last point)."""
        if self._same_point(self._fun_cache, z):
            return self._fun_cache[1]
        self._assert_replicated(z, 'point')
        value = float(self.full_fun(self.to_full(z)))
        self.nfev += 1
        self._fun_cache = (np.array(z, copy=True), value)
        return value

    def jac(self, z):
        """Gradient in reduced variables: chain rule through the scaling (memoized)."""
        if self._same_point(self._jac_cache, z):
            return self._jac_cache[1]
        g_full = np.asarray(self.full_jac(self.to_full(z)))
        g = g_full[self.free_mask] * self.scale[self.free_mask]
        self.njev += 1
        self._assert_replicated(g, 'gradient')
        self._jac_cache = (np.array(z, copy=True), g.copy())
        return g

    def has_hessp(self):
        """Return True if Hessian-vector products are available."""
        return self.full_hessp is not None

    def direction_to_full(self, p):
        """Map a reduced direction p to the full space: v[free] = p * scale[free], zero elsewhere.

        Unlike to_full, this is the linear part of the map only, since fixed entries do not move.
        """
        v = np.zeros_like(self.x0_full)
        v[self.free_mask] = np.asarray(p, dtype=float) * self.scale[self.free_mask]
        return v

    def hessp(self, z, p):
        """Reduced Hessian-vector product H_z p = (H_full(x) v_full)[free] * scale[free].

        x = to_full(z) and v_full = direction_to_full(p). This is the second-order counterpart of
        jac's chain rule through the scaling; the scaling enters twice, once for the direction
        and once for the result, so H_z = S P^T H_full P S is symmetric.
        """
        if self.full_hessp is None:
            raise ValueError('this ReducedProblem has no Hessian-vector product (full_hessp is None)')
        hv_full = np.asarray(self.full_hessp(self.to_full(z), self.direction_to_full(p)), dtype=float)
        if hv_full.shape != self.x0_full.shape:
            raise ValueError('full_hessp returned shape ' + str(hv_full.shape) + ', expected ' + str(self.x0_full.shape))
        self.nhvp += 1
        return hv_full[self.free_mask] * self.scale[self.free_mask]

    def cached_fun(self, z):
        """Return the cached objective at z, or None if z was not the last evaluated point.

        Collective when the problem is distributed (see _same_point).
        """
        if self._same_point(self._fun_cache, z):
            return self._fun_cache[1]
        return None

    def cached_jac(self, z):
        """Return the cached gradient at z, or None if z was not the last evaluated point.

        Collective when the problem is distributed (see _same_point).
        """
        if self._same_point(self._jac_cache, z):
            return self._jac_cache[1]
        return None

    def reduced_bounds(self):
        """Return the bounds (lb, ub) in reduced variables, or None if the problem is unbounded.

        Only free entries are kept, and each bound is divided by its scaling factor, so the arrays
        match the optimizer vector z. Infinite bounds stay infinite. Each optimizer backend turns
        them into its own bounds object (for SciPy, dimswe.optimize_scipy.scipy_bounds).
        """
        if self.bounds is None:
            return None
        lb, ub = self.bounds
        lb = np.array(lb, dtype=float)[self.free_mask] / self.scale[self.free_mask]
        ub = np.array(ub, dtype=float)[self.free_mask] / self.scale[self.free_mask]
        return lb, ub


class ParametricInitialCondition():
    """Differentiable map from analytic initial-condition parameters to the discrete initial state.

    The named entries of parameters['initial-conditions'] are replaced by R-space Functions, and
    the initial condition is rebuilt from these symbolic values, so its expressions depend on the
    parameters through UFL. forward(p) projects the expressions onto the model x space exactly as
    model.initialize does. The tangent dx0/dp_j is the projection of the Gateaux derivative of the
    expressions (computed with ufl.derivative), since projection is linear, and backward(g) applies
    the transpose of the Jacobian to a dual gradient g = dJ/dx0, giving dJ/dp.

    Only the prognostic x variables are differentiated. Quantities that are interpolated once at
    model initialization (coriolis, bottom topography) are held fixed.

    Point cache: the initial state, the
    tangents and the second tangents depend only on the parameter values, not on the HVP
    direction or the model trajectory. With cache=True (the default) they are kept for the most
    recent parameter point and reused until the parameters change. An optimizer calls jac and
    then many hessp at one point, so all of them after the first projection are free. The
    parameters are replicated, so every rank hits or misses the cache together. clear_cache()
    drops the cached values, for example to time a cold evaluation.

    Persistent projections: every
    projection of an expression onto a component of x0, a tangent or a second tangent is a
    PersistentProjector, built on first use and kept. Its mass matrix is factored once per space
    (shared with all other projectors through the model's mass-solver cache) and its right-hand
    side assembled persistently, so a projection at a new point costs one assembly and one
    triangular solve instead of a new solver with its own LU factorization.
    """

    def __init__(self, model, parameters, param_names, cache=True):
        from copy import deepcopy
        from firedrake import Function, FunctionSpace
        import ufl
        from ufl.algorithms import expand_derivatives
        from ufl.constantvalue import Zero

        self.model = model
        self.param_names = list(param_names)
        if len(self.param_names) == 0:
            raise ValueError('at least one initial-condition parameter is required')
        ic_parameters = parameters['initial-conditions']
        for name in self.param_names:
            if name not in ic_parameters:
                raise KeyError("unknown initial-condition parameter 'initial-conditions." + name + "'")
            if isinstance(ic_parameters[name], bool) or not isinstance(ic_parameters[name], (int, float)):
                raise ValueError("initial-condition parameter '" + name + "' must be numeric")

        self.comm = model.mesh.comm
        R = FunctionSpace(model.mesh, 'R', 0)
        self.param_funcs = [Function(R, name='icparam_' + name) for name in self.param_names]
        self.directions = [Function(R, name='icparam_dir_' + name).assign(1.0) for name in self.param_names]

        # rebuild the model's initial condition with symbolic parameter values
        symbolic_parameters = deepcopy(parameters)
        for name, func in zip(self.param_names, self.param_funcs):
            symbolic_parameters['initial-conditions'][name] = func
        varexpr = model.get_initial_expressions(symbolic_parameters, model.get_t_var())
        # the same (well-balanced) expressions Model.initialize projects; b is fixed model data
        varexpr = model.initial_state_expressions(varexpr)

        self.x_var_list = list(model.get_x_var_list())
        self.exprs = {}
        for var in self.x_var_list:
            expr = varexpr.get(var, 0)
            if not (isinstance(expr, (int, float)) and expr == 0):
                self.exprs[var] = expr

        # symbolic tangent expressions d(expr)/dp_j, None where an expression does not depend on p_j
        self.tangent_exprs = []
        for func, direction in zip(self.param_funcs, self.directions):
            tangents = {}
            for var, expr in self.exprs.items():
                dexpr = expand_derivatives(ufl.derivative(expr, func, direction))
                tangents[var] = None if isinstance(dexpr, Zero) else dexpr
            self.tangent_exprs.append(tangents)
        for name, tangents in zip(self.param_names, self.tangent_exprs):
            if all(dexpr is None for dexpr in tangents.values()):
                raise ValueError("initial condition '" + parameters['initial-conditions']['name'] + "' does not depend on parameter '" + name + "'")

        # direct solves keep the projections (and hence the loss) free of iterative-solver noise,
        # which would otherwise pollute Taylor tests and line searches
        self.projection_parameters = {'ksp_type': 'preonly', 'pc_type': 'lu'}
        self.x0, self.x0_sub, _ = model.get_x_var('icparam_x0')
        self.tangent_vars = [model.get_x_var('icparam_tangent_' + name) for name in self.param_names]
        # second derivatives d^2 x0 / dp_j dp_k, built on first use by second_tangents()
        self._second_tangent_exprs = None
        self._second_tangent_var = None
        # point cache: _point is the tuple of parameter values the parameter Functions currently
        # hold (None before the first assignment), and _cache maps 'x0', 'tangents' and
        # 'second_tangents' to the values computed at _point
        self.cache = cache
        self._point = None
        self._cache = {}
        # PersistentProjectors by key ('x0', var), ('tangent', j, var) or ('second', j, k, var),
        # and the dict of shared MassSolvers they draw their factored mass matrices from (the
        # same dict as the RK stage solves use; a different space gives a different entry)
        self._projectors = {}
        self._mass_solvers = model.__dict__.setdefault('_shared_mass_solvers', {})

    def clear_cache(self):
        """Drop the cached initial state, tangents and second tangents (they are recomputed on use)."""
        self._cache = {}

    def _cached(self, key, compute):
        """Return the cached value for key at the current point, computing and storing it on a miss.

        Nothing is cached before the parameters have been assigned (the Functions then hold
        their construction values), or with cache=False.
        """
        if not self.cache or self._point is None:
            return compute()
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    def get_initial_values(self, parameters):
        """Return the parameter values in parameters['initial-conditions'] as an array."""
        return np.array([float(parameters['initial-conditions'][name]) for name in self.param_names])

    def default_bounds(self):
        """Return the initial condition's default bounds (lb, ub) for param_names, as arrays.

        Initial-condition classes may declare ``PARAMETER_BOUNDS = {name: (low, high)}``; the
        thermal shallow-water cases bound ``subsaturation`` to [0, 1] and ``q0`` to [0, inf)
        (TODO-thermal-sw-initial-conditions.md §4a). Parameters without a declaration are unbounded
        (-inf, inf), so positions, offsets and amplitudes keep working with unbounded methods.

        Returns:
            (lb, ub): float arrays of length len(param_names).
        """
        declared = getattr(self.model.initcond, 'PARAMETER_BOUNDS', None) or {}
        lb = np.full(len(self.param_names), -np.inf)
        ub = np.full(len(self.param_names), np.inf)
        for k, name in enumerate(self.param_names):
            if name in declared:
                lb[k], ub[k] = (float(value) for value in declared[name])
        return lb, ub

    def set_param_values(self, params):
        """Assign parameter values to the R-space Functions; a new point clears the point cache.

        The values are compared exactly, so the cache is only reused at bitwise-equal points.
        """
        point = tuple(float(value) for value in np.ravel(params))
        if point != self._point:
            self.clear_cache()
            self._point = point
        for func, value in zip(self.param_funcs, point):
            func.assign(value)

    @timed("ic map forward")
    def forward(self, params):
        """Return the rank-local flattened discrete initial state for parameter values params.

        The returned array is a fresh copy, also on a cache hit, so callers may modify it.
        """
        self.set_param_values(params)
        return self._cached('x0', self._project_x0).copy()

    def _project(self, key, target, expr):
        """Project expr onto target with the PersistentProjector stored under key (built on first use).

        target and expr must be the same objects on every call with that key, as they are for the
        fixed symbolic expressions of this map; only their coefficient values change.
        """
        from .assembly import PersistentProjector

        projector = self._projectors.get(key)
        if projector is None:
            projector = PersistentProjector(target, expr, self._mass_solvers, self.projection_parameters,
                                            options_prefix='icmap-mass')
            self._projectors[key] = projector
        return projector.project()

    def _project_x0(self):
        """Project the initial-condition expressions at the current parameter values; return a flat copy."""
        self.x0.assign(0)
        for var, expr in self.exprs.items():
            self._project(('x0', var), self.x0_sub[var], expr)
        self._apply_walls(self.x0)
        return create_flattened_numpy_arr_from_mixed_function(self.x0).copy()

    def _apply_walls(self, func):
        """Zero the essential-wall entries of an x-space Function, as Model.initialize does.

        This is a fixed linear map applied after the projections, so it is applied to x0 and to
        its first and second tangents alike, and the gradients stay exact (TODO-diff-forms step 8).
        No-op without essential walls.
        """
        apply = getattr(self.model, 'apply_essential_bcs', None)
        if apply is not None:
            apply([func])

    @timed("ic map tangents")
    def tangents(self):
        """Return rank-local flattened tangents dx0/dp_j at the current parameter values.

        Cached per point; the returned list and arrays are copies, so callers may modify them.
        """
        return [tangent.copy() for tangent in self._cached('tangents', self._project_tangents)]

    def _project_tangents(self):
        """Project the tangent expressions d(expr)/dp_j at the current parameter values."""
        tangent_arrs = []
        for j, ((tangent, tangent_sub, _), dexprs) in enumerate(zip(self.tangent_vars, self.tangent_exprs)):
            tangent.assign(0)
            for var, dexpr in dexprs.items():
                if dexpr is not None:
                    self._project(('tangent', j, var), tangent_sub[var], dexpr)
            self._apply_walls(tangent)
            tangent_arrs.append(create_flattened_numpy_arr_from_mixed_function(tangent).copy())
        return tangent_arrs

    def backward(self, grad_x0):
        """Map a rank-local dual gradient dJ/dx0 to the global gradient dJ/dp.

        Must be called after forward() at the same parameter values. The pairing of a cofunction
        with a function is a sum over owned dofs, so it is summed across MPI ranks.
        """
        grad_x0 = np.ravel(grad_x0)
        local = np.array([np.dot(grad_x0, tangent) for tangent in self.tangents()])
        return self.comm.allreduce(local)

    def tangent_action(self, direction):
        """Return the rank-local flattened tangent dx0/dp . direction = sum_j direction_j dx0/dp_j.

        Must be called after forward() at the parameter values of interest. direction must be
        identical on every MPI rank, since the parameters are replicated.
        """
        direction = np.ravel(np.asarray(direction, dtype=float))
        result = None
        for value, tangent in zip(direction, self.tangents()):
            result = value * tangent if result is None else result + value * tangent
        return result

    def _build_second_tangent_exprs(self):
        """Build the symbolic second derivatives d^2(expr)/dp_j dp_k for j <= k (None where zero)."""
        import ufl
        from ufl.algorithms import expand_derivatives
        from ufl.constantvalue import Zero

        nparams = len(self.param_names)
        self._second_tangent_exprs = [[None] * nparams for _ in range(nparams)]
        for j in range(nparams):
            for k in range(j, nparams):
                exprs = {}
                for var, dexpr in self.tangent_exprs[j].items():
                    if dexpr is None:
                        exprs[var] = None
                        continue
                    d2expr = expand_derivatives(ufl.derivative(dexpr, self.param_funcs[k], self.directions[k]))
                    exprs[var] = None if isinstance(d2expr, Zero) else d2expr
                self._second_tangent_exprs[j][k] = exprs
        self._second_tangent_var = self.model.get_x_var('icparam_second_tangent')

    @timed("ic map second tangents")
    def second_tangents(self):
        """Return the rank-local flattened second derivatives d^2 x0 / dp_j dp_k at the current values.

        The result is a symmetric nparams x nparams nested list of arrays, with None for entries
        that are identically zero. As for tangents(), projection is linear, so each entry is the
        projection of the second Gateaux derivative of the initial-condition expressions. Only
        the upper triangle is projected; the lower triangle refers to the same arrays. Cached per
        point like tangents(); the returned arrays are copies (still shared between [j][k] and [k][j]).
        """
        cached = self._cached('second_tangents', self._project_second_tangents)
        nparams = len(cached)
        result = [[None] * nparams for _ in range(nparams)]
        for j in range(nparams):
            for k in range(j, nparams):
                if cached[j][k] is not None:
                    # one copy per upper-triangle entry, shared with its mirror as before
                    result[j][k] = result[k][j] = cached[j][k].copy()
        return result

    def _project_second_tangents(self):
        """Project the second-derivative expressions d^2(expr)/dp_j dp_k at the current parameter values."""
        if self._second_tangent_exprs is None:
            self._build_second_tangent_exprs()
        nparams = len(self.param_names)
        second, second_sub, _ = self._second_tangent_var
        result = [[None] * nparams for _ in range(nparams)]
        for j in range(nparams):
            for k in range(j, nparams):
                exprs = self._second_tangent_exprs[j][k]
                if all(d2expr is None for d2expr in exprs.values()):
                    continue
                second.assign(0)
                for var, d2expr in exprs.items():
                    if d2expr is not None:
                        self._project(('second', j, k, var), second_sub[var], d2expr)
                self._apply_walls(second)
                arr = create_flattened_numpy_arr_from_mixed_function(second).copy()
                result[j][k] = arr
                result[k][j] = arr
        return result

    def second_order_backward(self, grad_x0, direction):
        """Return the global curvature term of the reduced Hessian-vector product in p.

        For J(p) = Jhat(x0(p)) the Hessian action is::

            H_p v = T^T (H_x0 (T v)) + [ sum_j v_j (d^2 x0/dp_j dp_k) . dJ/dx0 ]_k,

        with T = dx0/dp. backward() gives the first term from H_x0 (T v); this returns the second
        one, from the rank-local dual gradient grad_x0 = dJ/dx0 and the direction v. Must be
        called after forward() at the same parameter values; summed across MPI ranks.
        """
        grad_x0 = np.ravel(grad_x0)
        direction = np.ravel(np.asarray(direction, dtype=float))
        nparams = len(self.param_names)
        second = self.second_tangents()
        local = np.zeros(nparams)
        for k in range(nparams):
            for j in range(nparams):
                if second[j][k] is not None and direction[j] != 0:
                    local[k] += direction[j] * np.dot(grad_x0, second[j][k])
        return self.comm.allreduce(local)


def ic_component_slices(model):
    """Return {state variable: slice} of the rank-local flattened initial state (section 8.2).

    The slices index the array of create_flattened_numpy_arr_from_mixed_function for a state
    (x) Function of the model, whose components are in the model's get_x_var_list() order (the
    mixed space's subfunctions). Each slice covers this rank's dofs of one variable, all its
    vector components included. The data blocks of the ic-field target repeat this layout.
    """
    from .numpy_helpers import component_layouts

    x, _, _ = model.get_x_var('ic_component_layout')
    names = list(model.get_x_var_list())
    layouts = component_layouts(x)
    if len(layouts) != len(names):
        raise ValueError('the state has ' + str(len(layouts)) + ' components, but the model lists ' + str(names))
    slices, start = {}, 0
    for name, (size, _) in zip(names, layouts):
        slices[name] = slice(start, start + size)
        start += size
    return slices


# optimizer inner products (section 3.7 of TODO-optimization-backends.md): 'l2' is the Euclidean
# one of the scaled variables, 'auto' the L2 one with the lumped mass (row sums, lumped_l2_scaling)
# and 'diagonal' the L2 one with the diagonal of the consistent mass (diagonal_l2_scaling)
INNER_PRODUCTS = ('l2', 'auto', 'diagonal')


def _l2_scaling_factors(function, measure, masses_of):
    """Per-dof factors ``sqrt(|Omega| / w_i)`` of a (mixed) Function, with w_i = masses_of(space, measure).

    Shared by lumped_l2_scaling and diagonal_l2_scaling: masses_of returns the rank-local
    weights of one (collapsed) component space as a flat array in dof order. Raises ValueError
    if a weight is not positive. Collective (assembly).
    """
    from firedrake import Constant, dx

    mesh = function.function_space().mesh()
    unique = getattr(mesh, 'unique', None)
    mesh = unique() if callable(unique) else mesh
    measure = dx(mesh) if measure is None else measure
    # a constant integrates exactly with any quadrature, so plain dx gives the domain's measure
    # (a model's dx may carry no domain: its integrands supply it)
    area = float(assemble(Constant(1.0) * dx(mesh)))
    factors = []
    for component in function.subfunctions:
        space = component.function_space()
        space = space.collapse() if getattr(space, 'index', None) is not None else space
        masses = masses_of(space, measure)
        if np.any(masses <= 0.0):
            raise ValueError('the lumped L2 inner product needs positive row sums of the mass matrix, but '
                             + str(space.ufl_element()) + ' has ' + str(int(np.count_nonzero(masses <= 0.0)))
                             + ' nonpositive ones on this rank; use inner_product diagonal (or l2)')
        factors.append(np.sqrt(area / masses))
    return np.concatenate(factors) if factors else np.zeros(0)


def _flat_dats(func):
    """The rank-local values of a (mixed) Function or Cofunction as one flat array, in dof order."""
    from .numpy_helpers import component_dats

    return np.ravel(np.concatenate([np.ravel(dat.data_ro) for dat in component_dats(func)]))


def _piola_mapped(element):
    """Whether a UFL element is mapped with a (co/contravariant, double) Piola transform: H(div), H(curl)."""
    pullback = getattr(element, 'pullback', None)
    name = type(pullback).__name__ if pullback is not None else str(element.mapping())
    return any(kind in name.lower() for kind in ('covariant', 'contravariant'))


def _lumped_masses(space, measure):
    """Row sums of the mass matrix of space, assemble(<test, (1, ..., 1)> measure).

    Raises ValueError for a Piola-mapped space (H(div), H(curl)): <phi_i, (1, ..., 1)> is the
    integral of a vector basis function along a fixed direction, not a mass, and its sign
    depends on the facet and cell orientations of the mesh (on the reference quadrilateral
    half of the RTCF basis functions give negative values), so it is rejected whatever the
    signs on a given mesh turn out to be.
    """
    from firedrake import TestFunction, as_tensor, as_vector, inner

    if _piola_mapped(space.ufl_element()):
        raise ValueError('the lumped L2 inner product (inner_product auto) has no lumped mass for the '
                         'Piola-mapped space ' + str(space.ufl_element()) + ' (H(div)/H(curl)); '
                         'use inner_product diagonal (or l2)')
    test = TestFunction(space)
    shape = test.ufl_shape
    if not shape:
        return _flat_dats(assemble(test * measure))
    ones = as_vector([1.0] * shape[0]) if len(shape) == 1 else as_tensor(np.ones(shape).tolist())
    return _flat_dats(assemble(inner(test, ones) * measure))


def _diagonal_masses(space, measure):
    """Diagonal of the consistent mass matrix of space, assemble(<trial, test> measure, diagonal=True).

    A Real (R) space has the single entry ``|Omega|`` (its mass is the constant's), computed
    directly, which gives a constant parameter the factor 1.
    """
    from firedrake import Constant, Function, TestFunction, TrialFunction, dx, inner

    if space.ufl_element().family() == 'Real':
        mesh = space.mesh()
        unique = getattr(mesh, 'unique', None)
        mesh = unique() if callable(unique) else mesh
        size = int(np.asarray(Function(space).dat.data_ro).size)
        return np.full(size, float(assemble(Constant(1.0) * dx(mesh))))
    return _flat_dats(assemble(inner(TrialFunction(space), TestFunction(space)) * measure, diagonal=True))


def lumped_l2_scaling(function, measure=None):
    """Return per-dof factors that turn the Euclidean inner product into a lumped L2 one (section 3.7).

    function is a (mixed) Function whose flattened rank-local dofs
    (create_flattened_numpy_arr_from_mixed_function) are optimization variables. With m_i the
    lumped mass of dof i (the row sum of its component's mass matrix, ``assemble(<test, 1> dx)``)
    and ``|Omega|`` the domain's measure, the factor is ``sqrt(|Omega| / m_i)``. Used as a scaling factor
    (z = x / scale), it gives ``sum_i z_i^2 = (1/|Omega|) sum_i m_i x_i^2``: the mean square of the
    field under the lumped mass, which does not depend on the mesh. Every backend then works in
    the L2 geometry, its gradient is the L2 Riesz representative (with the lumped mass), and its
    gtol tests the L2 dual norm. This is optimizer.inner_product: auto.

    The lumped mass is exact for DG0 and for DG on Gauss-Legendre points (the spectral variant)
    on affine cells, whose mass matrix is diagonal, and spectrally equivalent to the consistent
    mass for P1/Q1 and for Gauss-Lobatto-Legendre (spectral) elements, the bases whose row sums
    are positive. A space with a nonpositive row sum (higher-order Lagrange on simplices,
    H(div)/H(curl) bases, whose row sums <phi_i, (1, ..., 1)> have no fixed sign) has no such
    lumped mass, so it raises ValueError; diagonal_l2_scaling covers those spaces.

    Args:
        function: the Function giving the layout (its values are not used).
        measure: the integration measure, with its domain (default: dx on the function's mesh;
            a model's own dx gives the same lumped mass as the model's quadrature).

    Collective (assembly).
    """
    return _l2_scaling_factors(function, measure, _lumped_masses)


def diagonal_l2_scaling(function, measure=None):
    """Return per-dof factors ``sqrt(|Omega| / M_ii)``, with M_ii the diagonal of the consistent mass matrix.

    The scaling of optimizer.inner_product: diagonal (section 3.7), for every space, including
    those lumped_l2_scaling rejects: H(div) (the CF velocity: RTCF/NCF, RT, BDM, BDMCF), H(curl)
    and higher-order Lagrange on simplices. M_ii = int phi_i . phi_i is positive for any basis
    (with or without sign flips from the mesh's facet orientations), and on shape-regular meshes
    the diagonal is spectrally equivalent to the mass matrix with constants that depend on the
    element and its degree but not on the mesh, so the optimizer's geometry is again mesh
    independent. Unlike the lumped mass it is not exact for constants, so sum_i z_i^2 is the
    field's mean square only up to such a constant.

    Where the mass matrix is diagonal (DG0, DG on Gauss-Legendre points on affine cells, GLL
    elements with a model's lump_mass GLL measure) M_ii is the row sum and the factors equal
    lumped_l2_scaling's. A Real (R) component gets the factor 1.

    Args:
        function: the Function giving the layout (its values are not used).
        measure: the integration measure, as for lumped_l2_scaling.

    Collective (assembly).
    """
    return _l2_scaling_factors(function, measure, _diagonal_masses)


def l2_scaling(function, inner_product, measure=None):
    """Return the scaling factors of an optimizer.inner_product for a (mixed) Function, or None for 'l2'.

    'auto' gives lumped_l2_scaling, 'diagonal' diagonal_l2_scaling; any other value raises
    ValueError. Collective (assembly) unless inner_product is 'l2'.
    """
    if inner_product == 'l2':
        return None
    if inner_product == 'auto':
        return lumped_l2_scaling(function, measure)
    if inner_product == 'diagonal':
        return diagonal_l2_scaling(function, measure)
    raise ValueError('inner_product must be one of ' + ', '.join(INNER_PRODUCTS) + ', not ' + repr(inner_product))


def taylor_test(problem, direction, eps_list=None):
    """Taylor remainder test of a ReducedProblem gradient at its initial point.

    Returns (eps, remainders, rates), where ``remainder = |f(z0 + eps*d) - f(z0) - eps*g.d|``. A
    correct gradient gives rates close to 2. direction must be in reduced variables and must be
    identical on every MPI rank when the parameters are replicated (coefficients, ic-params).
    """
    if eps_list is None:
        eps_list = list(1e-2 * 0.5 ** np.arange(0, 6))
    z0 = problem.z0.copy()
    f0 = problem.fun(z0)
    g0 = problem.jac(z0)
    # g.d over all ranks; for replicated-only problems this is the plain local dot product
    dot = getattr(problem, 'global_dot', np.dot)
    dg = float(dot(g0, direction))
    remainders = []
    for eps in eps_list:
        fp = problem.fun(z0 + eps*np.asarray(direction))
        remainders.append(abs(fp - f0 - eps*dg))
    rates = []
    for i in range(len(remainders)-1):
        if remainders[i] > 0 and remainders[i+1] > 0:
            rates.append(float(np.log(remainders[i]/remainders[i+1]) / np.log(eps_list[i]/eps_list[i+1])))
        else:
            rates.append(float('nan'))
    # leave the memo pointing at the initial point so optimization starts without recomputation
    problem.fun(z0)
    return np.array(eps_list), np.array(remainders), np.array(rates)


# storage choices of the gradient and HVP sweeps (docs/hvp_performance_plan.md, items A1/A2):
# 'states' stores the trajectory x_n and recomputes stage values within each step; 'stages' also
# stores every step's stage values and stage adjoints during jac, so jac skips the recompute and
# HVPs at the point of the last jac only solve the tangent and second-order adjoint stages.
# The default (checkpoint=None) is 'stages' whenever the timestepper supports it.
CHECKPOINT_MODES = ('states', 'stages')


def resolve_checkpoint(checkpoint, timestepper):
    """Return the checkpoint mode to use for timestepper: checkpoint itself, or the default for None.

    None selects 'stages' when the timestepper supports the stage checkpoint (explicit GeneralRK
    timesteppers, and LieSplit of those)
    and 'states' otherwise. An explicit 'stages' for a timestepper without that support, or an
    unknown mode, raises ValueError.
    """
    supported = bool(getattr(timestepper, 'supports_stage_checkpoint', False))
    if checkpoint is None:
        return 'stages' if supported else 'states'
    if checkpoint not in CHECKPOINT_MODES:
        raise ValueError('checkpoint must be one of ' + ', '.join(CHECKPOINT_MODES) + ', not ' + repr(checkpoint))
    if checkpoint == 'stages' and not supported:
        raise ValueError("checkpoint 'stages' needs an explicit RK or LieSplit timestepper")
    return checkpoint


def root_print(comm, *args):
    """Call ``print(*args)`` on rank 0 of comm only (comm None means serial, so always print)."""
    if comm is None or comm.rank == 0:
        print(*args)


# --- optimizer backends: method tables, registry and dispatch ---------------------------------
# (TODO-optimization-backends.md sections 3.1, 3.4, 3.5)

@dataclasses.dataclass(frozen=True)
class MethodTable:
    """What one optimizer backend's methods can do (TODO-optimization-backends.md section 3.1).

    Method names are stored normalized (upper or lower case, see case); normalize() maps a
    user-given name to that form.

    Attributes:
        backend: backend name, as used by run_minimize ('scipy', 'tao', ...).
        known: every method the backend offers.
        hessp: methods that consume Hessian-vector products.
        hessp_required: HVP methods that cannot run without them.
        bounded: methods that honour bounds.
        gradient_required: methods that cannot run without the gradient.
        strict_bounds: if True, a bounded problem with a method outside bounded raises; if False
            (SciPy's legacy behaviour), only HVP methods raise, and first-order methods get the
            backend's own warning and ignore the bounds.
        distributed: True if the backend works on vectors distributed over MPI ranks.
        gtol_norm: the norm of the backend's gradient test, 'max' or 'l2'.
        default_unbounded: default method for an unbounded problem.
        default_bounded: default method for a bounded problem.
        case: 'upper' or 'lower', the case of the stored names.
        bounds_hint: end of the error message for a bounded problem with an unbounded method.
    """
    backend: str
    known: tuple
    hessp: tuple
    hessp_required: tuple
    bounded: tuple
    gradient_required: tuple
    strict_bounds: bool
    distributed: bool
    gtol_norm: str
    default_unbounded: str
    default_bounded: str
    case: str = 'lower'
    bounds_hint: str = 'use a bounded method, or optimize without bounds (use_bounds=False)'

    def normalize(self, method):
        """Return method in the table's case."""
        return method.upper() if self.case == 'upper' else method.lower()

    def default_method(self, bounded):
        """Return the default method for a bounded (True) or unbounded (False) problem."""
        return self.default_bounded if bounded else self.default_unbounded


# backend name -> (module relative to this package, minimize function, MethodTable attribute).
# Modules are imported only when a backend is used, so optional dependencies stay optional.
BACKENDS = {
    'scipy': ('.optimize_scipy', 'run_scipy_minimize', 'SCIPY_METHODS'),
    'tao': ('.optimize_tao', 'run_tao_minimize', 'TAO_METHODS'),
    'optax': ('.optimize_optax', 'run_optax_minimize', 'OPTAX_METHODS'),
    'pyrol': ('.optimize_pyrol', 'run_pyrol_minimize', 'PYROL_METHODS'),
}


def get_backend(backend, require_dependencies=True):
    """Return (minimize function, MethodTable) of a backend, importing its module on first use.

    A backend module with optional dependencies (optax, PyROL) imports without them and provides
    require_dependencies(), which raises ImportError naming the extra to install. It is called
    here unless require_dependencies is False (enough to read the method table).

    Raises:
        ValueError: unknown backend name.
        ImportError: the backend's module, or an optional dependency of it, cannot be imported.
    """
    if backend not in BACKENDS:
        raise ValueError('unknown optimizer backend ' + repr(backend) + '; choose one of ' + ', '.join(BACKENDS))
    module_name, function_name, table_name = BACKENDS[backend]
    module = importlib.import_module(module_name, __package__)
    check = getattr(module, 'require_dependencies', None)
    if require_dependencies and check is not None:
        check()
    return getattr(module, function_name), getattr(module, table_name)


def get_method_table(backend='scipy'):
    """Return the MethodTable of a backend, without requiring its optional dependencies."""
    return get_backend(backend, require_dependencies=False)[1]


def available_backends():
    """Return the names of the backends whose modules (and dependencies) import here."""
    names = []
    for name in BACKENDS:
        try:
            get_backend(name)
        except ImportError:
            continue
        names.append(name)
    return names


def method_uses_hessp(method, table=None):
    """Return True if a method consumes Hessian-vector products (default table: SciPy's)."""
    table = get_method_table('scipy') if table is None else table
    return table.normalize(method) in table.hessp


def method_supports_bounds(method, table=None):
    """Return True if a method honours bounds (default table: SciPy's)."""
    table = get_method_table('scipy') if table is None else table
    return table.normalize(method) in table.bounded


def resolve_hessp_use(method, use_hessp, use_jacobian, has_hessp, has_bounds, table=None):
    """Validate a method choice and decide whether Hessian-vector products are passed to the backend.

    use_hessp is True (require HVPs), False (never pass them) or None (pass them whenever the
    method consumes them and the problem provides them). has_hessp says whether the problem can
    compute HVPs, and has_bounds whether bounds would be passed to the backend. table is the
    backend's MethodTable (default: SciPy's). Raises ValueError for combinations the backend would
    reject or silently mishandle:

    - HVPs requested for a method that does not use them, or for a problem without them,
    - HVPs (or a gradient-based method) without a gradient,
    - a method that requires HVPs (trust-ncg / trust-krylov in SciPy) without them,
    - bounds with a method that ignores them: for HVP methods always; for every other method too
      when table.strict_bounds is set.

    With SciPy (strict_bounds False) first-order methods keep their previous behaviour: scipy
    warns about, and ignores, bounds it cannot handle (for example CG or BFGS), so existing
    configurations keep running unchanged. Returns True if hessp should be passed on.
    """
    table = get_method_table('scipy') if table is None else table
    name = table.normalize(method)
    uses_hessp = name in table.hessp
    if use_hessp and not uses_hessp:
        raise ValueError('method ' + method + ' does not use Hessian-vector products; HVP-enabled methods are '
                         + ', '.join(table.hessp))
    if use_hessp and not has_hessp:
        raise ValueError('Hessian-vector products were requested, but this problem does not provide them')
    if not use_jacobian and (use_hessp or name in table.gradient_required):
        raise ValueError('method ' + method + ' needs the gradient; do not set use_jacobian=False')
    hessp = uses_hessp and has_hessp and use_hessp is not False
    if name in table.hessp_required and not hessp:
        raise ValueError('method ' + method + ' requires Hessian-vector products')
    if has_bounds and name not in table.bounded and (uses_hessp or table.strict_bounds):
        raise ValueError('method ' + method + ' cannot handle bounds (' + table.backend + ' would ignore them); '
                         + table.bounds_hint)
    return hessp


def require_layout_supported(problem, table):
    """Raise ValueError if the problem is distributed over ranks and the backend is not parallel.

    A serial backend (SciPy, optax) keeps the whole optimization vector on every rank. A problem
    with distributed segments (initial-state fields, steady DG0 fields) on several ranks only has
    this rank's share of the vector, so such a backend would optimize the wrong vector
    (TODO-optimization-backends.md section 3.2).
    """
    if table.distributed or not getattr(problem, 'is_distributed', False):
        return
    names = [seg.name for seg in problem.segments if seg.distributed]
    raise ValueError('the ' + table.backend + ' optimizer backend keeps the whole optimization vector on every rank, '
                     'but this problem has parts distributed over ' + str(problem.comm.size) + ' MPI ranks ('
                     + ', '.join(names) + '); run on one rank, or use a backend that supports distributed vectors')


class IterationReporter:
    """Report optimizer iterations to a callback(iteration, x_full, f, gnorm) (section 3.4).

    Shared by every backend. Values come from the problem's memo when it holds the reported
    point, so reporting costs no model evaluation; otherwise the backend's own f and gnorm are
    used (None if it has none). gnorm is the global 2-norm of the reduced gradient. A repeated
    iteration number is dropped, so a backend that reports iteration 0 itself after the
    reporter did produces no duplicate row.

    Every rank must call report together when the problem is distributed (the memo test is
    collective).
    """

    def __init__(self, problem, callback):
        """Store the problem and callback (None disables reporting)."""
        self.problem = problem
        self.callback = callback
        self.last_iteration = None

    def report(self, iteration, z, f=None, gnorm=None):
        """Call the callback for iteration at the reduced point z (no-op without a callback)."""
        if self.callback is None or iteration == self.last_iteration:
            return
        cached_f = self.problem.cached_fun(z)
        cached_g = self.problem.cached_jac(z)
        if cached_f is not None:
            f = cached_f
        if cached_g is not None:
            gnorm = float(self.problem.global_norm(cached_g))
        self.last_iteration = iteration
        self.callback(iteration, self.problem.to_full(z), f, gnorm)


def finish_result(res, problem, backend, hessp_used, verbose, use_jacobian=True):
    """Attach DIMSWE's counters to an OptimizeResult and print the summary on rank 0 (section 3.4).

    Adds problem_nfev, problem_njev and problem_nhvp (actual model evaluations, after
    memoization), hessp_used (whether Hessian-vector products were passed to the backend) and
    backend (the backend's name; status codes are backend-specific). Returns res.
    """
    res.problem_nfev = problem.nfev
    res.problem_njev = problem.njev
    res.problem_nhvp = problem.nhvp
    res.hessp_used = bool(hessp_used)
    res.backend = backend
    if verbose:
        comm = getattr(problem, 'comm', None)
        root_print(comm, 'optimizer success', res.success, res.status, res.message)
        root_print(comm, 'optimizer nits', getattr(res, 'nit', None))
        root_print(comm, 'optimizer num func evals', problem.nfev)
        if use_jacobian:
            root_print(comm, 'optimizer num jac evals', problem.njev)
        if hessp_used:
            root_print(comm, 'optimizer num hessp evals', problem.nhvp)
    return res


def run_minimize(problem, backend='scipy', **kwargs):
    """Minimize a ReducedProblem with an optimizer backend; return what the backend returns.

    Every backend's minimize function has the signature (problem, method, use_jacobian, gtol,
    ftol, maxiter, callback, return_result, verbose, use_hessp, use_bounds, xtol,
    backend_options) and returns x_full, or (x_full, OptimizeResult) if return_result is True
    (TODO-optimization-backends.md section 3.5). method=None picks the backend's default for
    the problem (bounded or not). The problem's layout is checked against the backend first
    (require_layout_supported).
    """
    minimize, table = get_backend(backend)
    require_layout_supported(problem, table)
    if kwargs.get('method') is None:
        bounded = kwargs.get('use_bounds', True) and problem.reduced_bounds() is not None
        kwargs['method'] = table.default_method(bounded)
    return minimize(problem, **kwargs)


class _StageCallback:
    """A callback(iteration, x_full, f, gnorm) that continues iteration numbers across stages.

    Each stage's backend counts from 0, and its iteration 0 is the previous stage's last point,
    so that row is dropped and the stage's iterations continue after the last reported number.
    If the wrapped callback has set_stage(k), it is told the stage index before each stage (the
    workflow's History uses it for its stage column).
    """

    def __init__(self, callback):
        """Wrap callback (None: nothing is reported)."""
        self.callback = callback
        self.stage = 0
        self.offset = 0
        self.last = None

    def start(self, stage):
        """Begin stage number stage (0-based)."""
        self.stage = stage
        self.offset = 0 if self.last is None else self.last
        set_stage = getattr(self.callback, 'set_stage', None)
        if callable(set_stage):
            set_stage(stage)

    def __call__(self, iteration, x_full, f, gnorm):
        """Report a stage's iteration under its continued number."""
        if self.callback is None or (self.stage > 0 and iteration == 0):
            return
        number = self.offset + iteration
        self.last = number
        self.callback(number, x_full, f, gnorm)


# run_minimize keyword arguments a stage may set
STAGE_KEYS = ('backend', 'method', 'use_jacobian', 'gtol', 'ftol', 'maxiter', 'use_hessp', 'use_bounds', 'xtol',
              'backend_options')


def run_minimize_stages(problem, stages, callback=None, verbose=False):
    """Run optimizers one after another on one ReducedProblem (multi-stage runs, section 8.1).

    stages is a list of dicts of run_minimize keyword arguments (STAGE_KEYS; 'backend' defaults
    to scipy, 'method' to the backend's default). Each stage starts where the previous one
    stopped (its result's x, through problem.restart), and every stage runs, even after an
    earlier one converged: a converged start stops at once, after one memoized evaluation.

    Before anything runs, every stage's backend is imported (with its optional dependencies) and
    checked against the problem's layout, so a run never fails halfway for a reason known at the
    start. callback(iteration, x_full, f, gnorm) sees one sequence of iterations (_StageCallback).

    Returns (x_full, OptimizeResult): the last stage's result, with stages added, one entry per
    stage: backend, method, nit, success, status, message, fun, hessp_used, seconds (wall time),
    the stage's own nfev, njev and nhvp, and x_full (the stage's result as a full parameter
    vector, for example to save network weights after each stage). problem_nfev/njev/nhvp are
    the totals.
    """
    if not stages:
        raise ValueError('run_minimize_stages needs at least one stage')
    for k, stage in enumerate(stages):
        unknown = sorted(set(stage) - set(STAGE_KEYS))
        if unknown:
            raise ValueError('stage ' + str(k) + ' has unknown keys ' + str(unknown) + '; allowed: '
                             + ', '.join(STAGE_KEYS))
        _, table = get_backend(stage.get('backend', 'scipy'))
        require_layout_supported(problem, table)
    reporter = _StageCallback(callback)
    entries = []
    x_full, res = None, None
    for k, stage in enumerate(stages):
        reporter.start(k)
        before = (problem.nfev, problem.njev, problem.nhvp)
        start = time.perf_counter()
        x_full, res = run_minimize(problem, callback=reporter, return_result=True, verbose=verbose,
                                   **{'backend': 'scipy', **stage})
        seconds = time.perf_counter() - start
        _, table = get_backend(stage.get('backend', 'scipy'), require_dependencies=False)
        method = stage.get('method')
        if method is None:
            bounded = stage.get('use_bounds', True) and problem.reduced_bounds() is not None
            method = table.default_method(bounded)
        entries.append({
            'backend': stage.get('backend', 'scipy'), 'method': method, 'nit': int(getattr(res, 'nit', -1)),
            'success': bool(res.success), 'status': int(res.status), 'message': str(res.message),
            'fun': float(res.fun), 'hessp_used': bool(getattr(res, 'hessp_used', False)), 'seconds': seconds,
            'nfev': problem.nfev - before[0], 'njev': problem.njev - before[1], 'nhvp': problem.nhvp - before[2],
            'x_full': np.array(x_full, dtype=float),
        })
        problem.restart(res.x)
    res.stages = entries
    return x_full, res


# --- the reduced vector as a PETSc Vec (TAO and PyROL; section 3.6) ----------------------------

class _SerialComm:
    """The few communicator operations ReducedVecMap needs, for one rank without mpi4py."""
    rank = 0
    size = 1

    def allreduce(self, value):
        """Sum over one rank: value itself."""
        return value

    def Bcast(self, buffer, root=0):
        """Broadcast from one rank: nothing to do."""


class ReducedVecMap:
    """Lay out a ReducedProblem's vector z as a PETSc Vec on the problem's communicator.

    The Vec's local part on each rank holds the free entries of the distributed segments and,
    on rank 0 only, those of the replicated segments, in segment order. A replicated entry
    therefore appears once in every global dot product and norm (TODO-optimization-backends.md
    section 3.6). Serial runs and replicated-only problems use the same code: rank 0 holds the
    whole Vec.

    Every method that touches a Vec is collective when the problem is parallel.
    """

    def __init__(self, problem):
        """Precompute the index arrays between z and the local part of the Vec.

        comm is the problem's communicator (used for the Python-side reductions) and
        petsc_comm the one PETSc objects are created on. A serial problem (comm None) uses
        PETSc.COMM_SELF and needs no mpi4py.
        """
        from petsc4py import PETSc
        self.PETSc = PETSc
        self.problem = problem
        if problem.comm is None:
            self.comm = _SerialComm()
            self.petsc_comm = PETSc.COMM_SELF
        else:
            self.comm = problem.comm
            self.petsc_comm = problem.comm
        nz = problem.z0.size
        distributed = problem._distributed_z
        positions = np.arange(nz)
        self.replicated_index = positions[~distributed]
        self.distributed_index = positions[distributed]
        # z entries held in the Vec on this rank, in Vec order (segment order is z order)
        on_rank = distributed | (self.comm.rank == 0)
        self.local_index = positions[on_rank]
        self.local_size = int(self.local_index.size)
        self.global_size = int(self.comm.allreduce(self.local_size))
        # where the replicated and distributed z entries sit in this rank's local Vec array
        location = np.full(nz, -1, dtype=int)
        location[self.local_index] = np.arange(self.local_size)
        self.replicated_location = location[self.replicated_index]   # -1 off rank 0
        self.distributed_location = location[self.distributed_index]

    def create_vec(self):
        """Return a new zero Vec with this layout."""
        vec = self.PETSc.Vec().createMPI((self.local_size, self.global_size), comm=self.petsc_comm)
        vec.set(0.0)
        return vec

    def to_vec(self, z, vec=None):
        """Copy the reduced vector z into vec (a new Vec if None) and return it."""
        vec = self.create_vec() if vec is None else vec
        # setArray copies this rank's entries into the Vec's local part
        vec.setArray(np.ascontiguousarray(np.asarray(z, dtype=float)[self.local_index]))
        return vec

    def from_vec(self, vec):
        """Return the reduced vector z held by vec (collective).

        Distributed entries are copied from the local part. Replicated entries live on rank 0
        and are broadcast to the other ranks.
        """
        z = np.empty(self.problem.z0.size)
        array = vec.getArray(readonly=True)
        z[self.distributed_index] = array[self.distributed_location]
        replicated = np.empty(self.replicated_index.size)
        if self.comm.rank == 0:
            replicated[:] = array[self.replicated_location]
        if self.comm.size > 1 and replicated.size:
            self.comm.Bcast(replicated, root=0)
        z[self.replicated_index] = replicated
        return z

    def bounds_vecs(self, lb, ub):
        """Return (lower, upper) Vecs from reduced bound arrays; +-inf become +-PETSc.INFINITY."""
        lower = np.where(np.isneginf(lb), -self.PETSc.INFINITY, np.asarray(lb, dtype=float))
        upper = np.where(np.isposinf(ub), self.PETSc.INFINITY, np.asarray(ub, dtype=float))
        return self.to_vec(lower), self.to_vec(upper)


# --- stopping helpers (section 3.8) -------------------------------------------------------------

def ftol_reached(f_prev, f, ftol):
    """L-BFGS-B's relative-reduction test: ``(f_prev - f) / max(|f_prev|, |f|, 1) <= ftol``."""
    return (f_prev - f) / max(abs(f_prev), abs(f), 1.0) <= ftol


def stalled(history, ftol, patience):
    """True if the best objective has not improved by relative ftol over the last patience values.

    For non-monotone methods (optax's first-order methods): history is the sequence of objective
    values so far. The best value before the window is compared with the best value inside it;
    the run has stalled when the window's best is not better by more than ftol (relative, as in
    ftol_reached). Fewer than patience + 1 values never count as stalled.
    """
    if patience < 1 or len(history) < patience + 1:
        return False
    best_before = min(history[:-patience])
    best_window = min(history[-patience:])
    return ftol_reached(best_before, best_window, ftol)


def projected_gradient_norm(z, g, lb=None, ub=None, vector_norm=None):
    """Return ``||z - P(z - g)||``, the gradient norm of a bounded problem (the plain norm without bounds).

    P projects onto the box [lb, ub] (either may be None for no bound). vector_norm computes the
    norm of a reduced vector, for example problem.global_norm in parallel (default: numpy's 2-norm).
    """
    z = np.asarray(z, dtype=float)
    step = z - np.asarray(g, dtype=float)
    if lb is not None:
        step = np.maximum(step, lb)
    if ub is not None:
        step = np.minimum(step, ub)
    vector_norm = np.linalg.norm if vector_norm is None else vector_norm
    return float(vector_norm(z - step))


class _ODEConstrainedOptimization():
    """Base class for ODE-constrained optimization, holding the full-space infrastructure.

    Allocates state trajectory storage, adjoint variables, observation solvers and checkpoint
    machinery used by ``Lagrangian_ODEConstrainedOptimization``. Subclasses add ``jac`` and
    optionally ``hessp``.

    Args:
        model: DIMSWE model object.
        timestepper: a ``GeneralRK`` or ``LieSplittingIntegrator`` instance.
        objective: an objective object (e.g. ``ObservationL2Objective``).
        dt: time step size (float).
        checkpoint: checkpoint mode ('states', 'stages', or None for the default).
    """

    def __init__(self, model, timestepper, objective, dt, checkpoint=None):
        """Set up the reduced objective of an ODE-constrained problem.

        checkpoint is one of CHECKPOINT_MODES, or None for the default (see resolve_checkpoint:
        'stages' when the timestepper supports it, else 'states'). 'stages' needs a timestepper
        with supports_stage_checkpoint (explicit GeneralRK, or LieSplit of those) and costs memory
        for nsteps x substeps x stages copies of the forward stages, stage adjoints and tangent
        stages (see Lagrangian_ODEConstrainedOptimization.jac and _hvp_sweep).
        """
        self.checkpoint = resolve_checkpoint(checkpoint, timestepper)
        # point (see _point_key) whose stage values and gradient are stored, or None
        self._checkpoint_key = None
        self._checkpoint_gradient = None
        self.model = model
        self.timestepper = timestepper
        self.objective = objective
        self.verbose = True
#THIS IS A CHECKPOINTING/STORAGE CHOICE
        self.states, self.states_sub, self.tns = create_states(model, self.objective.nsteps)
        self.dt = dt
        self.lambda_np1, _, _ = self.model.get_x_var('lambda_np1')
        self.lambda_source, _, _ = self.model.get_x_var('lambda_source')
        self.delta_lambda, _, _ = self.model.get_x_var('delta_lambda')
        self.delta_grad_coeff, _, _ = self.model.get_coeff_var('delta_grad_coeff')
        self.grad_ic, _, _ = self.model.get_x_var('grad_ic')
        self.ic, _, _ = self.model.get_x_var('ic')

        # flattened arrays only hold rank-local dofs, so size them locally rather than globally
        self.local_x_size = create_flattened_numpy_arr_from_mixed_function(self.ic).size
        # gradient in the parameter vector [scalar coefficients, network weights]
        self.grad_coeffs = np.zeros(self.model.get_parameter_size())
        self.grad_ics = np.zeros((self.objective.num_data_blocks, self.local_x_size))

        self.mismatch, _, self.mismatch_split = self.model.get_x_var('mismatch')
        self.initial_mismatch = self.mismatch
        self.xtest, self.xtest_subs = self.model.get_x_test_vars()
        xtrial, _ = self.model.get_x_trial_vars()

        # loss and adjoint source forms for a single observation, built once from the objective
        self.loss_form, self.source_form = self.objective.build_forms(self.mismatch, self.mismatch_split, self.xtest, self.xtest_subs, self.model.spaces.dx)
        self.obs_steps = list(self.objective.get_observation_steps())
        self.obs_index = {step: k for k, step in enumerate(self.obs_steps)}
        # adjoint sources M^{-1} r_n for each observation, computed right after the forward pass
        self.obs_sources = [self.model.get_x_var('obs_source_' + str(step))[0] for step in self.obs_steps]

        a = inner(self.xtest, xtrial)* self.model.spaces.dx
        lambda_source_projector_problem = LinearVariationalProblem(a, self.source_form, self.lambda_source, constant_jacobian=True)
        self.lambda_np1_projector = LinearVariationalSolver(lambda_source_projector_problem,
            solver_parameters={ 'ksp_type': 'preonly', 'pc_type' : 'lu'}, #{ 'ksp_type': 'cg', 'pc_type' : 'jacobi',},
                options_prefix='opt-proj')

#        self.coeff_scaling_factors = self.model.get_coeff_scaling_factors()

    def reduced_problem(self, initial_guess, opt_type='coeffs', coeffs0=None, bounds=None, scaling_factors=None, free_mask=None, ic_map=None):
        """Build the ReducedProblem for an optimization type.

        opt_type is one of
        - 'coeffs': optimize the model parameters, the scalar coefficients followed by any network
          weights (default bounds from the model; weights are unbounded)
        - 'ics': optimize the full discrete initial state of every block
        - 'coeffs+ics': both of the above
        - 'ic-params': optimize parameters of the analytic initial condition through ic_map
          (a ParametricInitialCondition), using one data block
        bounds, if given, is a (lb, ub) pair of full-length arrays.
        """
        nblocks = self.objective.num_data_blocks
        if opt_type == 'coeffs':
            full_fun = lambda coeffs: self.obj(coeffs, None)
            full_jac = lambda coeffs: self.jac(coeffs, None)
            if bounds is None:
                bounds = self.model.get_parameter_bounds()
            #scaling_factors = self.coeff_scaling_factors
        elif opt_type == 'ics':
            full_fun = lambda ics: self.obj(None, np.reshape(ics, (nblocks, self.local_x_size)), coeffs0=coeffs0)
            full_jac = lambda ics: self.jac(None, np.reshape(ics, (nblocks, self.local_x_size)), coeffs0=coeffs0)
            # unbounded unless the caller passes bounds per dof (the workflow's ic_bounds, built
            # with ic_component_slices and repeated for every block)
        elif opt_type == 'coeffs+ics':
            ncoeff = self.model.get_parameter_size()
            full_fun = lambda coeffs_plus_ic: self.obj(coeffs_plus_ic[:ncoeff], np.reshape(coeffs_plus_ic[ncoeff:], (nblocks, self.local_x_size)))
            full_jac = lambda coeffs_plus_ic: self.jac(coeffs_plus_ic[:ncoeff], np.reshape(coeffs_plus_ic[ncoeff:], (nblocks, self.local_x_size)))
            #bounds = self.model.get_coeff_bounds() + self.model.get_ic_bounds() * self.objective.num_data_blocks
        elif opt_type == 'ic-params':
            if ic_map is None:
                raise ValueError("opt_type 'ic-params' requires an ic_map")
            if nblocks != 1:
                raise ValueError("opt_type 'ic-params' requires exactly one data block")
            full_fun = lambda params: self.obj(None, ic_map.forward(params)[None, :], coeffs0=coeffs0)
            # chain rule: dJ/dp = (dx0/dp)^T dJ/dx0, with dx0/dp from UFL derivatives in ic_map
            full_jac = lambda params: ic_map.backward(self.jac(None, ic_map.forward(params)[None, :], coeffs0=coeffs0))
        else:
            raise ValueError('unknown opt_type ' + str(opt_type))
        # Hessian-vector products are always available (network weights included, by JAX
        # vector-Jacobian products of their directional derivatives); they cost nothing until
        # scipy calls hessp
        full_hessp = self.full_hessp(opt_type, coeffs0=coeffs0, ic_map=ic_map) \
            if hasattr(self, 'full_hessp') else None
        segments = self._segments(opt_type, np.size(initial_guess))
        return ReducedProblem(full_fun, full_jac, initial_guess, free_mask=free_mask, scaling_factors=scaling_factors,
                              bounds=bounds, full_hessp=full_hessp, comm=self.model.mesh.comm, segments=segments)

    def _parameter_segments(self, size):
        """Segments of the parameter vector [scalar coefficients, network weights], all replicated.

        One 'coeffs' segment (omitted without coefficients), then one 'weights:<owner>.<name>'
        segment per network (TODO-optimization-backends.md section 3.2). If the model does not
        describe its parameters this way, or the sizes do not add up to size, the whole vector is
        one replicated 'coeffs' segment: every part is replicated, so only the labels are lost.
        """
        model = self.model
        try:
            ncoeff = int(model.get_coeff_size())
            names = list(model.get_network_weight_names())
            sizes = [int(np.prod(weights.ufl_shape, dtype=int)) for weights in model.get_network_weights()]
        except AttributeError:
            return [Segment('coeffs', 'coeffs', size, False)]
        # each network's unravel (flat weights -> layer arrays), where the model knows the network
        get_networks = getattr(model, 'get_networks', None)
        networks = list(get_networks()) if callable(get_networks) else []
        unravels = [getattr(network, 'unravel', None) for network in networks]
        unravels = unravels if len(unravels) == len(names) else [None] * len(names)
        segments = [Segment('coeffs', 'coeffs', ncoeff, False)] if ncoeff > 0 else []
        segments += [Segment('weights:' + name, 'weights', n, False, unravel)
                     for name, n, unravel in zip(names, sizes, unravels)]
        if len(names) != len(sizes) or sum(seg.size for seg in segments) != size:
            return [Segment('coeffs', 'coeffs', size, False)]
        return segments

    def _segments(self, opt_type, size):
        """Segments of the full vector of an opt_type (see reduced_problem), size entries in all.

        - 'coeffs': the parameter segments (replicated, _parameter_segments);
        - 'ics': one distributed 'ic:<b>' segment per data block (this rank's dofs);
        - 'coeffs+ics': both, in that order;
        - 'ic-params': one replicated 'ic-params' segment.
        """
        nblocks = self.objective.num_data_blocks
        ic_segments = [Segment('ic:' + str(b), 'ic', self.local_x_size, True) for b in range(nblocks)]
        if opt_type == 'coeffs':
            return self._parameter_segments(size)
        if opt_type == 'ics':
            return ic_segments
        if opt_type == 'coeffs+ics':
            return self._parameter_segments(size - nblocks * self.local_x_size) + ic_segments
        return [Segment('ic-params', 'ic-params', size, False)]

    def optimize(self, initial_guess, method='L-BFGS-B', opt_type='coeffs', use_jacobian=True, coeffs0=None, gtol=1e-5, ftol=1e-5, #cg, bfgs
            maxiter=200000, bounds=None, scaling_factors=None, free_mask=None, ic_map=None, callback=None, return_result=False, problem=None,
            use_hessp=None, use_bounds=True, xtol=None, backend='scipy', backend_options=None):
        """Minimize with an optimizer backend (default scipy.optimize.minimize); return the optimal full parameter vector.

        callback, if given, is called as callback(iteration, x_full, fun_value, grad_norm) for the
        initial point (iteration 0) and after every optimizer iteration. fun_value/grad_norm are
        None when not available without extra model evaluations. grad_norm is the 2-norm of the
        gradient in the reduced, scaled optimizer variables. If return_result is True, returns
        (x_full, scipy OptimizeResult). A prebuilt ReducedProblem can be passed as problem.

        Second-order methods: for methods that consume Hessian-vector products (HESSP_METHODS:
        Newton-CG, trust-ncg, trust-krylov, trust-constr), problem.hessp is passed to scipy by
        default (use_hessp=None). use_hessp=True requires HVPs and use_hessp=False never passes
        them. Of these methods only trust-constr honours bounds. Since scipy would ignore bounds
        for the others, bounds with Newton-CG, trust-ncg or trust-krylov raise a ValueError;
        use_bounds=False optimizes without bounds instead (note that 'coeffs' uses the model's
        coefficient bounds by default). xtol is the Newton-CG / trust-constr step tolerance.
        Methods that do not use HVPs behave exactly as before.

        The returned OptimizeResult additionally carries the problem's own evaluation counters
        problem_nfev, problem_njev and problem_nhvp (actual model evaluations, after memoization),
        hessp_used, whether Hessian-vector products were passed to the backend, and backend.

        backend names the optimizer backend (see BACKENDS; the method names and capabilities are
        the backend's, see its MethodTable), and backend_options are passed to it unchanged.
        method=None picks the backend's default method.
        """
        if problem is None:
            problem = self.reduced_problem(initial_guess, opt_type=opt_type, coeffs0=coeffs0, bounds=bounds,
                scaling_factors=scaling_factors, free_mask=free_mask, ic_map=ic_map)
        return run_minimize(problem, backend=backend, method=method, use_jacobian=use_jacobian, gtol=gtol, ftol=ftol,
                            maxiter=maxiter, callback=callback, return_result=return_result,
                            verbose=self.verbose, use_hessp=use_hessp, use_bounds=use_bounds, xtol=xtol,
                            backend_options=backend_options)

    def _set_coeffs(self, coeffs_arr, coeffs0):
        """Set the model parameters from a parameter-vector array, or from coeffs0 if it is None.

        coeffs_arr is [scalar coefficients, network weights]. With coeffs0 (a coefficient
        Function), the network weights keep their current values.
        """
        if coeffs_arr is None:
            self.timestepper.set_coeff(coeffs0)
        else:
            #self.timestepper.set_numpy_coeff(coeffs_arr * self.coeff_scaling_factors)
            self.timestepper.set_numpy_parameters(coeffs_arr)

    @timed("forward pass")
    def _compute_block_states(self, block_id, ics_arr, store_prefix=None):
        """Integrate one block from its data start state, or from ics_arr if given.

        store_prefix is passed to compute_states (trajectory stage checkpoint).
        """
        if ics_arr is None:
            compute_states(self.states, self.states_sub, self.tns, self.model, self.timestepper, self.objective.nsteps, self.dt, self.objective.data_blocks[block_id][0], self.objective.t_blocks[block_id][0],
                           store_prefix=store_prefix)
        else:
            set_mixed_function_from_flattened_array(self.ic, ics_arr[block_id,:])
            compute_states(self.states, self.states_sub, self.tns, self.model, self.timestepper, self.objective.nsteps, self.dt, [self.ic,], self.objective.t_blocks[block_id][0],
                           store_prefix=store_prefix)

    def _point_key(self, coeffs_arr, ics_arr, coeffs0):
        """Return the evaluation point as (coefficients, initial states) array copies, or None.

        The coefficients are coeffs_arr, or the values of coeffs0 when coeffs_arr is None (None
        for a model without coefficients); the initial states are ics_arr (None means the data
        start states). None is returned if coeffs0 cannot be flattened, so nothing is cached.
        """
        coeffs = None
        if self.model.has_parameters():
            if coeffs_arr is not None:
                coeffs = np.array(coeffs_arr, dtype=float, copy=True)
            else:
                # coeffs0 for the scalar coefficients, the current values for the network weights
                try:
                    parts = []
                    if self.model.has_coeff():
                        parts.append(create_global_numpy_arr_from_mixed_function(coeffs0))
                    parts.append(self.model.get_numpy_weights())
                    coeffs = np.array(np.concatenate(parts), dtype=float, copy=True)
                except (AttributeError, TypeError):
                    return None
        ics = None if ics_arr is None else np.array(ics_arr, dtype=float, copy=True)
        return (coeffs, ics)

    def _checkpoint_matches(self, key):
        """Return True on every rank if the stored stage checkpoint is for exactly the point key.

        The initial states are rank-local, so the comparison is reduced over the mesh
        communicator; all ranks then take the same (collective) path.
        """
        from mpi4py import MPI

        def same(a, b):
            if a is None or b is None:
                return a is None and b is None
            return a.shape == b.shape and np.array_equal(a, b)

        stored = self._checkpoint_key
        local = stored is not None and key is not None and all(same(a, b) for a, b in zip(stored, key))
        return bool(self.model.mesh.comm.allreduce(local, op=MPI.LAND))

    def _print_norm(self, label, replicated=None, distributed=None, extra=()):
        """Print label and the global 2-norm of a gradient or HVP on rank 0 (collective).

        replicated holds entries that are the same on every rank (coefficients, network weights,
        IC parameters) and are counted once; distributed holds this rank's share of the initial
        states, whose squares are summed over the ranks. extra values are printed after the norm.
        """
        comm = self.model.mesh.comm
        square = 0.0
        if replicated is not None:
            replicated = np.ravel(replicated)
            square += float(np.dot(replicated, replicated))
        if distributed is not None:
            distributed = np.ravel(distributed)
            local = float(np.dot(distributed, distributed))
            square += comm.allreduce(local) if comm.size > 1 else local
        root_print(comm, label, math.sqrt(square), *extra)

    def clear_checkpoint(self):
        """Forget the stored stage checkpoint; the next HVP recomputes from the states."""
        self._checkpoint_key = None
        self._checkpoint_gradient = None

    def _assign_mismatch(self, block_id, step):
        """Set the mismatch Function to the model state minus data at an observation step."""
        data = self.objective.get_observation(block_id, self.obs_index[step])
        self.mismatch.assign(self.states[step][0] - data[0])

    @timed("obj")
    def obj(self, coeffs_arr, ics_arr, coeffs0=None):
        """Evaluate the total loss J by integrating each data block and summing over observations.

        coeffs_arr is a flattened numpy array of model coefficients, or None to use coeffs0.
        ics_arr is a (nblocks, local_x_size) array of initial states, or None to use the data
        start states. Returns the scalar loss value.
        """
        self._set_coeffs(coeffs_arr, coeffs0)

        l2loss = 0.0
        for i in range(self.objective.num_data_blocks):
#THIS IS REQUIRED TO GET REPEATABILITY FOR OPT
#WHY?????
            self.timestepper.reset_internal_vars()
            self._compute_block_states(i, ics_arr)
            with region("loss"):
                for step in self.obs_steps:
                    self._assign_mismatch(i, step)
                    l2loss += assemble(self.loss_form)
        return l2loss

#EVENTUALLY ADD A CLASS WITH REGULARIZATION FOR CONSTRAINTS IE AUGMENTED LAGRANGIAN?
class Lagrangian_ODEConstrainedOptimization(_ODEConstrainedOptimization):
    """ODE-constrained optimization driver based on the discrete adjoint, with HVP support.

    Extends ``_ODEConstrainedOptimization`` with ``jac`` (discrete adjoint gradient),
    ``hessp`` (second-order forward-over-adjoint Hessian-vector product) and ``optimize``
    (wraps ``run_scipy_minimize`` with the same interface). The gradient and HVP can be
    combined to avoid redundant forward passes when using second-order scipy methods.
    """

    @timed("jac")
    def jac(self, coeffs_arr, ics_arr, coeffs0=None):
        """Gradient of the objective by the discrete adjoint, in the layout of the optimization type.

        With checkpoint 'stages', the forward pass stores every step's stage
        values, the adjoint sweep restores them instead of recomputing the step and stores the
        stage adjoints and lambdas, and the point and gradient are remembered: an HVP at the
        same point (_hvp_sweep) then reuses all first-order work.
        """
        store = self.checkpoint == 'stages'
        key = None
        if store:
            # a failed or partial sweep must not leave a valid-looking checkpoint behind
            self.clear_checkpoint()
            key = self._point_key(coeffs_arr, ics_arr, coeffs0)
        if self.model.has_parameters():
            self.grad_coeffs[:] = 0.0
        if self.model.has_coeff():
            self.delta_grad_coeff.assign(0)
        self.grad_ics[:] = 0.0
        self.grad_ic.assign(0)
        self.delta_lambda.assign(0)

        self._set_coeffs(coeffs_arr, coeffs0)

        for i in range(self.objective.num_data_blocks):
            self.lambda_np1.assign(0)
            self.ic.assign(0)

#THIS IS REQUIRED TO GET REPEATABILITY FOR JAC
#WHY?????
            self.timestepper.reset_internal_vars()

            #THIS IS A CHOICE/TYPE OF CHECKPOINT + RECOMPUTE
            self._compute_block_states(i, ics_arr, store_prefix=i if store else None)

            # each observation contributes a dual source r_n (the loss derivative with respect to x_n)
            # to the gradient, and M^{-1} r_n to the adjoint at step n. These are all computed before
            # the backward sweep, since the sweep is not guaranteed to leave self.states untouched.
            with region("observation sources"):
                for k, step in enumerate(self.obs_steps):
                    self._assign_mismatch(i, step)
                    self.lambda_np1_projector.solve()
                    self.obs_sources[k].assign(self.lambda_source)
                    self.grad_ics[i, :] = self.grad_ics[i, :] + create_flattened_numpy_arr_from_mixed_function(assemble(self.source_form))

            with region("adjoint sweep"):
                for n in range(self.objective.nsteps,0,-1):

                    # lambda_n += M^{-1} r_n at observation steps
                    if n in self.obs_index:
                        self.lambda_np1.assign(self.lambda_np1 + self.obs_sources[self.obs_index[n]])

                    #IF THIS IS NOT DONE THEN THE STATES[N] CHANGES!
                    #WHY??
                    #BUT THIS ONLY FIXES THE LAST ONE, THE OTHERS ARE STILL BROKEN
                    self.timestepper.reset_internal_vars()

                    #take a forward step to populate internal variables within timestepper
                    #THIS IS A CHOICE/TYPE OF CHECKPOINT + RECOMPUTE\
                    #self.timestepper.take_forward_step(self.states[n], self.states_sub[n], self.states[n-1], self.tns[n-1], self.dt)

                    # with the stage checkpoint, step n-1 -> n restores what the forward pass stored
                    slots = {'checkpoint_slot': (i, n-1)} if store else {}
                    delta_lambda_rhs, delta_grad_rhs = self.timestepper.take_adjoint_step(self.delta_grad_coeff, self.delta_lambda, self.lambda_np1, self.states[n-1], self.tns[n], self.dt, **slots)
                    self.lambda_np1.assign(self.lambda_np1 + self.delta_lambda)

                    if self.model.has_parameters():
                        #self.grad_coeffs[:] = self.grad_coeffs[:] + delta_grad_rhs * self.coeff_scaling_factors
                        self.grad_coeffs[:] = self.grad_coeffs[:] + delta_grad_rhs

                    self.grad_ics[i, :] = self.grad_ics[i, :] + delta_lambda_rhs
        #print(self.grad_coeffs)
        #print(delta_grad_rhs.dat.data)
        #print(delta_grad_rhs.dat.data)
        if store and key is not None:
            self._checkpoint_key = key
            self._checkpoint_gradient = (self.grad_coeffs.copy(), self.grad_ics.copy())

        if ics_arr is None:
            if self.verbose:
                self._print_norm('jac norm', replicated=self.grad_coeffs, extra=(coeffs_arr,))
            return self.grad_coeffs.copy()
        elif coeffs_arr is None:
            if self.verbose:
                self._print_norm('jac norm', distributed=self.grad_ics)
            return np.ravel(self.grad_ics).copy()
        else:
            if self.verbose:
                self._print_norm('jac norm', replicated=self.grad_coeffs, distributed=self.grad_ics)
            return np.hstack([self.grad_coeffs, np.ravel(self.grad_ics)])

    def _setup_hvp(self):
        """Allocate the extra storage needed for Hessian-vector products, on first use.

        Storage strategy (see docs/hessian_vector_products.md, section 4): the first-order path
        already stores the full forward trajectory self.states and recomputes stage values inside
        each timestepper step. The HVP adds, per block,
        - self.tangent_states: the full tangent trajectory w_0..w_N (x-space only), because the
          second-order adjoint step at n needs w_{n-1} alongside x_{n-1};
        - self.obs_tangent_sources: M^{-1} sdot_n at each observation step, the second-order
          counterpart of self.obs_sources;
        - single running buffers lambda_dot_np1 / delta_lambda_dot for the second-order adjoint.
        Stage values, stage tangents and stage adjoints are never stored; the timestepper
        recomputes them from (x_{n-1}, w_{n-1}, lambda_n, lambda_dot_n) in every reverse step.
        """
        if getattr(self, '_hvp_ready', False):
            return
        with region("setup hvp"):
            self._allocate_hvp_storage()
        self._hvp_ready = True

    def _allocate_hvp_storage(self):
        """Create the HVP storage and the tangent source projector (see _setup_hvp)."""
        self.tangent_states = create_tangent_states(self.model, self.objective.nsteps)
        self.tangent_ic, _, _ = self.model.get_x_var('tangent_ic')
        self.lambda_dot_np1, _, _ = self.model.get_x_var('lambda_dot_np1')
        self.delta_lambda_dot, _, _ = self.model.get_x_var('delta_lambda_dot')
        self.lambda_dot_source, _, _ = self.model.get_x_var('lambda_dot_source')
        self.obs_tangent_sources = [self.model.get_x_var('obs_tangent_source_' + str(step))[0] for step in self.obs_steps]
        self.hess_coeffs = np.zeros(self.model.get_parameter_size())
        self.hess_ics = np.zeros((self.objective.num_data_blocks, self.local_x_size))

        # second variation of the observation loss: sdot_n = d(source_form)/d(mismatch)[w_n]. For
        # the quadratic objectives this equals source_form with the mismatch replaced by w_n, but
        # differentiating keeps it exact for any loss whose source form depends on the mismatch.
        self.tangent_mismatch, _, _ = self.model.get_x_var('tangent_mismatch')
        self.tangent_source_form = derivative(self.source_form, self.mismatch, self.tangent_mismatch)
        xtrial, _ = self.model.get_x_trial_vars()
        a = inner(self.xtest, xtrial)*self.model.spaces.dx
        tangent_source_problem = LinearVariationalProblem(a, self.tangent_source_form, self.lambda_dot_source, constant_jacobian=True)
        self.lambda_dot_projector = LinearVariationalSolver(tangent_source_problem,
            solver_parameters={'ksp_type': 'preonly', 'pc_type': 'lu'}, options_prefix='opt-proj-tangent')

    def _set_coeff_direction(self, coeffs_dir_arr):
        """Set the timestepper parameter direction (None means zero).

        coeffs_dir_arr is in parameter-vector order, [coefficients, network weights]; the weight
        part becomes the model's weight directions.
        """
        if self.model.has_parameters():
            self.timestepper.set_numpy_parameters_direction(coeffs_dir_arr)

    @timed("forward+tangent pass")
    def _compute_block_states_and_tangents(self, block_id, ics_arr, ics_dir_arr, checkpoint_prefix=None):
        """Integrate one block's states and tangents, storing both trajectories.

        The start state is chosen as in _compute_block_states. The start tangent is
        ics_dir_arr[block_id] (rank-local flattened), or zero if ics_dir_arr is None, which is the
        case for coefficient-only directions. The coefficient direction must already be set.
        checkpoint_prefix is passed to compute_states_and_tangents (stage checkpoint).
        """
        if ics_arr is None:
            x0 = self.objective.data_blocks[block_id][0]
        else:
            set_mixed_function_from_flattened_array(self.ic, ics_arr[block_id,:])
            x0 = [self.ic,]
        w0 = None
        if ics_dir_arr is not None:
            set_mixed_function_from_flattened_array(self.tangent_ic, ics_dir_arr[block_id,:])
            w0 = self.tangent_ic
        compute_states_and_tangents(self.states, self.tns, self.tangent_states, self.timestepper,
            self.objective.nsteps, self.dt, x0, w0, self.objective.t_blocks[block_id][0],
            checkpoint_prefix=checkpoint_prefix)

    @timed("observation sources")
    def _compute_observation_sources(self, block_id):
        """Compute the first- and second-order adjoint sources at every observation step.

        Fills self.obs_sources[k] = M^{-1} s_n and self.obs_tangent_sources[k] = M^{-1} sdot_n, with
        s_n the loss derivative at x_n and sdot_n its directional derivative in the direction w_n.
        Returns the rank-local flattened dual sums (sum_n s_n, sum_n sdot_n), which are the direct
        observation contributions to the gradient and the Hessian-vector product in x_0. Like in
        jac, this is done before the reverse sweep, which may overwrite self.states.
        """
        grad_sum = np.zeros(self.local_x_size)
        hess_sum = np.zeros(self.local_x_size)
        for k, step in enumerate(self.obs_steps):
            self._assign_mismatch(block_id, step)
            self.tangent_mismatch.assign(self.tangent_states[step][0])
            self.lambda_np1_projector.solve()
            self.obs_sources[k].assign(self.lambda_source)
            self.lambda_dot_projector.solve()
            self.obs_tangent_sources[k].assign(self.lambda_dot_source)
            grad_sum += create_flattened_numpy_arr_from_mixed_function(assemble(self.source_form))
            hess_sum += create_flattened_numpy_arr_from_mixed_function(assemble(self.tangent_source_form))
        return grad_sum, hess_sum

    def _hvp_sweep(self, coeffs_arr, ics_arr, coeffs_dir_arr, ics_dir_arr, coeffs0=None):
        """Run the forward-over-adjoint HVP sweep and return gradient and Hessian action blocks.

        For every block: integrate the states and tangents together, precompute the first- and
        second-order observation sources, then sweep backward advancing lambda and lambda_dot
        together with take_second_order_adjoint_step (petsc-opt.pdf, eq. 2.11). Arguments are as
        for jac, plus the directions coeffs_dir_arr (flattened, or None for zero) and ics_dir_arr
        ((nblocks, local_x_size), or None for zero).

        Returns (grad_coeffs, grad_ics, hess_coeffs, hess_ics). The ics blocks are rank-local
        (nblocks, local_x_size) dual arrays, grad_ics = M lambda_0 and hess_ics = M lambda_dot_0
        per block; the coefficient blocks are summed over blocks. The gradient is a free
        by-product of the combined sweep and matches jac.

        Stage checkpoint (checkpoint 'stages'): if the last jac ran at exactly
        this point, its stored stage values, stage adjoints and lambdas are restored instead of
        recomputed. Only the tangent and second-order adjoint stages are solved (2 passes per
        substep instead of 6), and the gradient is jac's stored one. At any other point the
        sweep recomputes everything as with 'states'.
        """
        self._setup_hvp()
        key = self._point_key(coeffs_arr, ics_arr, coeffs0) if self.checkpoint == 'stages' else None
        # collective: every rank must call _checkpoint_matches
        reuse = self.checkpoint == 'stages' and self._checkpoint_matches(key)
        nblocks = self.objective.num_data_blocks
        # the coefficient blocks are in parameter-vector order, [coefficients, network weights]
        has_coeff = self.model.has_parameters()
        grad_coeffs = np.zeros(self.model.get_parameter_size())
        hess_coeffs = np.zeros(self.model.get_parameter_size())
        grad_ics = np.zeros((nblocks, self.local_x_size))
        hess_ics = np.zeros((nblocks, self.local_x_size))
        self.delta_lambda.assign(0)
        self.delta_lambda_dot.assign(0)

        self._set_coeffs(coeffs_arr, coeffs0)
        self._set_coeff_direction(coeffs_dir_arr)
        try:
            for i in range(nblocks):
                self.lambda_np1.assign(0)
                self.lambda_dot_np1.assign(0)
                self.ic.assign(0)
                self.tangent_ic.assign(0)
                self.timestepper.reset_internal_vars()

                # forward pass: x_n and w_n for every step (full storage, see _setup_hvp); with
                # reuse, the forward stages are restored and only the tangent stages are solved
                self._compute_block_states_and_tangents(i, ics_arr, ics_dir_arr, checkpoint_prefix=i if reuse else None)

                # observation sources s_n, sdot_n, before the sweep can overwrite self.states
                grad_sum, hess_sum = self._compute_observation_sources(i)
                if not reuse:
                    grad_ics[i, :] += grad_sum
                hess_ics[i, :] += hess_sum

                with region("second-order adjoint sweep"):
                    for n in range(self.objective.nsteps, 0, -1):
                        # lambda_n += M^{-1} s_n and lambda_dot_n += M^{-1} sdot_n at observation steps
                        if n in self.obs_index:
                            k = self.obs_index[n]
                            self.lambda_np1.assign(self.lambda_np1 + self.obs_sources[k])
                            self.lambda_dot_np1.assign(self.lambda_dot_np1 + self.obs_tangent_sources[k])

                        # same per-step reset as jac, for repeatability
                        self.timestepper.reset_internal_vars()
                        # with reuse, lambda_{n+1} and the first-order stage work come from jac's
                        # checkpoint, and the first-order increments are None
                        slots = {'checkpoint_slot': (i, n-1)} if reuse else {}
                        delta_lambda_rhs, delta_grad_rhs, delta_lambda_dot_rhs, delta_hess_coeff_rhs = self.timestepper.take_second_order_adjoint_step(
                            self.delta_lambda, self.delta_lambda_dot, self.lambda_np1, self.lambda_dot_np1,
                            self.states[n-1], self.tangent_states[n-1], self.tns[n], self.dt, **slots)
                        if not reuse:
                            self.lambda_np1.assign(self.lambda_np1 + self.delta_lambda)
                        self.lambda_dot_np1.assign(self.lambda_dot_np1 + self.delta_lambda_dot)

                        if has_coeff:
                            if not reuse:
                                grad_coeffs += delta_grad_rhs
                            hess_coeffs += delta_hess_coeff_rhs
                        if not reuse:
                            grad_ics[i, :] += delta_lambda_rhs
                        hess_ics[i, :] += delta_lambda_dot_rhs
        finally:
            # leave no stale direction behind for later first-order or HVP calls
            self._set_coeff_direction(None)
        if reuse:
            # the gradient at this point, as computed by the jac that stored the checkpoint
            grad_coeffs = self._checkpoint_gradient[0].copy()
            grad_ics = self._checkpoint_gradient[1].copy()
        return grad_coeffs, grad_ics, hess_coeffs, hess_ics

    @timed("hessp")
    def hessp(self, coeffs_arr, ics_arr, coeffs_dir_arr=None, ics_dir_arr=None, coeffs0=None):
        """Full-space Hessian-vector product of the objective, in the same layout as jac.

        The point is given exactly as for jac: coeffs_arr (flattened coefficients, or None to use
        coeffs0) and ics_arr ((nblocks, local_x_size), or None to start every block from its data).
        The direction has the matching parts coeffs_dir_arr and ics_dir_arr; a part may be None
        (zero), and is ignored for variables that are not being optimized. Returns H v for the
        coefficients if ics_arr is None, for the (raveled) initial states if coeffs_arr is None,
        and their hstack otherwise. The initial-state part is a rank-local dual array, like jac.
        """
        if coeffs_arr is None:
            coeffs_dir_arr = None
        if ics_arr is None:
            ics_dir_arr = None
        _, _, hess_coeffs, hess_ics = self._hvp_sweep(coeffs_arr, ics_arr, coeffs_dir_arr, ics_dir_arr, coeffs0=coeffs0)
        if ics_arr is None:
            result = hess_coeffs
        elif coeffs_arr is None:
            result = np.ravel(hess_ics)
        else:
            result = np.hstack([hess_coeffs, np.ravel(hess_ics)])
        if self.verbose:
            # the coefficient part is in the result unless only initial states are optimized,
            # and the initial-state part unless only coefficients are
            self._print_norm('hessp norm', replicated=hess_coeffs if coeffs_arr is not None else None,
                             distributed=hess_ics if ics_arr is not None else None)
        return result.copy()

    @timed("hessp")
    def ic_params_hessp(self, ic_map, params, direction, coeffs0=None):
        """Hessian-vector product for analytic initial-condition parameters (opt_type 'ic-params').

        With x0 = x0(p) and T = dx0/dp, H_p v = T^T H_x0 (T v) + (d^2 x0/dp^2 [v])^T dJ/dx0. The first
        term comes from a full-space HVP in the direction T v, and the second from the gradient
        dJ/dx0 = M lambda_0 that the same sweep returns, so one sweep gives both. Requires exactly
        one data block. Returns a global array, identical on every MPI rank.
        """
        if self.objective.num_data_blocks != 1:
            raise ValueError("opt_type 'ic-params' requires exactly one data block")
        x0 = ic_map.forward(params)
        tangent_x0 = ic_map.tangent_action(direction)
        _, grad_ics, _, hess_ics = self._hvp_sweep(None, x0[None, :], None, tangent_x0[None, :], coeffs0=coeffs0)
        # the sweep does not change the parameter Functions, so the tangents in backward() and
        # second_order_backward() are still evaluated at params
        result = ic_map.backward(hess_ics[0]) + ic_map.second_order_backward(grad_ics[0], direction)
        if self.verbose:
            self._print_norm('hessp norm', replicated=result)
        return np.asarray(result, dtype=float)

    def full_hessp(self, opt_type='coeffs', coeffs0=None, ic_map=None):
        """Return full_hessp(x_full, v_full) for an optimization type, matching reduced_problem.

        x_full and v_full are full parameter vectors laid out as for the full_fun / full_jac of
        reduced_problem with the same opt_type ('coeffs', 'ics', 'coeffs+ics' or 'ic-params').
        """
        nblocks = self.objective.num_data_blocks
        reshape = lambda arr: np.reshape(arr, (nblocks, self.local_x_size))
        if opt_type == 'coeffs':
            return lambda coeffs, v: self.hessp(coeffs, None, coeffs_dir_arr=v)
        elif opt_type == 'ics':
            return lambda ics, v: self.hessp(None, reshape(ics), ics_dir_arr=reshape(v), coeffs0=coeffs0)
        elif opt_type == 'coeffs+ics':
            # [coefficients, network weights] first, as in reduced_problem
            ncoeff = self.model.get_parameter_size()
            return lambda x, v: self.hessp(x[:ncoeff], reshape(x[ncoeff:]), coeffs_dir_arr=v[:ncoeff], ics_dir_arr=reshape(v[ncoeff:]))
        elif opt_type == 'ic-params':
            if ic_map is None:
                raise ValueError("opt_type 'ic-params' requires an ic_map")
            if nblocks != 1:
                raise ValueError("opt_type 'ic-params' requires exactly one data block")
            return lambda params, v: self.ic_params_hessp(ic_map, params, v, coeffs0=coeffs0)
        raise ValueError('unknown opt_type ' + str(opt_type))


class SteadyStateConstrainedOptimization():
    """Coefficient optimization constrained by a time-invariant (elliptic) model.

    The steady-state counterpart of Lagrangian_ODEConstrainedOptimization: one forward solve per
    objective evaluation, and one adjoint solve per gradient (model.solve_adjoint +
    model.coefficient_gradient), with no time stepping. It reuses ReducedProblem (free mask,
    scaling, bounds), scipy_options/run_scipy_minimize and taylor_test. Hessian-vector products
    use second-order adjoints (hessp: one tangent and one second-order adjoint solve each).

    Objective: J = sum_{v in fields} w_v * loss_scale * 0.5 * ||x_v - data_v||^2_{L2}, with x_v
    the solution fields ('sigma', 'u'; p is a derived quantity and not supported here) and data a
    dict of Functions in the matching spaces, plus an optional Tikhonov term on the (theta)
    parameters m against the reference m_ref (TODO-optimization-backends.md section 8.4):

    - a field parameter (a DG0 field) contributes 0.5 * regularization * int (m - m_ref)^2 dx, so
      the term does not depend on the mesh. The DG0 mass is diagonal (the cell volumes), so the
      value is a weighted sum, the gradient regularization * M (m - m_ref) and the HVP
      regularization * M v. For another scalar field space the same weights are the lumped mass
      (assemble(TestFunction(V) * dx)), an approximation of the L2 term;
    - a constant (R) parameter keeps the plain 0.5 * regularization * (m - m_ref)^2, so
      scalar-coefficient jobs are unchanged.
    """

    def __init__(self, model, data, fields=('u',), var_weights=None, loss_scale=1.0, regularization=0.0,
                 reference=None):
        """Set up the objective forms.

        Args:
            model: an EllipticProblem with model coefficients (treat_as_coeff).
            data: {field: Function} target fields (e.g. loaded from a truth run).
            fields: solution fields entering the loss.
            var_weights: optional {field: weight} (default 1).
            loss_scale: global factor of the loss.
            regularization: weight of the Tikhonov term on the parameters.
            reference: reference parameter vector of the Tikhonov term (default: initial values).
        """
        if not model.has_coeff():
            raise ValueError("the model has no coefficients to optimize (set treat_as_coeff)")
        for name in fields:
            if name not in ('sigma', 'u'):
                raise ValueError("loss field " + repr(name) + " must be 'sigma' or 'u'")
            if name not in data:
                raise ValueError("no data for loss field " + repr(name))
        self.model = model
        self.fields = list(fields)
        self.weights = {name: 1.0 for name in self.fields}
        self.weights.update(var_weights or {})
        self.loss_scale = float(loss_scale)
        self.regularization = float(regularization)
        self.verbose = True
        self.data = data
        self.index = {'sigma': model.sigma_index, 'u': model.u_index}
        self.x0 = model.get_numpy_coeff().copy()
        self.reference = self.x0.copy() if reference is None else np.asarray(reference, dtype=float)
        self._regularization_weights = None

        # J(w) as a UFL form in the model solution, and its derivative with respect to w.
        pieces = split(model.solution) if model.num_blocks > 1 else (model.solution,)
        form = 0
        for name in self.fields:
            mismatch = pieces[self.index[name]] - data[name]
            form = form + self.weights[name] * self.loss_scale * 0.5 * inner(mismatch, mismatch) * model.dx
        self.loss_form = form
        self.dloss_form = derivative(form, model.solution)
        self.nsolves = 0
        self.nhvp_solves = 0
        self._adjoint = None
        self._adjoint_point = None

    def _solve(self, coeffs_arr):
        """Forward solve at the given flattened parameters."""
        self.model.set_numpy_coeff(coeffs_arr)
        self.model.solve()
        self.nsolves += 1

    def regularization_weights(self):
        """Return (value weights, gradient weights) of the Tikhonov term per rank-local parameter dof.

        The term is 0.5 * regularization * sum over all ranks of value_w * (m - m_ref)^2, and its
        gradient (and HVP) on this rank's entries is regularization * grad_w * (m - m_ref) (and
        * v), in coefficients.flatten order (section 8.4):

        - field blocks: both weights are the lumped mass assemble(TestFunction(V) * dx), the cell
          volumes for DG0, so the term is the L2 norm of m - m_ref;
        - constant (R) blocks: the gradient weight is 1. A value held by one rank (Real spaces on
          Firedrake main) counts once; a replicated one (Real spaces on Firedrake releases, on
          several ranks) is on every rank, so its value weight is 1 / ranks.

        Computed once (collective: the masses are assembled and the layout is checked).
        """
        if self._regularization_weights is None:
            from firedrake import TestFunction
            from .numpy_helpers import component_layouts

            coefficients = self.model.coefficients
            comm = self.model.mesh.comm
            layouts = component_layouts(coefficients.coeff)
            value_w, grad_w = [], []
            for coef, space, (n, replicated) in zip(coefficients.parameters, coefficients.coeffspacelist, layouts):
                if coef.kind == 'field':
                    mass = np.asarray(assemble(TestFunction(space) * self.model.dx).dat.data_ro, dtype=float).ravel()
                    if mass.size != n:
                        raise ValueError('the mass of field parameter ' + coef.name + ' has ' + str(mass.size)
                                         + ' local entries, the parameter ' + str(n))
                    value_w.append(mass)
                    grad_w.append(mass)
                else:
                    value_w.append(np.full(n, 1.0 / comm.size if replicated and comm.size > 1 else 1.0))
                    grad_w.append(np.ones(n))
            self._regularization_weights = (np.concatenate(value_w) if value_w else np.zeros(0),
                                            np.concatenate(grad_w) if grad_w else np.zeros(0))
        return self._regularization_weights

    def _regularization_value(self, coeffs_arr):
        """The Tikhonov term (see regularization_weights): one weighted sum over all ranks."""
        if self.regularization == 0.0:
            return 0.0
        value_w, _ = self.regularization_weights()
        local = float(np.sum(value_w * (np.asarray(coeffs_arr) - self.reference) ** 2))
        return 0.5 * self.regularization * self.model.mesh.comm.allreduce(local)

    def obj(self, coeffs_arr):
        """J(m): solve the forward problem and evaluate the loss."""
        self._solve(coeffs_arr)
        return float(assemble(self.loss_form)) + self._regularization_value(coeffs_arr)

    def jac(self, coeffs_arr):
        """dJ/dm by the adjoint method (forward solve, adjoint solve, coefficient gradient).

        The forward solution and adjoint are kept, keyed by the parameters, so a following hessp
        at the same point (the usual pattern of Newton-type methods) skips both solves.
        """
        self._forward_and_adjoint(coeffs_arr)
        gradient = self.model.coefficients.flatten(self.model.coefficient_gradient(self._adjoint))
        if self.regularization != 0.0:
            _, grad_w = self.regularization_weights()
            gradient = gradient + self.regularization * grad_w * (np.asarray(coeffs_arr) - self.reference)
        return gradient

    def _forward_and_adjoint(self, coeffs_arr):
        """Forward and adjoint solves at coeffs_arr, reused if the last call was at the same point."""
        coeffs_arr = np.asarray(coeffs_arr, dtype=float)
        same = self._adjoint_point is not None and np.array_equal(self._adjoint_point, coeffs_arr) \
            and np.array_equal(self.model.get_numpy_coeff(), coeffs_arr)
        # the arrays are rank-local (DG0 fields), so decide on every rank together: a rank that
        # skipped the (collective) solves while another entered them would deadlock
        comm = self.model.mesh.comm
        if comm.size > 1:
            same = all(comm.allgather(bool(same)))
        if same:
            return
        self._solve(coeffs_arr)
        self._adjoint = self.model.solve_adjoint(assemble(self.dloss_form))
        self._adjoint_point = coeffs_arr.copy()

    def hessp(self, coeffs_arr, direction):
        """Full-space Hessian-vector product d^2J/dm^2 [direction] by second-order adjoints.

        With R(w; m) = A(m) w - L linear in w (and L independent of m), each product needs two
        extra linear solves with the same symmetric operator (homogeneous BCs, same harmonic
        treatment as the forward solve):

        1. tangent:               A dw      = -(dR/dm)[dm]
        2. second-order adjoint:  A dlambda = J_ww dw - (dA/dm)[dm] lambda
        3. HVP = directional derivative of the gradient form -(dR/dm)^T lambda along
           (dlambda, dw, dm), plus the Tikhonov term's regularization * grad_w * dm.

        The forward solution and the adjoint are reused from jac at the same point.
        """
        self._forward_and_adjoint(coeffs_arr)
        model = self.model
        dm = model._coefficient_direction(direction)
        tangent = model.solve_tangent(dm)
        # J is quadratic in the solution, so J_ww dw is the derivative of dJ/dw along dw.
        d2J_tangent = assemble(derivative(self.dloss_form, model.solution, tangent))
        second = model.solve_second_order_adjoint(self._adjoint, tangent, dm, d2J_tangent)
        result = model.coefficients.flatten(model.coefficient_hessian_action(self._adjoint, tangent, second, dm))
        self.nhvp_solves += 2
        if self.regularization != 0.0:
            _, grad_w = self.regularization_weights()
            result = result + self.regularization * grad_w * np.asarray(direction, dtype=float)
        return result

    def reduced_problem(self, initial_guess=None, bounds=None, scaling_factors=None, free_mask=None,
                        use_model_bounds=True):
        """ReducedProblem over the flattened parameters (model bounds/scaling by default)."""
        x0 = self.x0 if initial_guess is None else np.asarray(initial_guess, dtype=float)
        if bounds is None and use_model_bounds:
            lb, ub = self.model.get_coeff_bounds()
            bounds = None if (np.all(np.isinf(lb)) and np.all(np.isinf(ub))) else (lb, ub)
        if scaling_factors is None:
            scaling_factors = self.model.get_coeff_scaling_factors()
        return ReducedProblem(self.obj, self.jac, x0, free_mask=free_mask, scaling_factors=scaling_factors,
                              bounds=bounds, full_hessp=self.hessp, comm=self.model.mesh.comm,
                              segments=self._segments(np.size(x0)))

    def _segments(self, size):
        """One segment per coefficient block, in coefficients.flatten order (collective).

        Named after the coefficient; kind 'steady-field' for field coefficients and 'steady-R'
        otherwise. A block is distributed when its values are split over the ranks (DG0 fields,
        and Real spaces on Firedrake main, where one rank owns the value), and replicated when
        every rank holds all of them (Real spaces on Firedrake releases). If the blocks do not
        add up to size, the whole vector is one segment, distributed if any rank's size differs.
        """
        from .numpy_helpers import component_layouts
        coefficients = getattr(self.model, 'coefficients', None)
        coeff = getattr(coefficients, 'coeff', None)
        comm = self.model.mesh.comm
        if coeff is not None:
            layouts = component_layouts(coeff)
            parameters = list(coefficients.parameters)
            if len(layouts) == len(parameters) and sum(n for n, _ in layouts) == size:
                return [Segment(coef.name, 'steady-field' if coef.kind == 'field' else 'steady-R', n, not replicated)
                        for coef, (n, replicated) in zip(parameters, layouts)]
        sizes = comm.allgather(int(size)) if comm.size > 1 else [int(size)]
        return [Segment('coeffs', 'parameters', size, len(set(sizes)) > 1)]

    def optimize(self, initial_guess=None, method='L-BFGS-B', use_jacobian=True, gtol=1e-5, ftol=1e-5,
                 maxiter=200, bounds=None, scaling_factors=None, free_mask=None, callback=None,
                 return_result=False, problem=None, use_hessp=None, use_bounds=True, xtol=None,
                 backend='scipy', backend_options=None):
        """Minimize with an optimizer backend (see run_minimize); returns the optimal parameters.

        Second-order methods (Newton-CG, trust-ncg, trust-krylov, trust-constr with SciPy) get the
        second-order-adjoint Hessian-vector products (hessp) by default; use_hessp, backend and
        backend_options follow _ODEConstrainedOptimization.optimize (use_hessp None: whenever the
        method uses them).
        """
        if problem is None:
            problem = self.reduced_problem(initial_guess, bounds=bounds, scaling_factors=scaling_factors,
                                           free_mask=free_mask)
        return run_minimize(problem, backend=backend, method=method, use_jacobian=use_jacobian, gtol=gtol, ftol=ftol,
                            maxiter=maxiter, callback=callback, return_result=return_result,
                            verbose=self.verbose, use_hessp=use_hessp, use_bounds=use_bounds, xtol=xtol,
                            backend_options=backend_options)
