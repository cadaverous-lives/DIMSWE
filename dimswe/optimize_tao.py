"""PETSc TAO optimizer backend: TAO solvers on a ``ReducedProblem``, in parallel.

TAO ships with PETSc, so this backend needs no extra dependency in a Firedrake environment. It
works on the reduced vector laid out as a PETSc ``Vec`` by ``ReducedVecMap`` (replicated entries
on rank 0, distributed entries on their rank), so problems with distributed parts, such as
initial-state fields, run on several MPI ranks (TODO-optimization-backends.md section 4).

Reached through ``run_minimize(problem, backend='tao', ...)``, or a driver's
``optimize(..., backend='tao')``. Method names are TAO's own (``TAO_METHODS``):

- ``lmvm`` (default without bounds), ``blmvm`` (default with bounds), ``bqnls``, ``bqnkls``:
  limited-memory quasi-Newton;
- ``cg``, ``bncg``: nonlinear conjugate gradients;
- ``nls``, ``ntr``, ``ntl``, ``bnls``, ``bntr``, ``bntl``, ``tron``: Newton-Krylov methods that use
  the problem's Hessian-vector products (through a shell matrix).

Stopping: ``gtol`` is TAO's absolute gradient tolerance ``gatol`` on the 2-norm of the (projected)
gradient; ``xtol`` sets TAO's step tolerance (``tao_steptol``); ``ftol`` is not used, since TAO has
no function-value test. Any other TAO option goes in ``backend_options={'options': {...}}``.
"""
import itertools

import numpy as np
import scipy as sp
from petsc4py import PETSc

from .assembly import flatten_solver_parameters
from .optimize_common import (IterationReporter, MethodTable, ReducedVecMap, finish_result, resolve_hessp_use,
                              root_print)

# TAO's capabilities for the shared validation (TODO-optimization-backends.md section 4.4).
# Newton types need Hessian-vector products; bqnktr is left out, since it hit the iteration
# limit on the Phase 0 test problem.
TAO_METHODS = MethodTable(
    backend='tao',
    known=('lmvm', 'blmvm', 'bqnls', 'bqnkls', 'cg', 'bncg', 'nls', 'ntr', 'ntl', 'bnls', 'bntr', 'bntl', 'tron'),
    hessp=('nls', 'ntr', 'ntl', 'bnls', 'bntr', 'bntl', 'tron'),
    hessp_required=('nls', 'ntr', 'ntl', 'bnls', 'bntr', 'bntl', 'tron'),
    bounded=('blmvm', 'bqnls', 'bqnkls', 'bncg', 'bnls', 'bntr', 'bntl', 'tron'),
    gradient_required=('lmvm', 'blmvm', 'bqnls', 'bqnkls', 'cg', 'bncg', 'nls', 'ntr', 'ntl', 'bnls', 'bntr',
                       'bntl', 'tron'),
    # an unbounded TAO type would ignore bounds silently, so that is an error
    strict_bounds=True,
    distributed=True,
    gtol_norm='l2',
    default_unbounded='lmvm',
    default_bounded='blmvm',
    case='lower',
    bounds_hint=('use a bounded type (blmvm, bqnls, bqnkls, bncg, or bnls, bntr, bntl, tron with '
                 'Hessian-vector products), or optimize without bounds (use_bounds=False)'),
)

# The limited-memory BFGS types; DIMSWE sets their J0 rescaling (see tao_options), and lmvm's
# first step (first_step_length). blmvm's first step cannot be scaled: it resets the line search's
# initial step to 1 before every search, and TAO clamps the LMVM's initial inverse-Hessian scale to
# [1e-7, 100], so on a problem whose reduced Hessian is far outside that range (an initial state in
# physical units) its first step can overshoot; scale such parameters (parameters.<name>.scale).
LMVM_TYPES = ('lmvm', 'blmvm')


def first_step_length(f0, g0_norm2):
    """Return min(1, 2|f0| / ||g0||^2), the first line-search step of lmvm along -g0.

    TAO's lmvm starts from the identity as inverse Hessian, so its first direction is the raw
    gradient and its first trial step is a unit step along it. On a badly scaled problem (an
    initial state in physical units, with a loss of 1e16) that step leaves the region where the
    model runs. TAO's CG and BQN types scale their first step by this same estimate (the step
    that brings a linear model of f to zero); SciPy's L-BFGS-B scales its first step to unit
    length. f0 = 0 uses 2 / ||g0||^2, and g0 = 0 a unit step.
    """
    if g0_norm2 <= 0.0:
        return 1.0
    return min(1.0, (2.0 * abs(f0) if f0 != 0.0 else 2.0) / g0_norm2)


# backend_options keys this backend understands
TAO_OPTION_KEYS = ('options',)

# unique options prefixes, so the options of one solve never leak into another
_TAO_IDS = itertools.count()


def tao_reason_name(reason):
    """Return the name of a TAO converged reason (for example CONVERGED_GATOL), or str(reason)."""
    reasons = PETSc.TAO.ConvergedReason
    for name in dir(reasons):
        value = getattr(reasons, name)
        # some petsc4py builds also expose methods on the class; only integers are reasons, and
        # several names alias 0 (CONTINUE_ITERATING), so prefer a CONVERGED_/DIVERGED_ name
        if not name.startswith('_') and isinstance(value, int) and value == reason \
                and name.startswith(('CONVERGED_', 'DIVERGED_')):
            return name
    return str(reason)


class ReducedHessian:
    """Python context of TAO's shell Hessian: y = (H(z) + sigma I) p through problem.hessp.

    TAO calls the Hessian callback (set_point) whenever it moves to a new point, then mult once
    per Krylov iteration, so every product counts as one HVP in problem.nhvp. TAO's bounded
    Newton types (BNK: bnls, bntr, bntl) regularize an indefinite or failed Newton step by
    shifting the Hessian (MatShift); shift records sigma, and a new point resets it to 0, since
    the callback means a freshly computed Hessian.
    """

    def __init__(self, problem, vmap):
        """Store the problem and the vector map; the point is set by set_point."""
        self.problem = problem
        self.vmap = vmap
        self.z = None
        self.sigma = 0.0

    def set_point(self, tao, x, H, P):
        """TAO's Hessian callback: remember the reduced point x for later products, unshifted."""
        self.z = self.vmap.from_vec(x)
        self.sigma = 0.0

    def shift(self, mat, alpha):
        """MatShift: H <- H + alpha I until the next Hessian evaluation."""
        self.sigma += float(alpha)

    def mult(self, mat, p, y):
        """y = (H(z) + sigma I) p, with the reduced Hessian-vector product of the problem."""
        direction = self.vmap.from_vec(p)
        product = self.problem.hessp(self.z, direction)
        if self.sigma != 0.0:
            product = product + self.sigma * direction
        self.vmap.to_vec(product, y)


def tao_options(backend_options, xtol, verbose, method=None):
    """Return the TAO options to insert in the options database (without the prefix).

    DIMSWE's own settings come first, so the user's backend_options['options'] (a nested dict,
    flattened with assembly.flatten_solver_parameters) override them:

    - xtol sets ``tao_steptol``, TAO's step-length tolerance;
    - verbose adds ``tao_monitor`` (one line per iteration, printed on rank 0 by PETSc);
    - for lmvm and blmvm, ``mat_lmvm_scale_type: scalar``: the initial inverse Hessian of every
      update is the scalar s.y / y.y of the last step, as in SciPy's L-BFGS-B. TAO's default
      diagonal rescaling corrects only along the last step, so on a badly scaled problem the
      next step overshot (into a region where the model returns inf, where the More-Thuente line
      search gives up); scalar rescaling also needed fewer evaluations per iteration on
      well-scaled problems (1.1 against 1.7; TODO-optimization-backends.md section 4.3).

    Raises ValueError for unknown backend_options keys, and for ``tao_type``, since the method is
    chosen (and validated) with the method argument.
    """
    backend_options = dict(backend_options or {})
    unknown = sorted(set(backend_options) - set(TAO_OPTION_KEYS))
    if unknown:
        raise ValueError('unknown tao backend_options ' + str(unknown) + '; allowed: ' + ', '.join(TAO_OPTION_KEYS))
    options = {}
    if method in LMVM_TYPES:
        options['tao_' + method + '_mat_lmvm_scale_type'] = 'scalar'
    if xtol is not None:
        options['tao_steptol'] = xtol
    if verbose:
        options['tao_monitor'] = ''
    user = flatten_solver_parameters(backend_options.get('options') or {})
    if 'tao_type' in user:
        raise ValueError('choose the TAO type with method=, not with the tao_type option')
    options.update(user)
    return options


def run_tao_minimize(problem, method='lmvm', use_jacobian=True, gtol=1e-5, ftol=1e-5, maxiter=200000,
                     callback=None, return_result=False, verbose=True, use_hessp=None, use_bounds=True,
                     xtol=None, backend_options=None):
    """Minimize a ReducedProblem with a PETSc TAO solver; return x_full or (x_full, OptimizeResult).

    The signature is the one shared by every backend (see run_minimize). method is a TAO type
    from TAO_METHODS; Newton types get the problem's Hessian-vector products through a shell
    matrix, and bounds (when use_bounds and the problem has them) need a bounded type. gtol is
    TAO's absolute 2-norm gradient tolerance (gatol; grtol and gttol are off), xtol its step
    tolerance, and maxiter its iteration limit. ftol is not used: TAO stops on its gradient and
    step tests only. backend_options={'options': {...}} sets any TAO option (for example
    {'tao_ls_type': 'more-thuente'}); they are inserted under a unique options prefix, override
    the settings above and are removed after the solve.

    callback(iteration, x_full, f, gnorm) is called from TAO's monitor, from iteration 0. The
    OptimizeResult has x (reduced), fun, nit, success (reason > 0), status (TAO's converged
    reason), message (its name), gnorm (the final gradient norm: with a gtol below what the line
    search can resolve, TAO reaches the minimizer but stops with DIVERGED_LS_FAILURE, and gnorm
    tells that apart from a real failure), tao_type and tao_reason, plus the counters of
    finish_result.
    """
    name = TAO_METHODS.normalize(method)
    if name not in TAO_METHODS.known:
        raise ValueError('unknown TAO method ' + repr(method) + '; choose one of ' + ', '.join(TAO_METHODS.known))
    bounds = problem.reduced_bounds() if use_bounds else None
    pass_hessp = resolve_hessp_use(name, use_hessp, use_jacobian, problem.has_hessp(), bounds is not None,
                                   table=TAO_METHODS)
    options = tao_options(backend_options, xtol, verbose, method=name)

    vmap = ReducedVecMap(problem)
    reporter = IterationReporter(problem, callback)
    x = vmap.to_vec(problem.z0)
    gradient = vmap.create_vec()
    owned = [x, gradient]           # PETSc objects to destroy at the end
    prefix = 'dimswe_tao_' + str(next(_TAO_IDS)) + '_'
    database = PETSc.Options()
    global_keys = []                # unprefixed options set for lmvm's matrix (see below)
    tao = PETSc.TAO().create(comm=vmap.petsc_comm)
    try:
        tao.setType(name)

        # objective alone (for line searches that need no gradient) and objective with gradient;
        # the problem's memo makes a repeated point free
        def objective(tao, xv):
            return problem.fun(vmap.from_vec(xv))

        def objective_gradient(tao, xv, gv):
            z = vmap.from_vec(xv)
            value = problem.fun(z)
            vmap.to_vec(problem.jac(z), gv)
            return value

        tao.setObjective(objective)
        tao.setObjectiveGradient(objective_gradient, gradient)
        if pass_hessp:
            context = ReducedHessian(problem, vmap)
            sizes = ((vmap.local_size, vmap.global_size), (vmap.local_size, vmap.global_size))
            hessian = PETSc.Mat().createPython(sizes, context, comm=vmap.petsc_comm)
            hessian.setUp()
            tao.setHessian(context.set_point, hessian, hessian)
            owned.append(hessian)
        if bounds is not None:
            lower, upper = vmap.bounds_vecs(*bounds)
            tao.setVariableBounds((lower, upper))
            owned += [lower, upper]
        tao.setSolution(x)
        tao.setTolerances(gatol=gtol, grtol=0.0, gttol=0.0)
        tao.setMaximumIterations(maxiter)

        line_search = tao.getLineSearch()
        # lmvm's first step is scaled (first_step_length) unless the user chose an initial step;
        # blmvm sets its own initial step of 1 before every line search, so it relies on the
        # Armijo backtracking set in tao_options
        scale_first_step = name == 'lmvm' and 'tao_ls_stepinit' not in options

        # TAO calls the monitor at iteration 0 and after every iteration (Phase 0)
        def monitor(tao):
            its, value, gnorm, _, _, _ = tao.getSolutionStatus()
            if scale_first_step:
                # value and gnorm at iteration 0 are f0 and ||g0||; later line searches start at 1
                line_search.setInitialStepLength(first_step_length(float(value), float(gnorm) ** 2)
                                                 if its == 0 else 1.0)
            if reporter.callback is None:
                return
            reporter.report(int(its), vmap.from_vec(tao.getSolution()), float(value), float(gnorm))

        tao.setMonitor(monitor)
        tao.setOptionsPrefix(prefix)
        for key, value in options.items():
            database[prefix + key] = value
        # TAO gives lmvm's matrix the bare options prefix tao_lmvm_ (blmvm's matrix gets the
        # solver's prefix), so its options are also set without our prefix for this solve,
        # unless the options database already has them
        global_keys += [key for key in options if name == 'lmvm' and key.startswith('tao_lmvm_mat_')
                        and not database.hasName(key)]
        for key in global_keys:
            database[key] = options[key]
        tao.setFromOptions()
        tao.solve()

        its, value, gnorm, _, _, reason = tao.getSolutionStatus()
        reason = int(tao.getConvergedReason())
        z = vmap.from_vec(tao.getSolution())
    finally:
        for key in options:
            database.delValue(prefix + key)
        for key in global_keys:
            database.delValue(key)
        tao.destroy()
        for obj in owned:
            obj.destroy()

    res = sp.optimize.OptimizeResult(x=z, fun=float(value), nit=int(its), success=reason > 0, status=reason,
                                     message=tao_reason_name(reason), gnorm=float(gnorm), tao_type=name,
                                     tao_reason=tao_reason_name(reason))
    finish_result(res, problem, 'tao', pass_hessp, verbose, use_jacobian=use_jacobian)
    if verbose:
        root_print(problem.comm, 'optimizer final gradient norm', res.gnorm)
    x_opt = problem.to_full(np.asarray(z))
    if return_result:
        return x_opt, res
    return x_opt
