"""PyROL optimizer backend: Sandia's Rapid Optimization Library on a ``ReducedProblem``, in parallel.

``rol-python`` (module ``pyrol``) is optional: this module imports without it, and running it
raises an ImportError that names the ``pyrol`` extra. ROL runs SPMD on every rank. Its vectors are
``ReducedPetscVector``s on the PETSc ``Vec`` laid out by ``ReducedVecMap`` (replicated entries on
rank 0, distributed entries on their rank), so every dot product and norm is global and every
rank takes the same branch (TODO-optimization-backends.md section 5).

Reached through ``run_minimize(problem, backend='pyrol', ...)``, or a driver's
``optimize(..., backend='pyrol')``. Methods (``PYROL_METHODS``):

- ``lbfgs`` (default): line search with limited-memory BFGS; with bounds ROL picks L-Secant-B;
- ``newton-krylov``: line-search Newton-Krylov (CG) with the problem's Hessian-vector products;
  unbounded only (Phase 0: ROL's bounded variant needed about 200x Lin-More's evaluations, or did
  not converge, so bounded problems should use trust-region);
- ``trust-region``: truncated-CG trust region, Lin-More with bounds; with Hessian-vector products,
  or the L-BFGS secant model as the Hessian when use_hessp is False;
- ``cg``: nonlinear CG, unbounded.

Badly scaled problems: ROL's line search starts every iteration from a unit step, and its
quasi-Newton and CG methods start from the raw gradient, so on a problem in physical units (a
gradient norm of 1e13) the unbounded ``lbfgs`` and ``cg`` cannot make a first step; ROL 2 has no
first-iteration step scaling. ``trust-region``, ``newton-krylov`` and bounded ``lbfgs`` cope; or
scale the parameters (``parameters.<name>.scale``). See TODO-optimization-backends.md section 5.

Settings: ``maxiter`` is ROL's iteration limit, ``gtol`` its (absolute) gradient tolerance and
``xtol`` its step tolerance (without xtol the step test only stops on a zero step); ``ftol`` is not
used, since ROL stops on its gradient and step tests. Any other ROL parameter goes in
``backend_options={'parameters': {...}}`` (nested dicts, as ROL's XML/YAML parameter lists) or
``backend_options={'parameter_file': <YAML file>}``, merged on top; ROL cannot report unused keys
reliably (Phase 0), so these are not validated.
"""
import numpy as np
import scipy as sp

from .optimize_common import (IterationReporter, MethodTable, ReducedVecMap, finish_result, resolve_hessp_use,
                              root_print)

# PyROL's capabilities for the shared validation (TODO-optimization-backends.md section 5.3)
PYROL_METHODS = MethodTable(
    backend='pyrol',
    known=('lbfgs', 'newton-krylov', 'trust-region', 'cg'),
    hessp=('newton-krylov', 'trust-region'),
    hessp_required=('newton-krylov',),
    bounded=('lbfgs', 'trust-region'),
    gradient_required=('lbfgs', 'newton-krylov', 'trust-region', 'cg'),
    # an unbounded ROL method with bounds is an error (bounded newton-krylov: see the module docstring)
    strict_bounds=True,
    distributed=True,
    gtol_norm='l2',
    default_unbounded='lbfgs',
    default_bounded='lbfgs',
    case='lower',
    bounds_hint=('use lbfgs, or trust-region (Lin-More) for Hessian-vector products, or optimize without bounds '
                 '(use_bounds=False)'),
)

PYROL_OPTION_KEYS = ('parameters', 'parameter_file')

# ROL settings of each method (Phase 0 checked these key paths); bounds make ROL pick its bounded
# algorithm itself (L-Secant-B for lbfgs, Lin-More for trust-region)
SECANT = {'Type': 'Limited-Memory BFGS', 'Maximum Storage': 10}
METHOD_PARAMETERS = {
    'lbfgs': {'Step': {'Type': 'Line Search', 'Line Search': {'Descent Method': {'Type': 'Quasi-Newton Method'}}},
              'General': {'Secant': dict(SECANT)}},
    'newton-krylov': {'Step': {'Type': 'Line Search', 'Line Search': {'Descent Method': {'Type': 'Newton-Krylov'}}}},
    'trust-region': {'Step': {'Type': 'Trust Region',
                              'Trust Region': {'Subproblem Solver': 'Truncated CG', 'Subproblem Model': 'Lin-More'}}},
    'cg': {'Step': {'Type': 'Line Search', 'Line Search': {'Descent Method': {'Type': 'Nonlinear CG'}}}},
}


def import_pyrol():
    """Import and return pyrol, raising ImportError naming the pyrol extra when it is missing."""
    try:
        import pyrol
    except ImportError as exc:
        raise ImportError("the pyrol optimizer backend needs rol-python: pip install 'dimswe[pyrol]' "
                          "(rol-python is published as pre-releases only); " + str(exc)) from exc
    return pyrol


def require_dependencies():
    """Raise ImportError (naming the pyrol extra) if rol-python cannot be imported."""
    import_pyrol()


def merged(*specs):
    """Deep-merge nested dicts left to right (later values win) into a new dict."""
    out = {}
    for spec in specs:
        for key, value in (spec or {}).items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = merged(out[key], value)
            else:
                out[key] = value
    return out


def to_parameter_list(pyrol, spec, name='ROL'):
    """Convert a nested dict into a ROL (Teuchos) ParameterList, with a sublist per nested dict.

    ParameterList rejects dicts as values, so each level is built and attached with set (Phase 0).
    """
    plist = pyrol.ParameterList(name)
    for key, value in spec.items():
        plist.set(key, to_parameter_list(pyrol, value, key) if isinstance(value, dict) else value)
    return plist


def pyrol_parameters(method, gtol, maxiter, xtol, verbose, use_secant_hessian, backend_options):
    """Return the nested dict of ROL parameters for a run (see the module docstring).

    DIMSWE's settings come first and the user's ``parameters`` and ``parameter_file`` are merged on
    top. use_secant_hessian makes the trust-region model use the L-BFGS secant instead of
    Hessian-vector products.
    """
    options = dict(backend_options or {})
    unknown = sorted(set(options) - set(PYROL_OPTION_KEYS))
    if unknown:
        raise ValueError('unknown pyrol backend_options ' + str(unknown) + '; allowed: ' + ', '.join(PYROL_OPTION_KEYS))
    status = {'Gradient Tolerance': float(gtol), 'Iteration Limit': int(maxiter),
              # gtol is absolute (the workflow pre-multiplies relative tolerances), as for TAO
              'Use Relative Tolerances': False,
              # without xtol only a zero step stops the run
              'Step Tolerance': float(xtol) if xtol is not None else 0.0}
    spec = merged({'General': {'Output Level': 1 if verbose else 0}, 'Status Test': status}, METHOD_PARAMETERS[method])
    if use_secant_hessian:
        spec = merged(spec, {'General': {'Secant': dict(SECANT, **{'Use as Hessian': True})}})
    file_spec = {}
    if options.get('parameter_file'):
        import yaml
        with open(options['parameter_file']) as handle:
            file_spec = yaml.safe_load(handle) or {}
        # a ROL YAML file usually has the top-level list 'ROL'
        file_spec = file_spec.get('ROL', file_spec)
    return merged(spec, file_spec, options.get('parameters'))


def exit_status_name(pyrol, flag):
    """Return ROL's name of an exit status (for example 'Converged')."""
    try:
        return str(pyrol.pyrol.ROL.EExitStatusToString(flag))
    except Exception:  # noqa: BLE001 - an unknown flag still gets a name
        return str(flag)


def make_classes(pyrol):
    """Build the PyROL vector, bounds, objective and status-test classes (pyrol is imported lazily)."""

    class ReducedPetscVector(pyrol.Vector):
        """ROL vector on a PETSc Vec with ReducedVecMap's layout (section 5.1).

        Linear algebra goes through PETSc (dot and norm are global, so replicated entries count
        once); array is the writable local part. applyUnary/applyBinary are per-entry fallbacks:
        ROL's elementwise functors are C++ objects with no vectorized form, and Phase 0 found
        ROL does not call them once the bounds operations are overridden (ReducedVecBounds).
        """

        def __init__(self, vec):
            """Wrap a PETSc Vec (not copied)."""
            self.vec = vec
            super().__init__()

        @property
        def array(self):
            """This rank's entries as a writable numpy view."""
            return self.vec.getArray()

        def plus(self, other):
            """self += other."""
            self.vec.axpy(1.0, other.vec)

        def scale(self, alpha):
            """self *= alpha."""
            self.vec.scale(alpha)

        def axpy(self, alpha, other):
            """self += alpha * other."""
            self.vec.axpy(alpha, other.vec)

        def dot(self, other):
            """Global inner product (collective)."""
            return float(self.vec.dot(other.vec))

        def norm(self):
            """Global 2-norm (collective)."""
            return float(self.vec.norm())

        def zero(self):
            """Set every entry to 0."""
            self.vec.zeroEntries()

        def setScalar(self, value):
            """Set every entry to value."""
            self.vec.set(value)

        def set(self, other):
            """Copy other into self."""
            other.vec.copy(self.vec)

        def clone(self):
            """A new zero vector with the same layout."""
            out = self.vec.duplicate()
            out.zeroEntries()
            return type(self)(out)

        def dimension(self):
            """Global size."""
            return int(self.vec.getSize())

        def basis(self, i):
            """Unit vector i (set on the rank that owns entry i)."""
            out = self.clone()
            lo, hi = out.vec.getOwnershipRange()
            if lo <= i < hi:
                out.vec.setValue(i, 1.0)
            out.vec.assemble()
            return out

        def reduce(self, op):
            """ROL elementwise reduction: numpy on the local part, then over the ranks (collective)."""
            return reduce_local(pyrol, self.vec, op)

        def applyUnary(self, op):
            """Apply a ROL elementwise unary functor to every local entry (per-entry fallback)."""
            a = self.vec.getArray()
            for i in range(a.size):
                a[i] = op.apply(a[i])

        def applyBinary(self, op, other):
            """Apply a ROL elementwise binary functor entry by entry (per-entry fallback)."""
            a, b = self.vec.getArray(), other.vec.getArray(readonly=True)
            for i in range(a.size):
                a[i] = op.apply(a[i], b[i])

        def randomize(self, lower=0.0, upper=1.0):
            """Uniform random entries in [lower, upper], seeded by the rank (reproducible)."""
            a = self.vec.getArray()
            a[:] = np.random.default_rng(1 + self.vec.getComm().getRank()).uniform(lower, upper, a.size)

    class ReducedVecBounds(pyrol.Bounds):
        """Box bounds with numpy versions of the operations ROL calls every iteration (section 5.1).

        ROL's Elementwise min/max functors are not bound to Python, so the stock Bounds would fall
        back to per-entry Python loops. Every operation works on this rank's entries; isFeasible
        is reduced over the ranks. Infinite bounds are kept as numpy +-inf.
        """

        def __init__(self, lower, upper):
            """lower, upper: ReducedPetscVectors (+-inf allowed)."""
            super().__init__(lower, upper)
            self.lo = np.array(lower.array, copy=True)
            self.hi = np.array(upper.array, copy=True)
            self.comm = lower.vec.getComm()

        def project(self, x):
            """Clip x into [lo, hi]."""
            np.clip(x.array, self.lo, self.hi, out=x.array)

        def projectInterior(self, x):
            """Clip x strictly inside the box, by a small relative margin on finite bounds."""
            margin_lo = 1e-8 * np.maximum(1.0, np.abs(np.where(np.isfinite(self.lo), self.lo, 0.0)))
            margin_hi = 1e-8 * np.maximum(1.0, np.abs(np.where(np.isfinite(self.hi), self.hi, 0.0)))
            np.clip(x.array, self.lo + margin_lo, self.hi - margin_hi, out=x.array)

        def pruneUpperActive(self, v, *args):
            """Zero v where x is within eps of the upper bound (and, given g, where g < -geps).

            ROL calls one of two overloads: (v, x, eps) and (v, g, x, xeps, geps).
            """
            if len(args) <= 2:
                x, eps = args[0], (args[1] if len(args) > 1 else 0.0)
                mask = x.array >= self.hi - eps
            else:
                g, x = args[0], args[1]
                xeps = args[2] if len(args) > 2 else 0.0
                geps = args[3] if len(args) > 3 else 0.0
                mask = (x.array >= self.hi - xeps) & (g.array < -geps)
            v.array[mask] = 0.0

        def pruneLowerActive(self, v, *args):
            """Zero v where x is within eps of the lower bound (and, given g, where g > geps)."""
            if len(args) <= 2:
                x, eps = args[0], (args[1] if len(args) > 1 else 0.0)
                mask = x.array <= self.lo + eps
            else:
                g, x = args[0], args[1]
                xeps = args[2] if len(args) > 2 else 0.0
                geps = args[3] if len(args) > 3 else 0.0
                mask = (x.array <= self.lo + xeps) & (g.array > geps)
            v.array[mask] = 0.0

        def isFeasible(self, v):
            """True if lo <= v <= hi on every rank (collective)."""
            local = bool(np.all(v.array >= self.lo) and np.all(v.array <= self.hi))
            if self.comm.getSize() > 1:
                return all(self.comm.tompi4py().allgather(local))
            return local

    class PyROLObjective(pyrol.Objective):
        """ROL objective over a ReducedProblem: value, gradient and (optionally) hessVec (section 5.2).

        Points cross over through the vector map; tol is ignored, since the derivatives are exact.
        hessVec is only used when Hessian-vector products are passed to ROL.
        """

        def __init__(self, problem, vmap, use_hessp):
            """Store the problem, its vector map and whether hessVec may be used."""
            super().__init__()
            self.problem = problem
            self.vmap = vmap
            self.use_hessp = use_hessp

        def value(self, x, tol):
            """Objective at x."""
            return self.problem.fun(self.vmap.from_vec(x.vec))

        def gradient(self, g, x, tol):
            """Gradient at x, into g."""
            self.vmap.to_vec(self.problem.jac(self.vmap.from_vec(x.vec)), g.vec)

        def hessVec(self, hv, v, x, tol):
            """Hessian-vector product at x in direction v, into hv."""
            if not self.use_hessp:
                raise RuntimeError('ROL asked for a Hessian-vector product, but they are switched off for this run')
            z = self.vmap.from_vec(x.vec)
            self.vmap.to_vec(self.problem.hessp(z, self.vmap.from_vec(v.vec)), hv.vec)

    class CallbackStatusTest(pyrol.unsupported.StatusTest):
        """Report every iteration (from 0) to the shared IterationReporter; never stops the run.

        Combined with ROL's own status test (solve(..., combine=True)), which does the stopping.
        """

        def __init__(self, reporter, vmap):
            """Store the reporter and the vector map."""
            super().__init__()
            self.reporter = reporter
            self.vmap = vmap

        def check(self, state):
            """Report the state's iterate; True means continue."""
            if self.reporter.callback is not None:
                self.reporter.report(int(state.iter), self.vmap.from_vec(state.iterateVec.vec), float(state.value),
                                     float(state.gnorm))
            return True

    return ReducedPetscVector, ReducedVecBounds, PyROLObjective, CallbackStatusTest


def reduce_local(pyrol, vec, op):
    """Apply a ROL elementwise reduction to vec's local entries, then over the ranks (collective)."""
    local = vec.getArray(readonly=True)
    kinds = pyrol.pyrol.ROL.Elementwise
    rtype = op.reductionType()
    if rtype == kinds.REDUCE_MIN:
        value, combine = (float(local.min()) if local.size else np.inf), min
    elif rtype == kinds.REDUCE_MAX:
        value, combine = (float(local.max()) if local.size else -np.inf), max
    elif rtype == kinds.REDUCE_SUM:
        value, combine = float(local.sum()), sum
    elif rtype == kinds.REDUCE_AND:
        value, combine = (1.0 if np.all(local) else 0.0), min
    else:
        raise NotImplementedError('ROL reduction ' + str(rtype))
    comm = vec.getComm()
    if comm.getSize() > 1:
        value = combine(comm.tompi4py().allgather(value))
    return float(value)


def run_pyrol_minimize(problem, method='lbfgs', use_jacobian=True, gtol=1e-5, ftol=1e-5, maxiter=200000,
                       callback=None, return_result=False, verbose=True, use_hessp=None, use_bounds=True,
                       xtol=None, backend_options=None):
    """Minimize a ReducedProblem with PyROL; return x_full or (x_full, OptimizeResult).

    The signature is the one shared by every backend (see run_minimize); see the module docstring
    for the methods, settings and backend_options. callback(iteration, x_full, f, gnorm) is called
    from a ROL status test, from iteration 0. On rank 0 with verbose, ROL prints its iteration
    table; other ranks solve silently.

    The OptimizeResult has x (reduced), fun, nit, success (ROL converged, or stopped on its step
    test when xtol was given; without xtol a step-test stop means a zero step, a failed line
    search), status (ROL's exit status as an integer), message (its name), gnorm, snorm (the last
    step norm), pyrol_method and pyrol_nfval/pyrol_ngrad (ROL's own counters), plus the counters
    of finish_result.
    """
    pyrol = import_pyrol()
    name = PYROL_METHODS.normalize(method)
    if name not in PYROL_METHODS.known:
        raise ValueError('unknown pyrol method ' + repr(method) + '; choose one of ' + ', '.join(PYROL_METHODS.known))
    bounds = problem.reduced_bounds() if use_bounds else None
    pass_hessp = resolve_hessp_use(name, use_hessp, use_jacobian, problem.has_hessp(), bounds is not None,
                                   table=PYROL_METHODS)
    spec = pyrol_parameters(name, gtol, maxiter, xtol, verbose and problem.rank == 0,
                            use_secant_hessian=(name == 'trust-region' and not pass_hessp),
                            backend_options=backend_options)
    Vector, Bounds, Objective, StatusTest = make_classes(pyrol)
    vmap = ReducedVecMap(problem)
    reporter = IterationReporter(problem, callback)
    x = Vector(vmap.to_vec(problem.z0))
    rol_problem = pyrol.Problem(Objective(problem, vmap, pass_hessp), x, x.clone())
    if bounds is not None:
        lower, upper = (Vector(vec) for vec in vmap.bounds_vecs(*bounds))
        # ROL takes +-inf as no bound; bounds_vecs uses PETSc.INFINITY, which is finite but huge
        lower.array[np.isneginf(bounds[0])[vmap.local_index]] = -np.inf
        upper.array[np.isposinf(bounds[1])[vmap.local_index]] = np.inf
        rol_problem.addBoundConstraint(Bounds(lower, upper))
    solver = pyrol.Solver(rol_problem, to_parameter_list(pyrol, spec))
    status = StatusTest(reporter, vmap)
    # ROL prints on every rank it is given a stream, so only rank 0 gets one (Phase 0)
    if verbose and problem.rank == 0:
        solver.solve(pyrol.getCout(), status, True)
    else:
        solver.solve(status, True)
    state = solver.getAlgorithmState()
    exits = pyrol.pyrol.ROL.EExitStatus
    flag = state.statusFlag
    z = vmap.from_vec(x.vec)
    # ROL's step test counts as convergence only when xtol was asked for: without it the step
    # tolerance is 0, so it fires only on a zero step, which means the line search failed
    converged = flag == exits.EXITSTATUS_CONVERGED or (flag == exits.EXITSTATUS_STEPTOL and xtol is not None)
    res = sp.optimize.OptimizeResult(
        x=z, fun=float(state.value), nit=int(state.iter), success=converged,
        status=int(flag.value) if hasattr(flag, 'value') else int(flag), message=exit_status_name(pyrol, flag),
        gnorm=float(state.gnorm), snorm=float(state.snorm), pyrol_method=name,
        pyrol_nfval=int(state.nfval), pyrol_ngrad=int(state.ngrad))
    finish_result(res, problem, 'pyrol', pass_hessp, verbose, use_jacobian=use_jacobian)
    if verbose:
        root_print(problem.comm, 'optimizer final gradient norm', res.gnorm)
    x_opt = problem.to_full(z)
    if return_result:
        return x_opt, res
    return x_opt
