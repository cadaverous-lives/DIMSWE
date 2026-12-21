"""SciPy optimizer backend: ``scipy.optimize.minimize`` on a ``ReducedProblem``.

This module holds only the translation to SciPy: the method table ``SCIPY_METHODS`` (which
methods consume Hessian-vector products or accept bounds) and the constants derived from it,
``scipy_options``, ``scipy_bounds`` and ``run_scipy_minimize``. The problem layer it drives
(``ReducedProblem``, the time-dependent and steady-state drivers) and the pieces shared by every
backend (``resolve_hessp_use``, ``IterationReporter``, ``finish_result``) are in
``dimswe.optimize_common``; run_scipy_minimize is reached through ``run_minimize(backend='scipy')``.
"""
import scipy as sp

from .optimize_common import (IterationReporter, MethodTable, finish_result, method_supports_bounds,  # noqa: F401
                              method_uses_hessp, resolve_hessp_use)


# scipy.optimize.minimize methods that consume Hessian-vector products (hessp)
HESSP_METHODS = ('NEWTON-CG', 'TRUST-NCG', 'TRUST-KRYLOV', 'TRUST-CONSTR')
# hessp methods that cannot run without second-order information (scipy raises otherwise);
# Newton-CG falls back to finite differences of jac, trust-constr to a quasi-Newton update
HESSP_REQUIRED_METHODS = ('TRUST-NCG', 'TRUST-KRYLOV')
# methods that honour bounds; scipy only warns for the others and then ignores the bounds
BOUNDED_METHODS = ('L-BFGS-B', 'TNC', 'SLSQP', 'TRUST-CONSTR', 'NELDER-MEAD', 'POWELL', 'COBYLA', 'COBYQA')
# methods for which scipy requires an explicit gradient (CG, BFGS, ... fall back to finite differences)
GRADIENT_METHODS = ('NEWTON-CG', 'TRUST-NCG', 'TRUST-KRYLOV', 'DOGLEG', 'TRUST-EXACT')


# every scipy.optimize.minimize method, upper case
KNOWN_METHODS = ('NELDER-MEAD', 'POWELL', 'CG', 'BFGS', 'NEWTON-CG', 'L-BFGS-B', 'TNC', 'COBYLA', 'COBYQA',
                 'SLSQP', 'TRUST-CONSTR', 'DOGLEG', 'TRUST-NCG', 'TRUST-EXACT', 'TRUST-KRYLOV')

# SciPy's capabilities for the shared validation (dimswe.optimize_common.resolve_hessp_use). The
# module constants above stay the source of truth, since tests and the workflow mirror them.
SCIPY_METHODS = MethodTable(
    backend='scipy',
    known=KNOWN_METHODS,
    hessp=HESSP_METHODS,
    hessp_required=HESSP_REQUIRED_METHODS,
    bounded=BOUNDED_METHODS,
    gradient_required=GRADIENT_METHODS,
    # legacy: scipy warns about, and ignores, bounds for first-order methods it cannot bound
    strict_bounds=False,
    # scipy keeps the whole vector on every rank
    distributed=False,
    # L-BFGS-B's gtol tests the projected gradient's max-norm
    gtol_norm='max',
    default_unbounded='L-BFGS-B',
    default_bounded='L-BFGS-B',
    case='upper',
    bounds_hint=('use a bounded method such as L-BFGS-B or, for Hessian-vector products, trust-constr, '
                 'or optimize without bounds (use_bounds=False)'),
)


def _lbfgsb_accepts_disp():
    """True if scipy's L-BFGS-B still has the 'disp' option.

    scipy deprecated L-BFGS-B's disp (and iprint) options and later removed them; passing disp to
    a version without it makes minimize emit "OptimizeWarning: Unknown solver options: disp". The
    option list is read from the minimizer's signature, so no version number has to be guessed;
    if that private function cannot be inspected, disp is assumed to be accepted (old behaviour).
    """
    import inspect
    try:
        from scipy.optimize._lbfgsb_py import _minimize_lbfgsb
    except ImportError:
        return True
    return 'disp' in inspect.signature(_minimize_lbfgsb).parameters


def scipy_options(method, maxiter, gtol, ftol, disp, xtol=None):
    """Return the scipy.optimize.minimize options understood by a method.

    Passing options a method does not understand makes scipy warn, so only the relevant tolerances
    and iteration limits are included (disp for L-BFGS-B only where scipy still has it, see
    _lbfgsb_accepts_disp). xtol is only used by Newton-CG (its only convergence
    tolerance; scipy's default applies if None) and trust-constr.
    """
    method = method.upper()
    if method == 'L-BFGS-B':
        options = {'maxiter': maxiter, 'maxfun': maxiter, 'gtol': gtol, 'ftol': ftol}
        if _lbfgsb_accepts_disp():
            options['disp'] = disp
        return options
    if method == 'TNC':
        return {'disp': disp, 'maxfun': maxiter, 'gtol': gtol, 'ftol': ftol}
    if method in ('CG', 'BFGS', 'TRUST-NCG', 'TRUST-KRYLOV'):
        return {'disp': disp, 'maxiter': maxiter, 'gtol': gtol}
    if method == 'NEWTON-CG':
        options = {'disp': disp, 'maxiter': maxiter}
        if xtol is not None:
            options['xtol'] = xtol
        return options
    if method == 'TRUST-CONSTR':
        options = {'disp': disp, 'maxiter': maxiter, 'gtol': gtol}
        if xtol is not None:
            options['xtol'] = xtol
        return options
    if method == 'SLSQP':
        return {'disp': disp, 'maxiter': maxiter, 'ftol': ftol}
    return {'disp': disp, 'maxiter': maxiter}


def scipy_bounds(problem):
    """Return the problem's bounds as scipy Bounds in reduced variables, or None if unbounded.

    Wraps ReducedProblem.reduced_bounds; keep_feasible=True keeps the iterates of methods that
    honour it (trust-constr) inside the bounds.
    """
    bounds = problem.reduced_bounds()
    if bounds is None:
        return None
    lb, ub = bounds
    return sp.optimize.Bounds(lb=lb, ub=ub, keep_feasible=True)


def run_scipy_minimize(problem, method='L-BFGS-B', use_jacobian=True, gtol=1e-5, ftol=1e-5, maxiter=200000,
                       callback=None, return_result=False, verbose=True, use_hessp=None, use_bounds=True,
                       xtol=None, backend_options=None):
    """Minimize a ReducedProblem with scipy.optimize.minimize; return the optimal full parameter vector.

    Shared by the time-dependent (_ODEConstrainedOptimization.optimize) and steady-state
    (SteadyStateConstrainedOptimization) drivers.

    callback, if given, is called as callback(iteration, x_full, fun_value, grad_norm) for the
    initial point (iteration 0) and after every optimizer iteration; fun_value/grad_norm are None
    when not available without extra model evaluations, and grad_norm is the 2-norm of the gradient
    in the reduced, scaled optimizer variables. If return_result is True, returns
    (x_full, scipy OptimizeResult). use_hessp/use_bounds/xtol: see _ODEConstrainedOptimization.optimize
    (Hessian-vector products are passed only if the problem provides them, see resolve_hessp_use).
    The OptimizeResult additionally carries problem_nfev, problem_njev, problem_nhvp, hessp_used
    and backend ('scipy'), see finish_result. backend_options must be empty: SciPy takes its
    settings from the arguments above.
    """
    if backend_options:
        raise ValueError('the scipy backend takes no backend_options, got ' + str(sorted(backend_options)))
    bounds = scipy_bounds(problem) if use_bounds else None
    pass_hessp = resolve_hessp_use(method, use_hessp, use_jacobian, problem.has_hessp(), bounds is not None,
                                   table=SCIPY_METHODS)

    reporter = IterationReporter(problem, callback)
    iteration = [0]

    # trust-constr calls legacy callbacks as callback(xk, state), the other methods as callback(xk)
    def scipy_callback(zk, *args):
        iteration[0] += 1
        reporter.report(iteration[0], zk)

    # evaluate the starting point up front (memoized, so this costs nothing extra)
    if callback is not None:
        problem.fun(problem.z0)
        if use_jacobian:
            problem.jac(problem.z0)
        reporter.report(0, problem.z0)

    options = scipy_options(method, maxiter, gtol, ftol, verbose, xtol=xtol)
    kwargs = {}
    if use_jacobian:
        kwargs['jac'] = problem.jac
    if pass_hessp:
        kwargs['hessp'] = problem.hessp
    res = sp.optimize.minimize(problem.fun, problem.z0,
        method=method, bounds=bounds,
        options=options, callback=scipy_callback, **kwargs)

    # scipy's counters differ between methods (and some lack njev/nhev), so also record the
    # problem's counts of actual model evaluations; hessp_used says whether hessp was actually
    # passed to scipy (use_hessp=None resolves per method)
    finish_result(res, problem, 'scipy', pass_hessp, verbose, use_jacobian=use_jacobian)
    x_opt = problem.to_full(res.x)
    if return_result:
        return x_opt, res
    return x_opt
