"""Phase 0 spike: PETSc TAO through petsc4py (TODO-optimization-backends.md, section 9, TAO items 1-6).

Checks, on the numpy ``QuadraticProblem`` stand-in for ``ReducedProblem``:

1. The petsc4py version, and that every TAO type in the plan's table (section 4.4) exists.
2. A Python shell Mat as the Hessian (``ReducedHessian``, section 4.1) works with the Newton types
   ``nls, ntr, ntl, bnls, bntr, bntl`` and ``tron``, with no matrix-based preconditioner.
3. Whether the monitor is called at iteration 0.
4. Which option sets TAO's step tolerance, and that it stops the solve.
5. How infinite bounds are passed (``numpy.inf`` vs ``PETSc.INFINITY``).
6. The ConvergedReason names.

Also: the first-order and quasi-Newton types on bounded and unbounded problems; options inserted
under a unique prefix override DIMSWE's defaults and are removed after the solve (section 4.2);
and, under ``mpiexec``, the section 3.6 layout (replicated entries on rank 0, distributed entries
everywhere) gives the serial answer with identical results on every rank.

Run: ``python spike_tao.py``; in an MPI-enabled PETSc also ``mpiexec -n 2 python spike_tao.py``.
"""

import numpy as np

from spike_common import FAIL, INFO, PASS, SKIP, QuadraticProblem, SpikeReport, capture_fd_stdout, mpi_size

report = SpikeReport("spike_tao")

from petsc4py import PETSc  # noqa: E402

PLAN_TYPES = ["lmvm", "blmvm", "bqnls", "bqnkls", "bqnktr", "cg", "bncg", "nls", "ntr", "ntl",
              "bnls", "bntr", "bntl", "tron"]
BOUNDED_TYPES = {"blmvm", "bqnls", "bqnkls", "bqnktr", "bncg", "bnls", "bntr", "bntl", "tron"}
HESSIAN_TYPES = {"nls", "ntr", "ntl", "bnls", "bntr", "bntl", "tron"}


class ReducedHessian:
    """Python context for a shell Mat: y = H p through problem.hessp (plan section 4.1)."""

    def __init__(self, problem):
        """Remember the problem; the current point is set by the Hessian callback."""
        self.problem = problem
        self.z = None

    def mult(self, mat, p, y):
        """y = H(z) p."""
        y.getArray()[:] = self.problem.hessp(self.z, p.getArray(readonly=True))


GATOL_REL = 1e-8


def build_tao(problem, tao_type, bounds_inf=np.inf, options=None, monitor=None, gatol=None):
    """Create a serial TAO for problem with DIMSWE's defaults; return (tao, x, objects to keep alive).

    gatol: absolute gradient tolerance; by default GATOL_REL times the initial gradient 2-norm,
    as the workflow's ``tolerance: relative`` will do for TAO (plan section 8).
    options: dict inserted under a unique prefix and read by setFromOptions (section 4.2).
    """
    if gatol is None:
        gatol = GATOL_REL * float(np.linalg.norm(problem.jac(problem.z0)))
    n = problem.n
    x = PETSc.Vec().createSeq(n)
    x.getArray()[:] = problem.z0
    g = x.duplicate()

    def objgrad(tao, xv, gv):
        z = xv.getArray(readonly=True).copy()
        gv.getArray()[:] = problem.jac(z)
        return problem.fun(z)

    tao = PETSc.TAO().create(PETSc.COMM_SELF)
    tao.setType(tao_type)
    tao.setObjectiveGradient(objgrad, g)
    keep = [g]
    if tao_type in HESSIAN_TYPES:
        ctx = ReducedHessian(problem)
        H = PETSc.Mat().createPython([n, n], ctx, comm=PETSc.COMM_SELF)
        H.setUp()

        def hessian(tao, xv, Hm, Pm):
            ctx.z = xv.getArray(readonly=True).copy()

        tao.setHessian(hessian, H, H)
        keep += [ctx, H]
    if problem.bounded:
        xl, xu = x.duplicate(), x.duplicate()
        xl.getArray()[:] = np.where(np.isinf(problem.lb), -bounds_inf, problem.lb)
        xu.getArray()[:] = np.where(np.isinf(problem.ub), bounds_inf, problem.ub)
        tao.setVariableBounds((xl, xu))
        keep += [xl, xu]
    tao.setSolution(x)
    tao.setTolerances(gatol=gatol, grtol=0.0, gttol=0.0)
    tao.setMaximumIterations(500)
    if monitor is not None:
        tao.setMonitor(monitor)
    if options:
        prefix = "dimswe_tao_spike_"
        tao.setOptionsPrefix(prefix)
        opts = PETSc.Options()
        for key, value in options.items():
            opts[prefix + key] = value
        tao.setFromOptions()
        for key in options:
            opts.delValue(prefix + key)
    return tao, x, keep


def reason_name(reason):
    """Map a TAO converged-reason integer to its petsc4py name."""
    for name in dir(PETSc.TAO.ConvergedReason):
        if not name.startswith("_") and getattr(PETSc.TAO.ConvergedReason, name) == reason:
            return name
    return str(reason)


def check_version_and_types():
    """Item 1: petsc4py version, and which plan types setType accepts."""
    missing = []
    for t in PLAN_TYPES:
        tao = PETSc.TAO().create(PETSc.COMM_SELF)
        try:
            tao.setType(t)
        except PETSc.Error:
            missing.append(t)
        tao.destroy()
    import petsc4py
    detail = "petsc4py " + petsc4py.__version__ + ", PETSc " + ".".join(map(str, PETSc.Sys.getVersion())) \
        + "; missing types: " + (str(missing) if missing else "none")
    return (PASS if not missing else FAIL), detail


def check_type(tao_type, bounded):
    """Items 2 and 5: one TAO type on the quadratic (shell Hessian where needed)."""
    problem = QuadraticProblem(n=20, condition=100.0, bounded=bounded)
    with capture_fd_stdout():
        tao, x, keep = build_tao(problem, tao_type)
        tao.solve()
    err = problem.error(x.getArray(readonly=True))
    reason = tao.getConvergedReason()
    its = tao.getIterationNumber()
    detail = "reason=" + reason_name(reason) + " iterations=" + str(its) + " error=" + format(err, ".1e") \
        + " " + problem.counters()
    tao.destroy()
    return (PASS if (reason > 0 and err < 1e-6) else FAIL), detail


def check_tight_gatol():
    """A gatol far below what the line search can resolve: right answer, but a 'diverged' reason.

    Shows how the result's ``success`` (reason > 0) behaves when gtol is too tight, which matters
    for how the backend reports a run that stopped at the optimum (section 4.3).
    """
    rows = []
    for tao_type in ("lmvm", "blmvm"):
        problem = QuadraticProblem(n=20, condition=100.0)
        with capture_fd_stdout():
            tao, x, keep = build_tao(problem, tao_type, gatol=1e-12)
            tao.solve()
        rows.append(tao_type + ": reason=" + reason_name(tao.getConvergedReason()) + " error="
                    + format(problem.error(x.getArray(readonly=True)), ".1e") + " final gnorm="
                    + format(tao.getSolutionStatus()[2], ".1e"))
        tao.destroy()
    return INFO, "gatol=1e-12 (initial gnorm ~1e2): " + "; ".join(rows)


def check_monitor_iteration_zero():
    """Item 3: the monitor is called at its = 0, then every iteration."""
    problem = QuadraticProblem(n=20, condition=100.0)
    seen = []

    def monitor(tao):
        its, f, gnorm, cnorm, xdiff, reason = tao.getSolutionStatus()
        seen.append(int(its))

    with capture_fd_stdout():
        tao, x, keep = build_tao(problem, "lmvm", monitor=monitor)
        tao.solve()
    final = tao.getIterationNumber()
    tao.destroy()
    ok = bool(seen) and seen[0] == 0 and seen == sorted(seen)
    return (PASS if ok else FAIL), "monitor saw iterations " + str(seen[:4]) + "..." + str(seen[-2:]) + \
        " (" + str(len(seen)) + " calls), final " + str(final)


def check_step_tolerance():
    """Item 4: find the option that sets TAO's step tolerance, by giving each candidate a huge value."""
    rows = []
    found = None
    for key in ("tao_steptol", "tao_step_tolerance", "tao_ls_stepmin"):
        problem = QuadraticProblem(n=20, condition=100.0)
        with capture_fd_stdout():
            tao, x, keep = build_tao(problem, "lmvm", options={key: "1e6"})
            tao.solve()
        name = reason_name(tao.getConvergedReason())
        rows.append(key + " -> " + name + " after " + str(tao.getIterationNumber()) + " iterations")
        if "STEP" in name.upper() and found is None:
            found = key
        tao.destroy()
    return (PASS if found else INFO), "; ".join(rows) + ("; step-tolerance key: " + found if found else
                                                        "; no candidate stopped with a step-tolerance reason")


def check_infinite_bounds():
    """Item 5: numpy.inf and PETSc.INFINITY as 'no bound' give the same, correct answer with blmvm."""
    rows = []
    ok = True
    for label, value in (("numpy.inf", np.inf), ("PETSc.INFINITY", PETSc.INFINITY)):
        problem = QuadraticProblem(n=20, condition=100.0, bounded=True)
        with capture_fd_stdout():
            tao, x, keep = build_tao(problem, "blmvm", bounds_inf=value)
            tao.solve()
        err = problem.error(x.getArray(readonly=True))
        ok = ok and err < 1e-6 and tao.getConvergedReason() > 0
        rows.append(label + ": error=" + format(err, ".1e") + " reason=" + reason_name(tao.getConvergedReason()))
        tao.destroy()
    return (PASS if ok else FAIL), "; ".join(rows) + "; PETSc.INFINITY=" + format(PETSc.INFINITY, ".3e")


def check_reason_names():
    """Item 6: the ConvergedReason names petsc4py exposes.

    Only integer-valued attributes are reason codes; some petsc4py builds (Firedrake's) also
    expose methods on the class, which are skipped.
    """
    names = {}
    for n in dir(PETSc.TAO.ConvergedReason):
        value = getattr(PETSc.TAO.ConvergedReason, n)
        if not n.startswith("_") and isinstance(value, int):
            names[n] = int(value)
    return INFO, ", ".join(k + "=" + str(v) for k, v in sorted(names.items(), key=lambda kv: kv[1]))


def check_options_prefix():
    """Section 4.2: prefixed user options override DIMSWE's defaults and are gone after the solve."""
    problem = QuadraticProblem(n=20, condition=100.0)
    with capture_fd_stdout():
        tao, x, keep = build_tao(problem, "lmvm", options={"tao_max_it": "3"})
        tao.solve()
    its = tao.getIterationNumber()
    left = PETSc.Options().hasName("dimswe_tao_spike_tao_max_it")
    tao.destroy()
    ok = its == 3 and not left
    return (PASS if ok else FAIL), "tao_max_it=3 under the prefix -> " + str(its) + " iterations; option left in the database: " + str(left)


def check_parallel_layout():
    """Section 3.6 under MPI: replicated entries on rank 0 plus distributed entries, blmvm and bntr.

    Every rank must end with the same objective and iteration count, and the solution must equal
    the exact (clipped) minimizer. Needs mpi4py (also in serial, for the reductions).
    """
    try:
        import mpi4py  # noqa: F401
    except ImportError:
        return SKIP, "mpi4py not available (run in an MPI-enabled environment)"
    comm = PETSc.COMM_WORLD
    mpi = comm.tompi4py()
    n_rep, n_dist = 3, 7
    nloc = n_dist + (n_rep if comm.rank == 0 else 0)
    rng = np.random.default_rng(100 + comm.rank)
    d = np.geomspace(1.0, 100.0, nloc)
    b = rng.standard_normal(nloc) * d
    lb = -0.5 * np.ones(nloc)
    rows = []
    ok = True
    for tao_type in ("blmvm", "bntr"):
        x = PETSc.Vec().createMPI((nloc, PETSc.DECIDE), comm=comm)
        x.zeroEntries()
        g = x.duplicate()

        def objgrad(tao, xv, gv, d=d, b=b):
            a = xv.getArray(readonly=True)
            gv.getArray()[:] = d * a - b
            return float(mpi.allreduce(float(0.5 * np.dot(d * a, a) - np.dot(b, a))))

        tao = PETSc.TAO().create(comm)
        tao.setType(tao_type)
        tao.setObjectiveGradient(objgrad, g)
        if tao_type == "bntr":
            class Ctx:
                def mult(self, mat, p, y):
                    y.getArray()[:] = d * p.getArray(readonly=True)
            H = PETSc.Mat().createPython(((nloc, PETSc.DECIDE), (nloc, PETSc.DECIDE)), Ctx(), comm=comm)
            H.setUp()
            tao.setHessian(lambda *args: None, H, H)
        xl, xu = x.duplicate(), x.duplicate()
        xl.getArray()[:] = lb
        xu.set(PETSc.INFINITY)
        tao.setVariableBounds((xl, xu))
        tao.setSolution(x)
        tao.setTolerances(gatol=1e-8, grtol=0.0, gttol=0.0)
        tao.setMaximumIterations(500)
        with capture_fd_stdout():
            tao.solve()
        exact = np.clip(b / d, lb, np.inf)
        err = mpi.allreduce(float(np.max(np.abs(x.getArray(readonly=True) - exact))), op=__import__("mpi4py").MPI.MAX)
        its = mpi.allgather(int(tao.getIterationNumber()))
        fval = mpi.allgather(round(float(tao.getObjectiveValue()), 12))
        ok = ok and err < 1e-6 and len(set(its)) == 1 and len(set(fval)) == 1 and tao.getConvergedReason() > 0
        rows.append(tao_type + ": error=" + format(err, ".1e") + " iterations per rank " + str(its)
                    + " reason=" + reason_name(tao.getConvergedReason()))
        tao.destroy()
    return (PASS if ok else FAIL), "ranks=" + str(comm.size) + " local sizes " + str(mpi.allgather(nloc)) + "; " + "; ".join(rows)


if __name__ == "__main__":
    if mpi_size() == 1:
        report.run("TAO 1", "petsc4py version and plan types", check_version_and_types)
        for t in PLAN_TYPES:
            if t not in BOUNDED_TYPES or t in ("blmvm", "bntr"):
                report.run("TAO 2/4.4", t + " without bounds", lambda t=t: check_type(t, False))
            if t in BOUNDED_TYPES:
                report.run("TAO 2/4.4", t + " with bounds", lambda t=t: check_type(t, True))
        report.run("TAO 4.3", "gtol far too tight: reason vs answer", check_tight_gatol)
        report.run("TAO 3", "monitor called at iteration 0", check_monitor_iteration_zero)
        report.run("TAO 4", "step-tolerance option key", check_step_tolerance)
        report.run("TAO 5", "infinite bounds", check_infinite_bounds)
        report.run("TAO 6", "ConvergedReason names", check_reason_names)
        report.run("TAO 4.2", "prefixed options override defaults and are removed", check_options_prefix)
    report.run("TAO 3.6", "replicated-on-rank-0 layout, blmvm and bntr", check_parallel_layout)
    report.summary()
