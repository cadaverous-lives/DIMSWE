"""Phase 0 spike: PyROL / rol-python (TODO-optimization-backends.md, section 9, PyROL items 1-6).

Checks, on the numpy ``QuadraticProblem`` stand-in for ``ReducedProblem``:

1. ``checkVector`` on a vectorized ROL vector: ``ArrayVector`` (numpy, serial) and, when petsc4py
   imports, ``PetscVector`` (the plan's ``ReducedPetscVector`` design, section 5.1), which also
   runs under ``mpiexec`` with the replicated-on-rank-0 layout of section 3.6.
2. ``Bounds`` subclasses with numpy overrides of ``project``, ``projectInterior``,
   ``prune{Upper,Lower}Active`` and ``isFeasible`` are actually called by Lin-More and L-Secant-B.
3. The ``ParameterList`` key paths of section 5.3 take effect (and ``unused`` lists none of them).
4. ``Solver.solve`` without a stream prints nothing (the plan runs it on ranks other than 0).
5. The ``AlgorithmState`` attributes the result builder needs.
6. Which per-entry Python calls (``applyUnary``/``applyBinary``/``reduce``) remain in each algorithm.

It also runs the plan's method table (section 5.3) with and without bounds, records which ROL
algorithm each setting selects, and checks ±inf in ``Bounds`` and a user ``StatusTest`` callback.

Run: ``python spike_pyrol.py``; with petsc4py and MPI also ``mpiexec -n 2 python spike_pyrol.py``.
"""

import numpy as np

from spike_common import (FAIL, INFO, PASS, SKIP, QuadraticProblem, SpikeReport, capture_fd_stdout,
                          mpi_rank, mpi_size)

report = SpikeReport("spike_pyrol")

import pyrol  # noqa: E402 - after the report, so an import failure is still reported by Python
from pyrol import unsupported as rol_unsupported  # noqa: E402

REDUCE = rol_unsupported.Elementwise if hasattr(rol_unsupported, "Elementwise") else None


def to_parameter_list(spec, name="ROL"):
    """Convert a nested dict into a Teuchos ParameterList (sublists for nested dicts).

    ``ParameterList.__setitem__`` rejects dicts, so each level is built and attached with ``set``.
    """
    plist = pyrol.ParameterList(name)
    for key, value in spec.items():
        plist.set(key, to_parameter_list(value, key) if isinstance(value, dict) else value)
    return plist


def merged(*specs):
    """Deep-merge nested dicts left to right (later values win) into a new dict."""
    out = {}
    for spec in specs:
        for key, value in spec.items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = merged(out[key], value)
            else:
                out[key] = value
    return out


class CallCounter:
    """Class-level counters of the per-entry fallbacks ROL may call on a vector."""

    counts = {"applyUnary": 0, "applyBinary": 0, "reduce": 0}

    @classmethod
    def reset(cls):
        """Zero all counters."""
        for key in cls.counts:
            cls.counts[key] = 0

    @classmethod
    def snapshot(cls):
        """Return a copy of the counters."""
        return dict(cls.counts)


def _reduce_array(local, op, comm=None):
    """Apply a ROL Elementwise reduction to a local numpy array, then across ranks if comm is given."""
    rtype = op.reductionType()
    Elt = pyrol.pyrol.ROL.Elementwise
    if rtype == Elt.REDUCE_MIN:
        value, mpi_op = (local.min() if local.size else np.inf), "MIN"
    elif rtype == Elt.REDUCE_MAX:
        value, mpi_op = (local.max() if local.size else -np.inf), "MAX"
    elif rtype == Elt.REDUCE_SUM:
        value, mpi_op = local.sum(), "SUM"
    elif rtype == Elt.REDUCE_AND:
        value, mpi_op = float(np.logical_and.reduce(local)) if local.size else 1.0, "MIN"
    else:
        raise NotImplementedError(str(rtype))
    if comm is not None and comm.size > 1:
        from mpi4py import MPI
        value = comm.allreduce(float(value), op={"MIN": MPI.MIN, "MAX": MPI.MAX, "SUM": MPI.SUM}[mpi_op])
    return float(value)


class ArrayVector(pyrol.Vector):
    """A serial ROL vector on a numpy array with vectorized linear algebra (no per-entry loops).

    ``applyUnary``/``applyBinary`` still loop in Python, because ROL passes an opaque functor; they
    are counted, so the spike shows which algorithms still use them.
    """

    def __init__(self, array):
        """Wrap a 1-D float64 numpy array (not copied)."""
        self.array = np.asarray(array, dtype=np.float64)
        super().__init__()

    def plus(self, other):
        """self += other."""
        self.array += other.array

    def scale(self, alpha):
        """self *= alpha."""
        self.array *= alpha

    def axpy(self, alpha, other):
        """self += alpha * other."""
        self.array += alpha * other.array

    def dot(self, other):
        """Euclidean inner product."""
        return float(np.dot(self.array, other.array))

    def norm(self):
        """Euclidean norm."""
        return float(np.linalg.norm(self.array))

    def zero(self):
        """Set all entries to 0."""
        self.array[:] = 0.0

    def setScalar(self, value):
        """Set all entries to value."""
        self.array[:] = value

    def set(self, other):
        """Copy other's entries into self."""
        self.array[:] = other.array

    def clone(self):
        """A new zero vector of the same size."""
        return type(self)(np.zeros_like(self.array))

    def dimension(self):
        """Global size."""
        return int(self.array.size)

    def basis(self, i):
        """The i-th unit vector."""
        out = self.clone()
        out.array[i] = 1.0
        return out

    def reduce(self, op):
        """Vectorized reduction (counted)."""
        CallCounter.counts["reduce"] += 1
        return _reduce_array(self.array, op)

    def applyUnary(self, op):
        """Per-entry fallback (counted): ROL's functor is opaque to Python."""
        CallCounter.counts["applyUnary"] += 1
        for i in range(self.array.size):
            self.array[i] = op.apply(self.array[i])

    def applyBinary(self, op, other):
        """Per-entry fallback (counted)."""
        CallCounter.counts["applyBinary"] += 1
        for i in range(self.array.size):
            self.array[i] = op.apply(self.array[i], other.array[i])

    def randomize(self, lower=0.0, upper=1.0):
        """Fill with seeded uniform values."""
        self.array[:] = np.random.default_rng(1).uniform(lower, upper, self.array.size)


class ArrayBounds(pyrol.Bounds):
    """Bounds with numpy overrides of the methods ROL calls on every iteration (plan section 5.1).

    Each override is counted, so the spike can tell whether ROL dispatches to the Python methods.
    Infinite bounds are stored as numpy ±inf.
    """

    def __init__(self, lower, upper):
        """lower, upper: ArrayVector-like objects with ``.array`` (±inf allowed)."""
        super().__init__(lower, upper)
        self.lo = lower.array.copy()
        self.hi = upper.array.copy()
        self.calls = {"project": 0, "projectInterior": 0, "pruneUpperActive": 0,
                      "pruneLowerActive": 0, "isFeasible": 0}

    def project(self, x):
        """Clip x into [lo, hi]."""
        self.calls["project"] += 1
        np.clip(x.array, self.lo, self.hi, out=x.array)

    def projectInterior(self, x):
        """Clip x strictly inside the box, by a small relative margin on finite bounds."""
        self.calls["projectInterior"] += 1
        eps = 1e-8 * np.maximum(1.0, np.abs(np.where(np.isfinite(self.lo), self.lo, 0.0)))
        np.clip(x.array, self.lo + eps, self.hi - eps, out=x.array)

    def pruneUpperActive(self, v, *args):
        """Zero v where x is within eps of the upper bound (and, with g, where g < 0).

        Overloads: (v, x, eps) and (v, g, x, xeps, geps); ROL calls one of them.
        """
        self.calls["pruneUpperActive"] += 1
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
        """Zero v where x is within eps of the lower bound (and, with g, where g > 0)."""
        self.calls["pruneLowerActive"] += 1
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
        """True if lo <= v <= hi."""
        self.calls["isFeasible"] += 1
        return bool(np.all(v.array >= self.lo) and np.all(v.array <= self.hi))


class QuadObjective(pyrol.Objective):
    """ROL objective over a QuadraticProblem (value, gradient, hessVec)."""

    def __init__(self, problem):
        """Wrap a QuadraticProblem."""
        self.problem = problem
        super().__init__()

    def value(self, x, tol):
        """Objective value."""
        return self.problem.fun(x.array)

    def gradient(self, g, x, tol):
        """Gradient into g."""
        g.array[:] = self.problem.jac(x.array)

    def hessVec(self, hv, v, x, tol):
        """Hessian-vector product into hv."""
        hv.array[:] = self.problem.hessp(x.array, v.array)


class RecordingStatusTest(rol_unsupported.StatusTest):
    """A user StatusTest that records the iteration numbers it is called with and never stops."""

    def __init__(self):
        """Start with an empty record."""
        super().__init__()
        self.iterations = []

    def check(self, state):
        """Record state.iter and continue (True means 'keep going')."""
        self.iterations.append(int(state.iter))
        return True


# The plan's method table (section 5.3): DIMSWE name -> ROL settings, unbounded and bounded.
BASE = {"General": {"Output Level": 1},
        "Status Test": {"Gradient Tolerance": 1e-10, "Step Tolerance": 1e-14, "Iteration Limit": 300}}
METHODS = {
    "lbfgs": {"Step": {"Type": "Line Search",
                       "Line Search": {"Descent Method": {"Type": "Quasi-Newton Method"}}},
              "General": {"Secant": {"Type": "Limited-Memory BFGS", "Maximum Storage": 10}}},
    "newton-krylov": {"Step": {"Type": "Line Search",
                               "Line Search": {"Descent Method": {"Type": "Newton-Krylov"}}}},
    "trust-region": {"Step": {"Type": "Trust Region",
                              "Trust Region": {"Subproblem Solver": "Truncated CG",
                                               "Subproblem Model": "Lin-More"}}},
    "cg": {"Step": {"Type": "Line Search", "Line Search": {"Descent Method": {"Type": "Nonlinear CG"}}}},
}


def solve(problem, spec, bounded_cls=ArrayBounds, vector_cls=ArrayVector, status=None, quiet=False):
    """Solve problem with ROL settings spec; return (x, solver, header lines, bounds, plist, flag).

    The first non-empty output lines name the algorithm ROL picked.
    """
    x = vector_cls(problem.z0.copy())
    rol_problem = pyrol.Problem(QuadObjective(problem), x, x.clone())
    bounds = None
    if problem.bounded:
        bounds = bounded_cls(vector_cls(problem.lb.copy()), vector_cls(problem.ub.copy()))
        rol_problem.addBoundConstraint(bounds)
    plist = to_parameter_list(merged(BASE, spec))
    solver = pyrol.Solver(rol_problem, plist)
    with capture_fd_stdout() as out:
        if quiet:
            flag = solver.solve(status, True) if status is not None else solver.solve()
        else:
            flag = (solver.solve(pyrol.getCout(), status, True) if status is not None
                    else solver.solve(pyrol.getCout()))
    lines = [ln for ln in out[0].splitlines() if ln.strip()]
    return x, solver, lines, bounds, plist, flag


def check_vector_axioms():
    """Item 1: ROL's checkVector consistency errors on ArrayVector are at round-off."""
    rng = np.random.default_rng(0)
    vecs = [ArrayVector(rng.standard_normal(30)) for _ in range(3)]
    with capture_fd_stdout():
        errs = list(vecs[0].checkVector(vecs[1], vecs[2], False))
    worst = max(abs(e) for e in errs)
    return (PASS if worst < 1e-10 else FAIL), "max consistency error " + format(worst, ".1e") + " over " + str(len(errs)) + " checks"


def check_method(name, bounded):
    """Section 5.3 table: which algorithm each DIMSWE name selects, and whether it converges."""
    problem = QuadraticProblem(n=20, condition=100.0, bounded=bounded)
    CallCounter.reset()
    x, solver, lines, bounds, _, flag = solve(problem, METHODS[name])
    state = solver.getAlgorithmState()
    err = problem.error(x.array)
    calls = CallCounter.snapshot()
    detail = (lines[0] if lines else "?") + " | iter=" + str(state.iter) + " error=" + format(err, ".1e") + " " \
        + problem.counters() + " | per-entry calls " + str(calls)
    if bounds is not None:
        detail += " | bounds overrides " + str(bounds.calls)
    status = PASS if (err < 1e-6 and state.iter < 300) else FAIL
    return status, detail


def check_bounds_overrides():
    """Item 2: Lin-More and L-Secant-B call the Python Bounds overrides (not only the C++ base)."""
    out = []
    ok = True
    for name in ("trust-region", "lbfgs"):
        problem = QuadraticProblem(n=20, condition=100.0, bounded=True)
        x, _, lines, bounds, _, _ = solve(problem, METHODS[name])
        called = {k: v for k, v in bounds.calls.items() if v}
        ok = ok and bounds.calls["project"] > 0 and problem.error(x.array) < 1e-6
        out.append((lines[0] if lines else name) + ": " + str(called))
    return (PASS if ok else FAIL), " ; ".join(out)


def check_infinite_bounds():
    """±inf in Bounds: a problem with np.inf upper bounds solves and respects the finite ones."""
    problem = QuadraticProblem(n=20, condition=100.0, bounded=True)
    assert np.isinf(problem.ub).any()
    x, _, _, _, _, _ = solve(problem, METHODS["trust-region"])
    feasible = np.all(x.array >= problem.lb - 1e-12) and np.all(x.array <= problem.ub + 1e-12)
    return (PASS if feasible and problem.error(x.array) < 1e-6 else FAIL), \
        "inf upper bounds on " + str(int(np.isinf(problem.ub).sum())) + " entries, error=" + format(problem.error(x.array), ".1e")


def check_parameter_keys():
    """Item 3: the section 5.3 key paths take effect, and ParameterList.unused does not list them."""
    problem = QuadraticProblem(n=20, condition=100.0)
    spec = merged(METHODS["lbfgs"], {"Status Test": {"Iteration Limit": 3}})
    _, solver, _, _, plist, _ = solve(problem, spec)
    its = solver.getAlgorithmState().iter
    with capture_fd_stdout() as out:
        plist.unused(pyrol.getCout())
    unused = out[0].strip()
    # Step Tolerance: a huge value must stop at the first step
    problem2 = QuadraticProblem(n=20, condition=100.0)
    _, solver2, _, _, _, _ = solve(problem2, merged(METHODS["lbfgs"], {"Status Test": {"Step Tolerance": 1e3}}))
    st2 = solver2.getAlgorithmState()
    ok = its == 3 and st2.iter <= 2
    detail = ("Iteration Limit=3 -> iter=" + str(its) + "; Step Tolerance=1e3 -> iter=" + str(st2.iter)
              + " flag=" + str(st2.statusFlag) + "; unused: " + (unused.replace("\n", " / ")[:300] or "(none)"))
    return (PASS if ok else FAIL), detail


def check_silent_solve():
    """Item 4: solve() without a stream (and solve(status, True)) prints nothing."""
    problem = QuadraticProblem(n=20, condition=100.0)
    _, _, lines, _, _, _ = solve(problem, METHODS["lbfgs"], quiet=True)
    problem2 = QuadraticProblem(n=20, condition=100.0)
    _, _, lines2, _, _, _ = solve(problem2, METHODS["lbfgs"], status=RecordingStatusTest(), quiet=True)
    ok = not lines and not lines2
    return (PASS if ok else FAIL), "printed lines: " + str(len(lines)) + " (no status), " + str(len(lines2)) + " (with status)"


def check_status_test_callback():
    """Section 5.4: a user StatusTest is called every iteration, starting at iteration 0."""
    problem = QuadraticProblem(n=20, condition=100.0)
    status = RecordingStatusTest()
    _, solver, _, _, _, _ = solve(problem, METHODS["lbfgs"], status=status)
    its = status.iterations
    final = solver.getAlgorithmState().iter
    ok = bool(its) and its[0] == 0 and its == sorted(its)
    return (PASS if ok else FAIL), "called with iterations " + str(its[:4]) + "..." + str(its[-2:]) + " (" + \
        str(len(its)) + " calls), final iter=" + str(final)


def check_algorithm_state():
    """Item 5: the AlgorithmState attributes the result builder reads."""
    problem = QuadraticProblem(n=20, condition=100.0)
    _, solver, _, _, _, flag = solve(problem, METHODS["lbfgs"])
    st = solver.getAlgorithmState()
    fields = {}
    for name in ("iter", "value", "gnorm", "snorm", "nfval", "ngrad", "statusFlag", "flag", "cnorm"):
        try:
            fields[name] = getattr(st, name)
        except Exception as exc:  # noqa: BLE001
            fields[name] = "ERROR " + type(exc).__name__
    try:
        iterate = np.asarray(st.iterateVec.array) if hasattr(st.iterateVec, "array") else None
        fields["iterateVec"] = "available" if iterate is not None else str(type(st.iterateVec))
    except Exception as exc:  # noqa: BLE001
        fields["iterateVec"] = "ERROR " + type(exc).__name__
    detail = "solve returned " + str(flag) + "; " + ", ".join(k + "=" + str(v) for k, v in fields.items())
    ok = all(not str(fields[k]).startswith("ERROR") for k in ("iter", "value", "gnorm", "snorm", "nfval", "ngrad", "statusFlag"))
    return (PASS if ok else FAIL), detail


def check_elementwise_hotspots():
    """Item 6: per-entry Python calls per algorithm, unbounded and bounded (with overridden Bounds)."""
    rows = []
    for name in METHODS:
        for bounded in (False, True):
            if name == "cg" and bounded:
                continue
            problem = QuadraticProblem(n=20, condition=100.0, bounded=bounded)
            CallCounter.reset()
            solve(problem, METHODS[name])
            calls = CallCounter.snapshot()
            rows.append(name + ("/B" if bounded else "/U") + " " + str(calls))
    any_entrywise = any(("'applyUnary': 0" not in r) or ("'applyBinary': 0" not in r) for r in rows)
    return (INFO if any_entrywise else PASS), " ; ".join(rows)


# ---------------------------------------------------------------------------------------------
# PETSc-backed vector: the plan's ReducedPetscVector on the section 3.6 layout (optional).
# ---------------------------------------------------------------------------------------------

class SerialComm:
    """Stand-in for an mpi4py communicator when running on one rank without mpi4py."""

    rank = 0
    size = 1

    def allreduce(self, value, op=None):
        """One rank: the reduction is the value itself."""
        return value

    def allgather(self, value):
        """One rank: a one-element list."""
        return [value]


def mpi_comm(PETSc):
    """mpi4py COMM_WORLD when running on several ranks, else a SerialComm (no mpi4py needed)."""
    if PETSc.COMM_WORLD.size > 1:
        return PETSc.COMM_WORLD.tompi4py()
    return SerialComm()


def allreduce_max(comm, value):
    """Global max over comm (works with SerialComm)."""
    if isinstance(comm, SerialComm):
        return value
    from mpi4py import MPI
    return comm.allreduce(value, op=MPI.MAX)


def petsc_available():
    """Return petsc4py.PETSc, or None if petsc4py does not import."""
    try:
        from petsc4py import PETSc
        return PETSc
    except ImportError:
        return None


def make_petsc_vector_class(PETSc):
    """Build a ROL vector class over a PETSc Vec (dot/norm/axpy through PETSc, reductions collective)."""

    class PetscVector(pyrol.Vector):
        """ROL vector on a petsc4py Vec. ``.array`` is the local part, so ArrayBounds works on it."""

        def __init__(self, vec):
            """Wrap a PETSc Vec (not copied)."""
            self.vec = vec
            super().__init__()

        @property
        def array(self):
            """Local entries as a writable numpy view."""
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
            """Global inner product (VecDot, collective)."""
            return float(self.vec.dot(other.vec))

        def norm(self):
            """Global 2-norm (collective)."""
            return float(self.vec.norm())

        def zero(self):
            """Set all entries to 0."""
            self.vec.zeroEntries()

        def setScalar(self, value):
            """Set all entries to value."""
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
            """Unit vector i (set on the owning rank)."""
            out = self.clone()
            lo, hi = out.vec.getOwnershipRange()
            if lo <= i < hi:
                out.vec.setValue(i, 1.0)
            out.vec.assemble()
            return out

        def reduce(self, op):
            """Local numpy reduction, then an allreduce over the Vec's communicator (counted)."""
            CallCounter.counts["reduce"] += 1
            comm = self.vec.getComm()
            return _reduce_array(self.vec.getArray(readonly=True), op, comm.tompi4py() if comm.size > 1 else None)

        def applyUnary(self, op):
            """Per-entry fallback on the local part (counted)."""
            CallCounter.counts["applyUnary"] += 1
            a = self.vec.getArray()
            for i in range(a.size):
                a[i] = op.apply(a[i])

        def applyBinary(self, op, other):
            """Per-entry fallback on the local parts (counted)."""
            CallCounter.counts["applyBinary"] += 1
            a, b = self.vec.getArray(), other.vec.getArray(readonly=True)
            for i in range(a.size):
                a[i] = op.apply(a[i], b[i])

        def randomize(self, lower=0.0, upper=1.0):
            """Seeded uniform values (seed depends on the rank)."""
            a = self.vec.getArray()
            a[:] = np.random.default_rng(1 + mpi_rank()).uniform(lower, upper, a.size)

    return PetscVector


def section36_layout(PETSc, n_replicated, n_dist_local):
    """Create a Vec with the section 3.6 layout: replicated entries on rank 0, distributed ones everywhere."""
    comm = PETSc.COMM_WORLD
    nloc = n_dist_local + (n_replicated if comm.rank == 0 else 0)
    vec = PETSc.Vec().createMPI((nloc, PETSc.DECIDE), comm=comm)
    vec.zeroEntries()
    return vec


class PetscQuadObjective(pyrol.Objective):
    """Diagonal quadratic on the local part of a PetscVector: f = sum_ranks (1/2 xᵀDx − bᵀx)."""

    def __init__(self, d, b, comm):
        """d, b: local numpy arrays; comm: mpi4py communicator for the global sum."""
        self.d, self.b, self.comm = d, b, comm
        super().__init__()

    def value(self, x, tol):
        """Global objective value (allreduce of the local parts)."""
        a = x.vec.getArray(readonly=True)
        return float(self.comm.allreduce(float(0.5 * np.dot(self.d * a, a) - np.dot(self.b, a))))

    def gradient(self, g, x, tol):
        """Local gradient entries."""
        g.vec.getArray()[:] = self.d * x.vec.getArray(readonly=True) - self.b

    def hessVec(self, hv, v, x, tol):
        """Local Hessian-vector product entries."""
        hv.vec.getArray()[:] = self.d * v.vec.getArray(readonly=True)


def check_petsc_vector(PETSc):
    """Items 1 and 4 with the PETSc-backed vector: checkVector, then a Lin-More solve on the 3.6 layout.

    Under mpiexec the solve is SPMD: rank 0 prints, the others solve silently, and every rank must
    end with the same objective value and iteration count.
    """
    PetscVector = make_petsc_vector_class(PETSc)
    comm = mpi_comm(PETSc)
    vecs = []
    for seed in range(3):
        v = section36_layout(PETSc, 3, 7)
        v.getArray()[:] = np.random.default_rng(10 * seed + comm.rank).standard_normal(v.getLocalSize())
        vecs.append(PetscVector(v))
    with capture_fd_stdout():
        errs = list(vecs[0].checkVector(vecs[1], vecs[2], False))
    worst = max(abs(e) for e in errs)

    x = PetscVector(section36_layout(PETSc, 3, 7))
    nloc = x.vec.getLocalSize()
    rng = np.random.default_rng(100 + comm.rank)
    d = np.geomspace(1.0, 100.0, nloc) if nloc else np.zeros(0)
    b = rng.standard_normal(nloc) * d
    rol_problem = pyrol.Problem(PetscQuadObjective(d, b, comm), x, x.clone())
    lo, hi = x.clone(), x.clone()
    lo.vec.set(-0.5)
    hi.vec.set(np.inf)
    rol_problem.addBoundConstraint(ArrayBounds(lo, hi))
    solver = pyrol.Solver(rol_problem, to_parameter_list(merged(BASE, METHODS["trust-region"])))
    with capture_fd_stdout() as out:
        if comm.rank == 0:
            solver.solve(pyrol.getCout())
        else:
            solver.solve()
    st = solver.getAlgorithmState()
    exact = np.clip(b / d, -0.5, np.inf) if nloc else np.zeros(0)
    err = allreduce_max(comm, float(np.max(np.abs(x.vec.getArray(readonly=True) - exact))) if nloc else 0.0)
    values = comm.allgather((int(st.iter), round(float(st.value), 12)))
    printed = comm.allgather(len([ln for ln in out[0].splitlines() if ln.strip()]))
    ok = worst < 1e-10 and err < 1e-6 and len(set(values)) == 1 and all(p == 0 for p in printed[1:])
    detail = ("ranks=" + str(comm.size) + " checkVector max error " + format(worst, ".1e") + "; Lin-More error="
              + format(err, ".1e") + " (iter,value) per rank " + str(values) + "; lines printed per rank " + str(printed))
    return (PASS if ok else FAIL), detail


if __name__ == "__main__":
    report.add("PyROL", "rol-python version", INFO, pyrol.version())
    if mpi_size() == 1:
        report.run("PyROL 1", "checkVector on the vectorized numpy vector", check_vector_axioms)
        for method in METHODS:
            report.run("PyROL 5.3", method + " without bounds", lambda m=method: check_method(m, False))
            if method != "cg":
                report.run("PyROL 5.3", method + " with bounds", lambda m=method: check_method(m, True))
        report.run("PyROL 2", "Python Bounds overrides are called by Lin-More and L-Secant-B", check_bounds_overrides)
        report.run("PyROL 2", "np.inf upper bounds", check_infinite_bounds)
        report.run("PyROL 3", "ParameterList key paths take effect", check_parameter_keys)
        report.run("PyROL 4", "solve() without a stream is silent", check_silent_solve)
        report.run("PyROL 5.4", "user StatusTest called every iteration from 0", check_status_test_callback)
        report.run("PyROL 5", "AlgorithmState attributes", check_algorithm_state)
        report.run("PyROL 6", "per-entry Python calls per algorithm", check_elementwise_hotspots)
    PETSc = petsc_available()
    if PETSc is None:
        report.add("PyROL 1/4", "PETSc-backed vector on the section 3.6 layout", SKIP, "petsc4py does not import")
    else:
        report.run("PyROL 1/4", "PETSc-backed vector, section 3.6 layout, Lin-More SPMD", lambda: check_petsc_vector(PETSc))
    report.summary()
