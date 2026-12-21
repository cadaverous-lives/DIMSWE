"""Shared helpers for the Phase 0 spikes of TODO-optimization-backends.md (section 9).

The spikes are standalone scripts. They check the third-party APIs the optimization backends will
rely on, before any backend code is written. None of them imports ``dimswe`` except
``spike_firedrake_shared.py``.

This module provides:

- ``SpikeReport``: records one result per plan item (PASS, FAIL, INFO or SKIP), prints a summary
  table and writes the results as JSON next to the script.
- ``QuadraticProblem``: a small stand-in for ``dimswe.optimize.ReducedProblem`` (``fun``, ``jac``,
  ``hessp``, a one-point memo and evaluation counters) on a diagonal quadratic with a known
  minimizer, with and without bounds.
- ``capture_fd_stdout``: captures output written to file descriptor 1 by C/C++ code (PETSc, ROL),
  which ``contextlib.redirect_stdout`` cannot see.
"""

import contextlib
import json
import os
import sys
import tempfile
import traceback

import numpy as np

PASS = "PASS"
FAIL = "FAIL"
INFO = "INFO"
SKIP = "SKIP"


def mpi_rank():
    """Return the MPI rank of this process, or 0 if mpi4py is not available."""
    try:
        from mpi4py import MPI
    except ImportError:
        return 0
    return MPI.COMM_WORLD.rank


def mpi_size():
    """Return the size of COMM_WORLD, or 1 if mpi4py is not available."""
    try:
        from mpi4py import MPI
    except ImportError:
        return 1
    return MPI.COMM_WORLD.size


class SpikeReport:
    """Collect PASS/FAIL/INFO/SKIP results for one spike script.

    Each result is keyed by the plan item it answers (for example ``"TAO 2"`` for section 9, TAO,
    item 2), so the results can be read against the plan.
    """

    def __init__(self, name):
        """Start an empty report called ``name`` (used for the JSON file name)."""
        self.name = name
        self.results = []

    def add(self, item, check, status, detail=""):
        """Record one result.

        item: the plan reference, e.g. ``"optax 3"``.
        check: a short description of what was checked.
        status: one of PASS, FAIL, INFO, SKIP.
        detail: free text (numbers, error messages) shown in the summary and stored in the JSON.
        """
        self.results.append({"item": item, "check": check, "status": status, "detail": str(detail)})
        if mpi_rank() == 0:
            print("[" + status + "] " + item + ": " + check + (" -- " + str(detail) if detail else ""),
                  flush=True)

    def run(self, item, check, func):
        """Run ``func()`` and record its outcome.

        ``func`` returns either a status string, or a ``(status, detail)`` tuple. An exception is
        recorded as FAIL with the exception text, so one broken check doesn't stop the script.
        """
        try:
            out = func()
        except Exception as exc:  # noqa: BLE001 - a spike records every failure and goes on
            tb = traceback.format_exc(limit=3).strip().splitlines()
            self.add(item, check, FAIL, type(exc).__name__ + ": " + str(exc) + " | " + " / ".join(tb[-3:]))
            return None
        if isinstance(out, tuple):
            status, detail = out
        else:
            status, detail = out, ""
        self.add(item, check, status, detail)
        return status

    def summary(self):
        """Print counts per status and write ``<name>_results.json`` next to this file (rank 0)."""
        if mpi_rank() != 0:
            return
        counts = {}
        for r in self.results:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        print("\n== " + self.name + ": " + ", ".join(k + "=" + str(v) for k, v in sorted(counts.items())))
        suffix = "_np" + str(mpi_size()) if mpi_size() > 1 else ""
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results", self.name + suffix + "_results.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        env = {"python": sys.version.split()[0], "mpi_size": mpi_size()}
        with open(path, "w") as fh:
            json.dump({"spike": self.name, "environment": env, "results": self.results}, fh, indent=2)
        print("results written to " + path)


class QuadraticProblem:
    """A stand-in for ``ReducedProblem`` on f(z) = 1/2 zᵀ D z − bᵀ z with diagonal D > 0.

    The minimizer is z* = b / D, or its projection onto [lb, ub] when bounds are given (D is
    diagonal, so the bounded minimizer is the clipped one). Like ``ReducedProblem``, the object
    memoizes the last point for ``fun``/``jac`` and counts evaluations, so the spikes can compare
    how many forward and adjoint solves each optimizer would cost.
    """

    def __init__(self, n=20, condition=100.0, seed=0, bounded=False):
        """Build an n-dimensional problem with eigenvalues spread over [1, condition].

        With ``bounded=True`` the bounds are chosen so that about a third of the unbounded
        minimizer's entries lie outside them, which makes the bound constraints active.
        """
        rng = np.random.default_rng(seed)
        self.n = n
        self.d = np.geomspace(1.0, condition, n)
        self.b = rng.standard_normal(n) * self.d
        self.z0 = np.zeros(n)
        self.unbounded_min = self.b / self.d
        if bounded:
            spread = np.abs(self.unbounded_min)
            self.lb = -0.6 * spread.max() * np.ones(n)
            self.ub = 0.6 * spread.max() * np.ones(n)
            self.ub[::5] = np.inf
        else:
            self.lb = None
            self.ub = None
        self.nfev = 0
        self.njev = 0
        self.nhvp = 0
        self._memo_z = None

    @property
    def bounded(self):
        """True if the problem has bounds."""
        return self.lb is not None

    def minimizer(self):
        """Return the exact minimizer (clipped to the bounds when bounded)."""
        if self.bounded:
            return np.clip(self.unbounded_min, self.lb, self.ub)
        return self.unbounded_min.copy()

    def _evaluate(self, z):
        """Count one forward + adjoint evaluation unless z equals the memoized point."""
        z = np.asarray(z, dtype=np.float64)
        if self._memo_z is None or not np.array_equal(z, self._memo_z):
            self.nfev += 1
            self.njev += 1
            self._memo_z = z.copy()

    def fun(self, z):
        """Objective value at z (counts a forward solve on a memo miss)."""
        self._evaluate(z)
        z = np.asarray(z, dtype=np.float64)
        return float(0.5 * np.dot(self.d * z, z) - np.dot(self.b, z))

    def jac(self, z):
        """Gradient at z (counted together with fun, as one forward + adjoint pair)."""
        self._evaluate(z)
        return self.d * np.asarray(z, dtype=np.float64) - self.b

    def hessp(self, z, p):
        """Hessian-vector product at z (counts one HVP)."""
        self.nhvp += 1
        return self.d * np.asarray(p, dtype=np.float64)

    def projected_gradient_norm(self, z):
        """2-norm of z − P(z − g): zero exactly at a KKT point of the bounded problem."""
        g = self.jac(z)
        if not self.bounded:
            return float(np.linalg.norm(g))
        return float(np.linalg.norm(z - np.clip(z - g, self.lb, self.ub)))

    def error(self, z):
        """Max-norm distance of z from the exact minimizer."""
        return float(np.max(np.abs(np.asarray(z) - self.minimizer())))

    def counters(self):
        """Return the evaluation counters as a short string."""
        return "nfev=" + str(self.nfev) + " njev=" + str(self.njev) + " nhvp=" + str(self.nhvp)


@contextlib.contextmanager
def capture_fd_stdout():
    """Capture everything written to file descriptor 1 (including C/C++ output) into a list.

    Usage::

        with capture_fd_stdout() as out:
            solver.solve(pyrol.getCout())
        text = out[0]
    """
    sys.stdout.flush()
    saved = os.dup(1)
    captured = []
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), 1)
        try:
            yield captured
        finally:
            sys.stdout.flush()
            os.dup2(saved, 1)
            os.close(saved)
            tmp.seek(0)
            captured.append(tmp.read().decode(errors="replace"))
