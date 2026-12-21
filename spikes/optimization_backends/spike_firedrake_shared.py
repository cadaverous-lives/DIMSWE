"""Phase 0 spike: Firedrake-only shared checks (TODO-optimization-backends.md, section 9, Shared 1-2).

Needs Firedrake (the project's Firedrake ``main`` environment). Run it on 2 ranks:

    mpiexec -n 2 python spike_firedrake_shared.py

and also once in serial. It checks:

Shared 1 - layout of the controls the reduced vector is built from (sections 3.2 and 3.6):
  a. A scalar R Function and a MixedFunctionSpace of R spaces (like the ``coeff`` space): which
     rank owns the value, the size of ``dat.data_ro`` per rank, and whether ``dat.global_data``
     gives every rank the same value.
  b. A VectorFunctionSpace(mesh, 'R', 0, dim=n) Function (like the network weights): the same,
     and a set/get round trip through ``dimswe.ml.weights`` when that module is available
     (the ``jax_physics`` branch).
  c. An assembled R-space cofunction (like a coefficient gradient): what each rank holds, and
     whether the owned entries already carry the global sum.
  d. A distributed field (CG1 and DG0): the owned sizes per rank add up to the global size, so
     the section 3.6 local sizes are right.
  e. Whether the rank that owns the R values is rank 0 (the section 3.6 layout puts replicated
     entries on rank 0; if Firedrake puts them elsewhere the map must copy, not alias).

Shared 2 - the collective memo (section 3.3): with a point that differs on one rank only, the
  per-rank ``np.array_equal`` decision disagrees between ranks (the deadlock hazard), while the
  ``allreduce(LAND)`` decision agrees. No collective solve is entered, so nothing can hang.
"""

import numpy as np

from spike_common import FAIL, INFO, PASS, SKIP, SpikeReport

report = SpikeReport("spike_firedrake_shared")

from firedrake import (COMM_WORLD, Function, FunctionSpace, MixedFunctionSpace,  # noqa: E402
                       TestFunction, UnitSquareMesh, VectorFunctionSpace, assemble, dx)
from mpi4py import MPI  # noqa: E402

COMM = COMM_WORLD
MESH = UnitSquareMesh(8, 8)


def gather(value):
    """allgather a small Python value over COMM_WORLD."""
    return COMM.allgather(value)


def vec_sizes(func):
    """(local size, global size) of a Function's PETSc Vec; ``dat.vec_ro`` is a context manager."""
    with func.dat.vec_ro as vec:
        return int(vec.getLocalSize()), int(vec.getSize())


def r_function_layout(func):
    """Per-rank (owned size, global_data size, global_data values) for a Function on an R space."""
    owned = func.dat.data_ro
    glob = np.asarray(func.dat.global_data).reshape(-1)
    return int(owned.size), int(glob.size), np.round(glob, 12).tolist()


def check_scalar_and_mixed_r():
    """Shared 1a: scalar R and mixed R (coeff-like) Functions: ownership and global_data."""
    R = FunctionSpace(MESH, "R", 0)
    f = Function(R)
    f.assign(3.25)
    rows = {"scalar R": gather(r_function_layout(f))}
    W = MixedFunctionSpace([R, R, R])
    w = Function(W)
    for i, sub in enumerate(w.subfunctions):
        sub.assign(float(i + 1))
    rows["mixed R x3 (per component)"] = [gather(r_function_layout(sub)) for sub in w.subfunctions]
    # every rank must read the same value through global_data
    same = len({str(r[2]) for r in rows["scalar R"]}) == 1
    same = same and all(len({str(r[2]) for r in comp}) == 1 for comp in rows["mixed R x3 (per component)"])
    owners = [i for i, r in enumerate(rows["scalar R"]) if r[0] > 0]
    return (PASS if same else FAIL), "(owned, global_data size, values) per rank: " + str(rows) + "; owner rank(s) " + str(owners)


def check_vector_r_weights():
    """Shared 1b: vector R (weights-like) Function: ownership, global_data, and dimswe.ml.weights round trip."""
    n = 37
    V = VectorFunctionSpace(MESH, "R", 0, dim=n)
    w = Function(V)
    values = np.linspace(-1.0, 1.0, n)
    detail = []
    try:
        from dimswe.ml.weights import get_weights, set_weights
        set_weights(w, values)
        back = get_weights(w)
        roundtrip = gather(float(np.max(np.abs(back - values))))
        detail.append("dimswe.ml.weights round trip max error per rank " + str(roundtrip))
        ok = max(roundtrip) == 0.0
    except ImportError:
        # without the jax_physics branch: write where owned, but take data_wo on every rank
        owned = w.dat.data_ro
        target = w.dat.data_wo
        if owned.size:
            target[...] = values.reshape(owned.shape)
        back = np.asarray(w.dat.global_data).reshape(-1)[:n]
        roundtrip = gather(float(np.max(np.abs(back - values))))
        detail.append("dimswe.ml.weights not available; manual round trip max error per rank " + str(roundtrip))
        ok = max(roundtrip) == 0.0
    layout = gather((int(w.dat.data_ro.size), int(np.asarray(w.dat.global_data).size)))
    vec_local = gather(vec_sizes(w)[0])
    detail.append("(owned size, global_data size) per rank " + str(layout))
    detail.append("dat.vec local size per rank " + str(vec_local))
    return (PASS if ok else FAIL), "; ".join(detail)


def check_r_cofunction():
    """Shared 1c: an assembled R cofunction (gradient-like): per-rank owned values vs the global sum."""
    R = FunctionSpace(MESH, "R", 0)
    g = assemble(TestFunction(R) * dx)  # = area of the domain = 1
    owned = gather(np.round(g.dat.data_ro, 12).tolist())
    glob = gather(np.round(np.asarray(g.dat.global_data).reshape(-1), 12).tolist())
    owned_total = sum(sum(o) for o in owned)
    ok = abs(owned_total - 1.0) < 1e-10 and all(abs(gl[0] - 1.0) < 1e-10 for gl in glob)
    return (PASS if ok else FAIL), "owned values per rank " + str(owned) + "; global_data per rank " + str(glob) + \
        " (expected the domain area 1.0 once)"


def check_field_owned_sizes():
    """Shared 1d: owned dofs of CG1 and DG0 fields add up to the global size on every rank."""
    rows = []
    ok = True
    for family, degree in (("CG", 1), ("DG", 0)):
        V = FunctionSpace(MESH, family, degree)
        f = Function(V)
        local = gather(int(f.dat.data_ro.size))
        vec_local_size, global_size = vec_sizes(f)
        vec_local = gather(vec_local_size)
        ok = ok and sum(local) == global_size and local == vec_local
        rows.append(family + str(degree) + ": owned per rank " + str(local) + " sum " + str(sum(local))
                    + " global " + str(global_size) + " vec local " + str(vec_local))
    return (PASS if ok else FAIL), "; ".join(rows)


def check_owner_rank():
    """Shared 1e: is rank 0 the owner of R values (section 3.6 puts replicated entries on rank 0)?"""
    R = FunctionSpace(MESH, "R", 0)
    f = Function(R)
    owners = [i for i, s in enumerate(gather(int(f.dat.data_ro.size))) if s > 0]
    if COMM.size == 1:
        return INFO, "serial run: owner is rank 0 trivially"
    status = PASS if owners == [0] else INFO
    note = "" if owners == [0] else " -- not rank 0: ReducedVecMap must copy R values in/out, not alias dat.vec"
    return status, "R value owned by rank(s) " + str(owners) + note


def check_collective_memo():
    """Shared 2: per-rank vs allreduce(LAND) memo decisions with a point that differs on rank 1 only."""
    if COMM.size == 1:
        return SKIP, "needs at least 2 ranks"
    memo = np.arange(5, dtype=np.float64) + 10.0 * COMM.rank
    z = memo.copy()
    if COMM.rank == 1:
        z[2] += 1e-12  # a tiny difference on one rank, as a line search might produce
    local_hit = bool(np.array_equal(z, memo))
    collective_hit = bool(COMM.allreduce(local_hit, op=MPI.LAND))
    locals_ = gather(local_hit)
    collectives = gather(collective_hit)
    ok = len(set(locals_)) > 1 and len(set(collectives)) == 1 and collectives[0] is False
    return (PASS if ok else FAIL), "per-rank decisions " + str(locals_) + " (disagree: deadlock hazard); " \
        "allreduce(LAND) decisions " + str(collectives) + " (agree: every rank recomputes)"


def firedrake_version():
    """Best-effort Firedrake version string: package metadata, then the module attribute, else '?'.

    Firedrake ``main`` has no ``__version__`` attribute, so the installed distribution's metadata
    is tried first.
    """
    import importlib.metadata as md
    try:
        return md.version("firedrake")
    except md.PackageNotFoundError:
        import firedrake
        return getattr(firedrake, "__version__", "?")


if __name__ == "__main__":
    report.add("Shared", "environment", INFO, "Firedrake " + firedrake_version() + ", ranks=" + str(COMM.size))
    report.run("Shared 1a", "scalar and mixed R Functions: ownership, global_data", check_scalar_and_mixed_r)
    report.run("Shared 1b", "vector R (weights) Function: ownership, round trip", check_vector_r_weights)
    report.run("Shared 1c", "assembled R cofunction (gradient) per rank", check_r_cofunction)
    report.run("Shared 1d", "field owned sizes add up to the global size", check_field_owned_sizes)
    report.run("Shared 1e", "which rank owns R values", check_owner_rank)
    report.run("Shared 2", "collective memo with a point differing on one rank", check_collective_memo)
    report.summary()
