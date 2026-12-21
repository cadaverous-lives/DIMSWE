"""Helpers shared by the MPI tests (tests marked mpi, run with ``mpiexec -n 2 pytest -m mpi``).

In parallel, rank-local arrays of two runs can only be compared entry by entry if the runs share
one mesh (or meshes loaded from checkpoints with the same distribution): two meshes built
separately need not be distributed over the ranks in the same way (dimswe.meshes.reuse_meshes).
Global quantities (norms, maxima, Taylor remainders, parameter vectors) need no such care.
"""

import numpy as np
import yaml
from firedrake import COMM_WORLD


def max_op():
    """MPI.MAX."""
    from mpi4py import MPI
    return MPI.MAX


def sum_op():
    """MPI.SUM."""
    from mpi4py import MPI
    return MPI.SUM


def shared_tmp(tmp_path):
    """A directory every rank sees (rank 0's tmp_path), for cfg files and run outputs."""
    return type(tmp_path)(COMM_WORLD.bcast(str(tmp_path), root=0))


def write_cfg(directory, base, name, change):
    """Write base with change(parameters) applied, on rank 0, and return the path on every rank."""
    path = directory / name
    if COMM_WORLD.rank == 0:
        with open(base) as handle:
            parameters = yaml.safe_load(handle)
        change(parameters)
        path.write_text(yaml.safe_dump(parameters), encoding="utf-8")
    COMM_WORLD.barrier()
    return str(path)


def global_max_difference(a, b):
    """The global maximum difference of two rank-local arrays and the global maximum of |b|."""
    difference = COMM_WORLD.allreduce(float(np.max(np.abs(a - b), initial=0.0)), op=max_op())
    scale = COMM_WORLD.allreduce(float(np.max(np.abs(b), initial=0.0)), op=max_op())
    return difference, scale


def assert_same_on_every_rank(values, what="the array"):
    """Assert that a (replicated) numpy array is identical on every rank, shape included."""
    values = np.asarray(values)
    reference = COMM_WORLD.bcast(values, root=0)
    same = values.shape == reference.shape and bool(np.array_equal(values, reference))
    assert COMM_WORLD.allreduce(same, op=_land()), f"{what} differs between ranks (rank {COMM_WORLD.rank})"


def _land():
    """MPI.LAND."""
    from mpi4py import MPI
    return MPI.LAND
