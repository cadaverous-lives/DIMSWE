"""NumPy helper utilities for Firedrake mixed Functions.

This module provides low-level helpers for converting between Firedrake mixed
``Function`` objects and flat NumPy arrays.  The two main functions are used by
the PDE-constrained optimization routines (``optimize_common.py`` and the optimizer backends) to pack/unpack state
and coefficient vectors for scipy optimizers.
"""
import numpy as np


def component_dats(func):
    """Return the Dat of each component of a (mixed) Function or Cofunction, in component order.

    Portable across Firedrake's PyOP2 data layer (releases up to 2026.10.0, where a mixed
    ``Dat`` has ``.split`` and ``.data`` is a tuple of component arrays) and its pyop3 data layer
    (Firedrake main, where a mixed ``Dat`` is one flat buffer and has no ``.split``). Both have
    ``subfunctions``: a tuple of component (Co)Functions whose Dats are views into the parent, or
    ``(func,)`` for a non-mixed space.
    """
    return [sub.dat for sub in func.subfunctions]


def write_owned_values(dat, values):
    """Write values into the owned entries of a component Dat (reshaped to its owned shape).

    ``data_wo`` is written by item assignment only: on pyop3 a non-contiguous view returns an
    ``ArrayReference`` that writes back on ``[...] =`` but has no ``shape``, so the shape is read
    from ``data_ro``. Writing through ``data_wo`` marks the halos as out of date, so Firedrake
    updates them before the next kernel that reads them, exactly as after an assign.
    """
    shape = dat.data_ro.shape
    dat.data_wo[...] = np.reshape(values, shape)


def create_flattened_numpy_arr_from_mixed_function(func):
    """Return a 1-D NumPy array containing all owned DoF values of a (mixed) Function.

    Each component's owned values are ravelled in C order and the results are concatenated in
    component order.

    Args:
        func: a Firedrake ``Function`` or ``Cofunction``, mixed or not.

    Returns:
        A 1-D ``numpy.ndarray`` of all owned DoF values, in component order.
    """
    return np.hstack([np.ravel(dat.data_ro) for dat in component_dats(func)])


def set_mixed_function_from_flattened_array(func, arr):
    """Write values from a flat NumPy array back into a (mixed) Firedrake Function.

    The array must have been produced by ``create_flattened_numpy_arr_from_mixed_function``
    (or be otherwise laid out in the same component order and shape).

    Args:
        func: a Firedrake ``Function`` or ``Cofunction``, mixed or not; modified in place.
        arr: a 1-D ``numpy.ndarray`` whose length equals the total number of owned DoFs
            in ``func``.
    """
    offset = 0
    for dat in component_dats(func):
        size = dat.data_ro.size
        write_owned_values(dat, arr[offset:offset + size])
        offset += size


def copy_function_values(source, target):
    """Copy the owned dof values of source into target, a Function of the same function space.

    This is the stage store/restore copy of the HVP checkpoints. Function.assign goes through Firedrake's expression
    assignment machinery, which cost about 0.3 ms per Function there; a numpy copy of each
    component's owned values does the same work in microseconds. Works for mixed and plain
    Functions, on both Firedrake data layers (see component_dats).
    """
    for source_dat, target_dat in zip(component_dats(source), component_dats(target)):
        write_owned_values(target_dat, source_dat.data_ro)


def _component_layouts(func):
    """Return, per component, (local values, global size, sizes on every rank, replicated) (collective).

    A component is replicated if every rank holds all its values, as Real spaces do on Firedrake's
    PyOP2 data layer (releases). Otherwise its values are distributed: each global value is owned
    by one rank, as for every space on the pyop3 data layer (Firedrake main), where a Real space's
    value lives on one rank only. Global order is then rank order, as in a PETSc Vec.
    """
    comm = func.function_space().mesh().comm
    layouts = []
    for sub, dat in zip(func.subfunctions, component_dats(func)):
        local = np.ravel(dat.data_ro)
        size = int(sub.function_space().dim())
        sizes = comm.allgather(int(local.size))
        if all(s == size for s in sizes):
            replicated = True
        elif sum(sizes) == size:
            replicated = False
        else:
            raise RuntimeError(f"cannot lay out a component of global size {size} with rank-local sizes {sizes}")
        layouts.append((local, size, sizes, replicated))
    return comm, layouts


def component_layouts(func):
    """Return, per component of func, (rank-local size, replicated) (collective).

    A thin public view of _component_layouts for code that lays out optimization vectors: a
    replicated component has all its values on every rank (Real spaces on Firedrake releases), a
    distributed one has each value on one rank (fields; Real spaces on Firedrake main). On one
    rank every component counts as replicated.

    Args:
        func: a (mixed) Function or Cofunction.

    Returns:
        A list of (local_size, replicated) tuples, in the order of func.subfunctions.
    """
    _, layouts = _component_layouts(func)
    return [(int(local.size), bool(replicated)) for local, _, _, replicated in layouts]


def create_global_numpy_arr_from_mixed_function(func):
    """Return all DoF values of a (mixed) Function or Cofunction as one 1-D array, the same on every rank.

    Collective. Component by component, replicated values are taken as they are and distributed
    values are gathered in rank order (see _component_layouts). This is the layout of the scalar
    coefficients in the optimizer's parameter vector, which scipy keeps whole on every rank: on
    Firedrake main a coefficient (a Real space) is owned by one rank, so its rank-local array is
    empty on the others.
    """
    comm, layouts = _component_layouts(func)
    parts = []
    for local, _, _, replicated in layouts:
        parts.append(local if replicated else np.concatenate(comm.allgather(local)))
    return np.hstack(parts) if parts else np.zeros(0)


def set_mixed_function_from_global_array(func, arr):
    """Write a global 1-D array (layout of create_global_numpy_arr_from_mixed_function) into func.

    Collective; every rank passes the same array and writes the values it holds (all values of a
    replicated component, its own slice of a distributed one). Every rank takes the write access,
    also where it owns nothing, so the halos are updated consistently (write_owned_values).
    """
    arr = np.asarray(arr, dtype=float).reshape(-1)
    comm, layouts = _component_layouts(func)
    total = sum(size for _, size, _, _ in layouts)
    if arr.size != total:
        raise ValueError(f"got {arr.size} values for a function with {total} global values")
    offset = 0
    for dat, (_, size, sizes, replicated) in zip(component_dats(func), layouts):
        block = arr[offset:offset + size]
        if not replicated:
            start = sum(sizes[:comm.rank])
            block = block[start:start + sizes[comm.rank]]
        write_owned_values(dat, block)
        offset += size


def global_array_from_flattened(func, arr):
    """Turn a rank-local flattened array laid out like func into the global array (collective).

    arr is what create_flattened_numpy_arr_from_mixed_function(func) would return for other values,
    for example the output of a persistent assembly into func.
    """
    arr = np.asarray(arr, dtype=float).reshape(-1)
    comm, layouts = _component_layouts(func)
    parts, offset = [], 0
    for local, _, _, replicated in layouts:
        block = arr[offset:offset + local.size]
        offset += local.size
        parts.append(block if replicated else np.concatenate(comm.allgather(block)))
    return np.hstack(parts) if parts else np.zeros(0)
