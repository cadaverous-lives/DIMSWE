"""Version-portable access to Firedrake internals that changed with pyop3 (Firedrake main).

Firedrake main replaced PyOP2 with pyop3. DIMSWE runs on both: the analytic models on releases
and main, the learned components (dimswe.ml) on main. Every access to an internal whose API
changed goes through a helper here (or, for Dat values, dimswe.numpy_helpers), so the two code
paths live in one place:

- field index sets of a mixed space: ``space.dof_dset.field_ises`` (PyOP2) or
  ``space.field_ises`` (pyop3);
- zeroing: on pyop3 ``Dat.zero()`` and ``Dat.assign()`` are lazy by default (they return an
  unexecuted Assignment), so ``func.dat.zero()`` silently does nothing there. Function.zero()
  and Cofunction.zero() are eager on both;
- cell-to-node arrays: ``space.cell_node_map().values`` (PyOP2) or ``space.cell_node_list``
  (pyop3, where ``cell_node_map`` is a property holding an op3.Map).

Boundary facet markers are read from the DMPlex label directly (dimswe.boundary_conditions),
which both versions share.
"""


def field_index_sets(space):
    """Return the PETSc index sets of the fields of a (mixed) function space, in field order."""
    field_ises = getattr(space, 'field_ises', None)
    if field_ises is not None:
        return list(field_ises)
    return list(space.dof_dset.field_ises)


def zero_function(func):
    """Set all values of a Function or Cofunction to zero, eagerly, on both data layers.

    Uses func.zero() (eager in every Firedrake version); objects without it (test stand-ins)
    fall back to func.dat.zero().
    """
    zero = getattr(func, 'zero', None)
    if callable(zero):
        zero()
    else:
        func.dat.zero()


def cell_node_array(space):
    """Return the (ncells, nodes_per_cell) array of node numbers of each owned cell."""
    if hasattr(space, 'cell_node_map_dat'):
        # pyop3: cell_node_map is a property (an op3.Map); the numbers are in cell_node_map_dat
        return space.cell_node_list
    return space.cell_node_map().values
