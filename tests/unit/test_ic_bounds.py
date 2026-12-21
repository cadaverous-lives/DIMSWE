"""Unit tests of bounds on initial-state components (TODO-optimization-backends.md section 8.2).

On the small double-vortex model (tests/tswe_small.cfg): ic_component_slices against the mixed
state's layout, the bounds arrays the workflow builds from ic_bounds (repeated per data block),
the projection of an infeasible initial guess, and the report on the optimal state (dof extrema,
dofs on a bound, and the positivity diagnostics of bounded densities). Serial and parallel alike:
everything here is rank-local or reduced over the mesh's communicator.
"""

import math

import numpy as np
import pytest

pytest.importorskip("firedrake")

from dimswe.numpy_helpers import create_flattened_numpy_arr_from_mixed_function  # noqa: E402
from dimswe.optimize_common import ic_component_slices  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402
from workflows.optimize_params import Job  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    """The small double-vortex model with its analytic initial state."""
    return build_model()


def bounded_job(setup, ic_bounds):
    """A Job with just what the ic_bounds methods use: the spec's ic_bounds, the model and the mesh."""
    job = object.__new__(Job)
    job.spec = {"ic_bounds": ic_bounds}
    job.model = setup.model
    job.mesh = setup.model.mesh
    return job


def test_component_slices_follow_the_mixed_state(setup):
    x, x_sub, _ = setup.model.get_x_var("layout")
    slices = ic_component_slices(setup.model)
    assert list(slices) == list(setup.model.get_x_var_list())
    flat_size = create_flattened_numpy_arr_from_mixed_function(x).size
    start = 0
    for name, piece in slices.items():
        assert piece.start == start, name
        # each slice holds exactly this rank's dofs of its variable (all vector components)
        assert piece.stop - piece.start == x_sub[name].dat.data_ro.size, name
        start = piece.stop
    assert start == flat_size
    # a value written to one variable lands in its slice of the flattened array
    x.assign(0.0)
    x_sub["h"].assign(3.0)
    flat = create_flattened_numpy_arr_from_mixed_function(x)
    assert np.all(flat[slices["h"]] == 3.0)
    assert np.all(np.delete(flat, np.arange(flat.size)[slices["h"]]) == 0.0)


def test_bounds_arrays_repeat_for_every_block(setup):
    slices = ic_component_slices(setup.model)
    size = max(piece.stop for piece in slices.values())
    job = bounded_job(setup, {"h": [700.0, math.inf], "S": [-math.inf, 1.0e5]})
    lb, ub = job.ic_field_bounds(2 * size)
    for start in (0, size):
        h = slice(start + slices["h"].start, start + slices["h"].stop)
        S = slice(start + slices["S"].start, start + slices["S"].stop)
        assert np.all(lb[h] == 700.0) and np.all(np.isinf(ub[h]))
        assert np.all(np.isinf(lb[S])) and np.all(ub[S] == 1.0e5)
    # every other dof is unbounded
    bounded = np.zeros(2 * size, dtype=bool)
    for start in (0, size):
        for name in ("h", "S"):
            bounded[start + slices[name].start:start + slices[name].stop] = True
    assert np.all(np.isinf(lb[~bounded])) and np.all(np.isinf(ub[~bounded]))


def test_unknown_variables_and_partial_vectors_are_rejected(setup):
    with pytest.raises(ValueError, match=r"\['Qv'\], which are not state variables"):
        bounded_job(setup, {"Qv": [0.0, math.inf]}).ic_field_bounds(10)
    slices = ic_component_slices(setup.model)
    size = max(piece.stop for piece in slices.values())
    with pytest.raises(ValueError, match="not a whole number of states"):
        bounded_job(setup, {"h": [0.0, math.inf]}).ic_field_bounds(size + 1)


def test_an_infeasible_guess_is_projected_and_counted(setup, capsys):
    from mpi4py import MPI

    # setup.x0 is [state, auxiliary variables] (get_full_var with split_x_and_aux)
    guess = create_flattened_numpy_arr_from_mixed_function(setup.x0[0]).copy()
    slices = ic_component_slices(setup.model)
    job = bounded_job(setup, {"h": [700.0, math.inf]})
    lb, ub = job.ic_field_bounds(guess.size)
    projected = job.project_onto_ic_bounds(guess, (lb, ub))
    below = int(np.count_nonzero(guess[slices["h"]] < 700.0))
    # the double vortex's depressions reach about h = 680, so some dofs start below 700
    assert job.ic_bounds_projected_dofs == setup.model.mesh.comm.allreduce(below, op=MPI.SUM) > 0
    assert np.all(projected >= lb) and np.all(projected[slices["h"]][guess[slices["h"]] >= 700.0]
                                                == guess[slices["h"]][guess[slices["h"]] >= 700.0])
    assert "projected onto the bounds" in capsys.readouterr().out or setup.model.mesh.comm.rank != 0


def test_report_on_the_optimal_state(setup):
    from mpi4py import MPI

    x, x_sub, _ = setup.model.get_x_var("optimal")
    for name in setup.model.get_x_var_list():
        x_sub[name].assign(setup.x0_sub[name])
    flat = create_flattened_numpy_arr_from_mixed_function(x).copy()
    slices = ic_component_slices(setup.model)
    job = bounded_job(setup, {"h": [700.0, math.inf]})
    job.ic_field_bounds(flat.size)
    flat[slices["h"]] = np.maximum(flat[slices["h"]], 700.0)
    from dimswe.numpy_helpers import set_mixed_function_from_flattened_array

    set_mixed_function_from_flattened_array(x, flat)
    report = job.ic_bounds_report((x, x_sub, None), flat)
    comm = setup.model.mesh.comm
    h = report["h"]
    assert h["bounds"] == [700.0, math.inf]
    assert h["min"] == 700.0 and h["max"] == comm.allreduce(float(flat[slices["h"]].max()), op=MPI.MAX)
    assert h["dofs_at_lower"] == comm.allreduce(int(np.count_nonzero(flat[slices["h"]] == 700.0)), op=MPI.SUM) > 0
    assert h["dofs_at_upper"] == 0
    # h is a density: its cell means and (box cells) whole-cell lower bounds are reported; the
    # degree-3 field can dip below its smallest dof between nodes, which cellmin shows, so only
    # their order is checked
    assert h["cellmin_min"] <= h["cellmean_min"]
