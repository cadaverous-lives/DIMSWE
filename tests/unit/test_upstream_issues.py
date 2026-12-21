"""Regression watch for known bugs in Firedrake's dependencies (tests/upstream_issues.py).

Each test is the minimal failing example reported upstream, run through Firedrake. It is a strict
expected failure while the check in tests/upstream_issues.py finds the bug, so when an upstream fix
is installed the check turns off the marks elsewhere and this test runs (and must pass) normally;
if the check and Firedrake ever disagree, the strict mark makes this test fail. Remove a test, its
check and its TODO.md entry once no supported Firedrake has the bug.
"""
import numpy as np
import pytest
from firedrake import FunctionSpace, TestFunction, TrialFunction, UnitSquareMesh, assemble, dx, inner

from tests.upstream_issues import BDM_CUBE_REASON, finat_bdm_cube_assembly_broken


@pytest.mark.xfail(finat_bdm_cube_assembly_broken(), reason=BDM_CUBE_REASON, strict=True)
@pytest.mark.parametrize("family", ["BDMCE", "BDMCF"])
def test_bdm_cube_mass_matrix_assembles(family):
    """The mass matrix of a degree-1 BDMCE/BDMCF space on quadrilaterals assembles (fiat#336).

    The quadrature degree is fixed at an unusual value so that no other test compiles the same
    kernel: a cached kernel from before the bug would skip the compilation that fails, and the
    strict mark would then report an unexpected pass.
    """
    mesh = UnitSquareMesh(1, 1, quadrilateral=True)
    V = FunctionSpace(mesh, family, 1)
    u, v = TrialFunction(V), TestFunction(V)
    mass = assemble(inner(u, v) * dx(degree=7)).petscmat.convert("dense").getDenseArray()
    # a mass matrix is symmetric positive definite
    assert np.allclose(mass, mass.T)
    assert np.all(np.linalg.eigvalsh(mass) > 0.0)
