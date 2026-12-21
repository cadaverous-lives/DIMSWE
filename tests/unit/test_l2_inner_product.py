"""The L2 inner products of field variables (TODO-optimization-backends.md section 3.7).

dimswe.optimize_common.lumped_l2_scaling (inner_product auto) gives per-dof factors
sqrt(|Omega| / m_i), with m_i the lumped mass, and diagonal_l2_scaling (inner_product diagonal)
sqrt(|Omega| / M_ii), with M_ii the diagonal of the consistent mass; used as scaling factors they
turn every backend's Euclidean inner product into an L2 one. Checked here: the factors on the
double-vortex state space (every variable's lumped masses add up to the domain's area), DG0 on a
graded mesh (the cell volumes, for both), the rejection by auto of spaces without a lumped mass
(P2 triangles, H(div)) and their acceptance by diagonal, and the point of it all: on a quadratic
L2 misfit over a graded mesh, L-BFGS (SciPy and TAO) needs a few iterations with the L2 inner
product, however graded and fine the mesh, and more and more with the Euclidean one. The model
spaces (LP and CF at orders 1-3) are in tests/unit/test_l2_inner_product_models.py.
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import (Constant, Function, FunctionSpace, IntervalMesh, SpatialCoordinate, TestFunction,  # noqa: E402
                       TrialFunction, UnitSquareMesh, action, assemble, dx, inner)

from dimswe.optimize_common import (INNER_PRODUCTS, ReducedProblem, diagonal_l2_scaling, l2_scaling,  # noqa: E402
                                    lumped_l2_scaling, run_minimize)
from dimswe.numpy_helpers import write_owned_values  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402


def test_inner_products():
    assert INNER_PRODUCTS == ('l2', 'auto', 'diagonal')


def test_l2_scaling_dispatches_on_the_inner_product():
    V = FunctionSpace(UnitSquareMesh(2, 2), "DG", 0)
    assert l2_scaling(Function(V), 'l2') is None
    np.testing.assert_allclose(l2_scaling(Function(V), 'auto'), lumped_l2_scaling(Function(V)), rtol=1e-12)
    np.testing.assert_allclose(l2_scaling(Function(V), 'diagonal'), diagonal_l2_scaling(Function(V)), rtol=1e-12)
    with pytest.raises(ValueError, match="inner_product must be one of"):
        l2_scaling(Function(V), 'riesz')


def test_state_factors_follow_the_lumped_mass():
    setup = build_model()
    x, _, _ = setup.model.get_x_var("layout")
    factors = lumped_l2_scaling(x, setup.model.spaces.dx)
    assert factors.size == sum(sub.dat.data_ro.size for sub in x.subfunctions) and np.all(factors > 0)
    # sum_i m_i / |Omega| = 1 per scalar component: v (2 components), h and S give 4 on one rank
    if setup.model.mesh.comm.size == 1:
        components = sum(int(np.prod(sub.ufl_shape, dtype=int)) for sub in x.subfunctions)
        assert np.sum(1.0 / factors ** 2) == pytest.approx(components, rel=1e-10)


def graded_mesh(n, ratio):
    """An interval mesh of n cells on [0, 1] whose cell sizes grow geometrically by ratio overall."""
    mesh = IntervalMesh(n, 1.0)
    edges = np.geomspace(1.0, ratio, n)
    nodes = np.concatenate([[0.0], np.cumsum(edges)]) / np.sum(edges)
    # the coordinate array is (n,) on Firedrake releases and (n, 1) on main: rank the flat values
    coordinates = np.ravel(mesh.coordinates.dat.data_ro)
    ranks = np.argsort(np.argsort(coordinates))
    mesh.coordinates.dat.data[:] = np.reshape(nodes[ranks], mesh.coordinates.dat.data_ro.shape)
    return mesh


@pytest.mark.parametrize("scaling", [lumped_l2_scaling, diagonal_l2_scaling])
def test_dg0_factors_are_the_cell_volumes(scaling):
    # DG0's mass matrix is diagonal: the lumped mass and the mass diagonal are both the volumes
    mesh = graded_mesh(20, 30.0)
    V = FunctionSpace(mesh, "DG", 0)
    volumes = assemble(TestFunction(V) * dx).dat.data_ro
    np.testing.assert_allclose(scaling(Function(V)), np.sqrt(1.0 / volumes), rtol=1e-12)


def test_spaces_without_positive_row_sums_are_rejected_by_auto():
    # P2 on triangles: the row sums at the vertices are zero
    V = FunctionSpace(UnitSquareMesh(2, 2), "CG", 2)
    with pytest.raises(ValueError, match="nonpositive.*inner_product diagonal"):
        lumped_l2_scaling(Function(V))


@pytest.mark.parametrize("family, degree, quadrilateral", [("RTCF", 1, True), ("RTCF", 2, True), ("RT", 1, False),
                                                           ("N1curl", 2, False)])
def test_piola_mapped_spaces_are_rejected_by_auto(family, degree, quadrilateral):
    # H(div)/H(curl): <phi_i, (1, 1)> is no mass (its sign follows the mesh's orientations), so
    # auto rejects the space whatever the signs on this mesh are
    V = FunctionSpace(UnitSquareMesh(3, 3, quadrilateral=quadrilateral), family, degree)
    with pytest.raises(ValueError, match="Piola-mapped.*inner_product diagonal"):
        lumped_l2_scaling(Function(V))


@pytest.mark.parametrize("family, degree, quadrilateral", [("CG", 2, False), ("RTCF", 1, True), ("RTCF", 3, True),
                                                           ("RT", 2, False), ("N1curl", 2, False)])
def test_diagonal_covers_the_spaces_auto_rejects(family, degree, quadrilateral):
    # the factors are sqrt(|Omega| / M_ii) with M_ii = int phi_i . phi_i > 0 for any basis
    V = FunctionSpace(UnitSquareMesh(3, 3, quadrilateral=quadrilateral), family, degree)
    diagonal = assemble(inner(TrialFunction(V), TestFunction(V)) * dx, diagonal=True).dat.data_ro
    factors = diagonal_l2_scaling(Function(V))
    assert factors.size == np.asarray(Function(V).dat.data_ro).size and np.all(np.isfinite(factors)) and np.all(factors > 0)
    np.testing.assert_allclose(factors, np.sqrt(1.0 / np.ravel(diagonal)), rtol=1e-12)


def misfit_problem(n, inner_product):
    """J(x) = 0.5 int (x - f)^2 dx on a DG0 field over a graded mesh (exact: the cell volumes)."""
    mesh = graded_mesh(n, 100.0)
    V = FunctionSpace(mesh, "DG", 0)
    volumes = np.asarray(assemble(TestFunction(V) * dx).dat.data_ro)
    target = Function(V).interpolate(Constant(1.0) + 0.5 * mesh.coordinates[0] ** 2).dat.data_ro.copy()

    def fun(x):
        return 0.5 * float(np.sum(volumes * (x - target) ** 2))

    def jac(x):
        return volumes * (x - target)

    scale = lumped_l2_scaling(Function(V)) if inner_product == "auto" else None
    return ReducedProblem(fun, jac, np.zeros(n), scaling_factors=scale), target


@pytest.mark.parametrize("backend, method", [("scipy", "L-BFGS-B"), ("tao", "lmvm")])
def test_l2_inner_product_makes_lbfgs_mesh_independent(backend, method):
    if backend == "tao":
        pytest.importorskip("petsc4py")
    iterations = {}
    for inner_product in ("l2", "auto"):
        for n in (16, 64, 256):
            problem, target = misfit_problem(n, inner_product)
            x, res = run_minimize(problem, backend=backend, method=method, gtol=1e-10, ftol=0.0, maxiter=500,
                                  return_result=True, verbose=False)
            np.testing.assert_allclose(x, target, atol=1e-6)
            iterations[inner_product, n] = res.nit
    # the L2 geometry turns the Hessian (the cell volumes) into a multiple of the identity: L-BFGS
    # converges at once on every mesh; the Euclidean one sees the cell volumes' spread
    assert all(iterations["auto", n] <= 2 for n in (16, 64, 256)), iterations
    assert iterations["l2", 256] > iterations["auto", 256] + 3, iterations


def consistent_mass_misfit_problem(n, inner_product):
    """J(x) = 0.5 int (x - f)^2 dx on a P2 field over a graded mesh: the Hessian is the consistent mass.

    Unlike the DG0 misfit, the mass is not diagonal, so no scaling makes the Hessian a multiple
    of the identity; the mass diagonal makes it spectrally equivalent to one, with constants that
    do not depend on the mesh (the condition number of D^-1/2 M D^-1/2 is 2.5 for P2 in 1D).
    """
    mesh = graded_mesh(n, 100.0)
    V = FunctionSpace(mesh, "CG", 2)
    mass = inner(TrialFunction(V), TestFunction(V)) * dx
    target = Function(V).interpolate(Constant(1.0) + 0.5 * SpatialCoordinate(mesh)[0] ** 2)
    work = Function(V)

    def residual_action(x):
        """(x - f, M (x - f)) with the dofs of x in V's dat order."""
        write_owned_values(work.dat, x - target.dat.data_ro)
        return work.dat.data_ro.copy(), np.asarray(assemble(action(mass, work)).dat.data_ro).copy()

    def fun(x):
        residual, mass_residual = residual_action(x)
        return 0.5 * float(np.dot(residual, mass_residual))

    def jac(x):
        return residual_action(x)[1]

    scale = diagonal_l2_scaling(Function(V)) if inner_product == "diagonal" else None
    return ReducedProblem(fun, jac, np.zeros(np.asarray(target.dat.data_ro).size), scaling_factors=scale), target.dat.data_ro.copy()


@pytest.mark.parametrize("backend, method", [("scipy", "L-BFGS-B"), ("tao", "lmvm")])
def test_mass_diagonal_makes_lbfgs_mesh_independent_on_a_consistent_mass(backend, method):
    if backend == "tao":
        pytest.importorskip("petsc4py")
    iterations = {}
    for inner_product in ("l2", "diagonal"):
        for n in (16, 64, 256):
            problem, target = consistent_mass_misfit_problem(n, inner_product)
            # gtol 1e-6: tighter, TAO's More-Thuente line search on these tiny quadratics can stall
            # near round-off (TAO iteration counts of 63/104/4 at 1e-8 in a numpy stand-in, against
            # 7/4/3 at 1e-6), which would measure the line search rather than the geometry
            x, res = run_minimize(problem, backend=backend, method=method, gtol=1e-6, ftol=0.0, maxiter=1000,
                                  return_result=True, verbose=False)
            iterations[inner_product, n] = res.nit
            if inner_product == "diagonal":
                np.testing.assert_allclose(x, target, atol=1e-4)
    # numpy stand-in (same P2 mass, same graded meshes): SciPy diagonal 6/4/2 and l2 68/79/73,
    # TAO diagonal 7/4/3 and l2 29/47/59 iterations at n = 16/64/256
    assert all(iterations["diagonal", n] <= 10 for n in (16, 64, 256)), iterations
    assert iterations["l2", 256] > iterations["diagonal", 256] + 10, iterations
