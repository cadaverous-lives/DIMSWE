"""Tests for dimswe/ml/point_spaces.py: quadrature point spaces matched to their measure.

Interpolating into a point space and integrating with its measure must be exact (to round-off),
both for the default rule of the physics measure and for the lumped-mass GLL rule (spike item 3,
plans/jax-nn-plan.md section 1). These need only Firedrake, not Firedrake main.
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("firedrake")

from firedrake import (  # noqa: E402
    Function, FunctionSpace, SpatialCoordinate, TestFunction, UnitSquareMesh, as_vector, assemble,
    cos, dx, exp, inner, pi, sin,
)

from dimswe.meshes import gauss_lobatto_legendre_cube_rule  # noqa: E402
from dimswe.ml.point_spaces import get_point_space, point_space  # noqa: E402
from dimswe.numpy_helpers import create_flattened_numpy_arr_from_mixed_function  # noqa: E402

ORDER = 2
RTOL = 1e-10


def values(tensor):
    """Owned values of an assembled (co)function or number, as a numpy array."""
    if hasattr(tensor, 'dat'):
        return create_flattened_numpy_arr_from_mixed_function(tensor).copy()
    return np.atleast_1d(np.asarray(tensor, dtype=float))


def assert_same(form, reference):
    """Assemble form and reference and check that they agree to round-off."""
    a, b = values(assemble(form)), values(assemble(reference))
    scale = max(np.max(np.abs(b), initial=0.0), 1.0)
    assert a.shape == b.shape and np.allclose(a, b, rtol=RTOL, atol=RTOL * scale)


@pytest.fixture(params=[False, True], ids=['triangles', 'quads'])
def mesh(request):
    """A small unit-square mesh of triangles or quadrilaterals."""
    return UnitSquareMesh(3, 3, quadrilateral=request.param)


def smooth_field(mesh):
    """A smooth CG field u and a nonpolynomial expression of it."""
    V = FunctionSpace(mesh, "CG", ORDER)
    x, y = SpatialCoordinate(mesh)
    u = Function(V).interpolate(1.0 + 0.3 * sin(2 * pi * x) * cos(pi * y))
    return V, u, exp(x) * sin(3 * y) + u**3


@pytest.mark.parametrize("degree", [ORDER, 2 * ORDER + 2])
@pytest.mark.parametrize("explicit_scheme", [False, True], ids=['dx(degree)', 'measure'])
def test_default_point_space_is_exact(mesh, degree, explicit_scheme):
    """Default rule: dx(degree=q) (as get_physics_measure builds it) and the point-space measure.

    Both must select the points of the Quadrature element of degree q with the default scheme.
    """
    V, _, expr = smooth_field(mesh)
    space = point_space(mesh, degree)
    measure = space.measure if explicit_scheme else dx(degree=degree)
    point_values = Function(space.space()).interpolate(expr)
    v = TestFunction(V)
    assert_same(point_values * measure, expr * measure)
    assert_same(inner(point_values, v) * measure, inner(expr, v) * measure)


def test_vector_and_tensor_point_spaces(mesh):
    """Vector- and tensor-valued point spaces are exact too."""
    V, u, expr = smooth_field(mesh)
    space = point_space(mesh, 2 * ORDER + 2)
    vector = as_vector([expr, u * expr])
    tensor = as_vector([vector, 2 * vector])
    for value, shape in ((vector, (2,)), (tensor, (2, 2))):
        point_values = Function(space.space(shape)).interpolate(value)
        assert point_values.ufl_shape == shape
        assert_same(inner(point_values, point_values) * space.measure, inner(value, value) * space.measure)


def test_gll_point_space_matches_dimswe_lumped_measure():
    """Lumped mass (Q, GLL): the KMV point space of the CG degree against DIMSWE's measure.

    FInAT's KMV scheme on quadrilaterals is the tensor-product GLL rule with order + 1 points per
    direction, the rule DIMSWE builds with gauss_lobatto_legendre_cube_rule.
    """
    mesh = UnitSquareMesh(3, 3, quadrilateral=True)
    V = FunctionSpace(mesh, "Q", ORDER)
    _, _, expr = smooth_field(mesh)
    spaces = SimpleNamespace(mesh=mesh, order=ORDER, family='Q', CG=V)
    space = get_point_space(spaces, lump_mass=True)
    assert (space.degree, space.scheme) == (ORDER, 'KMV')
    dimswe_dx = dx(scheme=gauss_lobatto_legendre_cube_rule(dimension=2, degree=ORDER))
    v = TestFunction(V)
    point_values = Function(space.space()).interpolate(expr)
    for measure in (dimswe_dx, space.measure):
        assert_same(inner(point_values, v) * measure, inner(expr, v) * measure)
    assert_same(inner(expr, v) * space.measure, inner(expr, v) * dimswe_dx)


def test_get_point_space_defaults_and_errors():
    """Default degree 2 * order + 2, shared instances, and invalid lumped-mass requests."""
    mesh = UnitSquareMesh(2, 2, quadrilateral=True)
    spaces = SimpleNamespace(mesh=mesh, order=ORDER, family='Q', CG=FunctionSpace(mesh, "Q", ORDER))
    default = get_point_space(spaces, lump_mass=False)
    assert (default.degree, default.scheme) == (2 * ORDER + 2, 'default')
    assert default is point_space(mesh, 2 * ORDER + 2)
    assert default.space() is default.space(())
    assert get_point_space(spaces, lump_mass=False, degree=3).degree == 3
    with pytest.raises(ValueError, match="CG degree"):
        get_point_space(spaces, lump_mass=True, degree=ORDER + 1)
    triangles = UnitSquareMesh(2, 2)
    simplicial = SimpleNamespace(mesh=triangles, order=ORDER, family='P-', CG=FunctionSpace(triangles, "CG", ORDER))
    with pytest.raises(ValueError, match="family Q"):
        get_point_space(simplicial, lump_mass=True)
