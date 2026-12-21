"""Quadrature point spaces for pointwise networks, matched to their integration measure.

A ``PointSpace`` pairs a quadrature rule (degree and FInAT scheme) with Firedrake ``Quadrature``
element spaces on that rule's points and the ``dx`` measure that integrates exactly on them. A
network evaluated into such a space holds its values at exactly the points where a form using
the measure evaluates its integrand, so "pointwise network" means "integrand evaluated by the
network", with no projection error (checked by the spike, plans/jax-nn-plan.md section 1, item 3).

``get_point_space`` derives the rule DIMSWE's physics uses (ThreeWayPhysics.get_physics_measure):

- default: the default rule of degree 2 * order + 2 (or a given degree), i.e. ``dx(degree=q)``;
- lumped mass (family Q): the GLL rule of the CG degree. FInAT's ``KMV`` scheme on intervals,
  quadrilaterals and their products is that tensor-product GLL rule, so the point space uses
  ``quad_scheme='KMV'`` and the measure ``dx(scheme='KMV', degree=...)``, which is the same rule as
  DIMSWE's ``gauss_lobatto_legendre_cube_rule`` measure (spike item 3).

This module needs only Firedrake.
"""

import weakref

from finat.ufl import FiniteElement, TensorElement, VectorElement
from firedrake import FunctionSpace, dx

from ..ufl_helpers import ufl_attribute

# Point spaces by mesh, then (degree, scheme); weak in the mesh so meshes can be freed.
_POINT_SPACES = weakref.WeakKeyDictionary()


class PointSpace:
    """Quadrature-element spaces and the matching measure for one rule on one mesh.

    Use ``point_space(mesh, degree, scheme)`` to get the shared instance.

    Attributes:
        mesh: the Firedrake mesh.
        degree: quadrature degree.
        scheme: FInAT quadrature scheme name ('default' or 'KMV').
    """

    def __init__(self, mesh, degree, scheme):
        """Store the rule; spaces are created on demand by space()."""
        self.mesh = mesh
        self.degree = int(degree)
        self.scheme = str(scheme)
        self._spaces = {}

    def space(self, shape=()):
        """Return the Quadrature-element function space of the given value shape (cached).

        Args:
            shape: () for scalars, (n,) for vectors, (n, m, ...) for tensors.
        """
        shape = tuple(int(n) for n in shape)
        if shape not in self._spaces:
            element = FiniteElement("Quadrature", self.mesh.ufl_cell(), degree=self.degree,
                                    quad_scheme=self.scheme)
            if len(shape) == 1:
                element = VectorElement(element, dim=shape[0])
            elif len(shape) > 1:
                element = TensorElement(element, shape=shape)
            self._spaces[shape] = FunctionSpace(self.mesh, element)
        return self._spaces[shape]

    @property
    def measure(self):
        """The dx measure whose quadrature points are this space's nodes."""
        return dx(degree=self.degree, scheme=self.scheme)

    def __repr__(self):
        """Short description for logs and error messages."""
        return "PointSpace(degree=" + str(self.degree) + ", scheme=" + repr(self.scheme) + ")"


def point_space(mesh, degree, scheme='default'):
    """Return the shared PointSpace of (mesh, degree, scheme).

    Sharing matters: operators built on the same rule then share function spaces (and Firedrake's
    compiled kernels for them).
    """
    per_mesh = _POINT_SPACES.setdefault(mesh, {})
    key = (int(degree), str(scheme))
    if key not in per_mesh:
        per_mesh[key] = PointSpace(mesh, *key)
    return per_mesh[key]


def get_point_space(spaces, lump_mass, degree=None):
    """Return the PointSpace matching DIMSWE's physics measure for these spaces.

    Args:
        spaces: the DIMSWE spaces (DeRhamComplex): mesh, order, family and CG are used.
        lump_mass: spatial-discretization.lump_mass.
        degree: quadrature degree; default 2 * order + 2 (as threewayphysics.quadrature_degree).
            Not allowed with lump_mass, whose rule is fixed by the CG degree.

    Returns:
        PointSpace whose measure is the same rule as the physics measure.
    """
    if lump_mass:
        if spaces.family != 'Q':
            raise ValueError("lump_mass point spaces need family Q (the GLL rule), not " + str(spaces.family))
        cg_degree = ufl_attribute(spaces.CG.ufl_element(), 'degree')
        if degree is not None and int(degree) != int(cg_degree):
            raise ValueError("with lump_mass the point space uses the GLL rule of the CG degree ("
                             + str(cg_degree) + "); a quadrature degree of " + str(degree) + " cannot be set")
        return point_space(spaces.mesh, cg_degree, 'KMV')
    if degree is None:
        degree = 2 * spaces.order + 2
    return point_space(spaces.mesh, degree, 'default')
