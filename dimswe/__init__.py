"""DIMSWE: Data-Integrated Moist thermal Shallow Water simulation and optimization package.

This package provides Firedrake-based tools for simulating and optimizing neutral and charged
viscous fluids using geometric mechanics formulations (Poisson brackets, metric brackets,
Hamiltonians, entropies). The three supported formulations are CF (curl-form, H(div) velocity),
LP (Lie-Poisson, DG momentum), and H1 (curl-form, CG/H1 velocity and densities). The advection
model (``dimswe.advection``) transports differential forms by a prescribed velocity with the same
operators; elliptic Hodge Laplacian problems are in ``dimswe.elliptic``. Time stepping
uses explicit RK or composed LieSplit schemes with built-in adjoint, tangent-linear, and
second-order adjoint steps. PDE-constrained optimization uses scipy routines driven by the
discrete adjoint.

Main entry points: ``run_model.py`` (simulation runner), ``models.get_model`` (builds the model
selected by the cfg), ``initial_conditions.get_advdens_initcond`` (IC factory), and the bracket /
Hamiltonian classes in ``poisson_brackets``, ``metric_brackets``, and ``hamiltonians``.

This module re-exports most submodules with ``from .x import *``.
"""
from .diagnostics import *
from .dissipation import *
from .dynamics import *
from .entropies import *
from .hamiltonians import *
from .initial_conditions import *
from .logger import *
from .meshes import *
from .metric_brackets import *
from .models import *
from .numpy_helpers import *
from .operators import *
from .optimize_common import *
from .optimize_scipy import *
from .output import *
from .parameters import *
from .parameters import *
from .physics import *
from .poisson_brackets import *
from .statistics import *
from .timestepping import *
from .transport_operators import *
from .ufl_helpers import *
from .variables import *
