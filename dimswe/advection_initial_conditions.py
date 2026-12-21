"""Initial conditions and exact solutions of the advection model (TODO-advection-model §1.5, §4.4).

Every initial condition provides, as UFL expressions in the time Constant t,

- the velocity 'u' (a dim-vector; a scalar in 1D),
- the value of every advected quantity of ``model.quantities``,

through ``get_value(mesh, t)``, and the exact solution, where one is known, through
``exact(mesh, t)`` (None otherwise). For the ICs with an exact solution, get_value(mesh, t) is
that solution at time t, so it also serves as exact inflow data on natural faces.

Quantity values are a scalar *profile* (gaussian, cosine bell, slotted cylinder or constant, see
PROFILES) times the constant form that shapes the quantity (QuantitySpec.base_proxy: 1 for
0-forms and densities, the proxy of dx^I for k-forms of intermediate degree, the direction of a
covector-valued form).

Exact solutions of affine flows. For a velocity u(t, x) = alpha(t) A_0 (x - c(t)) + c'(t), with a
constant matrix A_0, an amplitude alpha(t) (with beta(t) = int_0^t alpha) and a centre path
c(t) = c_0 + v t, the relative position z = x - c(t) obeys z' = alpha(t) A_0 z, so the flow map is
affine and the solution is the pull-back of the initial form by the back-traced point
y = c_0 + G(t) (x - c(t)), G(t) = exp(-beta(t) A_0), for any A_0. The proxies transform as

======================  ===============================================
proxy kind              exact solution a(t, x)
======================  ===============================================
scalar (0-form)         a_0(y)
density (n-form)        det(G) a_0(y)
covector (Hcurl)        G^T a_0(y)
flux (Hdiv)             det(G) G^{-1} a_0(y)
cv (covector n-form)    det(G) G^T a_0(y)
======================  ===============================================

with a_0 = profile * base proxy. For rotations G is orthogonal with det G = 1, so every vector
proxy rotates: R(t) a_0(y). The exact solutions are checked against the strong equation in
tests/unit/test_advection_initial_conditions.py, not trusted.

The initial conditions (``initial-conditions.name``):

- 'advection-translation': constant velocity u0 * direction (1D/2D/3D), on periodic or bounded
  meshes. Along periodic directions the profiles are periodic (Profile), so the shifted profile is
  the exact solution there.
- 'advection-rotation': solid-body rotation about the domain centre (2D, or 3D about an axis),
  with a time-dependent amplitude and a moving centre.
- 'advection-affine': uniform strain or simple shear about the domain centre, with an amplitude.
- 'advection-deformation': the time-dependent swirling flow of LeVeque (2D), exact at t = T only.
- 'advection-compression': a divergent, steady flow (1D/2D), without an exact solution.
"""
import math

import ufl
from firedrake import Constant, SpatialCoordinate, as_matrix, as_vector, cos, dot, exp, pi, sin, sqrt
from ufl import as_ufl
from ufl.corealg.map_dag import map_expr_dag
from ufl.corealg.multifunction import MultiFunction

from .advection_config import AdvectionConfig, mesh_dimension
from .initial_conditions import IC

# Names of the advection initial conditions.
ADVECTION_ICS = ('advection-translation', 'advection-rotation', 'advection-affine', 'advection-deformation',
                 'advection-compression')
# Scalar profiles of the quantities.
PROFILES = ('gaussian', 'cosine-bell', 'slotted-cylinder', 'constant')
# Time-dependent amplitudes alpha(t) of the affine flows (TODO-advection-model §1.5).
AMPLITUDES = ('constant', 'cosine', 'ramp')
# Affine flows of 'advection-affine'.
AFFINE_FLOWS = ('strain', 'shear')
# Default domain: the unit box.
DEFAULT_LENGTHS = (1.0, 1.0, 1.0)
# Default rotation axis in 3D: tilted, so every component (and both 3D vector proxies) move.
DEFAULT_AXIS = (1.0, 1.0, 1.0)


class _VariableStripper(MultiFunction):
    """Replace every ufl.variable node by its expression (see strip_variables)."""
    expr = MultiFunction.reuse_if_untouched

    def variable(self, o, expression, label):
        """A Variable is its (processed) expression."""
        return expression


def strip_variables(expr):
    """expr with every ufl.variable node replaced by its expression.

    The exact solutions are differentiated in time with ufl.diff with respect to a ufl.variable
    wrapping the time Constant. ufl.replace only substitutes terminals, so it cannot remove the
    variable; this does, leaving an expression in the Constant itself, ready to be assembled.
    """
    return map_expr_dag(_VariableStripper(), as_ufl(expr))


def time_derivative(expr, t):
    """d expr / dt for the time Constant t (any UFL expression in t), with the derivatives expanded.

    The Constant is wrapped in a ufl.variable for ufl.diff, and the result is stripped of the
    variable again (strip_variables).
    """
    from ufl.algorithms import expand_derivatives
    variable = ufl.variable(t)
    substituted = ufl.replace(as_ufl(expr), {t: variable})
    return strip_variables(expand_derivatives(ufl.diff(substituted, variable)))


def _domain_zero(reference):
    """A zero that keeps the domain of reference (a UFL expression on the mesh).

    UFL simplifies 0 * expr to a domain-free Zero, and derivatives of a domain-free expression
    (expr.dx(i), grad) cannot be built, because UFL cannot find its geometric dimension. The
    difference reference - reference is not simplified, so it stays on the mesh.
    """
    return reference - reference


def _has_domain(expr):
    """True if the UFL expression lives on a mesh (has a domain)."""
    from ufl.domain import extract_domains
    return bool(extract_domains(as_ufl(expr)))


def _vector(values):
    """as_vector of a list of UFL expressions or numbers, with every component on the mesh.

    Components without a domain (literal zeros from zero matrix entries or zero proxy
    components, or numbers) are shifted by a zero that carries the domain of another component
    (_domain_zero), so that the vector can be differentiated componentwise (curl, grad, .dx).
    """
    from ufl.domain import extract_domains
    values = [as_ufl(value) for value in values]
    reference = next((value for value in values if _has_domain(value)), None)
    if reference is not None:
        # a zero built from the mesh coordinate, not from reference: it must not depend on t (or
        # on anything else reference contains), so that ufl.diff in t still sees a steady component
        zero = _domain_zero(ufl.SpatialCoordinate(extract_domains(reference)[0])[0])
        values = [value if _has_domain(value) else value + zero for value in values]
    return as_vector(values)


def _scalar(value):
    """A cfg number as a float, or a UFL expression unchanged.

    IC-parameter optimization (dimswe.optimize_common.ParametricInitialCondition) replaces numeric
    initial-conditions keys by R-space Functions; those must stay symbolic so that the initial
    condition can be differentiated with respect to them.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return value


def _numbers(value, n, key, default):
    """A list of n floats from the cfg value (a number is broadcast; None gives default)."""
    if value is None:
        value = default
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [float(value)] * n
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError("initial-conditions." + key + " must be a number or a list of " + str(n)
                         + " numbers, got " + repr(value))
    return [float(entry) for entry in value]


# ---------------------------------------------------------------------------------------------
# Amplitudes alpha(t) and their integrals beta(t)
# ---------------------------------------------------------------------------------------------

class Amplitude:
    """Time-dependent amplitude alpha(t) of an affine flow, with beta(t) = int_0^t alpha.

    Args:
        kind: 'constant' (alpha = 1), 'cosine' (alpha = cos(2 pi t / T), a reversing flow that
            returns to the initial state at t = T) or 'ramp' (alpha = t / T).
        period: the period or time scale T (> 0).
    """

    def __init__(self, kind='constant', period=1.0):
        if kind not in AMPLITUDES:
            raise ValueError("initial-conditions.amplitude must be one of " + str(list(AMPLITUDES)) + ", got "
                             + repr(kind))
        if not period > 0:
            raise ValueError("initial-conditions.period must be positive, got " + repr(period))
        self.kind = kind
        self.period = float(period)

    @property
    def is_constant(self):
        """True if alpha does not depend on t."""
        return self.kind == 'constant'

    def alpha(self, t):
        """alpha(t) (a UFL expression, or 1.0 for the constant amplitude)."""
        if self.kind == 'constant':
            return 1.0
        if self.kind == 'cosine':
            return cos(2 * pi * t / self.period)
        return t / self.period

    def beta(self, t):
        """beta(t) = int_0^t alpha(s) ds."""
        if self.kind == 'constant':
            return t
        if self.kind == 'cosine':
            return self.period / (2 * pi) * sin(2 * pi * t / self.period)
        return t * t / (2 * self.period)


# ---------------------------------------------------------------------------------------------
# Affine flows: matrices, exponentials, back-traced points and the proxy transformations
# ---------------------------------------------------------------------------------------------

def rotation_generator(dim, omega, axis=None):
    """The skew matrix A_0 of a rotation with angular velocity omega (2D; 3D about axis), as nested lists."""
    if dim == 2:
        return [[0.0, -omega], [omega, 0.0]]
    n = _unit(axis if axis is not None else DEFAULT_AXIS)
    # K v = n x v
    return [[0.0, -omega * n[2], omega * n[1]],
            [omega * n[2], 0.0, -omega * n[0]],
            [-omega * n[1], omega * n[0], 0.0]]


def _unit(axis):
    """The unit vector of a nonzero 3D axis."""
    if len(axis) != 3:
        raise ValueError("initial-conditions.axis must have 3 components, got " + repr(axis))
    norm = math.sqrt(sum(float(a) ** 2 for a in axis))
    if norm == 0:
        raise ValueError("initial-conditions.axis must be nonzero")
    return [float(a) / norm for a in axis]


class AffineFlow:
    """Affine velocity u = alpha(t) A_0 (x - c(t)) + c'(t) and its exact flow (TODO-advection-model §1.5).

    Args:
        kind: 'rotation' (A_0 skew), 'strain' (A_0 diagonal) or 'shear' (A_0 = gamma e_0 e_1^T,
            nilpotent); it picks the closed form of exp(s A_0).
        generator: A_0 as nested lists of floats (dim x dim).
        center: the centre c_0 (a list of dim floats).
        amplitude: an Amplitude.
        translation: the centre velocity v (c(t) = c_0 + v t), exact for any A_0 and amplitude
            (the relative position x - c(t) follows the flow of alpha(t) A_0). None or zero: a
            fixed centre.
        axis_angular_velocity: for 3D rotations, (unit axis, omega), so that the Rodrigues formula
            can be used for exp(s A_0).
    """

    def __init__(self, kind, generator, center, amplitude, translation=None, axis_angular_velocity=None):
        self.kind = kind
        self.generator = [list(map(float, row)) for row in generator]
        self.dim = len(self.generator)
        self.center = [float(c) for c in center]
        self.amplitude = amplitude
        self.translation = None
        # A_0 v: the part of the velocity that the moving centre makes time-dependent
        self.generator_translation = [0.0] * self.dim
        if translation is not None and any(float(v) != 0 for v in translation):
            self.translation = [float(v) for v in translation]
            Av = [sum(self.generator[i][j] * self.translation[j] for j in range(self.dim)) for i in range(self.dim)]
            scale = max(abs(a) for row in self.generator for a in row) * max(abs(v) for v in self.translation)
            # A_0 v = 0 (a 3D rotation translated along its axis: a steady helix) is set exactly to zero,
            # so that the velocity is recognized as steady (velocity_mode: auto)
            if max(abs(a) for a in Av) > 1e-12 * max(scale, 1e-300):
                self.generator_translation = Av
        self.axis_angular_velocity = axis_angular_velocity

    def centre(self, t):
        """c(t) = c_0 + v t (as a list of UFL expressions / floats)."""
        if self.translation is None:
            return list(self.center)
        return [c + v * t for c, v in zip(self.center, self.translation)]

    def velocity(self, X, t):
        """u(t, X) = alpha(t) A_0 (X - c(t)) + v, as a UFL vector (a scalar in 1D).

        Written as alpha (A_0 (X - c_0) - t A_0 v) + v, with the t A_0 v term left out when
        A_0 v = 0, so that a steady velocity has no t in it.
        """
        alpha = self.amplitude.alpha(t)
        rel = [X[i] - self.center[i] for i in range(self.dim)]
        u = []
        for i in range(self.dim):
            value = sum(self.generator[i][j] * rel[j] for j in range(self.dim))
            if self.generator_translation[i] != 0:
                value = value - t * self.generator_translation[i]
            value = value * alpha
            if self.translation is not None:
                value = value + self.translation[i]
            u.append(value)
        if self.dim == 1:
            return u[0]
        # (components with zero rows of A_0 are shifted onto the mesh by _vector)
        return _vector(u)

    def exponential(self, s):
        """exp(s A_0) as nested lists of UFL expressions (closed form per flow kind)."""
        dim = self.dim
        A = self.generator
        identity = [[1.0 if i == j else 0.0 for j in range(dim)] for i in range(dim)]
        if self.kind == 'strain':
            return [[exp(s * A[i][i]) if i == j else 0.0 for j in range(dim)] for i in range(dim)]
        if self.kind == 'shear':
            return [[identity[i][j] + s * A[i][j] for j in range(dim)] for i in range(dim)]
        # rotation
        if dim == 2:
            theta = s * A[1][0]
            return [[cos(theta), -sin(theta)], [sin(theta), cos(theta)]]
        n, omega = self.axis_angular_velocity
        theta = s * omega
        K = [[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]]
        K2 = [[sum(K[i][k] * K[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        # Rodrigues: exp(theta K) = I + sin(theta) K + (1 - cos(theta)) K^2
        return [[identity[i][j] + sin(theta) * K[i][j] + (1 - cos(theta)) * K2[i][j] for j in range(3)]
                for i in range(3)]

    def forward_map(self, t):
        """F(t) = exp(beta(t) A_0), the Jacobian of the flow map."""
        return self.exponential(self.amplitude.beta(t))

    def backward_map(self, t):
        """G(t) = F(t)^{-1} = exp(-beta(t) A_0), the Jacobian of the back-tracing map."""
        return self.exponential(-self.amplitude.beta(t))

    def back_trace(self, X, t):
        """y = c_0 + G(t) (X - c(t)), the initial position of the point at X at time t (a list)."""
        G = self.backward_map(t)
        c = self.centre(t)
        rel = [X[i] - c[i] for i in range(self.dim)]
        return [self.center[i] + sum(G[i][j] * rel[j] for j in range(self.dim)) for i in range(self.dim)]

    def transform(self, kind, value, t):
        """The exact solution of a quantity from its initial value value = a_0(y) (see the module table).

        kind is a QuantitySpec.proxy_kind; value a UFL scalar or vector (a scalar in 1D).
        """
        dim = self.dim
        if kind == 'scalar':
            return value
        G = self.backward_map(t)
        detG = _det(G)
        if dim == 1:
            # 1D quantities: 0-forms (handled above), densities and covector-valued 1-forms
            if kind == 'density':
                return detG * value
            if kind == 'cv':
                return detG * G[0][0] * value
            raise ValueError("1D quantities are scalars or densities (or CV), not " + kind)
        if kind == 'density':
            return detG * value
        if kind == 'covector':
            return _matvec(_transpose(G), value)
        if kind == 'flux':
            # det(G) G^{-1} = det(G) F
            return detG * _matvec(self.forward_map(t), value)
        if kind == 'cv':
            return detG * _matvec(_transpose(G), value)
        raise ValueError("unknown proxy kind " + repr(kind))


def _det(M):
    """Determinant of a 1x1, 2x2 or 3x3 nested-list matrix of UFL expressions."""
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
            - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))


def _transpose(M):
    """Transpose of a nested-list matrix."""
    return [list(row) for row in zip(*M)]


def _matvec(M, value):
    """M value for a nested-list matrix and a UFL vector, as a UFL vector."""
    n = len(M)
    return _vector([sum(M[i][j] * value[j] for j in range(n)) for i in range(n)])


def as_ufl_matrix(M):
    """A nested-list matrix as a UFL matrix (for tests and diagnostics)."""
    return as_matrix([[as_ufl(entry) for entry in row] for row in M])


# ---------------------------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------------------------

class Profile:
    """A scalar profile f(X) of the coordinates (X: a list of UFL coordinate expressions).

    Along a periodic direction i (periods[i] = L) the distance d = X_i - c_i is replaced by the
    smooth periodic distance (L / pi) sin(pi d / L), so the profile is L-periodic (and smooth across
    the periodic boundary); this is what makes the shifted profile an exact solution of the
    translation on a periodic mesh. It is the ordinary distance up to O(d^3 / L^2).

    Args:
        kind: 'gaussian' (amplitude exp(-abs(X - c)^2 / w^2)), 'cosine-bell' (amplitude
            (1 + cos(pi r / w)) / 2 for r < w, C1), 'slotted-cylinder' (amplitude inside the disk /
            ball of radius w around c, except a slot of width w/3 through c, discontinuous) or
            'constant' (amplitude).
        center: the centre c (a list of dim floats).
        width: w (> 0).
        amplitude: the peak value.
        background: a constant added everywhere (so densities can be kept positive).
        periods: per direction, the period L of a periodic direction or None (default: none).
    """

    def __init__(self, kind, center, width, amplitude=1.0, background=0.0, periods=None):
        if kind not in PROFILES:
            raise ValueError("unknown advection profile " + repr(kind) + " (allowed: " + str(list(PROFILES)) + ")")
        if isinstance(width, (int, float)) and not width > 0:
            raise ValueError("initial-conditions.width must be positive, got " + repr(width))
        self.kind = kind
        # numbers or UFL expressions (symbolic IC parameters, see _scalar)
        self.center = [_scalar(c) for c in center]
        self.width = _scalar(width)
        self.amplitude = _scalar(amplitude)
        self.background = _scalar(background)
        self.periods = list(periods) if periods is not None else [None] * len(self.center)

    def _offset(self, X, i):
        """X_i - c_i, or its periodic version (L / pi) sin(pi (X_i - c_i) / L) along a periodic direction."""
        d = X[i] - self.center[i]
        L = self.periods[i]
        if L is None:
            return d
        return (L / math.pi) * sin(pi * d / L)

    def __call__(self, X):
        """f(X) as a UFL expression."""
        dim = len(self.center)
        offsets = [self._offset(X, i) for i in range(dim)]
        r2 = sum(d * d for d in offsets)
        w = self.width
        if self.kind == 'constant':
            # 1 on the mesh, so that the profile can be differentiated
            shape = 1.0 + _domain_zero(X[0])
        elif self.kind == 'gaussian':
            shape = exp(-r2 / (w * w))
        elif self.kind == 'cosine-bell':
            r = sqrt(r2 + 1e-300)
            shape = ufl.conditional(ufl.lt(r, w), 0.5 * (1 + cos(pi * r / w)), 0.0)
        else:
            inside = ufl.lt(r2, w * w)
            if dim == 1:
                slot = ufl.lt(abs(offsets[0]), w / 6)
            else:
                # the slot: a strip of width w/3 along the last axis, through the centre, open at one end
                # (along periodic directions in terms of the periodic offsets)
                slot = ufl.And(ufl.lt(abs(offsets[0]), w / 6), ufl.gt(offsets[dim - 1], -w / 2))
            shape = ufl.conditional(ufl.And(inside, ufl.Not(slot)), 1.0, 0.0)
        return self.background + self.amplitude * shape


# ---------------------------------------------------------------------------------------------
# Initial conditions
# ---------------------------------------------------------------------------------------------

class AdvectionIC(IC):
    """Base class of the advection initial conditions.

    Reads parameters['model'] (the quantities, through AdvectionConfig) and
    parameters['initial-conditions']:

    - profiles: {quantity: profile kind} (default 'gaussian' for every quantity);
    - Lx, Ly, Lz: the domain lengths (default 1). With the centre (xc, yc) = (Lx/2, Ly/2) that
      this IC sets, every built-in box mesh (bounded or periodic line/rectangle, and boxes, see
      dimswe.meshes.get_domain_bounds) occupies [0, Lx] x [0, Ly] x [0, Lz], with the centre
      domain_center;
    - centers: {quantity: [x, y, z]} profile centres (default: offset from the domain centre by
      a quarter of the length along x, so the solution moves under rotations);
    - width: the profile width relative to the smallest length (default 1/8);
    - profiles are periodic along the periodic directions of the mesh (see Profile);
    - amplitude_value, background: the profile peak (default 1) and background (default 0 for
      0-forms and vector proxies, 1 for densities and CV forms);
    - cx, cy, cz: an offset added to every profile centre (default 0), the top-level numeric
      parameters for IC-parameter optimization (with width and amplitude_value, which also stay
      symbolic there).

    Subclasses implement velocity(X, t) and, where known, exact_value(spec, X, t).
    """

    has_exact_solution = False

    def __init__(self, parameters, mesh=None):
        self.parameters = parameters
        ics = parameters['initial-conditions']
        dim = mesh_dimension(parameters, mesh)
        if dim is None:
            raise ValueError("the advection initial conditions need a built-in mesh type (or a loaded mesh)")
        self.dim = dim
        self.config = AdvectionConfig.from_parameters(parameters, dim)
        self.t0 = float(ics.get('t0', 0.0))
        lengths = [float(ics.get(key, default)) for key, default in zip(('Lx', 'Ly', 'Lz'), DEFAULT_LENGTHS)]
        self.Lx, self.Ly, self.Lz = lengths
        self.lengths = lengths[:dim]
        # centres of bounded line/rectangle meshes (dimswe.meshes.get_domain_bounds)
        self.xc, self.yc, self.zc = self.Lx / 2, self.Ly / 2, self.Lz / 2
        from .meshes import get_mesh_spec, get_periodic_directions
        spec = get_mesh_spec(parameters['mesh']['type'])
        # 'box' meshes occupy [0, L]^dim (with the centre set below); 'radial' ones (unit disk,
        # annulus, unit ball) are centred at the origin; other topologies are not supported
        self.topology = 'box' if spec is None else spec.topology
        if self.topology not in ('box', 'radial'):
            raise ValueError("the advection model needs a box or radial (disk, annulus, ball) mesh, not "
                             + repr(parameters['mesh']['type']))
        if mesh is not None and getattr(mesh, 'periodic_directions', None) is not None:
            self.periodic = tuple(mesh.periodic_directions)
        else:
            self.periodic = tuple(get_periodic_directions(parameters['mesh']))
        self._read_profiles(ics)

    def domain_center(self):
        """The centre of the domain: (L_i / 2) for box meshes (see the class doc), the origin for radial ones."""
        if self.topology == 'radial':
            return [0.0] * self.dim
        return [self.Lx / 2, self.Ly / 2, self.Lz / 2][:self.dim]

    def _read_profiles(self, ics):
        """Build the Profile of every quantity from the cfg."""
        kinds = ics.get('profiles') or {}
        if not isinstance(kinds, dict):
            raise ValueError("initial-conditions.profiles must be a mapping quantity -> profile")
        unknown = [name for name in kinds if name not in self.config.names]
        if unknown:
            raise ValueError("initial-conditions.profiles refers to unknown quantities " + str(unknown))
        centers = ics.get('centers') or {}
        if not isinstance(centers, dict):
            raise ValueError("initial-conditions.centers must be a mapping quantity -> centre")
        width = _scalar(ics.get('width', 0.125)) * min(self.lengths)
        amplitude = _scalar(ics.get('amplitude_value', 1.0))
        background = ics.get('background')
        offset = [_scalar(ics.get(key, 0.0)) for key in ('cx', 'cy', 'cz')[:self.dim]]
        default_center = self.domain_center()
        if self.dim > 1:
            # off-centre, so that the profiles move under rotations
            default_center[0] = default_center[0] + 0.25 * self.lengths[0]
        self.profiles = {}
        for spec in self.config.quantities:
            center = _numbers(centers.get(spec.name), self.dim, 'centers.' + spec.name, default_center)
            center = [c + o for c, o in zip(center, offset)]
            value = background
            if value is None:
                value = 1.0 if spec.proxy_kind in ('density', 'cv') else 0.0
            periods = [self.lengths[i] if ('x', 'y', 'z')[i] in self.periodic else None for i in range(self.dim)]
            self.profiles[spec.name] = Profile(kinds.get(spec.name, 'gaussian'), center, width, amplitude, _scalar(value),
                                               periods)

    def set_params(self, parameters):
        """Rebuild the profiles from new initial-condition parameters (IC-parameter optimization).

        The velocity parameters stay those of construction (TODO-advection-model §4.4).
        """
        self.parameters = parameters
        self._read_profiles(parameters['initial-conditions'])

    def initial_value(self, spec, X):
        """a_0(X) = profile(X) * base proxy of spec (a UFL scalar or vector, every component on the mesh)."""
        profile = self.profiles[spec.name](X)
        base = spec.base_proxy()
        if isinstance(base, tuple):
            return _vector([b * profile for b in base])
        return base * profile

    def velocity(self, X, t):
        """The velocity at (t, X); implemented by the subclasses."""
        raise NotImplementedError

    def exact_times(self):
        """The times at which exact() is the exact solution: None for every time (or no exact solution)."""
        return None

    def velocity_time_scale(self):
        """The time scale over which the velocity changes (its period); None for a steady velocity's IC default."""
        return getattr(self, 'period', None)

    def velocity_sample_times(self, n):
        """n times over one velocity period from t0 (just t0 without a period), for wave-speed estimates."""
        period = self.velocity_time_scale()
        if period is None or n <= 1:
            return [self.t0]
        return [self.t0 + period * i / (n - 1) for i in range(n)]

    def exact_value(self, spec, X, t):
        """The exact solution of spec at (t, X), or None if unknown; implemented by subclasses."""
        return None

    def get_value(self, mesh, t):
        """{'u': velocity, <quantity>: value at time t}.

        With an exact solution the quantities take its value at t, so the same expressions are
        exact inflow data on natural faces (TODO-advection-model §1.4). Without one they are the
        initial values, which are only the solution at t = t0 (inflow data: the initial value).
        """
        X = list(SpatialCoordinate(mesh))
        values = {'u': self.velocity(X, t)}
        for spec in self.config.quantities:
            exact = self.exact_value(spec, X, t) if self.has_exact_solution else None
            values[spec.name] = self.initial_value(spec, X) if exact is None else exact
        return values

    def exact(self, mesh, t):
        """{<quantity>: exact solution at t} where known, else None."""
        if not self.has_exact_solution:
            return None
        X = list(SpatialCoordinate(mesh))
        values = {spec.name: self.exact_value(spec, X, t) for spec in self.config.quantities}
        if any(value is None for value in values.values()):
            return None
        return values

    def velocity_is_steady(self, mesh):
        """True if the velocity does not depend on t (checked with ufl.diff, as velocity_mode: auto)."""
        from ufl.classes import Zero
        t = Constant(0.0)
        u = as_ufl(self.velocity(list(SpatialCoordinate(mesh)), t))
        # component by component, so the check does not rely on UFL collapsing a tensor of zeros
        components = [u] if len(u.ufl_shape) == 0 else [u[i] for i in range(u.ufl_shape[0])]
        return all(isinstance(time_derivative(component, t), Zero) for component in components)


class TranslationIC(AdvectionIC):
    """'advection-translation': constant velocity u = u0 * direction, exact a_0(X - u t).

    Cfg (initial-conditions): u0 (default 1), direction (default e_x; normalized). The profiles
    are periodic along the periodic directions, so the plain shift is exact on periodic meshes as
    well as on bounded ones (where it is also the exact inflow data).
    """

    has_exact_solution = True

    def __init__(self, parameters, mesh=None):
        AdvectionIC.__init__(self, parameters, mesh)
        ics = parameters['initial-conditions']
        u0 = float(ics.get('u0', 1.0))
        direction = _numbers(ics.get('direction'), self.dim, 'direction', [1.0] + [0.0] * (self.dim - 1))
        norm = math.sqrt(sum(d * d for d in direction))
        if norm == 0:
            raise ValueError("initial-conditions.direction must be nonzero")
        self.speed = [u0 * d / norm for d in direction]

    def velocity(self, X, t):
        """The constant velocity (a UFL scalar in 1D)."""
        # constants on the mesh (0 * X would simplify to a domain-free zero), so that the velocity
        # can be differentiated (grad u in the CV transport and in the tests)
        zero = _domain_zero(X[0])
        if self.dim == 1:
            return self.speed[0] + zero
        return _vector([s + zero for s in self.speed])

    def exact_value(self, spec, X, t):
        """a_0(X - u t): every proxy is unchanged by a constant translation (G = I)."""
        return self.initial_value(spec, [X[i] - self.speed[i] * t for i in range(self.dim)])


class AffineFlowIC(AdvectionIC):
    """Common part of the rotation and affine ICs: an AffineFlow about the domain centre."""

    has_exact_solution = True

    def __init__(self, parameters, mesh=None):
        AdvectionIC.__init__(self, parameters, mesh)
        if self.periodic:
            # rotations, strain and shear do not map a periodic box onto itself, so their exact
            # solutions are only valid on bounded meshes (with exact natural inflow data)
            raise ValueError(parameters['initial-conditions']['name'] + " needs a bounded mesh (natural faces with "
                             "exact inflow data); the mesh is periodic in " + str(list(self.periodic)))
        ics = parameters['initial-conditions']
        self.period = float(ics.get('period', 1.0))
        self.amplitude = Amplitude(ics.get('amplitude', 'constant') or 'constant', self.period)
        self.flow = self.build_flow(ics)

    def build_flow(self, ics):
        """The AffineFlow of the IC; implemented by subclasses."""
        raise NotImplementedError

    def velocity(self, X, t):
        """u(t, X) of the flow."""
        return self.flow.velocity(X, t)

    def exact_value(self, spec, X, t):
        """The pull-back of the initial value along the affine flow (module table)."""
        y = self.flow.back_trace(X, t)
        return self.flow.transform(spec.proxy_kind, self.initial_value(spec, y), t)


class RotationIC(AffineFlowIC):
    """'advection-rotation': solid-body rotation about the domain centre (2D, or 3D about axis).

    Cfg (initial-conditions): period T (default 1; omega = 2 pi / T), axis (3D, default
    (1, 1, 1)), amplitude (constant | cosine | ramp), translation_velocity v (the centre moves
    as c(t) = c_0 + v t; in 3D with v parallel to the axis the velocity is steady, a helix).
    """

    def build_flow(self, ics):
        """The rotation AffineFlow."""
        if self.dim not in (2, 3):
            raise ValueError("advection-rotation needs a 2D or 3D mesh")
        omega = 2 * math.pi / self.period
        axis = _unit(ics.get('axis') or DEFAULT_AXIS) if self.dim == 3 else None
        generator = rotation_generator(self.dim, omega, axis)
        translation = ics.get('translation_velocity')
        if translation is not None:
            translation = _numbers(translation, self.dim, 'translation_velocity', [0.0] * self.dim)
        return AffineFlow('rotation', generator, self.domain_center(), self.amplitude, translation,
                          axis_angular_velocity=(axis, omega) if self.dim == 3 else None)


class AffineIC(AffineFlowIC):
    """'advection-affine': uniform strain or simple shear about the domain centre.

    Cfg (initial-conditions): flow ('strain' | 'shear', default 'shear'), lambdas (strain rates,
    default (1, -1, 0)[:dim]; a nonzero sum makes the flow divergent), gamma (shear rate,
    default 1; u_0 = gamma (y - c_y)), amplitude (constant | cosine | ramp), period, and
    translation_velocity (a moving centre, as for the rotation).
    """

    def build_flow(self, ics):
        """The strain or shear AffineFlow."""
        if self.dim not in (2, 3):
            raise ValueError("advection-affine needs a 2D or 3D mesh")
        kind = ics.get('flow', 'shear') or 'shear'
        if kind not in AFFINE_FLOWS:
            raise ValueError("initial-conditions.flow must be one of " + str(list(AFFINE_FLOWS)) + ", got " + repr(kind))
        dim = self.dim
        if kind == 'strain':
            lambdas = _numbers(ics.get('lambdas'), dim, 'lambdas', [1.0, -1.0, 0.0][:dim])
            generator = [[lambdas[i] if i == j else 0.0 for j in range(dim)] for i in range(dim)]
        else:
            gamma = float(ics.get('gamma', 1.0))
            generator = [[gamma if (i, j) == (0, 1) else 0.0 for j in range(dim)] for i in range(dim)]
        translation = ics.get('translation_velocity')
        if translation is not None:
            translation = _numbers(translation, dim, 'translation_velocity', [0.0] * dim)
        return AffineFlow(kind, generator, self.domain_center(), self.amplitude, translation)


class DeformationIC(AdvectionIC):
    """'advection-deformation': the swirling flow u0 sin^2(pi x) sin(2 pi y) cos(pi t / T) (2D).

    u = u0 cos(pi t / T) (sin^2(pi x) sin(2 pi y), -sin^2(pi y) sin(2 pi x)) on the unit square
    (LeVeque), divergence-free and time-dependent. The exact solution is only known at t = T,
    where it equals the initial state; exact(mesh, t) returns the initial state (callers compare
    at t = T only, see exact_times).
    """

    def __init__(self, parameters, mesh=None):
        AdvectionIC.__init__(self, parameters, mesh)
        if self.dim != 2:
            raise ValueError("advection-deformation needs a 2D mesh")
        ics = parameters['initial-conditions']
        self.u0 = float(ics.get('u0', 1.0))
        self.period = float(ics.get('period', 1.0))

    def velocity(self, X, t):
        """The swirling velocity, scaled to the domain lengths."""
        x, y = X[0] / self.Lx, X[1] / self.Ly
        scale = self.u0 * cos(pi * t / self.period)
        return _vector([scale * self.Lx * sin(pi * x) ** 2 * sin(2 * pi * y),
                        -scale * self.Ly * sin(pi * y) ** 2 * sin(2 * pi * x)])

    def exact_times(self):
        """The times at which the exact solution is known: t0 and t0 + T."""
        return (self.t0, self.t0 + self.period)

    def exact(self, mesh, t):
        """The initial state, which is the exact solution at the times of exact_times."""
        X = list(SpatialCoordinate(mesh))
        return {spec.name: self.initial_value(spec, X) for spec in self.config.quantities}


class CompressionIC(AdvectionIC):
    """'advection-compression': the divergent steady flow u = u0 sin(2 pi x / Lx) e_x (1D/2D).

    There is no exact solution; the case shows that densities keep their total while the total of
    a 0-form changes (d/dt int a = int a div u).
    """

    def __init__(self, parameters, mesh=None):
        AdvectionIC.__init__(self, parameters, mesh)
        if self.dim not in (1, 2):
            raise ValueError("advection-compression needs a 1D or 2D mesh")
        self.u0 = float(parameters['initial-conditions'].get('u0', 1.0))

    def velocity(self, X, t):
        """u0 sin(2 pi x / Lx) e_x."""
        ux = self.u0 * sin(2 * pi * X[0] / self.Lx)
        if self.dim == 1:
            return ux
        return _vector([ux] + [0.0] * (self.dim - 1))


ADVECTION_IC_CLASSES = {'advection-translation': TranslationIC, 'advection-rotation': RotationIC,
                        'advection-affine': AffineIC, 'advection-deformation': DeformationIC,
                        'advection-compression': CompressionIC}


def get_advection_initcond(parameters, mesh=None):
    """The advection initial condition named by parameters['initial-conditions']['name'].

    mesh: optional, to read the dimension of a loaded mesh ('file' meshes).

    Raises:
        ValueError: an unknown name, or invalid quantities / IC parameters.
    """
    name = parameters['initial-conditions'].get('name')
    if name not in ADVECTION_IC_CLASSES:
        raise ValueError("unknown advection initial condition " + repr(name) + " (allowed: "
                         + str(list(ADVECTION_IC_CLASSES)) + ")")
    return ADVECTION_IC_CLASSES[name](parameters, mesh)
