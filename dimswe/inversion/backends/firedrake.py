"""DIMSWE (Firedrake) backend: ``Φ_θ = M_θ ∘ P`` on main's moist thermal shallow-water model.

* ``P``, :class:`LieSplitStep`: main's ``LieSplittingIntegrator`` over the cfg's children
  before the moist one (dynamics, hyperviscosity, DG1 transport), with its exact UFL
  tangents and adjoints and its stage checkpoint.
* ``M_θ``, :class:`LearnedMoistStep`: the explicit Euler moist child with a pointwise closure,
  ``X⁺ = Y + Δt Σ_f E_f M_f⁻¹ A_f G_θ(I Y)_f`` over the fields ``f = S, Qv, Qc, Qr``, where
  ``I`` interpolates ``(h, S, Qv, Qc)`` to the broken GLL carrier (the CG space broken
  cellwise: its nodes are the GLL quadrature points of ``dx``), ``G_θ`` is the closure
  of :mod:`.closures`, ``A_f`` assembles carrier values against ``f``'s test functions with the
  model's GLL rule, and ``M_f`` is ``f``'s mass matrix. With the ``analytic`` closure this is
  main's ``Euler(threewayphysics)`` child (checked by the tests). The structure follows
  ``jax_moist_adapter.py``/``jax_moist_hvp.py`` of the ``learned-physics`` branch, with the
  linear maps as assembled sparse matrices and the closure in numpy.
* :class:`SplitStepper` composes the two and implements the
  :class:`~dimswe.inversion.core.interfaces.Stepper` protocol on flat arrays.

Serial only for now (the sparse maps are gathered to scipy); MPI is a later step.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from firedrake import (BrokenElement, Function, FunctionSpace, TestFunction, TrialFunction, assemble, inner, interpolate)

from ...logger import Logger
from ...models import get_model
from ...numpy_helpers import (create_flattened_numpy_arr_from_mixed_function,
                              set_mixed_function_from_flattened_array)
from ...parameters import overall_solver_parameters
from ...timestepping import LieSplittingIntegrator
from .closures import MoistClosure, MoistConstants

MOIST_TERM = "threewayphysics"
MOIST_FIELDS = ("S", "Qv", "Qc", "Qr")
INPUT_FIELDS = ("h", "S", "Qv", "Qc")


# ---------------------------------------------------------------------------
# the case: model, split, initial state
# ---------------------------------------------------------------------------

def split_children(parameters) -> Dict[str, list]:
    """The cfg's LieSplit children before the moist one (``P``), checking the last is ``Euler(threewayphysics)``."""
    ts = parameters["timestepping"]
    terms, methods, subs = ts["termlist"], ts["timestepper_list"], ts["subcycle_list"]
    last = terms[-1] if isinstance(terms[-1], (list, tuple)) else [terms[-1]]
    if list(last) != [MOIST_TERM] or methods[-1] != "Euler" or subs[-1] != 1:
        raise ValueError("the last LieSplit child must be Euler([threewayphysics]) with one substep")
    return {"termlist": terms[:-1], "timestepper_list": methods[:-1], "subcycle_list": subs[:-1]}


def _flat(func) -> np.ndarray:
    """Owned dof values of a (mixed) Function or Cofunction."""
    return create_flattened_numpy_arr_from_mixed_function(func)


def _set(func, arr):
    """Write a flat array into a (mixed) Function."""
    set_mixed_function_from_flattened_array(func, arr)


def _petsc_to_scipy(mat) -> sp.csr_matrix:
    """A serial PETSc AIJ matrix as scipy CSR."""
    handle = mat.petscmat if hasattr(mat, "petscmat") else mat.M.handle
    indptr, indices, data = handle.getValuesCSR()
    return sp.csr_matrix((data, indices, indptr), shape=handle.getSize())


@dataclass
class DimsweCase:
    """A built model with its time step and initial state (flat array)."""

    parameters: dict
    model: object
    logger: object
    dt: float
    t0: float
    x0: np.ndarray


def build_case(parameters) -> DimsweCase:
    """Build main's model from cfg parameters and initialise its state."""
    parameters = copy.deepcopy(parameters)
    logger = Logger(parameters)
    model = get_model(parameters, logger)
    xn, xn_sub, _ = model.get_full_var("inversion_ic", split_x_and_aux=True)
    t = model.get_t_var()
    model.initialize(xn_sub, t)
    coeff, coeff_sub, _ = model.get_coeff_var("coeff")
    model.set_coeffs(parameters, coeff_sub)
    return DimsweCase(parameters, model, logger, float(parameters["timestepping"]["dt"]), float(t), _flat(xn[0]))


# ---------------------------------------------------------------------------
# the space
# ---------------------------------------------------------------------------

class FiredrakeSpace:
    """The model's x space with its (GLL) mass matrix, gathered to scipy (serial)."""

    def __init__(self, model):
        self.model = model
        V = model.get_x_var("space_probe")[0].function_space()
        self.V = V
        M = assemble(inner(TrialFunction(V), TestFunction(V)) * model.spaces.dx)
        self.M = _petsc_to_scipy(M)
        self.size = self.M.shape[0]
        self._lu = spla.splu(self.M.tocsc())
        self._diag = np.asarray(self.M.sum(axis=1)).ravel()
        # field offsets in the flat layout (component order of the mixed space)
        probe = model.get_x_var("space_offsets")
        sizes = [sub.dat.data_ro.size for sub in probe[0].subfunctions]
        names = list(probe[1].keys())
        starts = np.concatenate([[0], np.cumsum(sizes)])
        self.slices = {name: slice(int(starts[i]), int(starts[i + 1])) for i, name in enumerate(names)}

    def mass(self, x):
        """``M x``."""
        return self.M @ x

    def riesz(self, g):
        """``M⁻¹ g``."""
        return self._lu.solve(g)

    def mass_diag(self):
        """Row sums of ``M`` (the lumped mass)."""
        return self._diag.copy()


# ---------------------------------------------------------------------------
# P: the LieSplit prefix
# ---------------------------------------------------------------------------

class LieSplitStep:
    """A ``LieSplittingIntegrator`` over some of the cfg's children, on flat arrays.

    ``linearise`` stores the step's stages under a checkpoint slot from a ring of ``slots``;
    a linearisation whose slot has since been reused recomputes its stages (still exact).
    """

    def __init__(self, case: DimsweCase, space: FiredrakeSpace, children: Dict[str, list], *, slots: int = 64,
                 solver_parameters=None):
        m = case.model
        self.case, self.space = case, space
        self.ts = LieSplittingIntegrator(m, case.logger, children["timestepper_list"], children["termlist"],
                                         children["subcycle_list"], solver_parameters or overall_solver_parameters)
        self.xn = m.get_full_var("ls_xn", split_x_and_aux=True)
        self.xnp1 = m.get_full_var("ls_xnp1", split_x_and_aux=True)
        self.wn = m.get_full_var("ls_wn", split_x_and_aux=True)
        self.wnp1 = m.get_full_var("ls_wnp1", split_x_and_aux=True)
        self.lam = m.get_x_var("ls_lam")[0]
        self.dlam = m.get_x_var("ls_dlam")[0]
        self.nslots = slots
        self._next = 0
        self._gen = [0] * slots

    def time(self, j: int) -> float:
        """``t_j``."""
        return self.case.t0 + j * self.case.dt

    def step(self, x, j):
        """``P(x)``."""
        _set(self.xn[0][0], x)
        self.ts.reset_internal_vars()
        self.ts.take_forward_step(self.xnp1[0], self.xnp1[1], self.xn[0], self.time(j), self.case.dt)
        return _flat(self.xnp1[0][0])

    def linearise(self, x, j):
        """``P(x)`` and a :class:`LieSplitLinearisation` holding its stage checkpoint."""
        slot = self._next
        self._next = (self._next + 1) % self.nslots
        self._gen[slot] += 1
        _set(self.xn[0][0], x)
        self.ts.reset_internal_vars()
        self.ts.take_forward_step(self.xnp1[0], self.xnp1[1], self.xn[0], self.time(j), self.case.dt,
                                  store_slot=("inv", slot))
        return _flat(self.xnp1[0][0]), LieSplitLinearisation(self, x.copy(), j, slot, self._gen[slot])


class LieSplitLinearisation:
    """``P`` linearised at one state: tangent and adjoint steps of main's integrator."""

    def __init__(self, owner: LieSplitStep, x, j, slot, gen):
        self.o, self.x, self.j, self.slot, self.gen = owner, x, j, slot, gen

    def _slots(self):
        """The checkpoint slot if it still holds this step's stages, else recompute."""
        return {"checkpoint_slot": ("inv", self.slot)} if self.o._gen[self.slot] == self.gen else {}

    def jvp(self, dx):
        """``P'(x) dx``."""
        o = self.o
        _set(o.xn[0][0], self.x)
        _set(o.wn[0][0], dx)
        o.ts.reset_internal_vars()
        o.ts.take_tangent_step(o.wnp1[0], o.wn[0], o.xn[0], o.time(self.j), o.case.dt, **self._slots())
        return _flat(o.wnp1[0][0])

    def vjp(self, y):
        """``P'(x)ᵀ y`` (dual): ``y`` plus the dual increments of main's adjoint step from ``λ = M⁻¹ y``."""
        o = self.o
        _set(o.xn[0][0], self.x)
        _set(o.lam, o.space.riesz(y))
        o.ts.reset_internal_vars()
        drhs, _ = o.ts.take_adjoint_step(None, o.dlam, o.lam, o.xn[0], o.time(self.j + 1), o.case.dt,
                                         **self._slots())
        drhs = drhs if isinstance(drhs, np.ndarray) else _flat(drhs)
        return y + drhs

    def jvp_theta(self, dtheta):
        """``P`` has no learned parameters."""
        return np.zeros(self.o.space.size)

    def vjp_theta(self, lam):
        """``P`` has no learned parameters."""
        return np.zeros(0)


# ---------------------------------------------------------------------------
# M_θ: the learned moist Euler child
# ---------------------------------------------------------------------------

def moist_constants(case: DimsweCase) -> MoistConstants:
    """The moist law's constants from the model's ``ThreeWayPhysics`` term."""
    term = moist_term(case.model)
    return MoistConstants(g=term.g, q0=term.q0, H0=term.H0, L=term.L, gamma_r=term.gamma_r,
                          qprecip=term.qprecip, dt=term.dt)


def moist_term(model):
    """The model's ``ThreeWayPhysics`` forcing term."""
    for term in getattr(model.dynamics, "forcing_terms", []):
        if getattr(term, "name", None) == MOIST_TERM:
            return term
    raise ValueError("the model has no threewayphysics forcing term")


class CarrierMaps:
    """The linear maps of the moist child as sparse matrices.

    ``I[f]``: field ``f`` → carrier nodes (interpolation, ``I[f][q, i] = φ_i(x_q)``); ``w``: the
    carrier's diagonal GLL mass, i.e. the quadrature weight times ``|J|`` of each node; ``A[f] =
    I[f]ᵀ diag(w)``: carrier values → ``f``'s dual, ``∫ φ_f g dx`` with the model's GLL rule (the
    carrier nodes are its quadrature points); ``M_f``: ``f``'s block of the model's mass matrix;
    ``B``: the topography at the carrier nodes.

    The carrier is the *broken CG* space (GLL nodes). Firedrake's ``DQ`` with
    ``variant="spectral"`` has Gauss–Legendre nodes, which are not the points of the GLL rule
    ``dx``; likewise the moisture fields' ``DQ1`` spectral nodes are Gauss points, so they are
    interpolated, not copied.
    """

    def __init__(self, case: DimsweCase, space: FiredrakeSpace):
        m = case.model
        sub = m.get_x_var("carrier_probe")[1]
        self.Vc = FunctionSpace(m.mesh, BrokenElement(sub["h"].function_space().ufl_element()))
        self.w = _flat(assemble(TestFunction(self.Vc) * m.spaces.dx))
        self.I, self.A, self._lu = {}, {}, {}
        for f in set(INPUT_FIELDS) | set(MOIST_FIELDS):
            Vf = sub[f].function_space()
            self.I[f] = _petsc_to_scipy(assemble(interpolate(TrialFunction(Vf), self.Vc)))
            if f in MOIST_FIELDS:
                self.A[f] = (self.I[f].T @ sp.diags(self.w)).tocsr()
                s = space.slices[f]
                self._lu[f] = spla.splu(space.M[s, s].tocsc())
        self.B = _flat(Function(self.Vc).interpolate(moist_term(m).B))
        self.slices = space.slices

    def minv(self, f, g):
        """``M_f⁻¹ g``."""
        return self._lu[f].solve(g)

    def features(self, x) -> np.ndarray:
        """``(h, S, Qv, Qc, B)`` at the carrier nodes, ``(nq, 5)``."""
        cols = [self.I[f] @ x[self.slices[f]] for f in INPUT_FIELDS]
        return np.stack(cols + [self.B], axis=1)

    def features_jvp(self, dx) -> np.ndarray:
        """Tangent of :meth:`features` (``B`` is fixed)."""
        cols = [self.I[f] @ dx[self.slices[f]] for f in INPUT_FIELDS]
        return np.stack(cols + [np.zeros_like(self.B)], axis=1)

    def features_vjp(self, Fbar, size) -> np.ndarray:
        """Transpose of :meth:`features_jvp`: a dual array of the state."""
        out = np.zeros(size)
        for i, f in enumerate(INPUT_FIELDS):
            out[self.slices[f]] += self.I[f].T @ Fbar[:, i]
        return out

    def update(self, G, dt, size) -> np.ndarray:
        """``Δt Σ_f E_f M_f⁻¹ A_f G_f`` (primal)."""
        out = np.zeros(size)
        for i, f in enumerate(MOIST_FIELDS):
            out[self.slices[f]] = dt * self.minv(f, self.A[f] @ G[:, i])
        return out

    def update_vjp(self, lam, dt) -> np.ndarray:
        """Transpose of :meth:`update`: ``Ḡ`` (``(nq, 4)``) from a dual ``λ`` (``M_f`` symmetric)."""
        return np.stack([dt * (self.A[f].T @ self.minv(f, lam[self.slices[f]])) for f in MOIST_FIELDS], axis=1)


class LearnedMoistStep:
    """``M_θ(Y) = Y + Δt Σ_f E_f M_f⁻¹ A_f G_θ(I Y)_f`` on flat arrays."""

    def __init__(self, case: DimsweCase, space: FiredrakeSpace, closure: MoistClosure):
        self.maps = CarrierMaps(case, space)
        self.closure, self.dt, self.size = closure, case.dt, space.size

    def step(self, y, theta):
        """``M_θ(y)``."""
        return y + self.maps.update(self.closure.sources(theta, self.maps.features(y)), self.dt, self.size)

    def linearise(self, y, theta):
        """``M_θ(y)`` and its linearisation."""
        lin = self.closure.linearise(theta, self.maps.features(y))
        return y + self.maps.update(lin.G, self.dt, self.size), MoistLinearisation(self, lin)


class MoistLinearisation:
    """``M_θ`` linearised at one state."""

    def __init__(self, owner: LearnedMoistStep, lin):
        self.o, self.lin = owner, lin

    def jvp(self, dy):
        """``M_θ'(y) dy``."""
        o = self.o
        return dy + o.maps.update(self.lin.jvp(o.maps.features_jvp(dy)), o.dt, o.size)

    def vjp(self, lam):
        """``M_θ'(y)ᵀ λ``."""
        o = self.o
        return lam + o.maps.features_vjp(self.lin.vjp(o.maps.update_vjp(lam, o.dt)), o.size)

    def jvp_theta(self, dtheta):
        """``(∂M_θ/∂θ) dθ``."""
        o = self.o
        return o.maps.update(self.lin.jvp_theta(dtheta), o.dt, o.size)

    def vjp_theta(self, lam):
        """``(∂M_θ/∂θ)ᵀ λ``."""
        return self.lin.vjp_theta(self.o.maps.update_vjp(lam, self.o.dt))


# ---------------------------------------------------------------------------
# Φ_θ = M_θ ∘ P
# ---------------------------------------------------------------------------

class PrefixStepper:
    """``Ψ = P``: the split without its moist child, as a Stepper (no parameters).

    The base step of EM0's field inversion: the correction field absorbs the moist physics.
    """

    def __init__(self, case: DimsweCase, *, space: Optional[FiredrakeSpace] = None, slots=64):
        self.case = case
        self.space = space or FiredrakeSpace(case.model)
        self.prefix = LieSplitStep(case, self.space, split_children(case.parameters), slots=slots)
        self.h = case.dt
        self.theta = np.zeros(0)

    def step(self, v, j):
        """``P(v)``."""
        return self.prefix.step(v, j)

    def linearise(self, v, j):
        """``P(v)`` and its linearisation."""
        return self.prefix.linearise(v, j)

    def linear_diag(self):
        """No diagonal estimate (identity)."""
        return None


class SplitStepper:
    """The :class:`~dimswe.inversion.core.interfaces.Stepper` of DIMSWE with a learned moist child.

    ``P(v)`` does not depend on ``θ``, so it is cached (``cache`` most recent states): fits that
    evaluate the same states for many ``θ`` (the M-step, H1) run the Firedrake prefix once per
    state. ``linearise`` defers ``P``'s linearisation to the first state product, so parameter
    gradients (``vjp_theta``) never touch the prefix.
    """

    def __init__(self, case: DimsweCase, closure: MoistClosure, theta: Optional[np.ndarray] = None, *, slots=64,
                 cache: int = 256, space: Optional[FiredrakeSpace] = None):
        self.case = case
        self.space = space or FiredrakeSpace(case.model)
        self.prefix = LieSplitStep(case, self.space, split_children(case.parameters), slots=slots)
        self.moist = LearnedMoistStep(case, self.space, closure)
        self.h = case.dt
        self.theta = np.zeros(closure.nparams) if theta is None else np.asarray(theta, float)
        self._cache: Dict[tuple, np.ndarray] = {}
        self._cache_size = cache

    def _prefix(self, v, j):
        """``P(v)``, cached by ``(j, v)``."""
        key = (j, v.tobytes())
        y = self._cache.pop(key, None)
        if y is None:
            y = self.prefix.step(v, j)
        self._cache[key] = y                     # most recent last
        if len(self._cache) > self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        return y

    def step(self, v, j):
        """``Φ_θ(v) = M_θ(P(v))``."""
        return self.moist.step(self._prefix(v, j), self.theta)

    def linearise(self, v, j):
        """``Φ_θ(v)`` and the composed linearisation (``P``'s part on demand)."""
        out, lm = self.moist.linearise(self._prefix(v, j), self.theta)
        return out, ComposedLinearisation(LazyLinearisation(self.prefix, v.copy(), j), lm)

    def linear_diag(self):
        """No diagonal estimate (identity)."""
        return None


class LazyLinearisation:
    """A linearisation of ``owner`` at ``(x, j)`` built on the first product."""

    def __init__(self, owner, x, j):
        self.owner, self.x, self.j, self._lin = owner, x, j, None

    def _get(self):
        if self._lin is None:
            self._lin = self.owner.linearise(self.x, self.j)[1]
        return self._lin

    def jvp(self, dx):
        """The owner's tangent."""
        return self._get().jvp(dx)

    def vjp(self, lam):
        """The owner's adjoint."""
        return self._get().vjp(lam)


class ComposedLinearisation:
    """``(M ∘ P)'``: ``M'P'`` forward, ``P'ᵀM'ᵀ`` backward; ``θ`` enters only ``M``."""

    def __init__(self, lp, lm):
        self.lp, self.lm = lp, lm

    def jvp(self, dx):
        """``M'(P x) P'(x) dx``."""
        return self.lm.jvp(self.lp.jvp(dx))

    def vjp(self, lam):
        """``P'(x)ᵀ M'(P x)ᵀ λ``."""
        return self.lp.vjp(self.lm.vjp(lam))

    def jvp_theta(self, dtheta):
        """``(∂M/∂θ) dθ``."""
        return self.lm.jvp_theta(dtheta)

    def vjp_theta(self, lam):
        """``(∂M/∂θ)ᵀ λ``."""
        return self.lm.vjp_theta(lam)


# ---------------------------------------------------------------------------
# the damping-rate operator for λ-weighted field priors
# ---------------------------------------------------------------------------

class ChildRate:
    """``hΛ q = (C'(x) − I) q``: one LieSplit child ``C`` (default: hyperviscosity) linearised at ``x``.

    For the hyperviscosity Euler child ``C = I + h L_hv``, ``hΛ = h L_hv``: the damping rate per step
    of the small scales, the strongly stable tail along which a wide filter would pass spatial
    noise into the field. Used by :func:`dimswe.inversion.core.lsr.rate_weighted_field`.
    """

    def __init__(self, case: DimsweCase, space: FiredrakeSpace, x: np.ndarray, term: str = "hyperviscosity"):
        children = split_children(case.parameters)
        for i, terms in enumerate(children["termlist"]):
            terms = terms if isinstance(terms, (list, tuple)) else [terms]
            if list(terms) == [term]:
                break
        else:
            raise ValueError(f"no LieSplit child [{term}]")
        one = {k: [v[i]] for k, v in children.items()}
        self.step = LieSplitStep(case, space, one, slots=1)
        self.lin = self.step.linearise(x, 0)[1]

    def apply(self, q):
        """``hΛ q``."""
        return self.lin.jvp(q) - q

    def adjoint(self, g):
        """``(hΛ)ᵀ g``."""
        return self.lin.vjp(g) - g


# ---------------------------------------------------------------------------
# observations: nodal values of some fields
# ---------------------------------------------------------------------------

class NodalObservations:
    """Values of the dofs ``idx`` (e.g. every k-th node of ``h`` and ``Qv``) every ``every`` steps.

    For CG/DG spectral (GLL) fields a dof value is a point value. ``H_j`` is a selection, so
    ``remap`` sets those dofs to the data.
    """

    def __init__(self, n: int, size: int, idx: np.ndarray, every: int, values: Sequence[Optional[np.ndarray]],
                 sigma: float, weights: Optional[np.ndarray] = None):
        self.n, self.size, self.idx, self.every, self.sigma = n, size, np.asarray(idx), every, sigma
        self.values = list(values)
        self.w = np.ones(len(self.idx)) if weights is None else weights

    @staticmethod
    def from_trajectory(traj: np.ndarray, idx, every: int, noise: np.ndarray, sigma: float) -> "NodalObservations":
        """Synthetic data: ``traj[j, idx] + noise[j]`` at every ``every``-th point."""
        n = traj.shape[0] - 1
        vals = [traj[j, idx] + noise[j] if j % every == 0 else None for j in range(n + 1)]
        return NodalObservations(n, traj.shape[1], idx, every, vals, sigma)

    def apply(self, v, j):
        """``v[idx]``."""
        return v[self.idx]

    def adjoint(self, y, j):
        """Scatter onto ``idx`` (dual)."""
        out = np.zeros(self.size)
        out[self.idx] = y
        return out

    def data(self, j):
        """``y_j``."""
        return self.values[j]

    def weights(self, j):
        """``ω`` at observed points."""
        return None if self.values[j] is None else self.w

    def mask(self, j):
        """1 on ``idx`` at observed points."""
        if self.values[j] is None:
            return None
        m = np.zeros(self.size)
        m[self.idx] = 1.0
        return m

    def remap(self, v, j):
        """``v`` with ``idx`` set to the data."""
        out = v.copy()
        if self.values[j] is not None:
            out[self.idx] = self.values[j]
        return out


def field_dofs(space: FiredrakeSpace, fields: Sequence[str], stride: int = 1) -> np.ndarray:
    """Every ``stride``-th dof of each of ``fields`` in the flat layout."""
    return np.concatenate([np.arange(space.slices[f].start, space.slices[f].stop, stride) for f in fields])
