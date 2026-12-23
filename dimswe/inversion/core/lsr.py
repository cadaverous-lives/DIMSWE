"""LSR and block Gauss–Seidel sweeps for field inversion, matrix free.

Based on LSRMGinT.jl ``src/pde/lsr_field_pde.jl`` (``lsr_field!`` and ``field_bgs!`` with the
``:shoot`` block solve) to the protocols of :mod:`.interfaces`, with two generalisations: the step is a
whole ``Φ_θ`` (its linearisation ``∂Φ/∂v`` replaces ``Ψ' + h N_x'``), and the field prior
is a mass-matrix norm.

The problem of one call
-----------------------
For states ``v_0..v_n`` (array ``(n+1, N)``) and fields ``c_0..c_{n-1}`` (``(n, N)``):

    min  Σ_j ½ ‖v_j − ref_j‖²_{G_j}  +  Σ_j ½ W_c ‖c_j − ĉ_j‖²_M
    s.t. v_{j+1} = Φ_θ(v_j) + h c_j,

with diagonal state precisions ``G_j`` (dual-valued weights per degree of freedom). The
window is split into blocks of ``L`` steps (``L + 1`` points; neighbouring blocks share
their end points). Each block takes one Gauss–Newton step of its own sub-problem with the
neighbours frozen and coupled through their multipliers; red blocks first, then black
(``order="rbr"`` adds a second red pass). Blocks of one colour are independent.

This is block Gauss–Seidel on a fixed problem (:func:`field_bgs_sweep`, LSRMGinT ``field_bgs!``).

LSR (the EM0 E-step, :func:`lsr_field`, LSRMGinT ``lsr_field!``) is the alternating projection of the
LSR paper instead (Alg. 4.2): every block is centred on the states and fields it starts from and no
multipliers are passed; see :func:`lsr_field_sweep`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np

from .interfaces import Linearisation, Observations, Stepper, is_forced
from .krylov import pcg

# products and iterations, for work accounting (like LSRMGinT's solver_stats)
STATS: Counter = Counter()


# ---------------------------------------------------------------------------
# state precisions
# ---------------------------------------------------------------------------

def trapezoid_weights(n: int) -> np.ndarray:
    """Time-quadrature weights of the window's points, normalised by the window length.

    ``w_j = h (½ at the ends) / (n h)``: the ``wb`` of LSRMGinT ``_window_weights``.
    """
    w = np.full(n + 1, 1.0 / n)
    w[0] = w[-1] = 0.5 / n
    return w


def projection_precisions(stepper: Stepper, obs: Observations, ws: float) -> List[np.ndarray]:
    """The proximal metric of projection LSR, one diagonal per point.

    ``G_j = wb_j · m ∘ (1 + (ws − 1) mask_j)``, ``m`` the lumped mass and ``mask_j`` the
    observed degrees of freedom: weight ``ws`` on the observed values at observed points and
    1 elsewhere. With ``m = 1`` and a site selection this is
    the metric of mlparareal ``em_l96_lib.jl`` (``norm_weights`` with ``obs = v``).
    """
    m = stepper.space.mass_diag()
    wb = trapezoid_weights(obs.n)
    out = []
    for j in range(obs.n + 1):
        mask = obs.mask(j)
        s = np.ones_like(m) if mask is None else 1.0 + (ws - 1.0) * mask
        out.append(wb[j] * m * s)
    return out


# ---------------------------------------------------------------------------
# one block: primal shooting Gauss–Newton step
# ---------------------------------------------------------------------------

@dataclass
class BlockStep:
    """A block solve's state updates ``p`` (``(L+1, N)``), field updates ``q`` (``(L, N)``),
    multipliers ``lam`` (``(L, N)``, dual; ``None`` if not asked for) and CG iterations."""

    p: np.ndarray
    q: np.ndarray
    lam: Optional[np.ndarray]
    iterations: int


def _field_jvp(lin: Linearisation, q, h):
    """The field's contribution to the next state: ``h q`` (additive) or ``(∂Φ/∂c) q``."""
    return lin.cjvp(q) if is_forced(lin) else h * q


def _field_vjp(lin: Linearisation, mu, h):
    """Transpose of :func:`_field_jvp`."""
    return lin.cvjp(mu) if is_forced(lin) else h * mu


def shoot_forward(lins: Sequence[Linearisation], Z, h, defects=None):
    """``P = B Z (+ p̄)``: the states' response to ``Z = (p_0, q_0..q_{L-1})``.

    ``p_{k+1} = (∂Φ/∂v)_k p_k + h q_k (+ d_k)``, one tangent sweep through the block.
    """
    L = len(lins)
    P = np.empty_like(Z)
    P[0] = Z[0]
    for k in range(L):
        P[k + 1] = lins[k].jvp(P[k]) + _field_jvp(lins[k], Z[k + 1], h)
        if defects is not None:
            P[k + 1] += defects[k]
    STATS["jvp"] += L
    return P


def shoot_adjoint(lins: Sequence[Linearisation], R, h):
    """``Bᵀ R``: one adjoint sweep, ``μ_L = R_L``, ``μ_k = R_k + (∂Φ/∂v)_kᵀ μ_{k+1}``."""
    L = len(lins)
    Y = np.empty_like(R)
    mu = R[L].copy()
    for k in range(L - 1, -1, -1):
        Y[k + 1] = _field_vjp(lins[k], mu, h)
        mu = R[k] + lins[k].vjp(mu)
    Y[0] = mu
    STATS["vjp"] += L
    return Y


def block_shoot(lins: Sequence[Linearisation], defects: Sequence[np.ndarray], G: Sequence[np.ndarray],
                g: Sequence[np.ndarray], field_mass: Callable[[np.ndarray], np.ndarray], field_diag: np.ndarray,
                rz: Sequence[np.ndarray], h: float, *, D: Optional[np.ndarray] = None,
                field_mask: Optional[np.ndarray] = None, tol: float = 1e-10, maxiter: int = 500,
                multipliers: bool = True) -> BlockStep:
    """One block's Gauss–Newton step in primal (shooting) form; port of ``_field_block_shoot``.

    Unknowns ``z = (p_0, q_0..q_{L-1})``; the other states follow the linearised dynamics
    ``p_{k+1} = A_k p_k + h q_k + d_k`` (``P = B z + p̄``). The step minimises

        Σ_k ½ p_kᵀ G_k p_k + g_kᵀ p_k  +  Σ_k ½ q_kᵀ W q_k + rz_kᵀ q_k,

    whose normal equations ``(Bᵀ G B + 0 ⊕ W) z = −Bᵀ(G p̄ + g) − (0, rz)`` are solved by
    CG. ``G`` are diagonal precisions (arrays), ``g`` the state terms' gradients at ``p = 0``
    (including the neighbours' coupling), ``field_mass(q) = W q`` the field prior's Hessian
    with diagonal ``field_diag``, ``rz`` its gradient. ``D``: a diagonal approximation of
    ``A_k`` for the preconditioner. ``field_mask`` (0/1 per degree of freedom) confines the
    field to the marked components (CG runs in that subspace). Multipliers follow from one more adjoint sweep:
    ``λ_{L-1} = −(G_L p_L + g_L)``, ``λ_{k-1} = A_kᵀ λ_k − (G_k p_k + g_k)`` (skipped, ``lam = None``,
    without ``multipliers``).
    """
    L = len(lins)
    G = np.asarray(G)
    g = np.asarray(g)
    rz = np.asarray(rz)
    forced = is_forced(lins[0])

    def hess(Z):
        Y = shoot_adjoint(lins, G * shoot_forward(lins, Z, h), h)
        for k in range(L):
            Y[k + 1] += field_mass(Z[k + 1])
        if field_mask is not None:
            Y[1:] *= field_mask
        return Y

    zero = np.zeros((L + 1,) + g.shape[1:])
    Pbar = shoot_forward(lins, zero, h, defects)
    R = -shoot_adjoint(lins, G * Pbar + g, h)
    R[1:] -= rz

    # diagonal preconditioner: 1/(diag G_0 + D² diag G_1) on p_0, 1/(W + h² diag G_{k+1}) on q_k
    Minv = np.empty_like(R)
    d2 = 1.0 if D is None else D**2
    Minv[0] = 1.0 / (G[0] + d2 * G[1])
    hb2 = h**2 if not forced else 1.0   # forced models: no field gain estimate; plain W + G
    for k in range(L):
        Minv[k + 1] = 1.0 / (field_diag + hb2 * G[k + 1])
    if field_mask is not None:
        R[1:] *= field_mask
        Minv[1:] *= field_mask

    sol = pcg(hess, R, Minv, tol=tol, maxiter=maxiter)
    STATS["cg"] += sol.iterations
    Z = sol.x
    P = shoot_forward(lins, Z, h, defects)
    if not multipliers:
        return BlockStep(P, Z[1:].copy(), None, sol.iterations)
    lam = np.empty((L,) + g.shape[1:])
    lam[L - 1] = -(G[L] * P[L] + g[L])
    for k in range(L - 1, 0, -1):
        lam[k - 1] = lins[k].vjp(lam[k]) - (G[k] * P[k] + g[k])
    STATS["vjp"] += L - 1
    return BlockStep(P, Z[1:].copy(), lam, sol.iterations)


# ---------------------------------------------------------------------------
# the red-black sweep
# ---------------------------------------------------------------------------

def block_colours(n: int, block: int, order: str = "rb") -> List[List[int]]:
    """Block indices per colour pass. Red = odd blocks (0-based), as LSRMGinT's ``2:2:nb``."""
    if n % (2 * block) != 0:
        raise ValueError(f"n = {n} must be a multiple of 2·block = {2 * block}")
    nb = n // block
    red, black = list(range(1, nb, 2)), list(range(0, nb, 2))
    if order == "rb":
        return [red, black]
    if order == "rbr":
        return [red, black, red]
    raise ValueError(f"order {order!r}")


def field_bgs_sweep(stepper: Stepper, v: np.ndarray, c: np.ndarray, *, ref: np.ndarray, chat: np.ndarray,
                    G: Sequence[np.ndarray], Wc, block: int, lam: Optional[np.ndarray] = None,
                    field_mask: Optional[np.ndarray] = None, field_op: Optional[Callable] = None,
                    field_op_diag: Optional[np.ndarray] = None, order: str = "rb", tol: float = 1e-10,
                    maxiter: int = 500) -> np.ndarray:
    """One red-black block Gauss–Seidel sweep on the fixed field problem (module docstring).

    Updates ``v`` (``(n+1, N)``) and ``c`` (``(n, N)``) in place and returns the multipliers
    ``lam`` (``(n, N)``, dual; pass them back to continue with the same anchors). The field
    prior is ``‖·‖²`` in ``W_c ∘ M`` through ``stepper.space.mass``: ``W_c`` a scalar or one
    precision per degree of freedom that is constant on each field (``M`` is block diagonal in
    the fields, so the product stays symmetric). ``field_mask`` confines the field.
    """
    n = c.shape[0]
    h = stepper.h
    space = stepper.space
    lam = np.zeros_like(c) if lam is None else lam
    D = stepper.linear_diag()
    G = np.asarray(G)
    field_mass, field_diag = _field_metric(space, Wc, field_op, field_op_diag)
    for colour in block_colours(n, block, order):
        for b in colour:
            s0 = b * block
            _block_update(stepper, v, c, lam, ref, chat, G, Wc, field_mass, field_diag, D, s0, block, n, h,
                          tol, maxiter, field_mask)
    return lam


def lsr_field_sweep(stepper: Stepper, v: np.ndarray, c: np.ndarray, prior: ProjectionPrior, *, block: int,
                    order: str = "rb", tol: float = 1e-10, maxiter: int = 500) -> None:
    """One sweep of alternating projections (LSR paper Alg. 4.2, with the field ``c`` as the correction), in place.

    Each block ``v_0..v_L``, ``c_0..c_{L-1}`` moves to the closest point of its linearised dynamics,

        min  Σ_{j=0..L} ½ ‖v_j − u_j‖²_{G_j}  +  Σ_{j=0..L-1} ½ W_c ‖c_j − c̄_j‖²_M
        s.t. v_{j+1} = Φ(v_j) + h c_j     (one Gauss–Newton step from (u, c̄)),

    centred on the states ``u`` and fields ``c̄`` it starts from: for a black block these include the red
    pass's update of the shared end points. Nothing else is passed between blocks. With exact block solves
    a sweep is ``P_black P_red`` in the prior's metric.
    """
    n = c.shape[0]
    field_mass, field_diag = _field_metric(stepper.space, prior.Wc, prior.field_op, prior.field_op_diag)
    G, D = np.asarray(prior.G), stepper.linear_diag()
    for colour in block_colours(n, block, order):
        for b in colour:
            _block_update(stepper, v, c, None, v, c, G, prior.Wc, field_mass, field_diag, D, b * block, block, n,
                          stepper.h, tol, maxiter, prior.field_mask)


def _field_metric(space, Wc, field_op=None, field_op_diag=None):
    """The field prior's Hessian ``q ↦ W q`` and its diagonal: ``W_c M`` unless ``field_op`` is given."""
    if field_op is not None:
        return field_op, field_op_diag
    return (lambda q: Wc * space.mass(q)), Wc * space.mass_diag()


def _block_update(stepper, v, c, lam, ref, chat, G, Wc, field_mass, field_diag, D, s0, L, n, h, tol, maxiter,
                  field_mask=None):
    """Linearise one block (steps s0..s0+L-1), solve it, and write its updates back.

    ``lam = None``: a block on its own, without the neighbours' multipliers."""
    lins, defects = [], []
    for k in range(L):
        phi, lin = stepper.linearise(v[s0 + k], s0 + k)
        lins.append(lin)
        defects.append(phi + h * c[s0 + k] - v[s0 + k + 1])
    STATS["steps"] += L
    Gb = G[s0:s0 + L + 1]
    g = Gb * (v[s0:s0 + L + 1] - ref[s0:s0 + L + 1])
    # the neighbours' frozen multipliers: λ_{s0-1} on the start point, −A_endᵀ λ_{s0+L} on the end point
    if lam is not None and s0 > 0:
        g[0] += lam[s0 - 1]
    if lam is not None and s0 + L < n:
        _, lin_end = stepper.linearise(v[s0 + L], s0 + L)
        g[L] -= lin_end.vjp(lam[s0 + L])
        STATS["steps"] += 1
        STATS["vjp"] += 1
    rz = [field_mass(c[s0 + k] - chat[s0 + k]) for k in range(L)]
    res = block_shoot(lins, defects, Gb, g, field_mass, field_diag, rz, h, D=D, field_mask=field_mask,
                      tol=tol, maxiter=maxiter, multipliers=lam is not None)
    if not (np.all(np.isfinite(res.p)) and np.all(np.isfinite(res.q))):
        STATS["nonfinite_blocks"] += 1
        return
    v[s0:s0 + L + 1] += res.p
    c[s0:s0 + L] += res.q
    if lam is not None:
        lam[s0:s0 + L] = res.lam


# ---------------------------------------------------------------------------
# projection LSR (the EM0 E-step)
# ---------------------------------------------------------------------------

@dataclass
class ProjectionOptions:
    """Projection-LSR iteration settings and the default (scalar) prior.

    ``sweeps``: projection sweeps; ``block``: steps per block (0: the data interval);
    ``order``: ``"rb"``/``"rbr"``; ``tol``/``maxiter``: the block CG (a loose tolerance changes
    the limit of projection LSR, see LSRMGinT ``lsr_field!``). ``w``, ``ws``: the scalar
    prior of mlparareal ``em_l96_lib.EStep`` (:func:`scalar_prior`), used when no
    :class:`ProjectionPrior` is given.
    """

    w: float = 3.0
    ws: float = 10.0
    sweeps: int = 10
    block: int = 0
    order: str = "rb"
    tol: float = 1e-8
    maxiter: int = 500


@dataclass
class ProjectionPrior:
    """The metric of projection LSR: state precisions ``G_j`` (diagonal, dual weights per degree of
    freedom), the field precision ``Wc`` (scalar or per degree of freedom, constant per field)
    and an optional field mask."""

    G: List[np.ndarray]
    Wc: object
    field_mask: Optional[np.ndarray] = None
    field_op: Optional[Callable] = None
    field_op_diag: Optional[np.ndarray] = None


def scalar_prior(stepper: Stepper, obs: Observations, opts: ProjectionOptions) -> ProjectionPrior:
    """The L96 study's prior: :func:`projection_precisions` and ``W_c = (w h)² / n``."""
    return ProjectionPrior(projection_precisions(stepper, obs, opts.ws), (opts.w * stepper.h) ** 2 / obs.n)


def wiener_prior(stepper: Stepper, obs: Observations, *, sigma_obs: np.ndarray, sigma_bg: np.ndarray,
                 sigma_c: np.ndarray) -> ProjectionPrior:
    """The prior for which converged projection LSR is the Wiener filter of the background defect.

    mlparareal ``experiments/lsrtheta/NOTE_LSR_FILTER.md``: the converged field is the filter
    ``F = 1 / (1 + (w_N²/W) τ(ω, hλ))`` of the background's defect, which is the Wiener (and
    MAP) gain when the background error is white with precision ``W`` and the field is white
    with precision ``w_N²`` (Sec. 6). So, per degree of freedom:

    * ``W = 1/σ_obs²`` on observed values at data times (the noise floor) and ``1/σ_bg²``
      elsewhere (the background's own error: forecast error between data times and at the
      unobserved sensors' locations);
    * ``w_N² = 1/σ_c²``, ``σ_c`` the RMS of the true field per component; ``σ_c = 0`` excludes a
      component from the field (mask).

    All arrays are per degree of freedom (primal units); ``sigma_obs`` matters only where
    ``obs.mask(j)`` is 1. Both terms carry the window's time weights (``trapezoid_weights``,
    ``1/n``) and the lumped mass, as in :func:`projection_precisions`, so only their ratio
    ``σ_ε² / σ_c²`` matters. Its half-power point ``τ = h²σ_c²/σ_ε²`` sets the temporal
    bandwidth that passes into the field (see :func:`filter_gain`).
    """
    m = stepper.space.mass_diag()
    wb = trapezoid_weights(obs.n)
    G = []
    for j in range(obs.n + 1):
        mask = obs.mask(j)
        p = 1.0 / sigma_bg**2
        if mask is not None:
            p = np.where(mask > 0, 1.0 / sigma_obs**2, p)
        G.append(wb[j] * m * p)
    has_field = sigma_c > 0
    Wc = np.where(has_field, 1.0 / np.where(has_field, sigma_c, 1.0) ** 2, 0.0) / obs.n    # w_N² / n
    return ProjectionPrior(G, Wc, None if has_field.all() else has_field.astype(float))


def filter_gain(tau, w2_over_W):
    """``F = 1/(1 + (w²/W) τ)``: the converged field's share of a defect mode with symbol ``τ``.

    For the additive field (the code's convention) ``τ = |e^{iω} − σ|²``, ``σ = e^{h λ̄}`` the mode's
    growth factor per step and ``ω = kπ/(n+1)`` its temporal frequency (NOTE_LSR_FILTER.md Sec. 3);
    near ``σ = 1``, ``τ ≈ (hλ̄)² + ω²`` (a Lorentzian of half-power radius ``√W/w``).
    """
    return 1.0 / (1.0 + w2_over_W * np.asarray(tau))


class DiagonalRate:
    """``hΛ = log|D|`` from a stepper's diagonal linear part ``D ≈ e^{hλ}`` (LSRMGinT ``linear_rate_weights``)."""

    def __init__(self, stepper: Stepper):
        D = stepper.linear_diag()
        if D is None:
            raise ValueError("the stepper has no diagonal linear part")
        self.z = np.log(np.abs(D))

    def apply(self, q):
        """``hΛ q``."""
        return self.z * q

    def adjoint(self, g):
        """``(hΛ)ᵀ g``."""
        return self.z * g

    def diag(self):
        """``hλ`` per degree of freedom."""
        return self.z


def rate_weighted_field(prior: ProjectionPrior, space, rate, kappa: float) -> ProjectionPrior:
    """Narrow the filter along λ only: field precision ``W_c (M + κ (hΛ)ᵀ M (hΛ))``.

    In a mode of rate ``λ`` this multiplies ``w²`` by ``1 + κ (hλ)²`` (LSRMGinT ``prior_weights``),
    so the filter ``F = 1/(1 + (w²/W)(1 + κ z²) τ)`` keeps its width in ``ω`` near ``z = 0`` and
    shrinks along ``z``. The term is local in time, so projection LSR still converges to a
    projection (NOTE_LSR_FILTER.md Lemma 1; unlike a time-difference prior, Sec. 9). ``rate``:
    ``apply(q) = hΛ q`` (primal), ``adjoint(g)`` its transpose (dual), optionally ``diag()``
    (``hλ`` per degree of freedom, for the preconditioner; otherwise the rate term is left out
    of the preconditioner). ``W_c`` must be constant per field.
    """
    Wc = prior.Wc

    def op(q):
        return Wc * (space.mass(q) + kappa * rate.adjoint(space.mass(rate.apply(q))))

    m = space.mass_diag()
    z2 = rate.diag() ** 2 if hasattr(rate, "diag") else 0.0
    return ProjectionPrior(prior.G, Wc, prior.field_mask, op, Wc * m * (1.0 + kappa * z2))


def defect_rms(stepper: Stepper, v: np.ndarray, c: np.ndarray) -> float:
    """RMS (mass norm) of the step defects ``v_{j+1} − Φ(v_j) − h c_j``."""
    tot = 0.0
    for j in range(c.shape[0]):
        d = v[j + 1] - stepper.step(v[j], j) - stepper.h * c[j]
        tot += float(d @ stepper.space.mass(d))
    return float(np.sqrt(tot / c.shape[0]))


def lsr_field(stepper: Stepper, obs: Observations, v: np.ndarray, c: np.ndarray,
              opts: ProjectionOptions, *, prior: Optional[ProjectionPrior] = None, data_interval: int = 1,
              onsweep: Optional[Callable[[int, np.ndarray, np.ndarray], None]] = None):
    """Projection-LSR sweeps from ``(v, c)``, in place; returns the defect RMS per sweep.

    Each :func:`lsr_field_sweep` is centred on the current iterate, so the data enter only through
    the start (``v`` remapped to the observations) and the metric's weights: for linear dynamics and
    exact block solves the sweeps converge to the projection of the start onto the dynamics in the
    prior's metric (NOTE_LSR_FILTER.md Lemma 1). ``prior`` defaults to :func:`scalar_prior`.
    """
    block = opts.block or data_interval
    prior = prior or scalar_prior(stepper, obs, opts)
    trace = []
    for s in range(opts.sweeps):
        lsr_field_sweep(stepper, v, c, prior, block=block, order=opts.order, tol=opts.tol, maxiter=opts.maxiter)
        trace.append(defect_rms(stepper, v, c))
        if onsweep is not None:
            onsweep(s, v, c)
    return trace


def window_projection(stepper: Stepper, v: np.ndarray, c: np.ndarray, prior: ProjectionPrior, *,
                      iterations: int = 3, tol: float = 1e-12, maxiter: int = 5000):
    """Reference for projection LSR: re-anchored Gauss–Newton steps on the whole window, in place.

    One block spanning all ``n`` steps, solved to ``tol``: the exact linearised projection of
    ``(v, c)`` onto the dynamics in the prior's metric. Projection LSR with exact block solves
    converges to the same projection for linear dynamics (NOTE_LSR_FILTER.md Lemma 1); for
    nonlinear ones the two agree to the linearisation error. Returns the defect RMS per step.
    """
    n = c.shape[0]
    field_mass, field_diag = _field_metric(stepper.space, prior.Wc, prior.field_op, prior.field_op_diag)
    G, D, trace = np.asarray(prior.G), stepper.linear_diag(), []
    for _ in range(iterations):
        _block_update(stepper, v, c, np.zeros_like(c), v.copy(), c.copy(), G, prior.Wc, field_mass, field_diag,
                      D, 0, n, n, stepper.h, tol, maxiter, prior.field_mask)
        trace.append(defect_rms(stepper, v, c))
    return trace


def lsr_estep(*args, **kwargs):
    """LSR block sweeps on the Gauss–Newton system ``A δv = q`` (preconditioner of joint GN–Krylov).

    Port of mlparareal ``joint_lib.lsr_estep`` (same block operators, linear right-hand
    side, red-black-red default, ``kfirst`` for the first block). Not yet ported.
    """
    raise NotImplementedError("lsr_estep: planned with the GN–Krylov port")
