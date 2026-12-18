"""Training objectives with exact gradients through the protocols of :mod:`.interfaces`.

* :func:`rollout_loss`: the k-step rollout baseline (mlparareal ``common/rollout_lib.jl``,
  DIMSWE ``learned-physics`` H_k objectives), started from the background at data times
  and scored at the sensors.
* :func:`field_fit_loss`: the EM M-step, the fit of the model to an inferred field
  (``N_θ(v_j) ≈ c_j`` for an additive closure); :func:`one_step_loss` the teacher-forced
  variant on a given trajectory.
* :func:`joint_value_grad`: the joint MAP objective over states and ``θ``
  (``common/joint_lib.jl`` ``joint_fg!``), with the step defect in the mass norm.

Every function takes the parameters ``theta`` explicitly and assigns them to the stepper.
Gradients with respect to ``θ`` are plain arrays; gradients with respect to states are dual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .interfaces import Observations, Stepper, observed


# ---------------------------------------------------------------------------
# k-step rollouts
# ---------------------------------------------------------------------------

def rollout_starts(obs: Observations, k: int, *, train_fraction: float = 0.8) -> Tuple[list, list]:
    """Non-overlapping rollout starts at data times, every ``k`` steps (train, validation).

    The first ``train_fraction`` of the window trains, the rest validates; ``k`` must be a
    multiple of the data interval.
    """
    n = obs.n
    K = data_interval(obs)
    if k % K != 0:
        raise ValueError(f"k = {k} must be a multiple of the data interval {K}")
    ntr = int(round(train_fraction * n))
    train = [s for s in range(0, ntr - k + 1, k) if observed(obs, s)]
    first_val = K * -(-ntr // K)
    val = [s for s in range(first_val, n - k + 1, k) if observed(obs, s)]
    return train, val


def data_interval(obs: Observations) -> int:
    """Steps between the first two data times (1 if fewer than two)."""
    js = [j for j in range(obs.n + 1) if observed(obs, j)]
    return 1 if len(js) < 2 else js[1] - js[0]


def observation_norm(obs: Observations) -> float:
    """Mean weighted ``‖y_j‖²`` over the data times: the rollout loss's normalisation."""
    vals = [float(np.sum(obs.weights(j) * obs.data(j) ** 2)) for j in range(obs.n + 1) if observed(obs, j)]
    return float(np.mean(vals))


def rollout_loss(stepper: Stepper, theta: np.ndarray, obs: Observations, ys: np.ndarray, starts: Sequence[int],
                 k: int, *, ynorm: float, grad: bool = True):
    """The k-rollout loss and (``grad``) its θ-gradient.

    ``L(θ) = Σ_s Σ_{i=1..k} ‖√ω (H x_{s,i} − y_{s+i})‖² / (number of data times hit · ynorm)``,
    ``x_{s,0} = ys[s]`` (the background at a data time), ``x_{s,i+1} = Φ_θ(x_{s,i})``.
    One forward sweep (keeping the linearisations) and one adjoint sweep per start.
    Returns ``(loss, g)`` (``g`` is ``None`` without ``grad``).
    """
    stepper.theta = theta
    hits = sum(1 for s in starts for i in range(1, k + 1) if observed(obs, s + i))
    scale = 1.0 / (max(hits, 1) * ynorm)
    loss = 0.0
    g = np.zeros_like(theta) if grad else None
    for s in starts:
        x = ys[s].copy()
        lins = []
        lam_direct = {}
        for i in range(k):
            if grad:
                x, lin = stepper.linearise(x, s + i)
                lins.append(lin)
            else:
                x = stepper.step(x, s + i)
            j = s + i + 1
            if observed(obs, j):
                w = obs.weights(j)
                r = obs.apply(x, j) - obs.data(j)
                loss += scale * float(np.sum(w * r * r))
                if grad:
                    lam_direct[i + 1] = 2.0 * scale * obs.adjoint(w * r, j)
        if not grad:
            continue
        # adjoint sweep: λ_i = ∂L/∂x_{s,i}; θ collects (∂Φ/∂θ)ᵀ λ_{i+1} at x_{s,i}
        lam = np.zeros_like(ys[s])
        for i in range(k, 0, -1):
            if i in lam_direct:
                lam = lam + lam_direct[i]
            g += lins[i - 1].vjp_theta(lam)
            lam = lins[i - 1].vjp(lam)
    return loss, g


# ---------------------------------------------------------------------------
# the EM M-step: fit the model to an inferred field
# ---------------------------------------------------------------------------

def field_targets(psi: Stepper, v: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``T_j = Ψ(v_j) + h c_j``: the inferred next states the learned step should reproduce."""
    return np.array([psi.step(v[j], j) + psi.h * c[j] for j in range(c.shape[0])])


def field_fit_loss(stepper: Stepper, theta: np.ndarray, v: np.ndarray, targets: np.ndarray, *,
                   steps: Optional[Sequence[int]] = None, grad: bool = True):
    """``(1/m) Σ_j ½ ‖(Φ_θ(v_j) − T_j)/h‖²_M`` over ``steps`` (default all), and its θ-gradient.

    With ``T_j = Ψ(v_j) + h c_j`` (:func:`field_targets`) and an additive model
    ``Φ_θ = Ψ + h N_θ`` this is the closure fit ``N_θ(v_j) ≈ c_j`` of the notes; for a learned
    step that is not additive (DIMSWE's moist child after the prefix) it is the same fit of the
    learned part's increment to ``h c_j``. Returns ``(loss, g)``.
    """
    stepper.theta = theta
    h = stepper.h
    steps = range(targets.shape[0]) if steps is None else steps
    m = len(steps)
    loss = 0.0
    g = np.zeros_like(theta) if grad else None
    for j in steps:
        if grad:
            phi, lin = stepper.linearise(v[j], j)
        else:
            phi = stepper.step(v[j], j)
        r = (phi - targets[j]) / h
        Mr = stepper.space.mass(r)
        loss += 0.5 * float(r @ Mr) / m
        if grad:
            g += lin.vjp_theta(Mr) / (h * m)
    return loss, g


def one_step_loss(stepper: Stepper, theta: np.ndarray, v: np.ndarray, *, steps: Optional[Sequence[int]] = None,
                  grad: bool = True):
    """Teacher-forced one-step loss on a trajectory, ``T_j = v_{j+1}`` in :func:`field_fit_loss`
    (Arjun's H1 objective on given states)."""
    return field_fit_loss(stepper, theta, v, v[1:], steps=steps, grad=grad)


# ---------------------------------------------------------------------------
# the joint MAP objective
# ---------------------------------------------------------------------------

@dataclass
class JointProblem:
    """The joint MAP problem's data: observations and the model-error std ``sigma_c``.

    ``J(v, θ) = (1/n)[½ Σ_j ‖√ω_j (H_j v_j − y_j)‖²/σ² + ½ Σ_j ‖r_j‖²_M/σ_c²]``,
    ``r_j = (v_{j+1} − Φ_θ(v_j))/h``.
    """

    stepper: Stepper
    obs: Observations
    sigma_c: float


def joint_value_grad(jp: JointProblem, v: np.ndarray, theta: np.ndarray, *, grad: bool = True):
    """``J(v, θ)`` and (``grad``) its gradient ``(g_v (dual, (n+1, N)), g_θ)``."""
    st, obs = jp.stepper, jp.obs
    st.theta = theta
    n, h = v.shape[0] - 1, st.h
    s2, sc2 = obs.sigma**2, jp.sigma_c**2
    J = 0.0
    gv = np.zeros_like(v) if grad else None
    gth = np.zeros_like(theta) if grad else None
    for j in range(n + 1):
        if observed(obs, j):
            w = obs.weights(j)
            r = obs.apply(v[j], j) - obs.data(j)
            J += 0.5 * float(np.sum(w * r * r)) / s2
            if grad:
                gv[j] += obs.adjoint(w * r, j) / s2
    for j in range(n):
        if grad:
            phi, lin = st.linearise(v[j], j)
        else:
            phi = st.step(v[j], j)
        r = (v[j + 1] - phi) / h
        Mr = st.space.mass(r)
        J += 0.5 * float(r @ Mr) / sc2
        if grad:
            gv[j + 1] += Mr / (h * sc2)
            gv[j] -= lin.vjp(Mr) / (h * sc2)
            gth -= lin.vjp_theta(Mr) / (h * sc2)
    if grad:
        gv /= n
        gth /= n
    return J / n, (gv, gth) if grad else None
