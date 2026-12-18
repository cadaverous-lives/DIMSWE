"""Lorenz-96 reference backend in numpy (for tests and method development).

``Φ_θ(x) = Ψ(x) + h N_θ(x)``: ``Ψ`` one classical RK4 step of

    dx_k/dt = (x_{k+1} − x_{k−2}) x_{k−1} − x_k + F,

and ``N_θ`` a pointwise polynomial closure ``N_θ(x)_k = Σ_p θ_p x_k^p`` (``p = 0..degree``),
the cubic closure of the mlparareal L96 study. ``M = I``. Observations select sites.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


class IdentitySpace:
    """``R^N`` with ``M = I``."""

    def __init__(self, size: int):
        self.size = size

    def mass(self, x):
        """``M x = x``."""
        return x.copy()

    def riesz(self, g):
        """``M⁻¹ g = g``."""
        return g.copy()

    def mass_diag(self):
        """Ones."""
        return np.ones(self.size)


# --- the L96 right-hand side and its derivatives (performance-critical kernels) ---

def l96_rhs(x, F):
    """``(x_{k+1} − x_{k−2}) x_{k−1} − x_k + F`` (periodic)."""
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F


def l96_jvp(x, w):
    """``f'(x) w``."""
    return ((np.roll(w, -1) - np.roll(w, 2)) * np.roll(x, 1)
            + (np.roll(x, -1) - np.roll(x, 2)) * np.roll(w, 1) - w)


def l96_vjp(x, lam):
    """``f'(x)ᵀ λ``: ``λ_{m−1} x_{m−2} − λ_{m+2} x_{m+1} + λ_{m+1}(x_{m+2} − x_{m−1}) − λ_m``."""
    return (np.roll(lam, 1) * np.roll(x, 2) - np.roll(lam, -2) * np.roll(x, -1)
            + np.roll(lam, -1) * (np.roll(x, -2) - np.roll(x, 1)) - lam)


_RK4_A = (0.0, 0.5, 0.5, 1.0)
_RK4_B = (1.0 / 6, 1.0 / 3, 1.0 / 3, 1.0 / 6)


def rk4_stages(x, h, F):
    """The RK4 stage states ``X_i`` and stage slopes ``K_i = f(X_i)``."""
    X, K = [], []
    for i in range(4):
        Xi = x if i == 0 else x + _RK4_A[i] * h * K[i - 1]
        X.append(Xi)
        K.append(l96_rhs(Xi, F))
    return X, K


def rk4_jvp(X, h, w):
    """Tangent of the RK4 step through its stages."""
    out = w.copy()
    dK = None
    for i in range(4):
        dXi = w if i == 0 else w + _RK4_A[i] * h * dK
        dK = l96_jvp(X[i], dXi)
        out += h * _RK4_B[i] * dK
    return out


def rk4_vjp(X, h, lam):
    """Transpose of :func:`rk4_jvp` (reverse through the stages)."""
    out = lam.copy()
    mu_next = None            # adjoint of stage slope K_{i}, accumulated from later stages
    for i in range(3, -1, -1):
        bar_K = h * _RK4_B[i] * lam
        if mu_next is not None:
            bar_K = bar_K + _RK4_A[i + 1] * h * mu_next
        bar_X = l96_vjp(X[i], bar_K)
        out += bar_X
        mu_next = bar_X
    return out


# --- the stepper ---

class L96Linearisation:
    """RK4 stages and the closure's features at one state."""

    def __init__(self, X, x, theta, h):
        self.X, self.x, self.theta, self.h = X, x, theta, h
        self.powers = np.vstack([x**p for p in range(theta.size)])           # (P, N)
        dpow = [np.zeros_like(x)] + [p * x ** (p - 1) for p in range(1, theta.size)]
        self.dN = theta @ np.vstack(dpow)                                     # N'(x), diagonal

    def jvp(self, dx):
        """``(Ψ'(x) + h N'(x)) dx``."""
        return rk4_jvp(self.X, self.h, dx) + self.h * self.dN * dx

    def vjp(self, lam):
        """``(Ψ'(x) + h N'(x))ᵀ λ``."""
        return rk4_vjp(self.X, self.h, lam) + self.h * self.dN * lam

    def jvp_theta(self, dtheta):
        """``h Σ_p dθ_p x^p``."""
        return self.h * (dtheta @ self.powers)

    def vjp_theta(self, lam):
        """``h (Σ_k λ_k x_k^p)_p``."""
        return self.h * (self.powers @ lam)


class L96Stepper:
    """``Φ_θ = RK4(L96) + h N_θ`` with a polynomial closure of ``degree``."""

    def __init__(self, N: int = 40, F: float = 8.0, h: float = 0.01, degree: int = 3,
                 theta: Optional[np.ndarray] = None):
        self.space = IdentitySpace(N)
        self.F, self.h = F, h
        self.theta = np.zeros(degree + 1) if theta is None else np.asarray(theta, float).copy()

    def closure(self, x):
        """``N_θ(x)``."""
        return sum(t * x**p for p, t in enumerate(self.theta))

    def step(self, v, j):
        """``Ψ(v) + h N_θ(v)``."""
        X, K = rk4_stages(v, self.h, self.F)
        return v + self.h * sum(b * k for b, k in zip(_RK4_B, K)) + self.h * self.closure(v)

    def linearise(self, v, j):
        """The step and its linearisation."""
        X, K = rk4_stages(v, self.h, self.F)
        phi = v + self.h * sum(b * k for b, k in zip(_RK4_B, K)) + self.h * self.closure(v)
        return phi, L96Linearisation(X, v.copy(), self.theta.copy(), self.h)

    def linear_diag(self):
        """``1 − h`` (the damping's share of the diagonal)."""
        return np.full(self.space.size, 1.0 - self.h)


# --- observations ---

@dataclass
class SiteObservations:
    """Noisy values of the sites ``sites[j]`` at the points where ``data[j]`` is not None."""

    n: int
    sigma: float
    size: int
    sites: List[Optional[np.ndarray]]
    values: List[Optional[np.ndarray]]

    def apply(self, v, j):
        """``v[sites_j]``."""
        return v[self.sites[j]]

    def adjoint(self, y, j):
        """Scatter ``y`` onto the observed sites."""
        out = np.zeros(self.size)
        out[self.sites[j]] = y
        return out

    def data(self, j):
        """``y_j``."""
        return self.values[j]

    def weights(self, j):
        """Ones on the sensors of an observed point."""
        return None if self.values[j] is None else np.ones(len(self.sites[j]))

    def mask(self, j):
        """1 on the observed sites."""
        if self.values[j] is None:
            return None
        m = np.zeros(self.size)
        m[self.sites[j]] = 1.0
        return m

    def remap(self, v, j):
        """``v`` with the observed sites set to the data."""
        out = v.copy()
        if self.values[j] is not None:
            out[self.sites[j]] = self.values[j]
        return out


def truth_trajectory(stepper: L96Stepper, x0: np.ndarray, n: int, spinup: int = 0) -> np.ndarray:
    """``n + 1`` states of the stepper from ``x0`` after ``spinup`` steps."""
    x = x0.copy()
    for j in range(spinup):
        x = stepper.step(x, j)
    traj = [x]
    for j in range(n):
        traj.append(stepper.step(traj[-1], j))
    return np.array(traj)


def sparse_observations(traj: np.ndarray, *, every: int, site_stride: int, sigma: float,
                        rng: np.random.Generator) -> SiteObservations:
    """Every ``site_stride``-th site every ``every`` steps, with noise ``σ`` (the ``half4`` pattern
    is ``site_stride = 2, every = 4``)."""
    n, N = traj.shape[0] - 1, traj.shape[1]
    sites = np.arange(0, N, site_stride)
    S, V = [], []
    for j in range(n + 1):
        if j % every == 0:
            S.append(sites)
            V.append(traj[j, sites] + sigma * rng.standard_normal(sites.size))
        else:
            S.append(None)
            V.append(None)
    return SiteObservations(n, sigma, N, S, V)
