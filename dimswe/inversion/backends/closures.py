"""Pointwise moist-physics closures with hand-written derivatives (numpy, performance-critical).

A closure maps features at the quadrature (carrier) nodes, ``F = (h, S, Qv, Qc, B)`` per node
(array ``(nq, 5)``), to the four moist source densities ``G = (S_t, Qv_t, Qc_t, Qr_t)``
(``(nq, 4)``). The three setups of DIMSWE ``learned-physics`` (``test2b_rain_learning.py``):

* ``A``: the network returns the net vapour rate ``A``; rain ``R`` is analytical;
* ``B``: the network returns ``(A, R)``;
* ``C``: the network returns the four source densities directly;

and ``analytic``: the exact law (no network; the reference and the truth model). For ``A``
and ``B`` the sources are ``G = (h β₂ A, h A, −h (A + R), h R)``.

The analytical rates follow ``dimswe.physics.ThreeWayPhysics.rhs`` on ``main``, including
its cap of rain production by the cloud water left after evaporation.

Derivatives with respect to the features and the flat parameter vector are exact (``jvp``,
``vjp``, ``jvp_theta``, ``vjp_theta`` on :meth:`MoistClosure.linearise`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

FEATURES = ("h", "S", "Qv", "Qc", "B")
SOURCES = ("S", "Qv", "Qc", "Qr")
OUTPUTS = {"A": ("A",), "B": ("A", "R"), "C": SOURCES, "analytic": ()}


# ---------------------------------------------------------------------------
# dense MLP on a batch (performance-critical)
# ---------------------------------------------------------------------------

_ACT = {
    "tanh": (np.tanh, lambda z, a: 1.0 - a * a),
    "silu": (lambda z: z / (1.0 + np.exp(-z)),
             lambda z, a: (1.0 / (1.0 + np.exp(-z))) * (1.0 + z * (1.0 - 1.0 / (1.0 + np.exp(-z))))),
}


@dataclass
class MLP:
    """A dense network ``sizes[0] → … → sizes[-1]`` with activation on the hidden layers.

    Parameters are one flat vector, layer by layer: ``W_l`` (``(n_in, n_out)``, row major) then
    ``b_l``, the layout of Arjun's ``DenseMLP`` pytrees flattened in order.
    """

    sizes: Tuple[int, ...]
    activation: str = "tanh"

    @property
    def nparams(self) -> int:
        """Number of parameters."""
        return sum(a * b + b for a, b in zip(self.sizes[:-1], self.sizes[1:]))

    def unpack(self, theta) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Views ``[(W_l, b_l)]`` into the flat parameter vector."""
        out, k = [], 0
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            W = theta[k:k + a * b].reshape(a, b); k += a * b
            out.append((W, theta[k:k + b])); k += b
        return out

    def init(self, rng: np.random.Generator, last_scale: float = 1.0) -> np.ndarray:
        """Glorot-uniform weights, zero biases; the last layer scaled by ``last_scale``."""
        theta = np.zeros(self.nparams)
        layers = self.unpack(theta)
        for l, (W, _) in enumerate(layers):
            lim = np.sqrt(6.0 / (W.shape[0] + W.shape[1]))
            W[...] = rng.uniform(-lim, lim, W.shape) * (last_scale if l == len(layers) - 1 else 1.0)
        return theta

    def forward(self, theta, X):
        """Outputs ``(nq, n_out)`` and the cache ``(inputs, pre-activations, activations)``."""
        act, _ = _ACT[self.activation]
        layers = self.unpack(theta)
        A, Z = [X], []
        for l, (W, b) in enumerate(layers):
            z = A[-1] @ W + b
            Z.append(z)
            A.append(act(z) if l < len(layers) - 1 else z)
        return A[-1], (A, Z)

    def jvp(self, theta, cache, dX=None, dtheta=None):
        """Output tangent for an input tangent ``dX`` and a parameter tangent ``dtheta``."""
        _, dact = _ACT[self.activation]
        A, Z = cache
        layers = self.unpack(theta)
        dlayers = self.unpack(dtheta) if dtheta is not None else None
        d = dX
        for l, (W, b) in enumerate(layers):
            dz = np.zeros_like(Z[l]) if d is None else d @ W
            if dlayers is not None:
                dW, db = dlayers[l]
                dz = dz + A[l] @ dW + db
            d = dz * dact(Z[l], A[l + 1]) if l < len(layers) - 1 else dz
        return d

    def vjp(self, theta, cache, Ybar, want_x=True, want_theta=True):
        """``(X̄, θ̄)`` for an output cotangent ``Ybar`` (either may be skipped: ``None``)."""
        _, dact = _ACT[self.activation]
        A, Z = cache
        layers = self.unpack(theta)
        gtheta = np.zeros(self.nparams) if want_theta else None
        glayers = self.unpack(gtheta) if want_theta else None
        g = Ybar
        for l in range(len(layers) - 1, -1, -1):
            W, _ = layers[l]
            if l < len(layers) - 1:
                g = g * dact(Z[l], A[l + 1])
            if want_theta:
                glayers[l][0][...] = A[l].T @ g
                glayers[l][1][...] = g.sum(axis=0)
            if l > 0 or want_x:
                g = g @ W.T
        return (g if want_x else None), gtheta


# ---------------------------------------------------------------------------
# the analytical moist rates and their feature derivatives
# ---------------------------------------------------------------------------

@dataclass
class MoistConstants:
    """Constants of ``ThreeWayPhysics``: ``g, q0, H0, L, gamma_r, qprecip`` and ``dt`` (= τ_v = τ_r)."""

    g: float
    q0: float
    H0: float
    L: float
    gamma_r: float
    qprecip: float
    dt: float

    @property
    def beta2(self) -> float:
        """``β₂ = g L``."""
        return self.g * self.L


def analytic_rates(F, k: MoistConstants, want_jac: bool = False):
    """``A = E − C`` and ``R`` per node, and (``want_jac``) their gradients ``(nq, 5)`` in the features.

    The law of ``ThreeWayPhysics.rhs`` (main): ``C = max(0, γ_v (q_v − q_sat)/τ)``,
    ``E = min(q_c/Δt, max(0, γ_v (q_sat − q_v)/τ))``,
    ``R = min(max(0, γ_r (q_c − q_p)/τ), max(0, q_c/Δt − E))``. The gradients take the active
    branch of every ``max``/``min`` (ties go to the first argument, as UFL's conditional).
    """
    h, S, Qv, Qc, B = (F[:, i] for i in range(5))
    tau = k.dt
    qv, qc, s = Qv / h, Qc / h, S / h
    qsat = k.q0 * k.H0 / (h + B) * np.exp(20.0 * (1.0 - s / k.g))
    gam = 1.0 / (1.0 + 20.0 * qsat * k.beta2 / k.g)
    u = gam * (qv - qsat) / tau          # condensation if positive, evaporation potential if negative
    C = np.maximum(0.0, u)
    e0 = np.maximum(0.0, -u)
    E = np.minimum(qc / k.dt, e0)
    r0 = np.maximum(0.0, k.gamma_r * (qc - k.qprecip) / tau)
    cap = np.maximum(0.0, qc / k.dt - E)
    R = np.minimum(r0, cap)
    A = E - C
    if not want_jac:
        return A, R, None, None
    # gradients of the primitive quantities in (h, S, Qv, Qc, B)
    z = np.zeros_like(h)
    d_qv = np.stack([-qv / h, z, 1.0 / h, z, z], axis=1)
    d_qc = np.stack([-qc / h, z, z, 1.0 / h, z], axis=1)
    d_s = np.stack([-s / h, 1.0 / h, z, z, z], axis=1)
    # q_sat = c/(h+B) exp(20(1 − s/g)): ∂ = q_sat [−1/(h+B) (∂h + ∂B) − 20/g ∂s]
    d_hB = np.stack([np.ones_like(h), z, z, z, np.ones_like(h)], axis=1)
    d_qsat = qsat[:, None] * (-d_hB / (h + B)[:, None] - (20.0 / k.g) * d_s)
    d_gam = -(gam**2)[:, None] * (20.0 * k.beta2 / k.g) * d_qsat
    d_u = (d_gam * (qv - qsat)[:, None] + gam[:, None] * (d_qv - d_qsat)) / tau
    d_C = np.where((u >= 0.0)[:, None], d_u, 0.0)
    d_e0 = np.where((u < 0.0)[:, None], -d_u, 0.0)
    d_E = np.where((qc / k.dt <= e0)[:, None], d_qc / k.dt, d_e0)
    d_r0 = np.where((k.gamma_r * (qc - k.qprecip) / tau >= 0.0)[:, None], (k.gamma_r / tau) * d_qc, 0.0)
    d_cap = np.where((qc / k.dt - E >= 0.0)[:, None], d_qc / k.dt - d_E, 0.0)
    d_R = np.where((r0 <= cap)[:, None], d_r0, d_cap)
    return A, R, d_E - d_C, d_R


# ---------------------------------------------------------------------------
# the closure
# ---------------------------------------------------------------------------

@dataclass
class Normalisation:
    """Affine input coordinates ``(F − offset)/scale`` and output scales (per network output)."""

    offset: np.ndarray
    scale: np.ndarray
    out_scale: np.ndarray

    @staticmethod
    def identity(n_out: int) -> "Normalisation":
        """No normalisation."""
        return Normalisation(np.zeros(5), np.ones(5), np.ones(max(n_out, 1)))

    @staticmethod
    def fit(F: np.ndarray, out_rms: Sequence[float], weights: Optional[np.ndarray] = None) -> "Normalisation":
        """Weighted mean / RMS of the features (degenerate scales → 1) and the given output RMS."""
        w = np.ones(F.shape[0]) if weights is None else weights
        w = w / w.sum()
        mean = w @ F
        rms = np.sqrt(w @ (F - mean) ** 2)
        rms[rms <= 1e-14 * np.maximum(1.0, np.abs(mean))] = 1.0
        return Normalisation(mean, rms, np.asarray(out_rms, float))


class MoistClosure:
    """``G_θ(F)``: setup ``A``/``B``/``C`` (a network) or ``analytic``.

    ``theta`` is the flat parameter vector (length 0 for ``analytic``). ``hidden`` and
    ``activation`` choose the network (Arjun's default: ``(32, 32)``, ``tanh``).
    """

    def __init__(self, setup: str, constants: MoistConstants, *, hidden=(32, 32), activation="tanh",
                 normalisation: Optional[Normalisation] = None):
        if setup not in OUTPUTS:
            raise ValueError(f"setup {setup!r}; expected one of {sorted(OUTPUTS)}")
        self.setup = setup
        self.k = constants
        n_out = len(OUTPUTS[setup])
        self.net = MLP((5, *hidden, n_out), activation) if n_out else None
        self.norm = normalisation or Normalisation.identity(n_out)

    @property
    def nparams(self) -> int:
        """Number of network parameters."""
        return 0 if self.net is None else self.net.nparams

    def init_params(self, rng: np.random.Generator, last_scale: float = 1.0) -> np.ndarray:
        """Initial parameters (``last_scale = 0``: zero output, i.e. the closure off for ``A``/``B``/``C``
        except for the analytical rain of ``A``)."""
        return np.zeros(0) if self.net is None else self.net.init(rng, last_scale)

    def sources(self, theta, F) -> np.ndarray:
        """``G_θ(F)``, ``(nq, 4)``."""
        return self.linearise(theta, F, derivatives=False).G

    def linearise(self, theta, F, derivatives: bool = True) -> "ClosureLinearisation":
        """The sources at ``F`` and what their products need."""
        return ClosureLinearisation(self, np.asarray(theta, float), F, derivatives)


def _rate_sources(h, A, R, beta2):
    """``(h β₂ A, h A, −h (A + R), h R)``."""
    return np.stack([h * beta2 * A, h * A, -h * (A + R), h * R], axis=1)


class ClosureLinearisation:
    """``G_θ`` at the features ``F``: values and the four products."""

    def __init__(self, closure: MoistClosure, theta, F, derivatives):
        self.c, self.theta, self.F = closure, theta, F
        k, nrm, s = closure.k, closure.norm, closure.setup
        self.h = F[:, 0]
        need_rates = s in ("A", "analytic")
        A_an, R_an, dA_an, dR_an = analytic_rates(F, k, want_jac=derivatives) if need_rates else (None,) * 4
        self.dA_an, self.dR_an = dA_an, dR_an
        if closure.net is not None:
            y, self.cache = closure.net.forward(theta, (F - nrm.offset) / nrm.scale)
            self.y = y * nrm.out_scale
        if s == "analytic":
            self.A, self.R = A_an, R_an
        elif s == "A":
            self.A, self.R = self.y[:, 0], R_an
        elif s == "B":
            self.A, self.R = self.y[:, 0], self.y[:, 1]
        if s == "C":
            self.G = self.y.copy()
        else:
            self.G = _rate_sources(self.h, self.A, self.R, k.beta2)

    # -- helpers: the network part in physical output units --
    def _net_jvp(self, dF=None, dtheta=None):
        nrm = self.c.norm
        dX = None if dF is None else dF / nrm.scale
        return self.c.net.jvp(self.theta, self.cache, dX, dtheta) * nrm.out_scale

    def _net_vjp(self, ybar, want_x=True, want_theta=True):
        nrm = self.c.norm
        gx, gth = self.c.net.vjp(self.theta, self.cache, ybar * nrm.out_scale, want_x, want_theta)
        return (None if gx is None else gx / nrm.scale), gth

    def _rates_tangent(self, dF, dy):
        """Tangents ``(dA, dR)`` of the rates from a feature tangent and a network-output tangent."""
        s = self.c.setup
        if s == "analytic":
            return np.einsum("qi,qi->q", self.dA_an, dF), np.einsum("qi,qi->q", self.dR_an, dF)
        if s == "A":
            return dy[:, 0], np.einsum("qi,qi->q", self.dR_an, dF)
        return dy[:, 0], dy[:, 1]

    def _sources_tangent(self, dh, dA, dR):
        """Tangent of ``(h β₂ A, h A, −h(A+R), h R)``."""
        b2 = self.c.k.beta2
        return np.stack([b2 * (dh * self.A + self.h * dA), dh * self.A + self.h * dA,
                         -(dh * (self.A + self.R) + self.h * (dA + dR)), dh * self.R + self.h * dR], axis=1)

    def jvp(self, dF):
        """``(∂G/∂F) dF``."""
        s = self.c.setup
        dy = None if s == "analytic" else self._net_jvp(dF=dF)
        if s == "C":
            return dy
        dA, dR = self._rates_tangent(dF, dy)
        return self._sources_tangent(dF[:, 0], dA, dR)

    def jvp_theta(self, dtheta):
        """``(∂G/∂θ) dθ``."""
        s = self.c.setup
        if s == "analytic":
            return np.zeros_like(self.G)
        dy = self._net_jvp(dtheta=dtheta)
        if s == "C":
            return dy
        zero = np.zeros_like(self.h)
        dA = dy[:, 0]
        dR = dy[:, 1] if s == "B" else zero
        return self._sources_tangent(zero, dA, dR)

    def _rates_cotangent(self, Gbar):
        """``(h̄, Ā, R̄)`` from a source cotangent (structured setups)."""
        b2 = self.c.k.beta2
        gS, gV, gC, gR = (Gbar[:, i] for i in range(4))
        hbar = b2 * self.A * gS + self.A * gV - (self.A + self.R) * gC + self.R * gR
        Abar = self.h * (b2 * gS + gV - gC)
        Rbar = self.h * (gR - gC)
        return hbar, Abar, Rbar

    def vjp(self, Gbar):
        """``(∂G/∂F)ᵀ Ḡ``, ``(nq, 5)``."""
        s = self.c.setup
        if s == "C":
            return self._net_vjp(Gbar, want_theta=False)[0]
        hbar, Abar, Rbar = self._rates_cotangent(Gbar)
        Fbar = np.zeros_like(self.F)
        Fbar[:, 0] += hbar
        if s == "analytic":
            return Fbar + Abar[:, None] * self.dA_an + Rbar[:, None] * self.dR_an
        if s == "A":
            Fbar += Rbar[:, None] * self.dR_an
            ybar = Abar[:, None]
        else:
            ybar = np.stack([Abar, Rbar], axis=1)
        return Fbar + self._net_vjp(ybar, want_theta=False)[0]

    def vjp_theta(self, Gbar):
        """``(∂G/∂θ)ᵀ Ḡ``."""
        s = self.c.setup
        if s == "analytic":
            return np.zeros(0)
        if s == "C":
            return self._net_vjp(Gbar, want_x=False)[1]
        _, Abar, Rbar = self._rates_cotangent(Gbar)
        ybar = Abar[:, None] if s == "A" else np.stack([Abar, Rbar], axis=1)
        return self._net_vjp(ybar, want_x=False)[1]
