"""L-BFGS with Armijo backtracking: port of ``lbfgs!`` in mlparareal ``common/joint_lib.jl``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np


@dataclass
class LBFGSResult:
    """The final iterate and value, and per iteration ``(it, f, ‖g‖, evaluations)``."""

    x: np.ndarray
    f: float
    trace: List[Tuple[int, float, float, int]] = field(default_factory=list)
    message: str = ""


def lbfgs(fg: Callable[[np.ndarray], Tuple[float, np.ndarray]], x0: np.ndarray, *, maxit: int, mem: int = 20,
          gtol: float = 0.0, ftol: float = 0.0, fpatience: int = 5,
          callback: Optional[Callable[[int, np.ndarray, float, np.ndarray], None]] = None,
          every: int = 10) -> LBFGSResult:
    """Minimise ``f`` with L-BFGS (two-loop recursion, ``H₀ = γI``, ``γ = sᵀy/yᵀy``).

    ``fg(x) -> (f, g)``. Armijo backtracking (``c₁ = 1e-4``, halving; the first step scaled to
    ``‖d‖ = 1e-3 ‖x‖`` as in ``lbfgs!``, or to ``1e-3`` from ``x = 0``, where ``lbfgs!`` cannot move). Stops at ``maxit``, ``‖g‖ ≤ gtol ‖g₀‖``, or (``ftol > 0``) after
    ``fpatience`` consecutive iterations that each lower ``f`` by at most ``ftol |f|``.
    """
    x = np.array(x0, dtype=float)
    f, g = fg(x)
    g0 = np.linalg.norm(g)
    S, Y, rho = [], [], []
    nfg, nflat = 1, 0
    res = LBFGSResult(x, f, [(0, f, g0, 1)])
    first_scale = lambda: 1e-3 * (np.linalg.norm(x) or 1.0) / max(np.linalg.norm(g), 1e-300)
    for it in range(1, maxit + 1):
        q = -g.copy()
        alpha = np.zeros(len(S))
        for i in range(len(S) - 1, -1, -1):
            alpha[i] = rho[i] * (S[i] @ q)
            q -= alpha[i] * Y[i]
        q *= first_scale() if not S else (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
        for i in range(len(S)):
            beta = rho[i] * (Y[i] @ q)
            q += (alpha[i] - beta) * S[i]
        d, gd = q, g @ q
        if gd >= 0:     # not a descent direction: restart from the scaled gradient
            d = -g * first_scale()
            gd = g @ d
            S, Y, rho = [], [], []
        t = 1.0
        xn = x + t * d
        fn, gn = fg(xn)
        nfg += 1
        while not (fn <= f + 1e-4 * t * gd) and t > 1e-10:
            t /= 2
            xn = x + t * d
            fn, gn = fg(xn)
            nfg += 1
        if t <= 1e-10:
            res.message = f"line search failed at iteration {it}"
            break
        s, y = xn - x, gn - g
        if s @ y > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            S.append(s); Y.append(y); rho.append(1.0 / (s @ y))
            if len(S) > mem:
                S.pop(0); Y.pop(0); rho.pop(0)
        nflat = nflat + 1 if f - fn <= ftol * abs(f) else 0
        x, f, g = xn, fn, gn
        res.trace.append((it, f, float(np.linalg.norm(g)), nfg))
        if callback is not None and it % every == 0:
            callback(it, x, f, g)
        if np.linalg.norm(g) <= gtol * g0:
            res.message = "gtol"
            break
        if ftol > 0 and nflat >= fpatience:
            res.message = f"stalled (relative decrease <= {ftol} for {fpatience} iterations)"
            break
    res.x, res.f = x, f
    return res
