"""Work accounting: a Stepper wrapper that counts steps and products.

The study's work unit is the forward-sweep equivalent (FSE): wall time over the time of one
sweep of the model over the window. Counts complement the timings (one ``step`` or
``linearise`` is one forward step; ``jvp``/``vjp`` are tangent/adjoint steps).
"""

from __future__ import annotations

import time
from collections import Counter


class CountingStepper:
    """Forwards the Stepper protocol to ``inner`` and counts its calls in ``counts``."""

    def __init__(self, inner):
        self.inner = inner
        self.counts: Counter = Counter()

    space = property(lambda self: self.inner.space)
    h = property(lambda self: self.inner.h)

    @property
    def theta(self):
        """The inner stepper's parameters."""
        return self.inner.theta

    @theta.setter
    def theta(self, value):
        self.inner.theta = value

    def step(self, v, j):
        """Counted ``step``."""
        self.counts["step"] += 1
        return self.inner.step(v, j)

    def linearise(self, v, j):
        """Counted ``linearise``; its products are counted too."""
        self.counts["step"] += 1
        phi, lin = self.inner.linearise(v, j)
        return phi, _CountingLinearisation(lin, self.counts)

    def linear_diag(self):
        """The inner stepper's diagonal estimate."""
        return self.inner.linear_diag()


class _CountingLinearisation:
    def __init__(self, lin, counts):
        self.lin, self.counts = lin, counts

    def jvp(self, dx):
        self.counts["jvp"] += 1
        return self.lin.jvp(dx)

    def vjp(self, lam):
        self.counts["vjp"] += 1
        return self.lin.vjp(lam)

    def jvp_theta(self, d):
        self.counts["jvp_theta"] += 1
        return self.lin.jvp_theta(d)

    def vjp_theta(self, lam):
        self.counts["vjp_theta"] += 1
        return self.lin.vjp_theta(lam)


def sweep_time(stepper, v0, n: int, repeats: int = 1) -> float:
    """Seconds for one forward sweep of ``n`` steps from ``v0`` (the FSE unit), best of ``repeats``."""
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        v = v0
        for j in range(n):
            v = stepper.step(v, j)
        best = min(best, time.perf_counter() - t)
    return best
