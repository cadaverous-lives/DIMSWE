"""The protocols every backend implements, and nothing else.

Conventions
-----------
* Every vector is a flat ``float64`` numpy array of a backend's (rank-local) degrees of
  freedom. *Primal* arrays are states, fields and tangents; *dual* arrays are gradients,
  adjoints and residuals of weak forms.
* ``jvp`` maps primal to primal. ``vjp`` maps dual to dual and is the exact transpose of
  ``jvp`` in the plain coefficient pairing: ``y @ lin.jvp(x) == lin.vjp(y) @ x``.
* ``Space.mass`` maps primal to dual (``M x``) and ``Space.riesz`` dual to primal
  (``M⁻¹ g``). Norms of states and fields are mass-matrix norms, ``‖x‖²_M = x @ M x``.
* A model step is a whole step ``Φ_θ`` (``v_{j+1} = Φ_θ(v_j)``), not ``Ψ + h N_θ``.
  The additive case is a stepper whose ``step`` returns ``Ψ(v) + h N_θ(v)``.

A field (model error, forcing) enters additively, ``v_{j+1} = Φ_θ(v_j) + h c_j``, so its
products are ``h q`` and need nothing from the backend. A backend whose forcing acts
inside the step adds ``cjvp``/``cvjp`` (the products with ``∂Φ/∂c``) to its
linearisations; :func:`is_forced` tells the algorithms which path to take.
"""

from __future__ import annotations

from typing import Optional, Protocol, Tuple, runtime_checkable

import numpy as np

Array = np.ndarray


@runtime_checkable
class Space(Protocol):
    """The state space: its size and its mass matrix ``M``."""

    size: int

    def mass(self, x: Array) -> Array:
        """``M x``: primal to dual."""

    def riesz(self, g: Array) -> Array:
        """``M⁻¹ g``: dual to primal (a mass solve)."""

    def mass_diag(self) -> Array:
        """A positive diagonal (lumped) approximation of ``M``, for preconditioners."""


@runtime_checkable
class Linearisation(Protocol):
    """``Φ_θ`` linearised at one state. May hold the step's stages or recompute them."""

    def jvp(self, dx: Array) -> Array:
        """``(∂Φ/∂v) dx``: primal to primal."""

    def vjp(self, lam: Array) -> Array:
        """``(∂Φ/∂v)ᵀ λ``: dual to dual."""

    def jvp_theta(self, dtheta: Array) -> Array:
        """``(∂Φ/∂θ) dθ``: parameter direction to primal."""

    def vjp_theta(self, lam: Array) -> Array:
        """``(∂Φ/∂θ)ᵀ λ``: dual to a parameter-space gradient."""


@runtime_checkable
class Stepper(Protocol):
    """One model step ``Φ_θ`` with its parameters ``θ``.

    ``theta`` is a flat array that the algorithms read and assign (``stepper.theta = x``);
    a backend maps it to its own parameter layout. A stepper is not assumed re-entrant:
    parallel code takes one stepper per worker.
    """

    space: Space
    h: float
    theta: Array

    def step(self, v: Array, j: int) -> Array:
        """``Φ_θ(v)`` for step ``j`` (from time ``t_j`` to ``t_{j+1}``)."""

    def linearise(self, v: Array, j: int) -> Tuple[Array, Linearisation]:
        """``(Φ_θ(v), linearisation at v)``: one forward step that keeps what the products need."""

    def linear_diag(self) -> Optional[Array]:
        """A diagonal approximation of ``∂Φ/∂v`` for preconditioners, or ``None`` (identity)."""


@runtime_checkable
class Observations(Protocol):
    """Linear observations of the window's points ``j = 0..n``, with their data.

    ``apply``/``adjoint`` are ``H_j`` and ``H_jᵀ`` (``adjoint`` returns a dual array);
    ``weights(j)`` is ``ω_j`` per sensor, or ``None`` where point ``j`` is unobserved.
    ``mask(j)`` marks the observed degrees of freedom (a 0/1 primal array, or ``None``),
    and ``remap(v, j)`` returns ``v`` with the observed values replaced by the data (the
    projection onto ``{H_j v = y_j}`` for a selection ``H_j``).
    """

    n: int
    sigma: float

    def apply(self, v: Array, j: int) -> Array:
        """``H_j v``."""

    def adjoint(self, y: Array, j: int) -> Array:
        """``H_jᵀ y`` (dual)."""

    def data(self, j: int) -> Optional[Array]:
        """``y_j``, or ``None`` where point ``j`` is unobserved."""

    def weights(self, j: int) -> Optional[Array]:
        """``ω_j`` (per sensor), or ``None`` where point ``j`` is unobserved."""

    def mask(self, j: int) -> Optional[Array]:
        """0/1 indicator of the observed degrees of freedom at point ``j``, or ``None``."""

    def remap(self, v: Array, j: int) -> Array:
        """``v`` with its observed degrees of freedom set to the data."""


def is_forced(lin: Linearisation) -> bool:
    """Whether a linearisation carries its own field products (``cjvp``/``cvjp``)."""
    return hasattr(lin, "cjvp") and hasattr(lin, "cvjp")


def observed(obs: Observations, j: int) -> bool:
    """Whether point ``j`` carries data."""
    return obs.weights(j) is not None
