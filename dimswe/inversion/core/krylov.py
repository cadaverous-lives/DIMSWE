"""Preconditioned conjugate gradients on arrays of any shape (performance-critical kernels).

The operator ``A`` maps an array to an array of the same shape and is symmetric positive
definite in the plain pairing ``sum(x * y)``. The preconditioner is either an array
(the inverse diagonal, applied elementwise) or a callable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Union

import numpy as np

Precond = Union[None, np.ndarray, Callable[[np.ndarray], np.ndarray]]


@dataclass
class CGResult:
    """A Krylov solve's solution, iteration count and final relative residual ``‖r‖/‖b‖``."""

    x: np.ndarray
    iterations: int
    relres: float


def _dot(a, b):
    """Plain pairing of two arrays of the same shape."""
    return float(np.vdot(a, b))


def _apply_precond(M: Precond, r):
    """``M r`` for an inverse-diagonal array, a callable, or ``None`` (identity)."""
    if M is None:
        return r.copy()
    if callable(M):
        return M(r)
    return M * r


def pcg(A, b, M: Precond = None, *, x0=None, tol=1e-10, maxiter=500, atol=0.0) -> CGResult:
    """Preconditioned CG on ``A x = b``.

    Stops at ``‖r‖ ≤ max(tol ‖b‖, atol)``, after ``maxiter`` iterations, or at a
    non-positive curvature (the iterate so far is returned). ``x0`` warm-starts.
    """
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b - A(x) if x0 is not None else b.copy()
    bnorm = np.sqrt(_dot(b, b))
    if bnorm == 0.0:
        return CGResult(x, 0, 0.0)
    stop = max(tol * bnorm, atol)
    z = _apply_precond(M, r)
    p = z.copy()
    rz = _dot(r, z)
    k = 0
    rnorm = np.sqrt(_dot(r, r))
    while k < maxiter and rnorm > stop:
        Ap = A(p)
        pAp = _dot(p, Ap)
        if pAp <= 0.0:
            break
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        k += 1
        rnorm = np.sqrt(_dot(r, r))
        if rnorm <= stop:
            break
        z = _apply_precond(M, r)
        rz_new = _dot(r, z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    return CGResult(x, k, rnorm / bnorm)


def fpcg(A, b, M: Precond = None, *, tol=1e-4, maxiter=100) -> CGResult:
    """Flexible PCG (Polak–Ribière β) on ``A x = b`` from ``x = 0``.

    The preconditioner may change between applications (e.g. an inexact inner solve such as
    an LSR sweep); port of ``fpcg`` in mlparareal ``common/joint_lib.jl``.
    """
    x = np.zeros_like(b)
    r = b.copy()
    bnorm = np.sqrt(_dot(b, b))
    if bnorm == 0.0:
        return CGResult(x, 0, 0.0)
    z = _apply_precond(M, r)
    p = z.copy()
    rz = _dot(r, z)
    k = 0
    rnorm = bnorm
    while k < maxiter and rnorm > tol * bnorm:
        Ap = A(p)
        pAp = _dot(p, Ap)
        if pAp <= 0.0:
            break
        alpha = rz / pAp
        x += alpha * p
        r_old = r.copy()
        r -= alpha * Ap
        k += 1
        rnorm = np.sqrt(_dot(r, r))
        if rnorm <= tol * bnorm:
            break
        z = _apply_precond(M, r)
        rz_new = _dot(r, z)
        beta = max(0.0, (rz_new - _dot(r_old, z)) / rz)
        p = z + beta * p
        rz = rz_new
    return CGResult(x, k, rnorm / bnorm)
