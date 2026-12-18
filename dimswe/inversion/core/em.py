"""EM0: field inversion by projection LSR, then a model fit to the inferred field.

As in the LSR-θ notes (mlparareal ``experiments/lsrtheta``, ``julia/l96/em_l96_lib.jl``):

* E-step 0 is *field inversion* with the base step ``Ψ`` alone: projection-LSR sweeps for
  states and a correction field ``(v, c)`` with ``v_{j+1} = Ψ(v_j) + h c_j``, from a
  background with ``c = 0``. No learned model and no ``θ`` enter.
* The M-step fits the learned model to the field: ``N_θ(v_j) ≈ c_j`` for an additive closure,
  in general ``Φ_θ(v_j) ≈ Ψ(v_j) + h c_j`` (:func:`.objectives.field_fit_loss`).

The background is an input (a model run remapped to the data by default, or e.g. a reanalysis).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .interfaces import Observations, Stepper, observed
from .lsr import ProjectionOptions, ProjectionPrior, projection_lsr
from .objectives import data_interval, field_fit_loss, field_targets
from .optim import LBFGSResult, lbfgs


@dataclass
class MStepOptions:
    """M-step settings: L-BFGS iterations and stopping tolerances."""

    maxit: int = 500
    gtol: float = 1e-7
    ftol: float = 1e-9


@dataclass
class EM0Result:
    """Inferred states ``v`` and field ``c``, fitted parameters, and the traces."""

    v: np.ndarray
    c: np.ndarray
    theta: np.ndarray
    defects: List[float] = field(default_factory=list)
    fit: Optional[LBFGSResult] = None


def remapped_background(psi: Stepper, obs: Observations, x0: np.ndarray) -> np.ndarray:
    """``x0`` remapped at point 0, then ``Ψ``, remapped to the data at the data times."""
    v = np.empty((obs.n + 1, x0.size))
    v[0] = obs.remap(x0, 0) if observed(obs, 0) else x0
    for j in range(obs.n):
        nxt = psi.step(v[j], j)
        v[j + 1] = obs.remap(nxt, j + 1) if observed(obs, j + 1) else nxt
    return v


def field_inversion(psi: Stepper, obs: Observations, background: np.ndarray, opts: ProjectionOptions,
                    *, prior: Optional[ProjectionPrior] = None, onsweep: Optional[Callable] = None):
    """E-step 0: projection LSR with ``Ψ`` from ``background`` and ``c = 0``. Returns ``(v, c, defects)``.

    ``prior``: the metric (default: the scalar prior of ``opts``; see :func:`.lsr.wiener_prior`).
    """
    v = background.copy()
    c = np.zeros((obs.n, v.shape[1]))
    trace = projection_lsr(psi, obs, v, c, opts, prior=prior, data_interval=data_interval(obs), onsweep=onsweep)
    return v, c, trace


def fit_to_field(model: Stepper, psi: Stepper, v: np.ndarray, c: np.ndarray, theta_init: np.ndarray,
                 opts: MStepOptions, *, steps=None, callback=None) -> LBFGSResult:
    """M-step: L-BFGS on :func:`.objectives.field_fit_loss` with targets ``Ψ(v_j) + h c_j``."""
    targets = field_targets(psi, v, c)
    fg = lambda th: field_fit_loss(model, th, v, targets, steps=steps)
    res = lbfgs(fg, theta_init, maxit=opts.maxit, gtol=opts.gtol, ftol=opts.ftol, callback=callback)
    model.theta = res.x
    return res


def em0(psi: Stepper, model: Stepper, obs: Observations, background: np.ndarray, theta_init: np.ndarray, *,
        estep_opts: ProjectionOptions = ProjectionOptions(), mstep_opts: MStepOptions = MStepOptions(),
        prior: Optional[ProjectionPrior] = None, steps=None) -> EM0Result:
    """EM0: :func:`field_inversion` with ``Ψ``, then :func:`fit_to_field` of ``model``.

    ``steps`` restricts the fit to a subset of steps (e.g. the training part of the window).
    """
    v, c, trace = field_inversion(psi, obs, background, estep_opts, prior=prior)
    fit = fit_to_field(model, psi, v, c, theta_init, mstep_opts, steps=steps)
    return EM0Result(v, c, fit.x, trace, fit)
