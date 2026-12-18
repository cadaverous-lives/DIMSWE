"""Train a learned moist closure for DIMSWE from sparse, noisy observations: k-rollouts or EM0.

Twin experiment: the truth is the model with its analytical moist physics, run from the cfg's
initial condition after ``--spinup`` steps; the data are nodal values of ``--obs-fields`` every
``--obs-every`` steps with relative noise ``--noise``. The learned model replaces the moist
child by a closure of setup ``A``, ``B`` or ``C`` (``dimswe.inversion.backends.closures``).

* ``--method rollout``: k-step rollouts from the background at data times, scored at the
  sensors (L-BFGS on the whole training loss).
* ``--method em0``: field inversion by projection LSR with the moist-free split ``Ψ`` from the
  remapped background, then the fit of the closure to the inferred field.

The first ``--train`` fraction of the window trains; the rest is held out for evaluation:
forecasts from the truth at the first held-out step, compared field by field with the truth.

    python workflows/fieldinv_train.py --cfg mtswe-h1-physics.cfg --method em0 --setup A --out runs/em0_A
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from dimswe.inversion.backends import firedrake as fb
from dimswe.inversion.backends.closures import OUTPUTS, MoistClosure, Normalisation
from dimswe.inversion.core import objectives
from dimswe.inversion.core.em import field_inversion, fit_to_field, remapped_background, MStepOptions
from dimswe.inversion.core.lsr import ProjectionOptions, rate_weighted_field, wiener_prior
from dimswe.inversion.core.optim import lbfgs
from dimswe.inversion.core.work import CountingStepper, sweep_time
from dimswe.parameters import get_parameters


# ---------------------------------------------------------------------------
# the twin experiment
# ---------------------------------------------------------------------------

def make_problem(args):
    """Model, truth trajectory, observations, base step Ψ and background."""
    params = get_parameters(args.cfg)
    if args.dt is not None:
        params["timestepping"]["dt"] = args.dt
    if args.nx is not None:
        params["mesh"]["nx"] = params["mesh"]["ny"] = args.nx
    case = fb.build_case(params)
    k = fb.moist_constants(case)
    space = fb.FiredrakeSpace(case.model)
    truth = fb.SplitStepper(case, MoistClosure("analytic", k), space=space, cache=0)
    x = case.x0
    for j in range(args.spinup):
        x = truth.step(x, j)
    traj = [x]
    for j in range(args.nsteps):
        traj.append(truth.step(traj[-1], j))
    traj = np.array(traj)

    rng = np.random.default_rng(args.seed)
    idx = fb.field_dofs(space, args.obs_fields.split(","), args.obs_stride)
    # noise and weights per observed field: σ_f = noise · std_f, ω = (1/σ_f)², σ = 1
    sig = np.empty(idx.size)
    for f in args.obs_fields.split(","):
        s = space.slices[f]
        sel = (idx >= s.start) & (idx < s.stop)
        sig[sel] = args.noise * max(traj[:, s].std(), 1e-30)
    noise = sig * rng.standard_normal((args.nsteps + 1, idx.size))
    obs = fb.NodalObservations.from_trajectory(traj, idx, args.obs_every, noise, sigma=1.0)
    obs.w = 1.0 / sig**2
    obs.sigma_dofs = sig

    psi = fb.PrefixStepper(case, space=space)
    background = remapped_background(psi, obs, case.x0)   # the unspun initial condition as first guess
    return dict(case=case, k=k, space=space, traj=traj, obs=obs, psi=psi, background=background)


def make_closure(args, prob):
    """The closure with inputs normalised on the background and outputs scaled by its moisture tendency."""
    maps = fb.CarrierMaps(prob["case"], prob["space"])
    bg = prob["background"]
    F = np.concatenate([maps.features(v) for v in bg[:: max(1, args.obs_every)]])
    # tendency scales from the background's moisture changes over one data interval
    sl, dtau = prob["space"].slices, args.obs_every * prob["case"].dt
    dQv = np.concatenate([maps.I["Qv"] @ (bg[j + args.obs_every][sl["Qv"]] - bg[j][sl["Qv"]])
                          for j in range(0, args.nsteps - args.obs_every + 1, args.obs_every)]) / dtau
    dS = np.concatenate([maps.I["S"] @ (bg[j + args.obs_every][sl["S"]] - bg[j][sl["S"]])
                         for j in range(0, args.nsteps - args.obs_every + 1, args.obs_every)]) / dtau
    rate = max(np.sqrt(np.mean((dQv / F[: dQv.size, 0]) ** 2)), 1e-12)
    src = max(np.sqrt(np.mean(dQv**2)), 1e-12)
    out = {"A": [rate], "B": [rate, rate],
           "C": [max(np.sqrt(np.mean(dS**2)), 1e-12), src, src, src]}[args.setup]
    cl = MoistClosure(args.setup, prob["k"], hidden=tuple(args.hidden), activation=args.activation,
                      normalisation=Normalisation.fit(F, out))
    theta0 = cl.init_params(np.random.default_rng(args.seed), last_scale=args.init_scale)
    return cl, theta0


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def train_rollout(args, prob, model, theta0):
    """k-rollout fit by L-BFGS on the training starts."""
    obs = prob["obs"]
    starts, _ = objectives.rollout_starts(obs, args.k, train_fraction=args.train)
    ynorm = objectives.observation_norm(obs)
    fg = lambda th: objectives.rollout_loss(model, th, obs, prob["background"], starts, args.k, ynorm=ynorm)
    res = lbfgs(fg, theta0, maxit=args.maxit, gtol=args.gtol, ftol=args.ftol, callback=_log, every=args.every)
    return res.x, {"loss": res.f, "iterations": len(res.trace) - 1, "message": res.message}


def prior_scales(args, prob):
    """Per-dof ``σ_obs``, ``σ_bg`` and ``σ_c`` for :func:`wiener_prior`, from the data alone.

    * ``σ_obs``: the noise floor (known).
    * ``σ_bg`` of an observed field: from the innovations, ``var(y − H Ψ^K(v)) − σ_obs²`` at the data
      times (the background's forecast error over one data interval); of an unobserved field: the
      observed fields' relative forecast error times the field's spread, and at least ``K h σ_c``.
    * ``σ_c`` of an observed field: the defect the remap leaves at the data times, over ``K h``
      (the field accumulated over one interval, less the noise); of an unobserved moist field: the
      moist source structure ``S_t = β₂ Qv_t`` (``Qc_t``, ``Qr_t`` as ``Qv_t``); fields not in
      ``--field-fields`` get no field (``σ_c = 0``).
    """
    obs, sp, bg, psi = prob["obs"], prob["space"], prob["background"], prob["psi"]
    K, h, size = args.obs_every, prob["case"].dt, sp.size
    sig_obs = np.ones(size)
    sig_obs[obs.idx] = obs.sigma_dofs
    observed = args.obs_fields.split(",")
    innov, defect = {f: [] for f in observed}, {f: [] for f in observed}
    for j in range(K, obs.n + 1, K):
        x = bg[j - K]
        for i in range(K):
            x = psi.step(x, j - K + i)
        for f in observed:
            s = sp.slices[f]
            sel = (obs.idx >= s.start) & (obs.idx < s.stop)
            innov[f].append(obs.data(j)[sel] - x[obs.idx[sel]])
    rel, sig_bg, sig_c = [], np.empty(size), np.zeros(size)
    for f in observed:
        s = sp.slices[f]
        sel = (obs.idx >= s.start) & (obs.idx < s.stop)
        noise2 = np.mean(obs.sigma_dofs[sel] ** 2)
        e2 = max(np.mean(np.concatenate(innov[f]) ** 2) - noise2, noise2)
        spread = max(bg[:, s].std(), 1e-30)
        sig_bg[s] = np.sqrt(e2)
        rel.append(np.sqrt(e2) / spread)
        # the remap's jump at a data time is the field over K steps plus the noise
        defect[f] = np.sqrt(e2) / (K * h)
    k = prob["k"]
    qv = defect.get("Qv", None)
    for f in args.field_fields.split(","):
        s = sp.slices[f]
        if f in defect:
            sig_c[s] = defect[f]
        elif qv is not None:
            sig_c[s] = k.beta2 * qv if f == "S" else qv
        else:
            raise ValueError(f"no data to scale the field of {f}: observe Qv or {f}")
    for f, s in sp.slices.items():
        if f not in observed:
            # at least what one interval of the field moves it (a field missing from Ψ, e.g. cloud
            # water without moist physics, has no spread of its own in the background)
            sig_bg[s] = max(np.mean(rel) * bg[:, s].std(), K * h * sig_c[s].max(), 1e-30)
    return sig_obs, sig_bg, sig_c


def train_em0(args, prob, model, theta0):
    """Field inversion with Ψ, then the closure fitted to the field on the training steps."""
    opts = ProjectionOptions(w=args.w, ws=args.ws, nu=args.nu, sweeps=args.sweeps, block=args.block,
                             order=args.order, tol=args.cgtol)
    prior, diag = None, {}
    if args.prior == "wiener":
        sig_obs, sig_bg, sig_c = prior_scales(args, prob)
        h, sl = prob["case"].dt, prob["space"].slices
        # widen the filter (NOTE_LSR_FILTER.md: set wide and let the fit separate the state-correlated
        # signal from the noise): σ_c ← κ σ_c scales the half-power radius by κ; "nyquist" picks κ so
        # that the observed fields' half-power frequency h σ_c/σ_obs reaches the data's π/K
        omegas = []
        for f in args.obs_fields.split(","):
            s = sl[f]
            sel = (prob["obs"].idx >= s.start) & (prob["obs"].idx < s.stop)
            if sig_c[s].max() > 0:
                omegas.append(h * sig_c[s].max() / np.mean(prob["obs"].sigma_dofs[sel]))
        if args.widen == "nyquist":
            kappa = max(1.0, (np.pi / args.obs_every) / max(omegas)) if omegas else 1.0
        else:
            kappa = float(args.widen)
        sig_c = kappa * sig_c
        diag["widen"] = kappa
        prior = wiener_prior(prob["psi"], prob["obs"], sigma_obs=sig_obs, sigma_bg=sig_bg, sigma_c=sig_c, nu=args.nu)
        # widen along ω only: narrow λ back with W_c(M + κ_λ (hΛ)ᵀM(hΛ)), κ_λ = (κ² − 1)/z_W² keeping
        # the λ half-power at its Wiener value z_W = h σ_c/σ_obs (before widening)
        if args.narrow_lambda and kappa > 1.0 and omegas:
            z_w = max(omegas)
            kappa_l = (kappa**2 - 1.0) / z_w**2
            rate = fb.ChildRate(prob["case"], prob["space"], prob["background"].mean(axis=0))
            prior = rate_weighted_field(prior, prob["space"], rate, kappa_l)
            diag["kappa_lambda"] = kappa_l
        # half-power bandwidth of the field at the sensors, against the data's Nyquist frequency π/K
        for f in args.obs_fields.split(","):
            s = sl[f]
            sel = (prob["obs"].idx >= s.start) & (prob["obs"].idx < s.stop)
            if sig_c[s].max() > 0:
                diag[f] = {"omega_half_power": float(h * sig_c[s].max() / np.mean(prob["obs"].sigma_dofs[sel])),
                           "nyquist": float(np.pi / args.obs_every)}
        diag["sigma_c"] = {f: float(sig_c[s].max()) for f, s in sl.items()}
        diag["sigma_bg"] = {f: float(sig_bg[s].max()) for f, s in sl.items()}
        print("Wiener prior:", json.dumps(diag), flush=True)
    v, c, defects = field_inversion(prob["psi"], prob["obs"], prob["background"], opts, prior=prior,
                                    onsweep=lambda s, v, c: print(f"  E-step sweep {s + 1}", flush=True))
    ntr = int(round(args.train * args.nsteps))
    fit = fit_to_field(model, prob["psi"], v, c, theta0, MStepOptions(args.maxit, args.gtol, args.ftol),
                       steps=range(ntr), callback=_log)
    staterr = float(np.linalg.norm(v - prob["traj"]) / np.linalg.norm(prob["traj"]))
    bgerr = float(np.linalg.norm(prob["background"] - prob["traj"]) / np.linalg.norm(prob["traj"]))
    return fit.x, {"defects": defects, "state_relerr": staterr, "background_relerr": bgerr, "prior": diag,
                   "fit_loss": fit.f, "iterations": len(fit.trace) - 1, "message": fit.message}


def _log(it, x, f, g):
    print(f"  it {it:5d}: loss {f:.6e}, |g| {np.linalg.norm(g):.2e}", flush=True)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def forecast_errors(prob, model, theta, start):
    """Relative error per moist field of a forecast from the truth at ``start`` to the window's end."""
    model.theta = theta
    traj, sl = prob["traj"], prob["space"].slices
    x = traj[start].copy()
    errs = []
    for j in range(start, traj.shape[0] - 1):
        x = model.step(x, j)
        errs.append({f: float(np.linalg.norm(x[sl[f]] - traj[j + 1, sl[f]]) / max(np.linalg.norm(traj[j + 1, sl[f]]),
                                                                                    1e-300))
                     for f in ("h", "S", "Qv", "Qc", "Qr")})
    return errs


def main(argv=None):
    """Run one training and write ``result.json`` and ``theta.npz`` to ``--out``."""
    args = parse_args(argv)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    prob = make_problem(args)
    closure, theta0 = make_closure(args, prob)
    model = CountingStepper(fb.SplitStepper(prob["case"], closure, theta0, space=prob["space"]))
    psi = CountingStepper(prob["psi"])
    prob["psi"] = psi
    t_sweep = sweep_time(psi.inner, prob["traj"][0], args.nsteps)
    t1 = time.perf_counter()
    train = train_rollout if args.method == "rollout" else train_em0
    theta, info = train(args, prob, model, theta0)
    t_train = time.perf_counter() - t1
    start = int(round(args.train * args.nsteps))
    nophys = fb.PrefixStepper(prob["case"], space=prob["space"])
    result = {
        "args": vars(args), "info": info,
        "work": {"train_seconds": t_train, "sweep_seconds": t_sweep, "fse": t_train / t_sweep,
                 "model_counts": dict(model.counts), "psi_counts": dict(psi.counts)},
        "forecast": {"learned": forecast_errors(prob, model, theta, start),
                     "no_moist_physics": forecast_errors(prob, nophys, np.zeros(0), start)},
        "setup_seconds": t1 - t0,
    }
    np.savez(out / "theta.npz", theta=theta, offset=closure.norm.offset, scale=closure.norm.scale,
             out_scale=closure.norm.out_scale)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"fse": result["work"]["fse"], "final_forecast": result["forecast"]["learned"][-1]}))
    return result


def parse_args(argv=None):
    """Command-line options (defaults: the L96 study's E-step settings, Arjun's network)."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cfg", required=True, help="DIMSWE cfg whose last LieSplit child is Euler(threewayphysics)")
    p.add_argument("--method", choices=["rollout", "em0"], required=True)
    p.add_argument("--setup", choices=[s for s in OUTPUTS if s != "analytic"], default="A")
    p.add_argument("--out", required=True)
    p.add_argument("--nx", type=int, default=None)
    p.add_argument("--dt", type=float, default=None)
    p.add_argument("--spinup", type=int, default=0)
    p.add_argument("--nsteps", type=int, default=40)
    p.add_argument("--train", type=float, default=0.5)
    p.add_argument("--obs-fields", default="h,Qv")
    p.add_argument("--obs-stride", type=int, default=2)
    p.add_argument("--obs-every", type=int, default=2)
    p.add_argument("--noise", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, nargs="+", default=[32, 32])
    p.add_argument("--activation", default="tanh", choices=["tanh", "silu"])
    p.add_argument("--init-scale", type=float, default=1.0)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--maxit", type=int, default=200)
    p.add_argument("--gtol", type=float, default=1e-7)
    p.add_argument("--ftol", type=float, default=1e-9)
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--prior", choices=["wiener", "scalar"], default="wiener",
                   help="E-step metric: Wiener weights from the noise floor and data (NOTE_LSR_FILTER.md), "
                        "or the L96 study's scalar w/ws/nu")
    p.add_argument("--widen", default="nyquist",
                   help="Wiener prior: factor κ on σ_c (the filter's half-power radius), or 'nyquist' to widen "
                        "the observed fields' half-power frequency to π/K")
    p.add_argument("--narrow-lambda", type=int, default=1,
                   help="with --widen > 1: keep the λ width at the Wiener value (rate-weighted field prior, "
                        "hyperviscosity as the rate operator), so the filter widens along ω only")
    p.add_argument("--field-fields", default="S,Qv,Qc,Qr", help="fields the correction field may act on")
    p.add_argument("--w", type=float, default=3.0)
    p.add_argument("--ws", type=float, default=10.0)
    p.add_argument("--nu", type=float, default=0.0)
    p.add_argument("--sweeps", type=int, default=10)
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--order", default="rb", choices=["rb", "rbr"])
    p.add_argument("--cgtol", type=float, default=1e-8)
    return p.parse_args(argv)


if __name__ == "__main__":
    main()
