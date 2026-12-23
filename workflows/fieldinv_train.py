"""Train a learned moist closure for DIMSWE from sparse, noisy observations: k-rollouts or EM0.

Twin experiment: the truth is the model with its analytical moist physics, run from the cfg's
initial condition after ``--spinup`` steps; the data are nodal values of ``--obs-fields`` every
``--obs-every`` steps with noise ``--noise`` times each field's spread. The learned model replaces the moist
child by a closure of setup ``A``, ``B`` or ``C`` (``dimswe.inversion.backends.closures``).

* ``--method rollout``: k-step rollouts from the background at data times, scored at the
  sensors (L-BFGS on the whole training loss).
* ``--method em0``: field inversion by projection LSR with the moist-free split ``Ψ`` from the
  remapped background, then the fit of the closure to the inferred field.
* ``--method estep``: the field inversion alone, with per-sweep errors against the truth and,
  with ``--reference``, against the whole-window projection.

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
from dimswe.inversion.core import lsr
from dimswe.inversion.core.lsr import (ProjectionOptions, rate_weighted_field, scalar_prior, wiener_prior,
                                       window_projection)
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
    # supersaturated start (Arjun's rain-active Test 2B: initial Qv = 1.06 × saturation), since
    # main's initial conditions stop at saturation (initial-conditions.subsaturation ≥ 0)
    case.x0 = case.x0.copy()
    case.x0[space.slices["Qv"]] *= args.vapour_loading
    truth = fb.SplitStepper(case, MoistClosure("analytic", k), space=space, cache=0)
    x = case.x0
    for j in range(args.spinup):
        x = truth.step(x, j)
    traj = [x]
    for j in range(args.nsteps):
        traj.append(truth.step(traj[-1], j))
    traj = np.array(traj)

    rng = np.random.default_rng(args.seed)
    if args.obs_fields == "all":
        args.obs_fields = ",".join(space.slices)
    idx = fb.field_dofs(space, args.obs_fields.split(","), args.obs_stride)
    # noise and weights per observed field: σ_f = noise · scale_f, ω = (1/σ_f)², σ = 1, with scale_f
    # the field's spread (standard deviation of its dof values over the window), since sensor
    # errors are absolute and do not grow with a field's mean (--noise-scale rms: its climatological
    # magnitude, the mass-weighted RMS). A field that is zero over the whole window gets a fixed
    # scale instead (below)
    m = space.mass_diag()
    sig = np.empty(idx.size)
    for f in args.obs_fields.split(","):
        s = space.slices[f]
        sel = (idx >= s.start) & (idx < s.stop)
        if args.noise_scale == "rms":
            scale = np.sqrt(np.mean(traj[:, s] ** 2 @ m[s]) / m[s].sum())
        else:
            scale = traj[:, s].std()
        if scale <= 0.0:
            # a field absent from the whole window (rain before onset): the scale of the rain
            # threshold, h q_precip, so that its weight stays finite
            scale = k.qprecip * np.abs(traj[:, space.slices["h"]]).mean() if f in ("Qc", "Qr") else 1.0
        sig[sel] = args.noise * scale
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


def em0_prior(args, prob):
    """The E-step metric: the Wiener prior from :func:`prior_scales`, widened along ω, or the scalar prior."""
    if args.prior != "wiener":
        return None, {}
    diag = {}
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
    prior = wiener_prior(prob["psi"], prob["obs"], sigma_obs=sig_obs, sigma_bg=sig_bg, sigma_c=sig_c)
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
    return prior, diag


def estep_options(args):
    return ProjectionOptions(w=args.w, ws=args.ws, sweeps=args.sweeps, block=args.block,
                             order=args.order, tol=args.cgtol, maxiter=args.cg_maxiter)


def field_errors(err2, true2):
    """Per-field relative errors from squared error and truth norms (dicts over fields).

    Returns ``{field: ‖e_f‖/‖x_f‖}`` with ``None`` for a field that is zero in the truth (listed
    under ``"zero_truth"``), and ``"normalised"``: the RMS of the per-field relative errors over the
    fields with a nonzero truth, so that every field counts the same whatever its units (the plain
    global relative error is dominated by the largest field, the entropy density S).
    """
    out = {f: (float(np.sqrt(err2[f] / true2[f])) if true2[f] > 0 else None) for f in err2}
    rel = [r for r in out.values() if r is not None]
    out["normalised"] = float(np.sqrt(np.mean(np.square(rel)))) if rel else None
    out["zero_truth"] = [f for f in err2 if true2[f] <= 0]
    return out


class EStepMonitor:
    """Per-sweep diagnostics of the field inversion against the truth and, optionally, the reference.

    The true field is what the moist child adds to ``Ψ`` on the truth, ``c*_j = (x_{j+1} − Ψ(x_j))/h``;
    the reference is :func:`window_projection`, the whole-window projection of the background
    (the alternating projections' limit for linear dynamics, not the MAP estimate).
    Errors are relative, in the mass norm; the reference distance of ``v`` is relative to the
    reference's move from the background.
    """

    def __init__(self, prob, field_fields, reference=None):
        sp, traj, psi, h = prob["space"], prob["traj"], prob["psi"], prob["case"].dt
        self.prob, self.fields, self.ref = prob, field_fields, reference
        self.c_true = np.array([(traj[j + 1] - psi.step(traj[j], j)) / h for j in range(traj.shape[0] - 1)])
        self.rows, self.t0, self.cg0 = [], time.perf_counter(), lsr.STATS["cg"]
        self.scale = self.norm(traj) / np.sqrt(traj.shape[0])     # RMS state norm, for relative defects

    def norm(self, x, f=None):
        sp = self.prob["space"]
        if f is not None:
            mask = np.zeros(sp.size)
            mask[sp.slices[f]] = 1.0
            x = x * mask
        return float(np.sqrt(sum(xi @ sp.mass(xi) for xi in np.atleast_2d(x))))

    def summary(self, v, c):
        traj = self.prob["traj"]
        sl = self.prob["space"].slices
        # state_relerr: one relative error over all fields (mass norm, all time points), which the
        # largest field dominates; state_relerr_fields: per field, and their field-normalised RMS
        row = {"state_relerr": self.norm(v - traj) / self.norm(traj),
               "state_relerr_fields": field_errors({f: self.norm(v - traj, f) ** 2 for f in sl},
                                                   {f: self.norm(traj, f) ** 2 for f in sl}),
               # a field that is absent from the truth (no rain yet) gets its absolute error
               "field_relerr": {f: self.norm(c - self.c_true, f) / (self.norm(self.c_true, f) or 1.0)
                                for f in self.fields},
               "field_norm": {f: self.norm(c, f) for f in self.fields}}
        if self.ref is not None:
            vr, cr = self.ref
            row["ref_dist_v"] = self.norm(v - vr) / max(self.norm(vr - self.prob["background"]), 1e-300)
            row["ref_dist_c"] = self.norm(c - cr) / max(self.norm(cr), 1e-300)
        return row

    def __call__(self, s, v, c):
        row = {"sweep": s + 1, "seconds": time.perf_counter() - self.t0, "cg": lsr.STATS["cg"] - self.cg0,
               "defect_rel": lsr.defect_rms(self.prob["psi"], v, c) / self.scale, **self.summary(v, c)}
        self.rows.append(row)
        print("  E-step", json.dumps(row), flush=True)


def run_estep(args, prob):
    """The field inversion alone (``--method estep``), with :class:`EStepMonitor` diagnostics."""
    prior, diag = em0_prior(args, prob)
    fields = args.field_fields.split(",")
    ref, refinfo = None, {}
    if args.reference_file:
        with np.load(args.reference_file) as z:
            ref = (z["v"], z["c"])
    elif args.reference:
        vr, cr = prob["background"].copy(), np.zeros((prob["obs"].n, prob["space"].size))
        t, cg = time.perf_counter(), lsr.STATS["cg"]
        refinfo["defects"] = window_projection(prob["psi"], vr, cr, prior or scalar_prior(prob["psi"], prob["obs"],
                                                                                           estep_options(args)),
                                               iterations=args.reference, tol=1e-12,
                                               maxiter=args.reference_maxiter)
        refinfo.update(seconds=time.perf_counter() - t, cg=lsr.STATS["cg"] - cg)
        ref = (vr, cr)
        np.savez(pathlib.Path(args.out) / "reference.npz", v=vr, c=cr)
    mon = EStepMonitor(prob, fields, ref)
    if ref is not None:
        refinfo.update(mon.summary(*ref))
        print("  reference", json.dumps(refinfo), flush=True)
    v, c, defects = field_inversion(prob["psi"], prob["obs"], prob["background"], estep_options(args),
                                    prior=prior, onsweep=mon)
    return v, c, {"defects": defects, "sweeps": mon.rows, "reference": refinfo, "prior": diag,
                  "background": mon.summary(prob["background"], np.zeros_like(c))}


def train_em0(args, prob, model, theta0):
    """Field inversion with Ψ, then the closure fitted to the field on the training steps."""
    if args.fields_from:
        # the E-step of an earlier --method estep run on the same problem (it does not depend on the
        # closure, so one E-step serves every setup)
        src = pathlib.Path(args.fields_from)
        with np.load(src / "fields.npz") as z:
            v, c = z["v"], z["c"]
        info = json.loads((src / "result.json").read_text())["info"]
        info["fields_from"] = str(src)
    else:
        v, c, info = run_estep(args, prob)
    ntr = int(round(args.train * args.nsteps))
    fit = fit_to_field(model, prob["psi"], v, c, theta0, MStepOptions(args.maxit, args.gtol, args.ftol),
                       steps=range(ntr), callback=_log)
    info.update(state_relerr=info["sweeps"][-1]["state_relerr"], fit_loss=fit.f,
                iterations=len(fit.trace) - 1, message=fit.message)
    return fit.x, info


def _log(it, x, f, g):
    print(f"  it {it:5d}: loss {f:.6e}, |g| {np.linalg.norm(g):.2e}", flush=True)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def forecast_errors(prob, model, theta, start):
    """Relative errors of a forecast from the truth at ``start`` to the window's end, per step.

    Each step's entry has the relative error (Euclidean norm of the dof values) of every field,
    ``None`` for a field that is zero in the truth, the field-normalised RMS ``"normalised"``
    (:func:`field_errors`), ``"zero_truth"``, and ``"global"``, one relative error over all fields.
    """
    model.theta = theta
    traj, sl = prob["traj"], prob["space"].slices
    x = traj[start].copy()
    errs = []
    for j in range(start, traj.shape[0] - 1):
        x = model.step(x, j)
        e, t = x - traj[j + 1], traj[j + 1]
        row = field_errors({f: float(e[s] @ e[s]) for f, s in sl.items()}, {f: float(t[s] @ t[s]) for f, s in sl.items()})
        row["global"] = float(np.linalg.norm(e) / np.linalg.norm(t))
        errs.append(row)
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
    if args.method == "estep":
        v, c, info = run_estep(args, prob)
        np.savez(out / "fields.npz", v=v, c=c)     # for em0 --fields-from
        result = {"args": vars(args), "info": info, "setup_seconds": t1 - t0,
                  "work": {"sweep_seconds": t_sweep, "psi_counts": dict(psi.counts)}}
        (out / "result.json").write_text(json.dumps(result, indent=1))
        return result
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
    p.add_argument("--method", choices=["rollout", "em0", "estep"], required=True,
                   help="estep: the EM0 field inversion alone, with per-sweep diagnostics")
    p.add_argument("--setup", choices=[s for s in OUTPUTS if s != "analytic"], default="A")
    p.add_argument("--out", required=True)
    p.add_argument("--nx", type=int, default=None)
    p.add_argument("--dt", type=float, default=None)
    p.add_argument("--spinup", type=int, default=0)
    p.add_argument("--vapour-loading", type=float, default=1.0,
                   help="factor on the initial Qv (1.06: the supersaturated start of the rain-active case)")
    p.add_argument("--nsteps", type=int, default=40)
    p.add_argument("--train", type=float, default=0.5)
    p.add_argument("--obs-fields", default="h,Qv", help="comma-separated fields, or 'all'")
    p.add_argument("--obs-stride", type=int, default=2)
    p.add_argument("--obs-every", type=int, default=2)
    p.add_argument("--noise", type=float, default=0.05, help="noise relative to each field's scale")
    p.add_argument("--noise-scale", choices=["std", "rms"], default="std",
                   help="field scale of the noise: its spread (default) or its climatological RMS")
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
                        "or the L96 study's scalar w/ws")
    p.add_argument("--widen", default="nyquist",
                   help="Wiener prior: factor κ on σ_c (the filter's half-power radius), or 'nyquist' to widen "
                        "the observed fields' half-power frequency to π/K")
    p.add_argument("--narrow-lambda", type=int, default=1,
                   help="with --widen > 1: keep the λ width at the Wiener value (rate-weighted field prior, "
                        "hyperviscosity as the rate operator), so the filter widens along ω only")
    p.add_argument("--field-fields", default="S,Qv,Qc,Qr", help="fields the correction field may act on")
    p.add_argument("--w", type=float, default=3.0)
    p.add_argument("--ws", type=float, default=10.0)
    p.add_argument("--sweeps", type=int, default=10)
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--order", default="rb", choices=["rb", "rbr"])
    p.add_argument("--cgtol", type=float, default=1e-8)
    p.add_argument("--cg-maxiter", type=int, default=500,
                   help="inner CG iterations per block solve (a few usually suffice)")
    p.add_argument("--reference", type=int, default=0,
                   help="estep/em0: Gauss–Newton steps of the whole-window reference projection (0: none); "
                        "saved to reference.npz")
    p.add_argument("--reference-file", default=None,
                   help="a reference.npz from an earlier run with the same problem options")
    p.add_argument("--fields-from", default=None,
                   help="em0: reuse the E-step (fields.npz, result.json) of an estep run in this directory")
    p.add_argument("--reference-maxiter", type=int, default=2000, help="CG iterations of each reference step")
    return p.parse_args(argv)


if __name__ == "__main__":
    main()
