"""Check the L96 parts of ``dimswe.inversion`` against the Julia reference (mlparareal/LSRMGinT.jl).

Follows ``experiments/lsrtheta/report/l96_port_reference/README.md`` of mlparareal (branch
``lsr-theta-l96``): k-rollouts and LSR EM0 with the cubic closure, on that directory's exported
inputs. Stages write JSON to ``--out``; ``table`` compares them with ``reference.log``. Needs
Python 3.11 and numpy only (no Firedrake)::

    R=<mlparareal>/experiments/lsrtheta/report/l96_port_reference
    python workflows/verify_l96_port.py all --jobs 8     --ref $R --out out   # every stage, then results.json and the table
    python workflows/verify_l96_port.py checks           --ref $R --out out
    python workflows/verify_l96_port.py rollout full 16  --ref $R --out out   # per pattern and k
    python workflows/verify_l96_port.py em0 half4        --ref $R --out out   # per pattern
    python workflows/verify_l96_port.py table            --ref $R --out out

The port is used unmodified. What it lacks and the comparison needs is in the section "adapters":
the site-interpolated background, the ramp of ``w`` over the sweeps, a least-squares cubic fit, and
the two-scale truth with the VPT score.
"""

import argparse
import concurrent.futures
import importlib.util
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import time
import tomllib
import types

for _var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "1")      # tiny arrays; the stages run in parallel instead

import numpy as np  # noqa: E402

if importlib.util.find_spec("firedrake") is None:
    # dimswe/__init__.py imports Firedrake; the inversion core and its L96 backend are numpy only
    _pkg = types.ModuleType("dimswe")
    _pkg.__path__ = [str(pathlib.Path(__file__).resolve().parents[1] / "dimswe")]
    sys.modules["dimswe"] = _pkg

from dimswe.inversion.backends.l96 import L96Stepper, SiteObservations, l96_rhs  # noqa: E402
from dimswe.inversion.core import lsr, objectives  # noqa: E402
from dimswe.inversion.core.em import MStepOptions, fit_to_field, remapped_background  # noqa: E402
from dimswe.inversion.core.optim import lbfgs  # noqa: E402

F = 10.0
THETA0 = np.array([1e-2, 0.0, 0.0, 0.0])
ROLLOUT_KS = {"full": (1, 4, 16, 64, 256), "half4": (4, 16, 64, 256)}
SWEEPS = 50
NU = 0.1
# joint_l96_lib.jl em0_estep: the weight w, its ramp's start w0 (None: fixed) and W_s
EM0_SETTINGS = {"full": dict(w=3.0, w0=300.0, ws=3.0), "half4": dict(w=30.0, w0=None, ws=100.0)}


# ---------------------------------------------------------------------------
# the exported inputs
# ---------------------------------------------------------------------------

class Reference:
    """The exported arrays (time first) and settings of the reference directory."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.manifest = tomllib.loads((self.path / "data" / "manifest.toml").read_text())
        self.K, self.h = self.manifest["K"], self.manifest["h"]

    def __getitem__(self, name):
        entry = self.manifest[name]
        size, m = entry["shape"]
        return np.fromfile(self.path / "data" / entry["file"], "<f8").reshape(m, size)

    def psi(self):
        """The port's Ψ: the L96 stepper with a zero closure."""
        return L96Stepper(N=self.K, F=F, h=self.h)

    def observations(self, pattern):
        """The exported data and 0/1 mask as the port's observations."""
        obs, w = self[f"{pattern}_obs"], self[f"{pattern}_obs_w"]
        sites = [np.flatnonzero(row) if row.any() else None for row in w]
        values = [None if s is None else y[s] for s, y in zip(sites, obs)]
        return SiteObservations(obs.shape[0] - 1, self.manifest[f"{pattern}_sigma"], self.K, sites, values)


def relerr(a, b):
    """``√(Σ‖a − b‖² / Σ‖b‖²)``."""
    assert a.shape == b.shape
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ---------------------------------------------------------------------------
# adapters: what the comparison needs and the port does not have
# ---------------------------------------------------------------------------

def interpolated_background(psi, obs):
    """L96Exp.jl ``background``: data at the data times with the unobserved sites interpolated
    linearly (periodic) from their observed neighbours, ``Ψ`` steps in between."""
    v = np.empty((obs.n + 1, obs.size))
    for j in range(obs.n + 1):
        if obs.data(j) is None:
            v[j] = psi.step(v[j - 1], j - 1)
        else:
            v[j] = np.interp(np.arange(obs.size), obs.sites[j], obs.data(j), period=obs.size)
    return v


def ramped_field_inversion(psi, obs, background, *, w, w0, ws, tol, current_background):
    """E-step 0 of em_l96_lib.jl: one port sweep per value of ``w``, with the ramp ``:first``
    ``w_rel = w + (w0 − w) min(1, (d/d₀)²)`` (``w0 = None``: fixed ``w``).

    ``current_background``: use :func:`julia_sweep` instead of the port's sweep.
    Returns ``v``, ``c`` and per sweep ``(w_rel, defect)``.
    """
    v, c = background.copy(), np.zeros((obs.n, obs.size))
    gap = objectives.data_interval(obs)
    d0 = lsr.defect_rms(psi, v, c)
    wrel = w if w0 is None else w0
    trace = []
    for _ in range(SWEEPS):
        opts = lsr.ProjectionOptions(w=wrel, ws=ws, nu=NU, sweeps=1, block=gap, tol=tol)
        if current_background:
            julia_sweep(psi, obs, v, c, opts)
            d = lsr.defect_rms(psi, v, c)
        else:
            d, = lsr.projection_lsr(psi, obs, v, c, opts)
        trace.append((wrel, d))
        if w0 is not None:
            wrel = w + (w0 - w) * min(1.0, (d / d0) ** 2)
    return v, c, trace


def julia_sweep(psi, obs, v, c, opts):
    """The sweep of ``lsr_field!`` as em_l96_lib.jl ``lsr_sweep!`` calls it, from the port's block solve.

    The port centres every block on the states it starts from and passes nothing else (LSR paper Alg. 4.2).
    ``lsr_sweep!`` centres the data part ``W_d`` of the state metric on the *sweep's* start in both
    colours and passes red's multipliers to black, which is the same for linear dynamics; it centres the
    ``ν²`` part on the block's current state (``_field_refs``: ``b = W_d y + ν² w_b u``) without
    compensating for the multipliers. ``ref`` below makes the gradient ``G (v − ref)`` equal ``W_d (v − start)``.
    """
    prior = lsr.scalar_prior(psi, obs, opts)
    G = np.asarray(prior.G)
    share = 1.0 - (opts.nu**2 * lsr.trapezoid_weights(obs.n))[:, None] / G     # W_d / G  (M = I)
    start, chat, lam = v.copy(), c.copy(), np.zeros_like(c)
    mass, diag = lsr._field_metric(psi.space, prior.Wc)
    for colour in lsr.block_colours(obs.n, opts.block, opts.order):
        ref = v - share * (v - start)
        for b in colour:
            lsr._block_update(psi, v, c, lam, ref, chat, G, prior.Wc, mass, diag, psi.linear_diag(),
                              b * opts.block, opts.block, obs.n, psi.h, opts.tol, opts.maxiter)


def lbfgs_julia_first_step(fg, x0, **kwargs):
    """The port's L-BFGS with Julia's first step, to isolate that one difference.

    ``lbfgs!`` scales the first step to ``1e-3 ‖x‖``, the port to ``1e-3 max(‖x‖, 1)``: 100 times
    longer from ``THETA0``. L-BFGS is otherwise invariant to a uniform scaling of ``x``, so running
    the port in ``z = x / s`` with ``‖z₀‖ > 1`` gives Julia's iteration.
    """
    s = 1e-3 * np.linalg.norm(x0)

    def scaled(z):
        f, g = fg(s * z)
        return f, s * g

    res = lbfgs(scaled, x0 / s, **kwargs)
    res.x = s * res.x
    return res


def julia_loss_scale(ref, pattern):
    """The port's rollout normalisation over Julia's: ``fit_rollout_lbfgs!`` takes the mean ``‖y‖²`` at the
    data times over all sites, unobserved ones included, the port over the observed sites only."""
    y, w = ref[f"{pattern}_obs"], ref[f"{pattern}_obs_w"].any(axis=1)
    return objectives.observation_norm(ref.observations(pattern)) / float(np.mean(np.sum(y[w] ** 2, axis=1)))


def cubic_features(x):
    """``[1, x, x², x³]`` per entry of ``x``."""
    x = x.ravel()
    return np.stack([np.ones_like(x), x, x**2, x**3], axis=1)


def least_squares_cubic(v, c):
    """l96_model_lib.jl ``fit_cubic``."""
    return np.linalg.lstsq(cubic_features(v), c.ravel(), rcond=None)[0]


def cubic_field(a, u):
    """``N_a(u)`` for states ``u`` of any shape."""
    return (cubic_features(u) @ a).reshape(u.shape)


def two_scale_tendency(z, K, J=10, h_c=1.0, c=10.0, b=10.0):
    """The two-scale L96 tendency (l96_field_model.jl), ``z = [x; y]`` with ``y`` one ring of ``K J``."""
    x, y = z[:K], z[K:]
    a = h_c * c / b
    dx = l96_rhs(x, F) - a * y.reshape(K, J).sum(axis=1)
    dy = -c * b * np.roll(y, -1) * (np.roll(y, -2) - np.roll(y, 1)) - c * y + a * np.repeat(x, J)
    return np.concatenate([dx, dy])


def truth_advance(z, K, nsteps, dt=0.005, nsub=2):
    """``nsteps`` Ψ-steps of the truth: ``nsub`` RK4 steps of ``dt`` each."""
    for _ in range(nsteps * nsub):
        k1 = two_scale_tendency(z, K)
        k2 = two_scale_tendency(z + dt / 2 * k1, K)
        k3 = two_scale_tendency(z + dt / 2 * k2, K)
        k4 = two_scale_tendency(z + dt * k3, K)
        z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return z


def vpt(ref, theta):
    """Valid prediction times (in T_λ) of the port's ``Ψ + h N_θ`` from the exported starts."""
    conf = ref.manifest["vpt"]
    model = L96Stepper(N=ref.K, F=F, h=ref.h, theta=theta)
    out = []
    for z in ref["vpt_starts"]:
        x, steps = z[:ref.K].copy(), conf["nmax"]
        for i in range(1, conf["nmax"] + 1):
            x = model.step(x, i - 1)
            z = truth_advance(z, ref.K, 1)
            if np.linalg.norm(x - z[:ref.K]) > conf["threshold"]:
                steps = i
                break
        out.append(steps / conf["kλ"])
    return out


def scores(ref, pattern, a):
    """Field error on the window and the held-out window, and the VPT quartiles."""
    out = {"a": list(map(float, a))}
    for key, prefix in (("field", pattern), ("out", f"{pattern}_holdout")):
        cstar = ref[f"{prefix}_cstar"]
        out[key] = relerr(cubic_field(a, ref[f"{prefix}_u"][:-1]), cstar)
    times = vpt(ref, np.asarray(a))
    out["vpt"], out["vpt_q25"], out["vpt_q75"] = (float(np.quantile(times, q)) for q in (0.5, 0.25, 0.75))
    return out


# ---------------------------------------------------------------------------
# the stages
# ---------------------------------------------------------------------------

def port_mstep(ref, v, c):
    """The port's M-step (L-BFGS, its default options) from the rollouts' start."""
    fit = fit_to_field(L96Stepper(N=ref.K, F=F, h=ref.h), ref.psi(), v, c, THETA0, MStepOptions())
    return fit.x, {"its": fit.trace[-1][0], "message": fit.message, "loss": fit.f}


def rollout_problem(ref, pattern, k):
    """``loss(theta, starts, grad)`` of the port's k-rollout loss, and its training and validation starts."""
    obs = ref.observations(pattern)
    ys = ref[f"{pattern}_background"]
    model = L96Stepper(N=ref.K, F=F, h=ref.h)
    ynorm = objectives.observation_norm(obs)
    train, val = objectives.rollout_starts(obs, k)

    def loss(theta, starts, grad):
        with np.errstate(over="ignore", invalid="ignore"):     # a diverging trial rollout counts as f = ∞, as in Julia
            f, g = objectives.rollout_loss(model, theta, obs, ys, starts, k, ynorm=ynorm, grad=grad)
        return (f if np.isfinite(f) else np.inf), g

    return loss, train, val


def checks(ref):
    """README steps 1–5."""
    out = {}
    psi = ref.psi()
    x1 = psi.step(F + 0.01 * np.arange(1, ref.K + 1), 0)
    out["psi_sum"], out["psi_first"] = float(x1.sum()), float(x1[0])
    starts = ref["vpt_starts"]
    kl = ref.manifest["vpt"]["kλ"]
    # consecutive starts are round(T_λ/h) Ψ-steps apart (round half to even, as in Julia)
    gap = round(ref.manifest["T_lambda"] / ref.h)
    out["truth_gap"], out["kl"] = gap, kl
    out["truth_vs_next_start"] = relerr(truth_advance(starts[0], ref.K, gap), starts[1])
    for pattern in ROLLOUT_KS:
        u, cstar, obs = ref[f"{pattern}_u"], ref[f"{pattern}_cstar"], ref.observations(pattern)
        c = np.array([(u[j + 1] - psi.step(u[j], j)) / ref.h for j in range(obs.n)])
        bg, bg_ref = interpolated_background(psi, obs), ref[f"{pattern}_background"]
        own = remapped_background(psi, obs, bg_ref[0])
        a = least_squares_cubic(u[:-1], cstar)
        a_port, info = port_mstep(ref, u[:-1], cstar)
        out[pattern] = {
            "cstar": relerr(c, cstar), "background": relerr(bg, bg_ref), "background_state": relerr(bg, u),
            "port_background": relerr(own, bg_ref), "port_background_state": relerr(own, u),
            "oracle": scores(ref, pattern, a), "oracle_port_mstep": {"a": list(a_port), **info},
        }
    log = parse_log(ref)
    grads = {}
    loss, train, val = rollout_problem(ref, "full", 16)
    for name, theta in (("start", THETA0), ("k16", np.array(log["full"]["k16"]["a"]))):
        f, g = loss(theta, train, True)
        fd = []
        for i in range(4):
            e = np.zeros(4)
            e[i] = 1e-5 * 10.0**-i          # the closure's features grow like x^i
            fd.append((loss(theta + e, train, False)[0] - loss(theta - e, train, False)[0]) / (2 * e[i]))
        grads[name] = {"train": f, "val": loss(theta, val, False)[0], "g": list(g),
                       "fd_relerr": relerr(np.array(fd), g) if name == "start" else None,
                       "fd_abserr": float(np.linalg.norm(np.array(fd) - g))}
    out["rollout_k16"] = grads
    return out


def rollout(ref, pattern, k, julia_first_step):
    """README step 6 (and its scores)."""
    loss, train, val = rollout_problem(ref, pattern, k)
    start = time.perf_counter()
    minimise = lbfgs_julia_first_step if julia_first_step else lbfgs
    res = minimise(lambda th: loss(th, train, True), THETA0, maxit=300, gtol=1e-7)
    out = {"train": loss(res.x, train, False)[0], "val": loss(res.x, val, False)[0], "its": res.trace[-1][0],
           "evals": res.trace[-1][3], "message": res.message, "seconds": time.perf_counter() - start,
           "gnorm_ratio": res.trace[-1][2] / res.trace[0][2],
           "train_at_reference_a": loss(np.array(parse_log(ref)[pattern][f"k{k}"]["a"]), train, False)[0]}
    return {**out, **scores(ref, pattern, res.x)}


def em0(ref, pattern, tol, current_background):
    """README steps 7 and 8."""
    psi, obs, u = ref.psi(), ref.observations(pattern), ref[f"{pattern}_u"]
    lsr.STATS.clear()
    start = time.perf_counter()
    v, c, trace = ramped_field_inversion(psi, obs, ref[f"{pattern}_background"], tol=tol,
                                         current_background=current_background, **EM0_SETTINGS[pattern])
    out = {"seconds": time.perf_counter() - start, "stats": dict(lsr.STATS), "trace": trace,
           "v_vs_julia": relerr(v, ref[f"{pattern}_em0_v"]), "c_vs_julia": relerr(c, ref[f"{pattern}_em0_c"]),
           "state": relerr(v, u), "field_c": relerr(c, ref[f"{pattern}_cstar"])}
    a_port, info = port_mstep(ref, v[:-1], c)
    out["port_mstep"] = {**info, **scores(ref, pattern, a_port)}
    return {**out, **scores(ref, pattern, least_squares_cubic(v[:-1], c))}


# ---------------------------------------------------------------------------
# reference.log and the table
# ---------------------------------------------------------------------------

_NUM = r"(-?\d+\.\d+(?:e[+-]\d+)?|\d+)"


def parse_log(ref):
    """The numbers of ``reference.log``: ``{pattern: {row: {quantity: value}}}``."""
    out, pattern = {}, None
    for line in (ref.path / "reference.log").read_text().splitlines():
        if m := re.match(r"== (\w+):", line):
            pattern = m[1]
            out[pattern] = {}
            continue
        if pattern is None:
            continue
        row = {}
        if m := re.search(r"a = \[(.*?)\]", line):
            row["a"] = [float(x) for x in m[1].split(",")]
        for key, label in (("train", "train "), ("val", "val "), ("its", "its "), ("evals", "evals "),
                           ("state", r"\| state "), ("field_c", r"field c vs c\* "), ("field", r"\| field "),
                           ("out", "out ")):
            if m := re.search(label + _NUM, line):
                row[key] = float(m[1])
        if m := re.search(rf"VPT {_NUM} \({_NUM}–{_NUM}\)", line):
            row["vpt"], row["vpt_q25"], row["vpt_q75"] = map(float, m.groups())
        if m := re.match(r"rollout k=(\d+)", line):
            out[pattern][f"k{m[1]}"] = row
        elif line.startswith("oracle"):
            out[pattern]["oracle"] = row
        elif line.startswith("EM0 a"):
            out[pattern]["em0"] = row
        elif line.startswith("EM0 sweeps"):
            d = re.search(rf"sweep 1 {_NUM}, 10 {_NUM}, 50 {_NUM}; w_rel at 1, 10, 50: {_NUM} {_NUM} {_NUM}", line)
            vals = list(map(float, d.groups()))
            out[pattern]["sweeps"] = {"defect": vals[:3], "w": vals[3:]}
        elif line.startswith("background"):
            out[pattern]["background_state"] = float(re.search(_NUM, line)[1])
    return out


def table(ref, outdir):
    """Print port, reference and relative difference for every quantity of ``reference.log``.

    The rollout losses are multiplied by :func:`julia_loss_scale` (1 for ``full``)."""
    log = parse_log(ref)
    load = lambda name: json.loads((outdir / f"{name}.json").read_text())
    chk = load("checks")

    def line(name, port, reference):
        rel = abs(port - reference) / abs(reference)
        print(f"| {name} | {port:.10g} | {reference:.10g} | {rel:.1e} |")

    def rows(name, port, reference):
        for i, (p, r) in enumerate(zip(port["a"], reference["a"], strict=True)):
            line(f"{name} a{i}", p, r)
        for key in [k for k in reference if k != "a"]:
            line(f"{name} {key}", port[key], reference[key])

    print("| quantity | port | reference | rel. diff |\n|---|---|---|---|")
    for pattern, ks in ROLLOUT_KS.items():
        r = log[pattern]
        scale = julia_loss_scale(ref, pattern)
        line(f"{pattern} background state", chk[pattern]["background_state"], r["background_state"])
        rows(f"{pattern} oracle", chk[pattern]["oracle"], r["oracle"])
        for k in ks:
            for suffix, label in (("", ""), ("_julia_first_step", " [Julia's first step]")):
                fit = load(f"rollout_{pattern}_{k}{suffix}")
                fit |= {key: fit[key] * scale for key in ("train", "val")}
                rows(f"{pattern} k={k}{label}", fit, r[f"k{k}"])
        for suffix, label in (("", ""), ("_current_background", " [Julia's sweep]")):
            e = load(f"em0_{pattern}{suffix}")
            for i, s in enumerate((1, 10, 50)):
                line(f"{pattern} EM0{label} defect, sweep {s}", e["trace"][s - 1][1], r["sweeps"]["defect"][i])
                line(f"{pattern} EM0{label} w_rel, sweep {s}", e["trace"][s - 1][0], r["sweeps"]["w"][i])
            rows(f"{pattern} EM0{label}", e, r["em0"])
            for key in ("v_vs_julia", "c_vs_julia"):
                print(f"| {pattern} EM0{label} {key} (relative error of the array) | | | {e[key]:.1e} |")


def stage_commands():
    """The arguments of every stage: EM0, the rollouts and the checks, and the EM0 and rollout stages with
    the diagnostic flags that each remove a known difference between the codes."""
    em0s = [["em0", p] for p in ROLLOUT_KS]
    rollouts = [["rollout", p, str(k)] for k in (256, 64, 16, 4, 1) for p in ROLLOUT_KS if k in ROLLOUT_KS[p]]
    return (em0s + [[*cmd, "--current-background"] for cmd in em0s] + rollouts + [["checks"]]
            + [[*cmd, "--julia-first-step"] for cmd in rollouts])


def stage_name(cmd):
    """The output file of a stage's arguments, without its suffix."""
    return "_".join(part.strip("-").replace("-", "_") for part in cmd)


def run_all(ref, outdir, jobs, tol):
    """Every stage in its own process, ``jobs`` at a time; finished stages are kept, so a rerun resumes.
    Bundles the outputs in ``results.json``."""
    def run(cmd):
        name = stage_name(cmd)
        if (outdir / f"{name}.json").exists():
            return name, 0.0
        start = time.perf_counter()
        subprocess.run([sys.executable, __file__, *cmd, "--ref", str(ref.path), "--out", str(outdir), "--tol", repr(tol)],
                       check=True)
        return name, time.perf_counter() - start

    results = {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__, "tol": tol}
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for future in concurrent.futures.as_completed([pool.submit(run, cmd) for cmd in stage_commands()]):
            name, seconds = future.result()
            print(f"done {name} ({seconds:.0f} s)", flush=True)
            results[name] = json.loads((outdir / f"{name}.json").read_text())
    (outdir / "results.json").write_text(json.dumps(results, indent=1))


def main():
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("all", "checks", "rollout", "em0", "table"))
    ap.add_argument("pattern", nargs="?", choices=tuple(ROLLOUT_KS))
    ap.add_argument("k", nargs="?", type=int)
    ap.add_argument("--ref", required=True, help="the reference directory (README.md, reference.log, data/)")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--jobs", type=int, default=4, help="all: stages run at the same time")
    ap.add_argument("--tol", type=float, default=1e-13, help="block CG tolerance (the reference solves densely)")
    ap.add_argument("--current-background", action="store_true",
                    help="em0: sweep as lsr_field! does (diagnostic; not the port's sweep)")
    ap.add_argument("--julia-first-step", action="store_true",
                    help="rollout: scale the first L-BFGS step as lbfgs! does (diagnostic; not the port's step)")
    args = ap.parse_args()
    ref = Reference(args.ref)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        run_all(ref, args.out, args.jobs, args.tol)
    if args.stage in ("all", "table"):
        table(ref, args.out)
        return
    cmd = [args.stage]
    if args.stage == "checks":
        res = checks(ref)
    elif args.stage == "rollout":
        res = rollout(ref, args.pattern, args.k, args.julia_first_step)
        cmd += [args.pattern, str(args.k)] + ["julia-first-step"] * args.julia_first_step
    else:
        res = em0(ref, args.pattern, args.tol, args.current_background)
        cmd += [args.pattern] + ["current-background"] * args.current_background
    name = stage_name(cmd)
    (args.out / f"{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
