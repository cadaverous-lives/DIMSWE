# Running the field-inversion study on a shared server

`workflows/fieldinv_study.sh` runs the LSR checks and the k-rollout vs EM0 training of the learned
moist closure (`workflows/fieldinv_train.py`). Its header lists every setting; this note covers
running it on a server without a job scheduler.

## Parallelism

Each run is one serial Python process: the inversion code (`dimswe.inversion`) does not use MPI
yet, and the script pins BLAS/OpenMP to one thread per run (`OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` = 1). The parallelism is across
runs: up to `JOBS` of them at once (default 32).

The core budget assumed here: a server with 16 sockets × 28 cores × 2 threads per core, of which
a job under 72 hours may use half, read as **224 physical cores**. The default study has at most
21 runs at once (3 E-steps and 18 rollouts), so `JOBS=32` stays far below that. To use more of
the budget, widen the sweep rather than the runs (below). Check memory with `free -g` before
raising `JOBS`; one 12×12 run is expected to need about 1-2 GB.

## Setup

```bash
git clone https://github.com/cadaverous-lives/DIMSWE.git && cd DIMSWE
git checkout claude/project-thread-pxz52v
source ~/venv-firedrake/bin/activate     # or DIMSWE_VENV=... / PYTHON=...
python -m pytest -q tests/unit/test_inversion_core.py      # numpy only, seconds
```

The script runs `PYTHON` (default `python3`) after activating `$VENV/bin/activate`, where `VENV`
defaults to `$DIMSWE_VENV` and then `~/venv-firedrake`. If that file does not exist it says so and
uses whatever `python3` is on `PATH`, which is right when the Firedrake environment is already
active (a conda environment or a loaded module) and wrong otherwise. Before any run it checks
that the interpreter is Python 3 and imports `firedrake` and `dimswe.inversion.backends.firedrake`,
and stops with the reason if not. On a server whose plain `python` is Python 2, an error like
`SyntaxError: Non-ASCII character '\xce'` means the Firedrake environment was not active; point
the script at it:

```bash
DIMSWE_VENV=/path/to/venv-firedrake bash workflows/fieldinv_study.sh all runs/fieldinv
# or, with the environment already active:
source /path/to/venv-firedrake/bin/activate && bash workflows/fieldinv_study.sh all runs/fieldinv
```

The first lines of `runs/fieldinv.log` name the environment and interpreter in use, and the
thread settings the interpreter sees (all should be 1).

### With an Apptainer image of Firedrake

`PYTHON` may be a wrapper that runs the image's `python3`, for example `~/bin/fdpython`:

```sh
#!/bin/sh
exec apptainer exec ~/firedrake.sif python3 "$@"
```

Apptainer passes the environment through by default (do not add `--cleanenv`, or the thread
settings stay outside), binds `$HOME`, `/tmp` and the working directory, and each run is one
`apptainer exec` with one Python process. Firedrake's kernel caches go to `/tmp` and `~/.cache`,
which are writable. Launch from the DIMSWE checkout with no venv:

```bash
cd ~/DIMSWE    # the checkout of claude/project-thread-pxz52v
PYTHON=~/bin/fdpython VENV=none nohup bash workflows/fieldinv_study.sh all runs/fieldinv > runs/fieldinv.log 2>&1 &
head -3 runs/fieldinv.log    # "using /usr/bin/python3 (... Firedrake found; OMP_NUM_THREADS=1 ...)"
```

## Launch

The study outlives the login session under `nohup` or `tmux`:

```bash
nohup bash workflows/fieldinv_study.sh all runs/fieldinv > runs/fieldinv.log 2>&1 &
tail -f runs/fieldinv.log        # one line per run start / done / FAILED
```

or `tmux new -s fieldinv`, run the command in the foreground, and detach with `Ctrl-b d`
(`tmux attach -t fieldinv` to come back). Each run writes `<out-root>/<stage>/<run>/log.txt` and,
when it finishes, `result.json`; `runs/fieldinv/summary.md` collects the tables at the end
(`bash workflows/fieldinv_study.sh summary runs/fieldinv` rebuilds it at any time).

## Resume and skip

A run whose `result.json` exists is skipped, so after a stop (or a `FAILED` line) the same command
continues where it left off; `FORCE=1` reruns everything. Stages can be run on their own
(`reference`, `cgcap`, `train`, `summary`); `cgcap` needs the `reference` stage's
`reference/reference.npz` to report distances, and the EM0 fits read the E-steps in
`estep/seed<N>/`, which the `train` stage runs first. To stop the study, kill the script and its
runs: `pkill -f fieldinv_study.sh; pkill -f fieldinv_train.py`.

## What runs, and how long it should take

Wall times are rough: extrapolated from single sweeps and single L-BFGS evaluations on 12×12 in
the development container (one 12×12 step of the base split ≈ 0.07 s, a linearised block solve
≈ 0.5 s per CG iteration per step, a rollout step forward and back ≈ 1.2 s). The cluster's cores
may be faster or slower.

| Stage | Runs (at once) | Each run | Stage wall time |
|---|---|---|---|
| `reference` | 1 | 2 Gauss–Newton steps over 8 steps, CG to 1e-12 | ~15 min (at most ~2 h at the 2000-iteration cap) |
| `cgcap` | 6 (6) | 10 sweeps on 8 steps, caps 2-500 | ~5-30 min, set by cap 500 |
| `train`, phase 1 | 3 E-steps + 18 rollouts (21) | E-step: 10 sweeps on 40 steps, cap 5; rollout: L-BFGS ≤ 200 iterations, non-overlapping k-step rollouts covering the 20 training steps | E-step ~30-40 min; rollout ~1.5-2 h for any k |
| `train`, phase 2 | 9 EM0 fits (9) | L-BFGS ≤ 200 iterations on 20 steps of the closure | ~10-30 min |

So `all` should take about 2.5-3 hours with the defaults, set by the rollouts. L-BFGS often
stops before 200 iterations (`--gtol 1e-7`, `--ftol 1e-9`), which shortens the training runs.

## Using the spare cores

The sweep dimensions are environment variables, and every combination is one run:

```bash
SETUPS="A B C" SEEDS="0 1 2 3 4 5 6 7" KS="1 2 4 8" CAPS="1 2 3 5 10 20 500" JOBS=128 \
  nohup bash workflows/fieldinv_study.sh all runs/fieldinv-wide > runs/fieldinv-wide.log 2>&1 &
```

That is 8 E-steps, 96 rollouts and 24 EM0 fits, at most 104 at once. Several studies can run side
by side in different out-roots (for example `NOISE=0.01` and `NOISE=0.1`; the default is 5 % of each field's spread, `NOISE_SCALE=rms` scales by the RMS instead), as long as the sum
of their `JOBS` stays within the budget. Arjun's full case (64×64, 160 steps) is ~25× the work per
run: `NX=64 VAPOUR=1.06 NSTEPS=160 LSR_SPINUP=60`; check one rollout's progress in its log before
launching a wide sweep of it, since its rollouts may take a few days and the limit is 72 hours.
