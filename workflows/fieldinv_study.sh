# Field-inversion study for the learned moist closure: LSR checks, then k-rollout vs EM0 training.
# Running it on a shared server: workflows/FIELDINV_STUDY.md.
#
# Usage: bash workflows/fieldinv_study.sh <stage> [out-root]
#
# Stages (each run writes <out-root>/<stage>/<run>/{result.json,log.txt}; default out-root runs/fieldinv):
#   reference  whole-window Gauss–Newton projection of the remapped background onto the dynamics
#              in the prior's metric (not the MAP estimate): the limit of the alternating block
#              projections for linear dynamics (NOTE_LSR_FILTER.md Lemma 1); one run, slow
#   cgcap      E-step alone for each inner CG cap in CAPS, scored against the reference
#   train      one E-step per seed (estep/seed<N>), then for every setup in SETUPS and seed in SEEDS:
#              k-rollout for each k in KS and the EM0 fit to that seed's E-step; held-out forecasts
#   summary    tables of all of the above (python -m workflows.fieldinv_summary)
#   all        reference, cgcap, train, summary
#
# Runs whose result.json exists are skipped (FORCE=1 reruns them), so a stopped study resumes by
# running the same command again. Every run is serial Python with one BLAS/OpenMP thread; up to
# JOBS runs go at once.
#
# The case is the rain-active double vortex (workflows/examples/fieldinv_rain_active.cfg) on a
# 12×12 grid for 40 steps with initial Qv at VAPOUR × saturation: 1.07 starts rain at step 5 and
# it is above 1 % of its peak in 29 of the 40 steps (on 6×6, 1.06 starts it at step 8; the onset
# is sensitive: 1.06 on 12×12 waits until step 34, 1.08 rains from step 2). Fully observed in
# space and time with noise NOISE times each field's spread (NOISE_SCALE=rms: its RMS). Training uses the whole
# window (the first TRAIN fraction trains, the rest is held out); the LSR checks (reference,
# cgcap) use a short window of LSR_NSTEPS steps after LSR_SPINUP steps, inside the rain. SEED sets
# the noise realisation and θ0 together.
#
#   CFG=workflows/examples/fieldinv_rain_active.cfg NX=12 VAPOUR=1.07 NOISE=0.05 NOISE_SCALE=std
#   NSTEPS=40 TRAIN=0.5 LSR_SPINUP=10 LSR_NSTEPS=8 LSR_SEED=0
#   OBS_FIELDS=all OBS_STRIDE=1 OBS_EVERY=1
#   SWEEPS=10 CAPS="2 3 5 10 20 500" CAP=5 REFERENCE=2 REFERENCE_MAXITER=2000
#   SETUPS="A B C" SEEDS="0 1 2" KS="1 4" MAXIT=200
#   JOBS=32 FORCE=0 VENV=$DIMSWE_VENV or ~/venv-firedrake (activated when present) PYTHON=python3
#
# Before any run the script checks that $PYTHON is Python 3 and imports firedrake and the
# inversion backend, and stops with a message otherwise (an already active environment, e.g. a
# conda or module-loaded Firedrake, also works: set VENV to a path that does not exist).
#
# Arjun's full Test 2B case (64×64, 160 steps, rain onset near step 51):
#   NX=64 VAPOUR=1.06 NSTEPS=160 LSR_SPINUP=60 bash workflows/fieldinv_study.sh all runs/fieldinv-64
set -euo pipefail

stage=${1:?usage: bash workflows/fieldinv_study.sh <reference|cgcap|train|summary|all> [out-root]}
root=${2:-runs/fieldinv}

: "${CFG:=workflows/examples/fieldinv_rain_active.cfg}" "${NX:=12}" "${VAPOUR:=1.07}" "${NOISE:=0.05}" "${NOISE_SCALE:=std}"
: "${NSTEPS:=40}" "${TRAIN:=0.5}" "${LSR_SPINUP:=10}" "${LSR_NSTEPS:=8}" "${LSR_SEED:=0}"
: "${OBS_FIELDS:=all}" "${OBS_STRIDE:=1}" "${OBS_EVERY:=1}"
: "${SWEEPS:=10}" "${CAPS:=2 3 5 10 20 500}" "${CAP:=5}" "${REFERENCE:=2}" "${REFERENCE_MAXITER:=2000}"
: "${SETUPS:=A B C}" "${SEEDS:=0 1 2}" "${KS:=1 4}" "${MAXIT:=200}"
: "${JOBS:=32}" "${FORCE:=0}" "${VENV:=${DIMSWE_VENV:-$HOME/venv-firedrake}}" "${PYTHON:=python3}"

# one thread per run: the runs are many small serial processes, and threaded BLAS/OpenMP in each
# would oversubscribe the cores
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [ -f "$VENV/bin/activate" ]; then
  source "$VENV/bin/activate"
else
  echo "note: no environment at $VENV/bin/activate; using $PYTHON as found on PATH ($(command -v "$PYTHON" || echo none))"
fi
cd "$(dirname "$0")/.."

# stop early, with the reason, if the interpreter cannot run the study (a Python 2 'python', or a
# Python 3 without Firedrake: the runs would otherwise fail one by one in their logs)
if ! "$PYTHON" - <<'PYCHECK'
import sys
if sys.version_info < (3, 9):
    sys.exit("fieldinv_study.sh: %s is Python %d.%d; the study needs Python 3 with Firedrake. Activate the "
             "Firedrake environment, or set VENV (or DIMSWE_VENV) to it, or PYTHON to its python3."
             % (sys.executable, sys.version_info[0], sys.version_info[1]))
try:
    import firedrake  # noqa: F401
    import dimswe.inversion.backends.firedrake  # noqa: F401
except Exception as exc:
    sys.exit("fieldinv_study.sh: %s cannot import Firedrake and the inversion backend (%s: %s). Activate the "
             "Firedrake environment, or set VENV (or DIMSWE_VENV) to it." % (sys.executable, type(exc).__name__, exc))
import os
print("using %s (Python %s, Firedrake found; OMP_NUM_THREADS=%s OPENBLAS_NUM_THREADS=%s MKL_NUM_THREADS=%s)"
      % (sys.executable, sys.version.split()[0], os.environ.get("OMP_NUM_THREADS"),
         os.environ.get("OPENBLAS_NUM_THREADS"), os.environ.get("MKL_NUM_THREADS")))
PYCHECK
then
  exit 1
fi

common=(--cfg "$CFG" --vapour-loading "$VAPOUR" --noise "$NOISE" --noise-scale "$NOISE_SCALE"
        --obs-fields "$OBS_FIELDS" --obs-stride "$OBS_STRIDE" --obs-every "$OBS_EVERY")
if [ -n "$NX" ]; then common+=(--nx "$NX"); fi
train_window="--nsteps $NSTEPS --train $TRAIN"
lsr_window="--spinup $LSR_SPINUP --nsteps $LSR_NSTEPS --seed $LSR_SEED"

# run <out-dir> <args...>: one driver run, its log next to its result; skipped when it has a result
run() {
  local out=$1; shift
  if [ -f "$out/result.json" ] && [ "$FORCE" != 1 ]; then
    echo "[$(date +%T)] skip  $out (has result.json)"
    return 0
  fi
  mkdir -p "$out"
  echo "[$(date +%T)] start $out"
  if "$PYTHON" -u workflows/fieldinv_train.py "${common[@]}" --out "$out" "$@" > "$out/log.txt" 2>&1; then
    echo "[$(date +%T)] done  $out"
  else
    echo "[$(date +%T)] FAILED $out (see $out/log.txt)"
  fi
}

# parallel_runs <command lines...>: run up to JOBS of them at once and wait for all
parallel_runs() {
  for cmd in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || true; done
    eval "$cmd" &
  done
  wait
}

stage_reference() {
  run "$root/reference" $lsr_window --method estep --sweeps 0 \
      --reference "$REFERENCE" --reference-maxiter "$REFERENCE_MAXITER"
}

stage_cgcap() {
  local ref="$root/reference/reference.npz" refarg=""
  if [ -f "$ref" ]; then refarg="--reference-file $ref"; else echo "no $ref: cgcap runs without the reference"; fi
  local cmds=()
  for cap in $CAPS; do
    cmds+=("run '$root/cgcap/cap$cap' $lsr_window --method estep --sweeps $SWEEPS --cg-maxiter $cap $refarg")
  done
  parallel_runs "${cmds[@]}"
}

stage_train() {
  # the E-step does not depend on the closure: one per seed, shared by every setup's EM0 fit;
  # the rollouts need no E-step, so they start alongside
  local cmds=()
  for seed in $SEEDS; do
    cmds+=("run '$root/estep/seed$seed' $train_window --seed $seed --method estep --sweeps $SWEEPS --cg-maxiter $CAP")
  done
  for setup in $SETUPS; do
    for seed in $SEEDS; do
      for k in $KS; do
        cmds+=("run '$root/train/rollout-$setup-k$k-seed$seed' $train_window --seed $seed --method rollout --setup $setup --k $k --maxit $MAXIT")
      done
    done
  done
  parallel_runs "${cmds[@]}"
  cmds=()
  for setup in $SETUPS; do
    for seed in $SEEDS; do
      cmds+=("run '$root/train/em0-$setup-cap$CAP-seed$seed' $train_window --seed $seed --method em0 --setup $setup --fields-from '$root/estep/seed$seed' --maxit $MAXIT")
    done
  done
  parallel_runs "${cmds[@]}"
}

stage_summary() {
  "$PYTHON" -m workflows.fieldinv_summary "$root"
}

case "$stage" in
  reference|cgcap|train|summary) "stage_$stage" ;;
  all) stage_reference; stage_cgcap; stage_train; stage_summary ;;
  *) echo "unknown stage $stage"; exit 1 ;;
esac
