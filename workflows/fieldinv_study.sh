# Field-inversion study for the learned moist closure: LSR checks, then k-rollout vs EM0 training.
#
# Usage: bash workflows/fieldinv_study.sh <stage> [out-root]
#
# Stages (each writes <out-root>/<stage>/<run>/result.json; default out-root: runs/fieldinv):
#   reference  whole-window Gauss–Newton projection of the remapped background onto the dynamics
#              in the prior's metric (not the MAP estimate): the limit of the alternating block
#              projections for linear dynamics (NOTE_LSR_FILTER.md Lemma 1); slow
#   cgcap      E-step alone for each inner CG cap in CAPS, scored against the reference
#   train      k-rollout and EM0 (inner CG cap CAP) for closure setup SETUP, with held-out forecasts
#   summary    tables of all of the above (python -m workflows.fieldinv_summary)
#   all        reference, cgcap, train, summary
#
# Every run is serial Python; up to JOBS runs go at once. The case is the rain-active double vortex
# (workflows/examples/fieldinv_rain_active.cfg) on a 12×12 grid for 40 steps with initial Qv at
# VAPOUR × saturation: 1.07 starts rain at step 5 and it is above 1 % of its peak in 29 of the 40
# steps (on 6×6, 1.06 starts it at step 8; the onset is sensitive: 1.06 on 12×12 waits until step
# 34, 1.08 rains from step 2). Fully observed in space and time with noise NOISE times each
# field's climatological RMS. Training uses the whole window (the first TRAIN fraction trains, the rest
# is held out); the LSR checks (reference, cgcap) use a short window of LSR_NSTEPS steps after
# LSR_SPINUP steps, inside the rain (the reference is one CG over its whole window).
#
#   CFG=workflows/examples/fieldinv_rain_active.cfg NX=12 VAPOUR=1.07 NOISE=0.01 SEED=0
#   NSTEPS=40 TRAIN=0.5 LSR_SPINUP=10 LSR_NSTEPS=8
#   OBS_FIELDS=all OBS_STRIDE=1 OBS_EVERY=1
#   SWEEPS=10 CAPS="2 3 5 10 20 500" CAP=5 REFERENCE=2 REFERENCE_MAXITER=2000
#   SETUP=A K=4 MAXIT=200 JOBS=4
#   VENV=~/venv-firedrake (activated when present) PYTHON=python
#
# Arjun's full Test 2B case (64×64, 160 steps, rain onset near step 51):
#   NX=64 VAPOUR=1.06 NSTEPS=160 LSR_SPINUP=60 bash workflows/fieldinv_study.sh all runs/fieldinv-64
set -euo pipefail

stage=${1:?usage: bash workflows/fieldinv_study.sh <reference|cgcap|train|summary|all> [out-root]}
root=${2:-runs/fieldinv}

: "${CFG:=workflows/examples/fieldinv_rain_active.cfg}" "${NX:=12}" "${VAPOUR:=1.07}" "${NOISE:=0.01}" "${SEED:=0}"
: "${NSTEPS:=40}" "${TRAIN:=0.5}" "${LSR_SPINUP:=10}" "${LSR_NSTEPS:=8}"
: "${OBS_FIELDS:=all}" "${OBS_STRIDE:=1}" "${OBS_EVERY:=1}"
: "${SWEEPS:=10}" "${CAPS:=2 3 5 10 20 500}" "${CAP:=5}" "${REFERENCE:=2}" "${REFERENCE_MAXITER:=2000}"
: "${SETUP:=A}" "${K:=4}" "${MAXIT:=200}" "${JOBS:=4}"
: "${VENV:=$HOME/venv-firedrake}" "${PYTHON:=python}"

if [ -f "$VENV/bin/activate" ]; then source "$VENV/bin/activate"; fi
cd "$(dirname "$0")/.."

common=(--cfg "$CFG" --vapour-loading "$VAPOUR" --noise "$NOISE" --seed "$SEED"
        --obs-fields "$OBS_FIELDS" --obs-stride "$OBS_STRIDE" --obs-every "$OBS_EVERY")
if [ -n "$NX" ]; then common+=(--nx "$NX"); fi
train_window=(--nsteps "$NSTEPS" --train "$TRAIN")
lsr_window=(--spinup "$LSR_SPINUP" --nsteps "$LSR_NSTEPS")

# run <out-dir> <args...>: one driver run, its log next to its result
run() {
  local out=$1; shift
  mkdir -p "$out"
  echo "[$(date +%T)] start $out"
  if "$PYTHON" -u workflows/fieldinv_train.py "${common[@]}" --out "$out" "$@" > "$out/log.txt" 2>&1; then
    echo "[$(date +%T)] done  $out"
  else
    echo "[$(date +%T)] FAILED $out (see $out/log.txt)"
  fi
}
# parallel <command lines...>: run up to JOBS of them at once
parallel_runs() {
  local pids=()
  for cmd in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || true; done
    eval "$cmd" &
    pids+=($!)
  done
  wait "${pids[@]}" || true
}

stage_reference() {
  run "$root/reference" "${lsr_window[@]}" --method estep --sweeps 0 --reference "$REFERENCE" --reference-maxiter "$REFERENCE_MAXITER"
}

stage_cgcap() {
  local ref="$root/reference/reference.npz"
  local refarg=()
  if [ -f "$ref" ]; then refarg=(--reference-file "$ref"); else echo "no $ref: cgcap runs without the reference"; fi
  local cmds=()
  for cap in $CAPS; do
    cmds+=("run '$root/cgcap/cap$cap' ${lsr_window[*]} --method estep --sweeps $SWEEPS --cg-maxiter $cap ${refarg[*]}")
  done
  parallel_runs "${cmds[@]}"
}

stage_train() {
  parallel_runs \
    "run '$root/train/rollout-$SETUP-k$K' ${train_window[*]} --method rollout --setup $SETUP --k $K --maxit $MAXIT" \
    "run '$root/train/em0-$SETUP-cap$CAP' ${train_window[*]} --method em0 --setup $SETUP --sweeps $SWEEPS --cg-maxiter $CAP --maxit $MAXIT"
}

stage_summary() {
  "$PYTHON" -m workflows.fieldinv_summary "$root"
}

case "$stage" in
  reference|cgcap|train|summary) "stage_$stage" ;;
  all) stage_reference; stage_cgcap; stage_train; stage_summary ;;
  *) echo "unknown stage $stage"; exit 1 ;;
esac
