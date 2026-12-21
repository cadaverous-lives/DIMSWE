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
# Every run is serial Python; up to JOBS runs go at once. All runs of one out-root share the
# problem options below (the reference is only valid for the same problem). Defaults: full
# observations in space and time with 1 % noise.
#
#   CFG=tests/mtswe-h1-moist.cfg NX=12 NSTEPS=40 SPINUP=20 NOISE=0.01 SEED=0
#   OBS_FIELDS=all OBS_STRIDE=1 OBS_EVERY=1
#   SWEEPS=10 CAPS="2 3 5 10 20 500" CAP=5 REFERENCE=2 REFERENCE_MAXITER=2000
#   SETUP=A K=4 MAXIT=200 JOBS=4
#   VENV=~/venv-firedrake (activated when present) PYTHON=python
#
# For example, the tiny grid in a few minutes:
#   NX=6 NSTEPS=8 bash workflows/fieldinv_study.sh all runs/fieldinv-tiny
set -euo pipefail

stage=${1:?usage: bash workflows/fieldinv_study.sh <reference|cgcap|train|summary|all> [out-root]}
root=${2:-runs/fieldinv}

: "${CFG:=tests/mtswe-h1-moist.cfg}" "${NX:=12}" "${NSTEPS:=40}" "${SPINUP:=20}" "${NOISE:=0.01}" "${SEED:=0}"
: "${OBS_FIELDS:=all}" "${OBS_STRIDE:=1}" "${OBS_EVERY:=1}"
: "${SWEEPS:=10}" "${CAPS:=2 3 5 10 20 500}" "${CAP:=5}" "${REFERENCE:=2}" "${REFERENCE_MAXITER:=2000}"
: "${SETUP:=A}" "${K:=4}" "${MAXIT:=200}" "${JOBS:=4}"
: "${VENV:=$HOME/venv-firedrake}" "${PYTHON:=python}"

if [ -f "$VENV/bin/activate" ]; then source "$VENV/bin/activate"; fi
cd "$(dirname "$0")/.."

problem=(--cfg "$CFG" --nx "$NX" --nsteps "$NSTEPS" --spinup "$SPINUP" --noise "$NOISE" --seed "$SEED"
         --obs-fields "$OBS_FIELDS" --obs-stride "$OBS_STRIDE" --obs-every "$OBS_EVERY")

# run <out-dir> <args...>: one driver run, its log next to its result
run() {
  local out=$1; shift
  mkdir -p "$out"
  echo "[$(date +%T)] start $out"
  if "$PYTHON" -u workflows/fieldinv_train.py "${problem[@]}" --out "$out" "$@" > "$out/log.txt" 2>&1; then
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
  run "$root/reference" --method estep --sweeps 0 --reference "$REFERENCE" --reference-maxiter "$REFERENCE_MAXITER"
}

stage_cgcap() {
  local ref="$root/reference/reference.npz"
  local refarg=()
  if [ -f "$ref" ]; then refarg=(--reference-file "$ref"); else echo "no $ref: cgcap runs without the reference"; fi
  local cmds=()
  for cap in $CAPS; do
    cmds+=("run '$root/cgcap/cap$cap' --method estep --sweeps $SWEEPS --cg-maxiter $cap ${refarg[*]}")
  done
  parallel_runs "${cmds[@]}"
}

stage_train() {
  parallel_runs \
    "run '$root/train/rollout-$SETUP-k$K' --method rollout --setup $SETUP --k $K --maxit $MAXIT" \
    "run '$root/train/em0-$SETUP-cap$CAP' --method em0 --setup $SETUP --sweeps $SWEEPS --cg-maxiter $CAP --maxit $MAXIT"
}

stage_summary() {
  "$PYTHON" -m workflows.fieldinv_summary "$root"
}

case "$stage" in
  reference|cgcap|train|summary) "stage_$stage" ;;
  all) stage_reference; stage_cgcap; stage_train; stage_summary ;;
  *) echo "unknown stage $stage"; exit 1 ;;
esac
