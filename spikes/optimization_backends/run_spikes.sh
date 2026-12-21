#!/bin/bash
# Run the Phase 0 spikes of TODO-optimization-backends.md (section 9).
#
# Usage, from this directory:
#   bash run_spikes.sh            # serial spikes (TAO, PyROL, optax, Shampoo/SOAP, Firedrake checks)
#   bash run_spikes.sh mpi        # also the 2-rank runs (TAO layout, PyROL SPMD, Firedrake checks)
#
# Each spike prints one line per check and writes results/<spike>[_np2]_results.json.
# A spike whose packages don't import is reported and skipped; the others still run.
# OPENBLAS/XLA threads are pinned to 1 so MPI ranks don't oversubscribe the cores.

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"

run() {
    # run one spike, report a missing dependency instead of stopping the whole script
    echo
    echo "################ $*"
    "$@" || echo "!!! '$*' exited with status $?"
}

run python spike_optax.py
# Shampoo comes from Google Research's repository, patched for float64 (needs git and network once)
if [ ! -d third_party/scalable_shampoo ]; then
    run python patch_shampoo.py --fetch
fi
run python spike_optax_precond.py
run python spike_pyrol.py
run python spike_tao.py
run python spike_firedrake_shared.py

if [ "$1" = "mpi" ]; then
    run mpiexec -n 2 python spike_tao.py
    run mpiexec -n 2 python spike_pyrol.py
    run mpiexec -n 2 python spike_firedrake_shared.py
fi
