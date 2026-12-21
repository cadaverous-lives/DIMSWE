# DIMSWE_VENV selects another environment, e.g. DIMSWE_VENV=~/venv-firedrake-main for learned components
source "${DIMSWE_VENV:-$HOME/venv-firedrake}/bin/activate"

if [ "$#" -lt 1 ]; then
  echo "Usage: bash workflows/optimize_params.sh <mpi-ranks> [optimize_params.py args...]"
  exit 1
fi

MPI_RANKS="$1"
shift

mpiexec -n "$MPI_RANKS" python -m workflows.optimize_params "$@"
