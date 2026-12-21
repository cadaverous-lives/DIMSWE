# DIMSWE_VENV selects another environment, e.g. DIMSWE_VENV=~/venv-firedrake-main for learned components
source "${DIMSWE_VENV:-$HOME/venv-firedrake}/bin/activate"

if [ "$#" -lt 2 ]; then
  echo "Usage: bash workflows/advection_convergence.sh <mpi-ranks> <cfg> --nx N1 N2 ... [--case CASE] [--cfl C] [--set PATH=VALUE ...]"
  exit 1
fi

MPI_RANKS="$1"
shift

mpiexec -n "$MPI_RANKS" python -m workflows.advection_convergence "$@"
