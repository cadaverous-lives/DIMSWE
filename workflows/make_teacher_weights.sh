# DIMSWE_VENV selects another environment, e.g. DIMSWE_VENV=~/venv-firedrake-main for learned components
source "${DIMSWE_VENV:-$HOME/venv-firedrake}/bin/activate"

# serial: the weights are written from the block's settings alone, without a mesh
python -m workflows.make_teacher_weights "$@"
