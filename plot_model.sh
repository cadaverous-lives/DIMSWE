# DIMSWE_VENV selects another environment, e.g. DIMSWE_VENV=~/venv-firedrake-main for learned components
source "${DIMSWE_VENV:-$HOME/venv-firedrake}/bin/activate"
rm *.png *.webp
python -m plot_model $1
