# DIMSWE_VENV selects another environment, e.g. DIMSWE_VENV=~/venv-firedrake-main for learned components
source "${DIMSWE_VENV:-$HOME/venv-firedrake}/bin/activate"
mpiexec -n $2 python -m run_model $1 -log_view :flamegraph.txt:ascii_flamegraph
./flamegraph.pl --countname us flamegraph.txt > flamegraph.svg
