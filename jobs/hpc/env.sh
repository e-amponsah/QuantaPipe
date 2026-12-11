#!/bin/bash
# Sourced by every cluster script: the Python software stack + the project venv.
# Site-specific locations live in jobs/hpc/site.sh (not committed; copy site.example.sh):
#   HPC_WORK_BASES  candidate large-storage directories for the venv (first existing one wins)
#   HPC_PY_SETUPS   candidate setup scripts that provide Python >= 3.11 (first existing one wins)
# The setup script chosen when the venv was built is recorded in $VENV/py_setup, so batch nodes
# use exactly the same Python. Override the venv location with VENV=/path.
_here=$(dirname "${BASH_SOURCE[0]}")
[[ -f "$_here/site.sh" ]] && source "$_here/site.sh"
if [[ -z "${VENV:-}" ]]; then
    for base in ${HPC_WORK_BASES:-}; do
        if [[ -d $base ]]; then VENV=$base/venvs/insar; break; fi
    done
    VENV=${VENV:-$HOME/work/venvs/insar}
fi
PY_SETUP=
for rec in "$VENV"/py_setup "$VENV"/*_view; do      # *_view: record written by older versions
    if [[ -f $rec ]]; then PY_SETUP=$(cat "$rec"); break; fi
done
if [[ -z $PY_SETUP ]]; then
    for f in ${HPC_PY_SETUPS:-}; do
        if [[ -f $f ]]; then PY_SETUP=$f; break; fi
    done
fi
if [[ -n $PY_SETUP ]]; then
    if [[ ! -f $PY_SETUP ]]; then
        echo "env.sh: Python setup script $PY_SETUP not found" >&2
        return 1 2>/dev/null || exit 1
    fi
    # site setup scripts may reference unset variables; relax nounset while sourcing
    set +u
    source "$PY_SETUP"
    set -u
fi
# A software stack may put its own site-packages on PYTHONPATH, which would shadow the venv.
# Once the venv is active the stack only provides the interpreter and shared libraries;
# scripts add the project directory to PYTHONPATH themselves.
if [[ -f "$VENV/bin/activate" ]]; then
    source "$VENV/bin/activate"
    export PYTHONPATH=
fi
export PY_SETUP VENV
# Periodic DFT (M2): Quantum ESPRESSO from conda-forge and the SSSP pseudopotentials live next
# to the venv (<base>/conda, <base>/pseudo); see jobs/hpc/setup_qe.sh.
_base=$(dirname "$(dirname "$VENV")")
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$_base/conda}
export QE_ENV=${QE_ENV:-$MAMBA_ROOT_PREFIX/envs/qe}
export SSSP_DIR=${SSSP_DIR:-$_base/pseudo/SSSP_1.3.0_PBE_efficiency}
unset _base _here
