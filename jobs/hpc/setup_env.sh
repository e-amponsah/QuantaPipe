#!/bin/bash
# One-time environment setup on the cluster (Linux, Python >= 3.11). From the project root:
#   bash jobs/hpc/setup_env.sh
# The venv (~3 GB) goes to the first existing HPC_WORK_BASES directory from jobs/hpc/site.sh
# (see env.sh); override with VENV=/path. A small home volume is too small.
set -euo pipefail
cd "$(dirname "$0")/../.."
source jobs/hpc/env.sh
mkdir -p "$(dirname "$VENV")"
echo "venv: $VENV"
# free space where the venv goes (a small home volume cannot hold it)
if avail=$(df -Pk "$(dirname "$VENV")" 2>/dev/null | awk 'NR==2{print $4}') && [[ -n $avail ]]; then
    free_gb=$(( avail / 1024 / 1024 ))
    echo "free space for $VENV: ${free_gb} GB"
    if (( free_gb < 4 )); then
        echo "Not enough space (need ~4 GB): set HPC_WORK_BASES in jobs/hpc/site.sh or VENV=/path/to/large/storage/venvs/insar" >&2
        exit 1
    fi
fi
python3 - <<'PY'
import sys
if sys.version_info < (3, 11):
    sys.exit(f"Python {sys.version.split()[0]} is too old (need >= 3.11): set HPC_PY_SETUPS in jobs/hpc/site.sh")
PY
echo "Python setup: ${PY_SETUP:-system} ($(python3 --version))"
if [[ ! -f "$VENV/bin/activate" ]]; then
    python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"
[[ -n $PY_SETUP ]] && echo "$PY_SETUP" > "$VENV/py_setup"
# A software stack may put its own site-packages (an older pip among them) on PYTHONPATH; clear it
# so every command below sees only the venv, and call pip as a module of the venv's Python.
export PYTHONPATH=
python -m pip install --no-cache-dir --upgrade pip
# lean batch requirements; no pip cache (it would land in the small home volume)
python -m pip install --no-cache-dir -r requirements-hpc.txt
python - <<'PY'
from importlib.metadata import version
import pyscf, qiskit, qiskit_aer, ffsim, qiskit_addon_sqd, pyblock2   # noqa: F401  (import check)
# not every package defines __version__ (ffsim does not): read the installed distributions
print(" | ".join(f"{p} {version(p)}" for p in ("pyscf", "qiskit", "qiskit-aer", "ffsim", "qiskit-addon-sqd", "block2")))
print("environment OK")
PY
python -m pytest -q tests
echo "VENV=$VENV ready"
