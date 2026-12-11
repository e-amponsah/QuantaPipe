#!/bin/bash
# One-time setup of the periodic-DFT stack for M2 on the cluster. From the project root:
#   bash jobs/hpc/setup_qe.sh
# Installs, next to the Python venv (the large-storage work area, never a small home volume):
#   $QE_ENV     Quantum ESPRESSO (pw.x) + OpenMPI from conda-forge, via a standalone micromamba
#   $SSSP_DIR   SSSP 1.3.0 PBE efficiency pseudopotentials, md5-checked against src/steel/sssp.py
# then runs a 2-atom bcc Fe SCF on 2 MPI ranks through the project's own pw.x driver.
set -euo pipefail
cd "$(dirname "$0")/../.."
source jobs/hpc/env.sh
export PYTHONPATH=$PWD
python -c "import ase" 2>/dev/null || python -m pip install --no-cache-dir "ase>=3.23"   # structures + pw.x I/O
echo "micromamba root: $MAMBA_ROOT_PREFIX"
echo "QE env:          $QE_ENV"
echo "pseudopotentials: $SSSP_DIR"
mkdir -p "$MAMBA_ROOT_PREFIX/bin" "$(dirname "$SSSP_DIR")"

# 1) micromamba (single static binary; official download)
MM=$MAMBA_ROOT_PREFIX/bin/micromamba
if [[ ! -x $MM ]]; then
    curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$MAMBA_ROOT_PREFIX" bin/micromamba
fi
"$MM" --version

# 2) Quantum ESPRESSO with MPI (package cache stays under $MAMBA_ROOT_PREFIX, i.e. not in $HOME)
if [[ ! -x $QE_ENV/bin/pw.x ]]; then
    "$MM" create -y -p "$QE_ENV" -c conda-forge --override-channels "qe>=7.3" openmpi
    "$MM" clean -a -y >/dev/null
fi
"$MM" list -p "$QE_ENV" | grep -E "^ *(qe|openmpi) "

# 3) SSSP 1.3.0 PBE efficiency (official files, linked from sssp.materialscloud.org/download)
if [[ ! -d $SSSP_DIR ]]; then
    tmp=$(mktemp -d)
    url=$(python -c "from src.steel import sssp; print(sssp.TARBALL_URL)")
    curl -fsSL "$url" -o "$tmp/sssp.tar.gz"
    mkdir -p "$SSSP_DIR"
    tar -xzf "$tmp/sssp.tar.gz" -C "$SSSP_DIR"
    # some releases unpack into a sub-directory: flatten so the UPF files sit in $SSSP_DIR
    find "$SSSP_DIR" -mindepth 2 -type f \( -iname '*.upf' \) -exec mv -n {} "$SSSP_DIR"/ \;
    rm -rf "$tmp"
fi
python -m src.steel.sssp "$SSSP_DIR"

# 4) smoke test: bcc Fe, 2 atoms, low cutoff, 2 MPI ranks, through src/steel/qe.py
python - <<'PY'
from pathlib import Path
import tempfile
from ase.build import bulk
from src.steel import qe
w = Path(tempfile.mkdtemp(prefix="qe_smoke_"))
at = qe.run_pw(bulk("Fe", "bcc", a=2.83, cubic=True), w, "scf", {"Fe": 0.3}, (4, 4, 4), 2,
               extra={"system": dict(ecutwfc=30, ecutrho=360)})
m = qe.magnetic_summary(at)["total_magnetization"] / len(at)
print(f"pw.x smoke test OK: E = {at.get_potential_energy():.4f} eV, {m:.2f} mu_B/atom (bcc Fe: ~2.2)")
PY
echo "QE ready: QE_ENV=$QE_ENV SSSP_DIR=$SSSP_DIR"
