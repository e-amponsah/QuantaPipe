#!/bin/bash
# Executed by HTCondor on a batch node: one campaign task.
#   $1 = Python module, remaining arguments are passed to it.
set -euo pipefail
PROJECT_DIR=${PROJECT_DIR:?set PROJECT_DIR in the submit file}
cd "$PROJECT_DIR"
source jobs/hpc/env.sh
export PYTHONPATH="$PROJECT_DIR"            # the venv, not the software stack, provides packages
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
# PySCF scratch on the node's local disk, never shared storage
export PYSCF_TMPDIR=${_CONDOR_SCRATCH_DIR:-/tmp}
export TMPDIR=$PYSCF_TMPDIR
echo "host $(hostname)  start $(date -Is)  cpus $OMP_NUM_THREADS  commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
module=$1; shift
python -u -m "$module" "$@"
echo "end $(date -Is)"
