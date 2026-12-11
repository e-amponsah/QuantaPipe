#!/bin/bash
# Site settings for the cluster scripts. Copy to jobs/hpc/site.sh (not committed) and adapt.
u=${USER:-$(id -un)}
# Large-storage directories for the ~3 GB venv, Quantum ESPRESSO and pseudopotentials, in order
# of preference (a small home volume will not fit them). Must be visible from the batch nodes.
HPC_WORK_BASES="/path/to/work/$u /path/to/large-storage/$u"
# Setup scripts that put Python >= 3.11 on PATH (e.g. a software-stack view or module init).
# Leave empty to use the system python3.
HPC_PY_SETUPS=""
