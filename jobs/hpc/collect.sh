#!/bin/bash
# Package a campaign's outputs + logs + manifest:   bash jobs/hpc/collect.sh <campaign>
# Prints the path of the tarball (exports/<campaign>_<stamp>.tar.gz) on the last line.
set -euo pipefail
cd "$(dirname "$0")/../.."
source jobs/hpc/env.sh >/dev/null
export PYTHONPATH=$PWD
python -m src.jobs.campaigns status "$1" >&2
python -m src.jobs.campaigns collect "$1" | tail -1 | awk '{print $1}'
