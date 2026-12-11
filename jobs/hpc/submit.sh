#!/bin/bash
# Submit every unfinished task of a campaign:   bash jobs/hpc/submit.sh <campaign> [--dry-run]
# Re-running it later resubmits only what has no output yet (failed or evicted tasks).
set -euo pipefail
cd "$(dirname "$0")/../.."
campaign=${1:?usage: submit.sh <campaign> [--dry-run]   (list: python -m src.jobs.campaigns list)}
source jobs/hpc/env.sh
export PYTHONPATH=$PWD
vars=$(python -m src.jobs.campaigns queue "$campaign")
echo "$vars"
eval "$vars"
if [[ "$ntasks" == 0 ]]; then echo "nothing to submit"; exit 0; fi
if [[ "${2:-}" == "--dry-run" ]]; then
    head -3 "jobs/hpc/queues/$campaign.txt"; echo "(dry run: not submitted)"; exit 0
fi
condor_submit jobs/hpc/task.sub campaign="$campaign" cpus="$cpus" memory="$memory" flavour="$flavour"
echo "monitor: bash jobs/hpc/status.sh $campaign"
