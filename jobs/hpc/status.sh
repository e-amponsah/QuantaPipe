#!/bin/bash
# Status of a campaign:   bash jobs/hpc/status.sh <campaign>
# Task status from the outputs and logs (done / pending / failed), then the HTCondor queue for
# the campaign's jobs (a bare `condor_q <word>` would treat the word as a user name).
set -euo pipefail
cd "$(dirname "$0")/../.."
campaign=${1:?usage: status.sh <campaign>}
source jobs/hpc/env.sh >/dev/null
export PYTHONPATH=$PWD
python -m src.jobs.campaigns status "$campaign"
echo
condor_q -constraint "JobBatchName == \"$campaign\"" -nobatch \
    -af ClusterId ProcId JobStatus RemoteHost Out 2>/dev/null \
    | awk 'BEGIN{split("idle running removed done held transferring suspended", s, " ")}
           NR==1{print "cluster.proc  state     task                 host"}
           {n=split($5, p, "/"); sub(/\.out$/, "", p[n]);
            printf "%-13s %-9s %-20s %s\n", $1"."$2, s[$3], p[n], ($4=="undefined"?"-":$4)}' || true
condor_q -constraint "JobBatchName == \"$campaign\"" -totals 2>/dev/null | grep "Total for query" || true
