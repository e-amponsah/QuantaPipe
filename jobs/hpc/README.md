# Running the heavy computations on an HTCondor cluster

Long computations run as **campaigns** on an HTCondor cluster; development and analysis continue
locally on the results. A campaign is a list of independent tasks defined in
[`src/jobs/campaigns.py`](../../src/jobs/campaigns.py). Each task is one Python command with a
known output file, so a finished task is never recomputed and a failed or evicted one is
resubmitted just by submitting again.

```
 local (Windows)                         cluster (shared storage + HTCondor)
 ───────────────                         ───────────────────────────────────
 commit code
 tools\hpc.ps1 push         ──bundle──▶  git fast-forward of ~/work/QuantaPipe
 tools\hpc.ps1 submit c     ──────────▶  jobs/hpc/submit.sh c → condor_submit (one job per task)
 tools\hpc.ps1 status c     ◀─────────   done / pending / failed
 tools\hpc.ps1 pull c       ◀─tar.gz──   results + logs + manifest (git commit, task states)
 run the campaign's "after" step locally (report, analysis) and continue developing
```

## Campaigns

| campaign | what | tasks | per job |
|---|---|---|---|
| `feh_svp` | FeH curve, x2c-SVPall, CAS(9e,15o) = 30 qubits: CCSD(T), exact, SQD, SKQD, NEVPT2, DFT | 16 | 8 cpu, 32 GB, 3 days |
| `feh_production` | FeH curve, cc-pwCVTZ-DK (3s3p correlated), + DMRG; CCSD may fail → NEVPT2 | 23 | 16 cpu, 64 GB, 1 week |
| `feh_spin_gap` | ⁴Δ vs ⁶Δ ordering, x2c-TZVPall, all methods | 10 | 16 cpu, 64 GB, 3 days |
| `emu24_fez` | noisy IBM Heron (FakeFez) emulation of 24-qubit SQD (2,621 / 2,320 CZ), r = 1.6 and 2.4 Å, 20,000 shots each (~28 s per noisy shot) | 160 chunks of 250 shots | 8 cpu, 16 GB, 1 day |
| `fe_dft_ref` | M2: PBE lattice constant of bcc Fe, H₂ energy + ZPE (Quantum ESPRESSO) | 2 | 8 cpu, 16 GB, 1 day |
| `h_traps_n3` | M2 baseline: H in 54-atom bcc Fe: T/O/TT sites, vacancy, C, 9 solutes; relaxed + ZPE; checkpointed, resubmit to continue (needs `fe_dft_ref`) | 43 | 16 cpu, 64 GB, 3 days |
| `h_cluster_corr` | M2 step 2: correlated − PBE correction from Fe_n(H) clusters (UCCSD(T) + DMRG CAS) | 11 | 16 cpu, 64 GB, 3 days |
| `h_traps_dft` | M2 size check: the same 43 configurations in 128-atom cells (weeks; checkpointed) | 43 | 16 cpu, 64 GB, 3 days |

`python -m src.jobs.campaigns list` shows the live list with progress; `show <campaign>` prints
every task's command line.

## One-time setup on the cluster

Site-specific locations go in `jobs/hpc/site.sh` (not committed): copy
[`site.example.sh`](site.example.sh) and set
* `HPC_WORK_BASES`: large-storage directories for the ~3 GB venv, Quantum ESPRESSO and the
  pseudopotentials, visible from the batch nodes (a small home volume will not fit them);
* `HPC_PY_SETUPS`: setup scripts that provide Python ≥ 3.11 (empty: the system `python3`).

```bash
cd ~/work/QuantaPipe && cp jobs/hpc/site.example.sh jobs/hpc/site.sh   # then edit it
bash jobs/hpc/setup_env.sh     # venv + lean batch requirements (requirements-hpc.txt) + tests
bash jobs/hpc/setup_qe.sh      # M2 only: micromamba + Quantum ESPRESSO + SSSP 1.3.0, pw.x smoke test
```
`env.sh` records the Python setup script in `$VENV/py_setup`, so batch nodes use exactly the
interpreter the venv was built with. Batch jobs skip the FTQC resource estimates (no
PennyLane/JAX in the batch environment); `pull` prints the local step that fills them from the
saved active-space Hamiltonians. `setup_qe.sh` checks every pseudopotential's md5 against
`src/steel/sssp.py`; pw.x runs with only the conda environment's libraries.

## Round trip from the local machine

```powershell
$env:HPC_USER = "<username>"; $env:HPC_HOST = "<login-node>"
.\tools\hpc.ps1 push               # committed code only; refuses if the tree is dirty
.\tools\hpc.ps1 submit feh_svp
.\tools\hpc.ps1 status feh_svp
.\tools\hpc.ps1 pull feh_svp       # unpacks into results\..., prints the local follow-up command
```
`HPC_SSH` / `HPC_SCP` override the connection commands (extra options, a jump host).

## Directly on the cluster

```bash
bash jobs/hpc/submit.sh feh_svp --dry-run   # prepare + write the queue, do not submit
bash jobs/hpc/submit.sh feh_svp
bash jobs/hpc/status.sh feh_svp             # done / pending / failed + each job's HTCondor state
bash jobs/hpc/collect.sh feh_svp            # -> exports/feh_svp_<stamp>.tar.gz
```
Run `source jobs/hpc/env.sh` first to use the environment interactively. Select a campaign's
jobs with `condor_q -constraint 'JobBatchName == "feh_svp"'`.

Logs: `jobs/hpc/logs/<campaign>/<task>.{out,err}`. A job exiting non-zero is put on hold
(`condor_q -hold`); fix the cause, `condor_rm` it, and submit again: only tasks without output
are queued. Scratch goes to the node's local disk (`$_CONDOR_SCRATCH_DIR`).

A task whose vibration checkpoint already holds every displacement but whose job ran out of
wall time can be completed anywhere without pw.x:
`python -m src.steel.h_traps finalise --config <name>`.

## Adding a campaign
Add a constructor to `campaigns()` in `src/jobs/campaigns.py`: a list of `Task(id, module,
args, outputs)`, the resources, optional `prepare` commands (run once on the submit node,
e.g. freezing a circuit) and the local `after` step. `tests/test_quantum.py` checks the
registry (unique ids and outputs, queue format).
