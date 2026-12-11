"""HTCondor cluster campaigns: every long computation of the project, as independent tasks.

A campaign is a list of tasks. Each task is one Python module invocation, knows the file it
produces (so finished tasks are skipped on resubmission), and runs in one HTCondor job with
the campaign's resources. Campaigns may also have `prepare` commands, run once on the submit
node before queueing (cheap steps whose output every task needs, e.g. freezing a circuit).

Workflow (see jobs/hpc/README.md):
  cluster$ bash jobs/hpc/submit.sh <campaign>         # queue all unfinished tasks
  cluster$ bash jobs/hpc/status.sh <campaign>          # tasks + HTCondor queue
  cluster$ bash jobs/hpc/collect.sh <campaign>         # -> exports/<campaign>_<stamp>.tar.gz
  local > .\\tools\\hpc.ps1 pull <campaign>            # fetch + unpack into results/

Commands:
  list                 campaigns with task counts and resources
  queue <c> [--all]    write jobs/hpc/queues/<c>.txt (pending tasks), print submit variables
  status <c>           done / running-or-pending / failed per task (from outputs and logs)
  collect <c>          tarball of outputs + logs + manifest (git commit, statuses, host)
  show <c>             print every task's command line
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import tarfile
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JOBS = ROOT / "jobs" / "hpc"


@dataclass(frozen=True)
class Task:
    id: str
    module: str
    args: tuple[str, ...]
    outputs: tuple[Path, ...]

    def done(self) -> bool:
        return all(p.exists() for p in self.outputs)


@dataclass(frozen=True)
class Campaign:
    name: str
    description: str
    cpus: int
    memory_gb: int
    flavour: str                     # espresso 20m, microcentury 1h, longlunch 2h, workday 8h,
                                     # tomorrow 1d, testmatch 3d, nextweek 1w
    tasks: tuple[Task, ...]
    prepare: tuple[tuple[str, ...], ...] = ()
    collect: tuple[Path, ...] = field(default_factory=tuple)   # directories exported by `collect`
    after: str = ""                  # what to run locally once results are back


def _cfg(path: str) -> dict:
    return tomllib.loads((ROOT / path).read_text())


def _feh_validation(name: str, config: str, cpus: int, mem: int, flavour: str, desc: str) -> Campaign:
    from src.quantum.experiments.feh_validation import species_list

    cfg = _cfg(config)
    d = ROOT / "results" / "feh" / cfg["name"]
    tasks = tuple(Task(key, "src.quantum.experiments.feh_validation", ("--config", config, "--only", key),
                       (d / "points" / f"{key}.json",)) for key, _, _ in species_list(cfg))
    return Campaign(name, desc, cpus, mem, flavour, tasks, collect=(d,),
                    after=f"python -m src.quantum.resources --run results/feh/{cfg['name']} && "
                          f"python -m src.quantum.experiments.feh_report --run results/feh/{cfg['name']}")


def _spin_gap(name: str, config: str) -> Campaign:
    from src.quantum.experiments.feh_spin_gap import out_dir, tasks as gap_tasks

    cfg = _cfg(config)
    d = out_dir(cfg)
    tasks = tuple(Task(key, "src.quantum.experiments.feh_spin_gap", ("--config", config, "--only", key),
                       (d / "points" / f"{key}.json",)) for key, *_ in gap_tasks(cfg))
    return Campaign(name, "FeH 4Delta vs 6Delta ordering (x2c-TZVPall, CAS(9e,15o), CC / quantum / NEVPT2 / DFT)",
                    16, 64, "testmatch", tasks, collect=(d,),
                    after=f"python -m src.quantum.experiments.feh_spin_gap --config {config} --summarise")


def _emulation(name: str, emu: str, space: str, r_list, chunks: int, shots: int) -> Campaign:
    mod = "src.quantum.experiments.hardware_emulation"
    base = ROOT / "results" / "hardware_emulation" / emu
    prepare = tuple(("python", "-m", mod, "prepare", "--name", emu, "--space", space, "--r", str(r)) for r in r_list)
    tasks = tuple(Task(f"r{r:.3f}_c{c:04d}", mod,
                       ("sample", "--name", emu, "--r", str(r), "--chunk", str(c), "--shots", str(shots)),
                       (base / f"r{r:.3f}" / f"chunk_{c:04d}.npz",))
                  for r in r_list for c in range(chunks))
    after = " && ".join(f"python -m {mod} analyse --name {emu} --r {r}" for r in r_list)
    return Campaign(name, f"Noisy IBM Heron (FakeFez) emulation of SQD, {space} active space, "
                          f"{chunks}x{shots} shots per geometry", 8, 16, "tomorrow", tasks, prepare, (base,), after)


def _steel_reference() -> Campaign:
    d = ROOT / "results" / "steel" / "dft"
    tasks = tuple(Task(w, "src.steel.h_traps", ("reference", "--what", w), (d / "reference" / f"{w}.json",))
                  for w in ("a0", "h2"))
    return Campaign("fe_dft_ref", "M2 periodic PBE references: bcc Fe lattice constant (k 16^3), H2 energy + ZPE",
                    8, 16, "tomorrow", tasks, collect=(d / "reference",))


def _steel_traps(n: int) -> Campaign:
    from src.steel.h_traps import task_names

    d = ROOT / "results" / "steel" / "dft"
    tasks = tuple(Task(k, "src.steel.h_traps", ("run", "--config", k), (d / "configs" / f"{k}.json",))
                  for k in task_names(n))
    atoms = {3: 54, 4: 128}[n]
    use = ("M2 baseline" if n == 3 else "supercell-size check")
    # resumable tasks: a job near the flavour's wall-time limit checkpoints and exits 0; resubmitting
    # the campaign continues every unfinished task from its checkpoint
    return Campaign(f"h_traps_n{n}" if n == 3 else "h_traps_dft",
                    f"M2 H in bcc Fe, PBE {atoms}-atom cells ({use}): T/O/TT, vacancy, C, 9 solutes; "
                    f"relaxed + H ZPE; checkpointed (needs fe_dft_ref)", 16, 64, "testmatch", tasks,
                    collect=(d,), after="python -m src.steel.h_traps summarise")


def _cluster_correction() -> Campaign:
    from src.steel.cluster_correction import OUT, tasks

    ts = tuple(Task(t.key, "src.steel.cluster_correction", ("run", "--task", t.key), (OUT / "points" / f"{t.key}.json",))
               for t in tasks())
    return Campaign("h_cluster_corr", "M2 step 2: Fe_n(H) clusters at T/O/TT/vacancy; PBE spin scan, UCCSD(T), "
                                      "DMRG/exact CAS(H 1s + Fe 3d4s) composite -> delta = correlated - PBE",
                    16, 64, "testmatch", ts, collect=(OUT,), after="python -m src.steel.cluster_correction summarise")


def campaigns() -> dict[str, Campaign]:
    cs = [
        _feh_validation("feh_svp", "configs/feh_svp.toml", 8, 32, "testmatch",
                        "FeH curve, x2c-SVPall, CAS(9e,15o) = 30 qubits: CCSD(T), exact, SQD, SKQD, NEVPT2, DFT"),
        _feh_validation("feh_production", "configs/feh_production.toml", 16, 64, "nextweek",
                        "FeH curve, cc-pwCVTZ-DK (3s3p correlated), CAS(9e,15o), + DMRG; CC may fail -> NEVPT2"),
        _spin_gap("feh_spin_gap", "configs/feh_spin_gap.toml"),
        _emulation("emu24_fez", "cas12", "12o", (1.6, 2.4), chunks=80, shots=250),
        _steel_reference(),
        _steel_traps(3),
        _steel_traps(4),
        _cluster_correction(),
    ]
    return {c.name: c for c in cs}


def _log_dir(c: Campaign) -> Path:
    return JOBS / "logs" / c.name


def task_status(c: Campaign, t: Task) -> str:
    if t.done():
        return "done"
    err = _log_dir(c) / f"{t.id}.err"
    if err.exists() and ("Traceback" in (txt := err.read_text(errors="replace")) or "Killed" in txt):
        return "failed"
    return "pending"


def cmd_list(_):
    for c in campaigns().values():
        n = len(c.tasks)
        done = sum(t.done() for t in c.tasks)
        print(f"{c.name:16s} {done:3d}/{n:<3d} done  {c.cpus:2d} cpu {c.memory_gb:3d} GB {c.flavour:10s} {c.description}")


def cmd_show(a):
    for t in campaigns()[a.campaign].tasks:
        print(t.id, "python -m", t.module, *t.args)


def cmd_queue(a):
    c = campaigns()[a.campaign]
    for cmd in c.prepare:
        print("prepare:", " ".join(cmd), file=sys.stderr)
        # stdout of this command is eval'ed by submit.sh: send the prepare step's output to stderr
        subprocess.run([sys.executable, *cmd[1:]], cwd=ROOT, check=True, stdout=sys.stderr)
    todo = [t for t in c.tasks if a.all or not t.done()]
    q = JOBS / "queues"
    q.mkdir(parents=True, exist_ok=True)
    _log_dir(c).mkdir(parents=True, exist_ok=True)
    # one line per job: task_id, module, args (the last submit variable takes the rest of the line)
    (q / f"{c.name}.txt").write_text("".join(f"{t.id}, {t.module}, {' '.join(t.args)}\n" for t in todo))
    print(f"{len(todo)} of {len(c.tasks)} tasks queued in {q / (c.name + '.txt')}", file=sys.stderr)
    # submit variables for jobs/hpc/task.sub, consumed by submit.sh
    print(f"campaign={c.name} cpus={c.cpus} memory={c.memory_gb}GB flavour={c.flavour} ntasks={len(todo)}")


def cmd_status(a):
    c = campaigns()[a.campaign]
    st = {t.id: task_status(c, t) for t in c.tasks}
    for s in ("done", "pending", "failed"):
        ids = [k for k, v in st.items() if v == s]
        shown = "" if s == "done" else " ".join(ids[:12]) + (f" ... (+{len(ids) - 12})" if len(ids) > 12 else "")
        print(f"{s:8s} {len(ids):3d}  {shown}")
    if any(v == "failed" for v in st.values()):
        print(f"inspect: tail {_log_dir(c)}/<task>.err ; resubmit with: bash jobs/hpc/submit.sh {c.name}")
    return st


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def cmd_collect(a):
    c = campaigns()[a.campaign]
    st = {t.id: task_status(c, t) for t in c.tasks}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    manifest = dict(campaign=c.name, description=c.description, created=stamp, host=socket.gethostname(),
                    python=platform.python_version(), git_commit=_git("rev-parse", "HEAD"),
                    git_dirty=bool(_git("status", "--porcelain", "--untracked-files=no")),
                    tasks=st, after=c.after)
    out = ROOT / "exports" / f"{c.name}_{stamp}.tar.gz"
    out.parent.mkdir(exist_ok=True)
    mpath = ROOT / "exports" / f"{c.name}_{stamp}.manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2))
    with tarfile.open(out, "w:gz") as tar:
        tar.add(mpath, arcname=f"results/manifests/{c.name}.json")
        for d in c.collect:
            if d.exists():
                tar.add(d, arcname=str(d.relative_to(ROOT)))
        if _log_dir(c).exists():
            tar.add(_log_dir(c), arcname=str(_log_dir(c).relative_to(ROOT)))
    n_done = sum(v == "done" for v in st.values())
    print(f"{out}  ({n_done}/{len(st)} tasks done)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    for name in ("queue", "status", "collect", "show"):
        p = sub.add_parser(name)
        p.add_argument("campaign", choices=sorted(campaigns()))
        if name == "queue":
            p.add_argument("--all", action="store_true", help="queue finished tasks too")
    a = ap.parse_args()
    {"list": cmd_list, "queue": cmd_queue, "status": cmd_status, "collect": cmd_collect, "show": cmd_show}[a.cmd](a)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
