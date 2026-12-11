"""M2 periodic DFT baseline: hydrogen solution, diffusion saddles and trap binding in bcc Fe.

Two cluster campaigns (src/jobs/campaigns.py):
  fe_dft_ref   PBE lattice constant of bcc Fe; the H2 molecule (energy and zero-point energy)
  h_traps_dft  every configuration of src/steel/structures.py at that lattice constant
               (relaxed; harmonic H frequencies for the zero-point energy)

Energies (eV; positive binding = H prefers the trap):
  E_sol(X)  = E(Fe_n + H@X) - E(Fe_n) - 1/2 E(H2)                        (+ ZPE(H@X) - 1/2 ZPE(H2))
  E_b(trap) = [E(trap) + E(H@T)] - [E(trap + H) + E(Fe_n)]              (+ ZPE(H@T) - ZPE(trap + H))

Usage:
  python -m src.steel.h_traps reference --what a0|h2
  python -m src.steel.h_traps run --config H_T_n4
  python -m src.steel.h_traps list
  python -m src.steel.h_traps summarise
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk

from . import qe, reference, sssp
from .structures import FE_START_MAG, all_configs

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "steel" / "dft"
REF = OUT / "reference"
PTS = OUT / "configs"
RELAXED = OUT / "relaxed"          # relaxed energies, available before the ZPE is done
CKPT = OUT / "checkpoints"         # resumable state of unfinished tasks
T_START = time.time()
ZPE_MIN_CM1 = 200.0      # modes below this are translations/rotations (H2) and are not ZPE
A_PLACEHOLDER = 2.83     # only for listing task names; runs use the computed lattice constant


def ncpu() -> int:
    return int(os.environ.get("NCPU") or os.environ.get("OMP_NUM_THREADS") or os.cpu_count() or 1)


def _qe_version(workdir: Path) -> str:
    for f in workdir.glob("*.out"):
        m = re.search(r"Program PWSCF (v\.\S+)", f.read_text(errors="replace"))
        if m:
            return m.group(1)
    return "unknown"


def lattice_constant() -> float:
    f = REF / "a0.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: run the fe_dft_ref campaign first")
    return json.loads(f.read_text())["a0_A"]


def zpe(freqs_cm1) -> float:
    from ..quantum.constants import CM1_TO_EV
    return 0.5 * sum(w for w in freqs_cm1 if w > ZPE_MIN_CM1) * CM1_TO_EV


def cmd_reference(a) -> None:
    sssp.verify(elements=["Fe", "H"])
    t0 = qe.timer()
    if a.what == "a0":
        at = bulk("Fe", "bcc", a=2.83, cubic=True)
        w = qe.scratch("a0")
        res = qe.run_pw(at, w, "vc-relax", {"Fe": FE_START_MAG}, (16, 16, 16), ncpu())
        a0 = float(np.cbrt(res.get_volume()))
        rec = dict(a0_A=a0, a0_exp_A=reference.FE_LATTICE_CONSTANT_EXP_A, kpts=[16, 16, 16],
                   energy_per_atom_eV=float(res.get_potential_energy()) / len(res),
                   magnetism=qe.magnetic_summary(res), qe=_qe_version(w), seconds=qe.timer() - t0)
        qe.save(REF / "a0.json", rec, res)
    else:
        L = 12.0
        at = Atoms("H2", positions=[(L / 2, L / 2, L / 2 - 0.37), (L / 2, L / 2, L / 2 + 0.37)], cell=[L, L, L])
        w = qe.scratch("h2")
        res = qe.run_pw(at, w, "relax", None, (1, 1, 1), ncpu())
        vib = qe.h_vibrations(res, w, None, (1, 1, 1), ncpu(), [0, 1])
        vib["zpe_eV"] = zpe(vib["frequencies_cm1"])
        rec = dict(energy_eV=float(res.get_potential_energy()), bond_A=float(res.get_distance(0, 1)), box_A=L,
                   vib=vib, qe=_qe_version(w), seconds=qe.timer() - t0)
        qe.save(REF / "h2.json", rec, res)
    print(json.dumps({k: v for k, v in rec.items() if k != "structure"}, indent=1))


def job_seconds() -> float:
    """Wall time this job may use: MaxRuntime from the HTCondor job ad (set by the cluster's job flavours),
    or $JOB_MAX_SECONDS, else 3 days (testmatch)."""
    t = os.environ.get("JOB_MAX_SECONDS")
    ad = os.environ.get("_CONDOR_JOB_AD")
    if not t and ad and Path(ad).exists():
        m = re.search(r"^MaxRuntime\s*=\s*(\d+)", Path(ad).read_text(errors="replace"), re.M)
        t = m.group(1) if m else None
    return float(t) if t else 72 * 3600.0


def seconds_left() -> float:
    """Wall time left before this job must have saved its checkpoint (1 h margin for the kill)."""
    return job_seconds() - 3600.0 - (time.time() - T_START)


def _ckpt(name: str) -> Path:
    return CKPT / f"{name}.json"


def _structure(rec: dict, like: Atoms) -> Atoms:
    at = like.copy()
    at.set_constraint(like.constraints)
    at.positions = np.array(rec["structure"]["positions"])
    return at


def cmd_run(a) -> None:
    """Relax, then H vibrations, resumable across HTCondor jobs (a job that runs out of wall time
    saves a checkpoint and exits 0; resubmitting the campaign continues it):
      stage 1  relaxation: pw.x stops at max_seconds; the last geometry with a completed SCF is
               saved in checkpoints/<name>.json and the next job continues the BFGS from it.
      stage 2  the relaxed record is written to relaxed/<name>.json (usable before the ZPE is
               done), then each finite-difference displacement is checkpointed as it completes.
    The task's output configs/<name>.json appears only when both stages are complete."""
    a0 = lattice_constant()
    cfg = all_configs(a0)[a.config]
    sssp.verify(elements=sorted(set(cfg.atoms.get_chemical_symbols()) | {"Fe", "H"}))
    t0 = qe.timer()
    kpts = qe.kmesh(cfg.atoms)
    w = qe.scratch(cfg.name)
    ck = json.loads(_ckpt(cfg.name).read_text()) if _ckpt(cfg.name).exists() else {}
    relaxed = RELAXED / f"{cfg.name}.json"
    if relaxed.exists():
        rec = json.loads(relaxed.read_text())
        res = _structure(rec, cfg.atoms)
        print(f"{cfg.name}: relaxation already done (E = {rec['energy_eV']:.6f} eV); continuing with vibrations")
    else:
        start = _structure(ck, cfg.atoms) if ck.get("stage") == "relax" else cfg.atoms
        if ck.get("stage") == "relax":
            print(f"{cfg.name}: continuing the relaxation from checkpoint {ck['jobs']} "
                  f"(last E = {ck['energy_eV']:.6f} eV)")
        try:
            res = qe.run_pw(start, w, "relax", cfg.start_mag, kpts, ncpu(), max_seconds=seconds_left())
        except qe.Interrupted as e:
            if e.atoms is None:
                print(f"{cfg.name}: {e}; no SCF completed in this job, checkpoint unchanged")
                return
            qe.save(_ckpt(cfg.name), dict(stage="relax", jobs=ck.get("jobs", 0) + 1,
                                          energy_eV=float(e.atoms.get_potential_energy()),
                                          seconds=ck.get("seconds", 0.0) + qe.timer() - t0), e.atoms)
            print(f"{cfg.name}: {e}; relaxation checkpoint saved, resubmit the campaign to continue")
            return
        rec = dict(name=cfg.name, note=cfg.note, a0_A=a0, n_atoms=len(res), kpts=list(kpts),
                   energy_eV=float(res.get_potential_energy()), magnetism=qe.magnetic_summary(res),
                   fixed_h=bool(cfg.atoms.constraints), qe=_qe_version(w),
                   relax_seconds=ck.get("seconds", 0.0) + qe.timer() - t0, relax_jobs=ck.get("jobs", 0) + 1)
        qe.save(relaxed, rec, res)
        ck = dict(stage="vib", jobs=0, seconds=0.0, done={})
        qe.save(_ckpt(cfg.name), ck)
    if cfg.h_indices:
        t1 = qe.timer()

        def keep(done):
            qe.save(_ckpt(cfg.name), dict(stage="vib", jobs=ck.get("jobs", 0), done=done,
                                          seconds=ck.get("seconds", 0.0) + qe.timer() - t1))
        try:
            vib = qe.h_vibrations(res, w, cfg.start_mag, kpts, ncpu(), cfg.h_indices,
                                  done=ck.get("done", {}), checkpoint=keep, seconds_left=seconds_left)
        except qe.Interrupted as e:
            c = json.loads(_ckpt(cfg.name).read_text())
            c["jobs"] = c.get("jobs", 0) + 1
            qe.save(_ckpt(cfg.name), c)
            print(f"{cfg.name}: {e}; {len(c.get('done', {}))}/{6 * len(cfg.h_indices)} displacements "
                  f"saved, resubmit the campaign to continue")
            return
        vib["zpe_eV"] = zpe(vib["frequencies_cm1"])
        vib["seconds"] = ck.get("seconds", 0.0) + qe.timer() - t1
        rec["vib"] = vib
        p = res.positions[cfg.h_indices[0]]
        d = res.get_distances(cfg.h_indices[0], [i for i in range(len(res)) if i not in cfg.h_indices], mic=True)
        rec["h_position_A"] = p.tolist()
        rec["h_nearest_A"] = sorted(float(x) for x in d)[:6]
    rec["seconds"] = rec.get("relax_seconds", 0.0) + rec.get("vib", {}).get("seconds", 0.0)
    qe.save(PTS / f"{cfg.name}.json", rec, res)
    print(json.dumps({k: v for k, v in rec.items() if k != "structure"}, indent=1))


def cmd_finalise(a) -> None:
    """Write configs/<name>.json from relaxed/<name>.json and a vibration checkpoint that already
    holds every displacement (a job that ran out of wall time after its last SCF). No pw.x run:
    qe.h_vibrations only assembles the Hessian from the checkpointed forces. Refuses otherwise."""
    a0 = lattice_constant()
    cfg = all_configs(a0)[a.config]
    relaxed, ckf = RELAXED / f"{cfg.name}.json", _ckpt(cfg.name)
    if not relaxed.exists() or not ckf.exists():
        raise SystemExit(f"{cfg.name}: needs relaxed/{cfg.name}.json and checkpoints/{cfg.name}.json")
    rec, ck = json.loads(relaxed.read_text()), json.loads(ckf.read_text())
    done = ck.get("done", {})
    need = {f"{i}:{x}:{s:+d}" for i in cfg.h_indices for x in range(3) for s in (+1, -1)}
    if ck.get("stage") != "vib" or not need <= set(done):
        raise SystemExit(f"{cfg.name}: {len(need & set(done))}/{len(need)} displacements checkpointed; run it on the cluster")
    res = _structure(rec, cfg.atoms)
    vib = qe.h_vibrations(res, None, None, None, 1, cfg.h_indices, done=done)
    vib["zpe_eV"] = zpe(vib["frequencies_cm1"])
    vib["seconds"] = ck.get("seconds", 0.0)
    rec["vib"] = vib
    p = res.positions[cfg.h_indices[0]]
    d = res.get_distances(cfg.h_indices[0], [i for i in range(len(res)) if i not in cfg.h_indices], mic=True)
    rec["h_position_A"] = p.tolist()
    rec["h_nearest_A"] = sorted(float(x) for x in d)[:6]
    rec["seconds"] = rec.get("relax_seconds", 0.0) + vib["seconds"]
    qe.save(PTS / f"{cfg.name}.json", rec, res)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("structure", "magnetism")}, indent=1))


def task_names(n: int | None = None) -> list[str]:
    """Configuration names in campaign priority order; n = 3 or 4 selects one cell size."""
    return [k for k in all_configs(A_PLACEHOLDER) if n is None or re.search(rf"_n{n}(_|$)", k)]


# ------------------------------------------------------------------ analysis
TRAP_ELEMENTS = ("Mn", "Nb", "V", "Ti", "Mo", "Cr", "Ni", "Si", "Cu", "C")


def _load() -> tuple[dict, dict]:
    """References and configurations. A configuration whose ZPE is still running is taken from
    relaxed/ (no 'vib'): its energies are reported, its ZPE-corrected values are None."""
    ref = {f.stem: json.loads(f.read_text()) for f in REF.glob("*.json")}
    pts = {f.stem: dict(json.loads(f.read_text()), zpe_done=True) for f in PTS.glob("*.json")}
    for f in RELAXED.glob("*.json"):
        if f.stem not in pts:
            pts[f.stem] = dict(json.loads(f.read_text()), zpe_done=False)
    # magnetic alternatives (_par/_anti): keep the lower-energy one under the bare name
    for name in sorted(pts):
        m = re.match(r"(.*)_(par|anti)$", name)
        if m:
            base = m.group(1)
            if base not in pts or pts[name]["energy_eV"] < pts[base]["energy_eV"]:
                pts[base] = dict(pts[name], magnetic_start=m.group(2))
    return ref, pts


def _zpe(p: dict) -> float | None:
    """ZPE of the configuration's H; 0 when it has no H; None while the vibrations are running."""
    if "vib" in p:
        return p["vib"]["zpe_eV"]
    return None if _has_h(p) else 0.0


def _has_h(p: dict) -> bool:
    return "H" in p.get("structure", {}).get("symbols", [])


def _sum(*terms):
    return None if any(t is None for t in terms) else float(sum(terms))


def summarise() -> dict:
    ref, pts = _load()
    out = dict(reference={k: {kk: vv for kk, vv in v.items() if kk != "structure"} for k, v in ref.items()},
               solution={}, saddles={}, traps={}, convergence={}, experiment={}, status={})
    h2 = ref.get("h2")
    for n in (3, 4):
        bulk_, ht = pts.get(f"bulk_n{n}"), pts.get(f"H_T_n{n}")
        if not (bulk_ and ht):
            continue
        tag = f"n{n}"
        if h2:
            for site in ("T", "O", "TT"):
                p = pts.get(f"H_{site}_n{n}")
                if p:
                    e = p["energy_eV"] - bulk_["energy_eV"] - 0.5 * h2["energy_eV"]
                    out["solution"][f"{site}_{tag}"] = dict(
                        E_sol_eV=e, E_sol_zpe_eV=_sum(e, _zpe(p), -0.5 * h2["vib"]["zpe_eV"]))
        for site in ("O", "TT"):
            p = pts.get(f"H_{site}_n{n}")
            if p:
                out["saddles"][f"{site}-T_{tag}"] = dict(
                    dE_eV=p["energy_eV"] - ht["energy_eV"],
                    dE_zpe_eV=_sum(p["energy_eV"], _zpe(p), -ht["energy_eV"], None if _zpe(ht) is None else -_zpe(ht)),
                    n_imaginary=p.get("vib", {}).get("n_imaginary"))
        traps = [("vacancy", f"vac_n{n}", f"vac_H_n{n}")]
        traps += [(m, f"{m}_n{n}", f"{m}_H{k}_n{n}") for m in TRAP_ELEMENTS for k in (1, 2, 3)]
        for label, t, th in traps:
            if t in pts and th in pts:
                key = f"{label}_{th.split('_')[1] if label != 'vacancy' else 'H'}_{tag}"
                e = pts[t]["energy_eV"] + ht["energy_eV"] - pts[th]["energy_eV"] - bulk_["energy_eV"]
                zt, zth = _zpe(ht), _zpe(pts[th])
                out["traps"][key] = dict(
                    E_b_eV=e, E_b_zpe_eV=_sum(e, zt, None if zth is None else -zth),
                    note=pts[th].get("note", ""), magnetic_start=pts[th].get("magnetic_start"))
    for k in list(out["solution"]) + list(out["saddles"]) + list(out["traps"]):
        if k.endswith("_n3"):
            sec = next(s for s in ("solution", "saddles", "traps") if k in out[s])
            k4 = k[:-3] + "_n4"
            if k4 in out[sec]:
                v3, v4 = out[sec][k], out[sec][k4]
                key = next(x for x in v3 if x.endswith("_eV") and "zpe" not in x)
                out["convergence"][k[:-3]] = dict(n3=v3[key], n4=v4[key], diff=v4[key] - v3[key])

    # experiment: the largest cell for which the quantity exists (128 atoms once done, else 54)
    def best(sec, base, field):
        for tag in ("n4", "n3"):
            v = out[sec].get(f"{base}_{tag}")
            if v and v.get(field) is not None:
                return dict(value=v[field], cell=tag)
        return None
    out["experiment"] = dict(
        solution=dict(dft_zpe=best("solution", "T", "E_sol_zpe_eV"), exp=reference.H_SOLUTION_EXP_EV),
        diffusion_barrier=dict(dft_zpe=best("saddles", "TT-T", "dE_zpe_eV"), exp=reference.H_DIFFUSION_BARRIER_EXP_EV),
        vacancy_binding=dict(dft_zpe=best("traps", "vacancy_H", "E_b_zpe_eV"), exp=reference.H_VACANCY_BINDING_EXP_EV),
        lattice_constant=dict(dft=ref.get("a0", {}).get("a0_A"), exp=reference.FE_LATTICE_CONSTANT_EXP_A))
    out["status"] = dict(
        complete=sorted(k for k, v in pts.items() if v.get("zpe_done") and "name" in v and k == v["name"]),
        zpe_pending=sorted(k for k, v in pts.items() if not v.get("zpe_done") and "name" in v and k == v["name"]),
        checkpointed=sorted(f.stem for f in CKPT.glob("*.json") if f.stem not in pts))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("reference")
    p.add_argument("--what", choices=["a0", "h2"], required=True)
    p = sub.add_parser("run")
    p.add_argument("--config", required=True, choices=task_names())
    p = sub.add_parser("finalise", help="write a config whose vibrations are fully checkpointed (no pw.x)")
    p.add_argument("--config", required=True, choices=task_names())
    sub.add_parser("list")
    sub.add_parser("summarise")
    a = ap.parse_args()
    if a.cmd == "reference":
        cmd_reference(a)
    elif a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "finalise":
        cmd_finalise(a)
    elif a.cmd == "list":
        for c in all_configs(A_PLACEHOLDER).values():
            print(f"{c.name:22s} {len(c.atoms):4d} atoms  {c.note}")
    else:
        print(json.dumps(summarise(), indent=1))


if __name__ == "__main__":
    main()
