"""Quantum ESPRESSO (pw.x) driver: relaxation, H vibrational frequencies, results as JSON.

Settings (identical for every calculation, so energy differences are consistent):
  PBE, SSSP 1.3.0 efficiency, ecutwfc/ecutrho = 90/1080 Ry (Fe sets the cutoffs),
  spin-polarised, Methfessel-Paxton smearing 0.02 Ry, k-mesh density ~34 A (n = round(34 / L)),
  fixed cell at the PBE lattice constant, forces < 1e-3 Ry/bohr.
pw.x runs under MPI from the conda environment ($QE_ENV, see jobs/hpc/setup_qe.sh); one
MPI rank per allocated core, OpenMP off. Wavefunctions stay on the node's scratch disk.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read
from ase.io.espresso import write_espresso_in

from . import sssp

RY_TO_EV = 13.605693122994
K_DENSITY_ANG = 34.0
SMEARING_RY = 0.02


def kmesh(atoms: Atoms, density: float = K_DENSITY_ANG) -> tuple[int, int, int]:
    return tuple(max(1, int(round(density / L))) for L in atoms.cell.lengths())


def species_labels(atoms: Atoms) -> list[str]:
    return sorted(set(atoms.get_chemical_symbols()))


def input_data(atoms: Atoms, calculation: str, start_mag: dict | None, prefix: str, outdir: str,
               extra: dict | None = None) -> dict:
    ecutwfc, ecutrho = sssp.cutoffs(["Fe", "H"] + species_labels(atoms))
    spin = start_mag is not None
    d = {
        "control": dict(calculation=calculation, prefix=prefix, outdir=outdir, pseudo_dir=str(sssp.pseudo_dir()),
                        tprnfor=True, tstress=False, forc_conv_thr=1e-3, etot_conv_thr=1e-5,
                        disk_io="low", verbosity="low"),
        "system": dict(ecutwfc=ecutwfc, ecutrho=ecutrho, occupations="smearing", smearing="mv",
                       degauss=SMEARING_RY, nspin=2 if spin else 1),
        "electrons": dict(conv_thr=1e-9, mixing_beta=0.2, mixing_mode="local-TF", electron_maxstep=300),
    }
    # pw.x reads &IONS only for relaxations and &CELL only for vc-relax
    if calculation in ("relax", "vc-relax"):
        d["ions"] = dict(ion_dynamics="bfgs")
    if calculation == "vc-relax":
        d["cell"] = dict(cell_dynamics="bfgs", press_conv_thr=0.1)
    # starting_magnetization(i) is written by ASE from the atoms' initial moments (set in
    # run_pw), with its own species numbering; QE >= 7.3 takes the values unscaled.
    for sec, kv in (extra or {}).items():
        d[sec].update(kv)
    return d


def write_input(path: Path, atoms: Atoms, data: dict, pseudos: dict, kpts) -> None:
    """pw.x input via ASE, without the empty namelists ASE always emits (&IONS, &CELL, &FCP,
    &RISM): pw.x reads those only when the calculation needs them and rejects them otherwise."""
    import io

    buf = io.StringIO()
    write_espresso_in(buf, atoms, input_data=data, pseudopotentials=pseudos, kpts=kpts)
    lines, out, i = buf.getvalue().splitlines(), [], 0
    while i < len(lines):
        if lines[i].startswith("&") and i + 1 < len(lines) and lines[i + 1].strip() == "/":
            i += 2
            continue
        out.append(lines[i])
        i += 1
    Path(path).write_text("\n".join(out) + "\n")


def pw_env() -> dict:
    """Environment for pw.x: only the conda environment's libraries. A software stack's
    LD_LIBRARY_PATH (its own MPI, BLAS, FFTW) would otherwise override the libraries pw.x
    was built against. MPI ranks = cores, OpenMP off; a relocated OpenMPI needs OPAL_PREFIX.
    Oversubscription is allowed because HTCondor's cpuset may expose hardware threads."""
    qe_env = os.environ.get("QE_ENV", "")
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
    env.update(PATH=f"{qe_env}/bin:/usr/bin:/bin", LD_LIBRARY_PATH=f"{qe_env}/lib", OPAL_PREFIX=qe_env,
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               OMPI_MCA_rmaps_base_oversubscribe="1", PRTE_MCA_rmaps_default_mapping_policy=":oversubscribe")
    return env


def _mpirun(ncpu: int) -> list[str]:
    env = os.environ.get("QE_ENV")
    if not env:
        raise RuntimeError("QE_ENV is not set (jobs/hpc/env.sh sets it; see jobs/hpc/setup_qe.sh)")
    return [f"{env}/bin/mpirun", "--bind-to", "none", "-np", str(ncpu), f"{env}/bin/pw.x"]


class Interrupted(Exception):
    """pw.x stopped at its max_seconds limit (before the HTCondor wall-time kill). `atoms` is the
    last structure with a completed SCF (relaxations), or None."""

    def __init__(self, msg: str, atoms: Atoms | None = None):
        super().__init__(msg)
        self.atoms = atoms


TIME_LIMIT_MARK = "Maximum CPU time exceeded"      # printed by pw.x (check_stop) at max_seconds


def run_pw(atoms: Atoms, workdir: Path, calculation: str, start_mag: dict | None, kpts, ncpu: int,
           extra: dict | None = None, restart: bool = False, max_seconds: float | None = None) -> Atoms:
    """Run pw.x once; returns the final structure with energy (eV) and forces attached.
    With max_seconds, pw.x stops cleanly at that wall time and Interrupted is raised."""
    workdir.mkdir(parents=True, exist_ok=True)
    data = input_data(atoms, calculation, start_mag, "pw", str(workdir / "out"), extra)
    if max_seconds is not None:
        data["control"]["max_seconds"] = max(60, int(max_seconds))
    if restart and (workdir / "out" / "pw.save").exists():
        data["electrons"].update(startingpot="file", startingwfc="file")
    pseudos = sssp.pseudopotentials(species_labels(atoms))
    inp, out = workdir / f"{calculation}.in", workdir / f"{calculation}.out"
    at = atoms.copy()
    at.set_constraint(atoms.constraints)
    at.set_initial_magnetic_moments([float((start_mag or {}).get(s, 0.0)) for s in at.get_chemical_symbols()])
    write_input(inp, at, data, pseudos, kpts)
    env = pw_env()
    with open(inp) as fi, open(out, "w") as fo:
        r = subprocess.run(_mpirun(ncpu) + ["-nk", str(_pools(ncpu, len(atoms), kpts))], stdin=fi, stdout=fo,
                           stderr=subprocess.STDOUT, cwd=workdir, env=env)
    txt = out.read_text(errors="replace")
    if TIME_LIMIT_MARK in txt:
        last = None
        if calculation in ("relax", "vc-relax"):
            try:                                   # last geometry whose SCF completed
                last = read(out, format="espresso-out", index=-1)
                last.set_constraint(atoms.constraints)
            except Exception:
                last = None
        raise Interrupted(f"pw.x reached max_seconds={data['control']['max_seconds']} ({calculation})", last)
    if r.returncode != 0 or "JOB DONE" not in txt:
        raise RuntimeError(f"pw.x failed ({r.returncode}); see {out}\n" + txt[-3000:])
    if "convergence NOT achieved" in txt:
        raise RuntimeError(f"pw.x SCF did not converge; see {out}")
    if calculation in ("relax", "vc-relax") and "bfgs converged" not in txt and "End of BFGS" not in txt:
        raise RuntimeError(f"pw.x relaxation did not converge; see {out}")
    final = read(out, format="espresso-out", index=-1)
    final.set_constraint(atoms.constraints)
    final.info["magnetization"] = parse_magnetization(txt, final.get_chemical_symbols())
    return final


_SITE = re.compile(r"atom[:\s]+(\d+)\s*(?:\(R=[^)]*\))?\s*charge[:=]\s*(-?[\d.]+)\s+magn[:=]\s*(-?[\d.]+)")


def parse_magnetization(txt: str, symbols: list[str]) -> dict:
    """Total, absolute and per-site moments (mu_B) of the last SCF in a pw.x output. Read from the
    text because ASE's espresso-out reader does not return moments for every QE version (7.6:
    PropertyNotImplementedError 'magmom'). Both site formats are accepted:
      QE >= 7.x  'atom    1 (R=0.165)  charge= 13.3486  magn=  2.3146'
      QE 6.x     'atom:    1    charge:   13.3486    magn:    2.3146    constr:    0.0000'"""
    out: dict = {}
    for key, pat in (("total_magnetization", r"total magnetization\s*=\s*(-?[\d.]+)"),
                     ("absolute_magnetization", r"absolute magnetization\s*=\s*(-?[\d.]+)")):
        v = re.findall(pat, txt)
        if v:
            out[key] = float(v[-1])
    blocks = txt.split("Magnetic moment per site")
    if len(blocks) > 1:
        sites = {}
        for line in blocks[-1].splitlines()[1:]:
            m = _SITE.search(line)
            if m:
                sites[int(m.group(1))] = float(m.group(3))
            elif sites:
                break                                       # end of the block
        if len(sites) == len(symbols):
            out["site_moments"] = [sites[i + 1] for i in range(len(symbols))]
    return out


def _pools(ncpu: int, n_atoms: int = 0, kpts=(1, 1, 1)) -> int:
    """k-point pools (near-ideal scaling, more memory per rank). The meshes used here have at least
    4 irreducible k-points (x2 spins) except the Gamma-only H2 box. 4 pools for cells up to 64 atoms;
    2 for the 128-atom cells, whose memory at 16 ranks / 64 GB was measured with 2 pools."""
    if ncpu < 8 or int(np.prod(kpts)) == 1:
        return 1
    p = 4 if n_atoms <= 64 else 2
    return p if ncpu % p == 0 else 1


def magnetic_summary(atoms: Atoms) -> dict:
    """Moments parsed by run_pw from the pw.x output, condensed per element."""
    mag = atoms.info.get("magnetization", {})
    out = {k: v for k, v in mag.items() if k != "site_moments"}
    if "site_moments" in mag:
        m, syms = mag["site_moments"], atoms.get_chemical_symbols()
        for s in sorted(set(syms)):
            v = [m[i] for i in range(len(syms)) if syms[i] == s]
            out[f"moment_{s}"] = v if len(v) <= 2 else dict(mean=float(np.mean(v)), min=float(min(v)), max=float(max(v)))
    if not out:
        out["error"] = "no magnetization in pw.x output"
    return out


def h_vibrations(atoms: Atoms, workdir: Path, start_mag, kpts, ncpu: int, h_idx: list[int],
                 delta: float = 0.01, done: dict | None = None, checkpoint=None, seconds_left=None) -> dict:
    """Harmonic frequencies of the H atoms (Fe held at the relaxed positions): central finite
    differences of the forces, +-delta (A) on each Cartesian coordinate of each H atom.
    Each displacement restarts from the previous charge density when one is on disk.
    Resumable: `done` maps 'i:x:+1' to the H forces already computed; `checkpoint(done)` is called
    after every displacement; when `seconds_left()` cannot fit another SCF (1.3 x the slowest so
    far + 10 min), or pw.x hits max_seconds, Interrupted is raised with the work kept in `done`."""

    done = dict(done or {})
    slowest = 0.0
    for i in h_idx:
        for x in range(3):
            for sgn in (+1, -1):
                key = f"{i}:{x}:{sgn:+d}"
                if key in done:
                    continue
                left = seconds_left() if seconds_left else None
                if left is not None and left < 1.3 * slowest + 600:
                    raise Interrupted(f"not enough wall time for displacement {key} ({left:.0f} s left)")
                at = atoms.copy()
                at.set_constraint()
                at.positions[i, x] += sgn * delta
                t0 = time.time()
                res = run_pw(at, workdir, "scf", start_mag, kpts, ncpu, restart=True,
                             max_seconds=None if left is None else left - 300)
                slowest = max(slowest, time.time() - t0)
                done[key] = res.get_forces()[h_idx].reshape(-1).tolist()
                if checkpoint:
                    checkpoint(done)
    n = 3 * len(h_idx)
    H = np.zeros((n, n))
    for a, i in enumerate(h_idx):
        for x in range(3):
            fp, fm = np.array(done[f"{i}:{x}:+1"]), np.array(done[f"{i}:{x}:-1"])
            H[3 * a + x] = -(fp - fm) / (2 * delta)       # eV / A^2
    H = 0.5 * (H + H.T)
    m = 1.00782503207  # amu, 1H
    # omega^2 = k/m ; convert eV/A^2/amu -> (rad/s)^2 -> cm^-1
    ev, amu, ang, c = 1.602176634e-19, 1.66053906660e-27, 1e-10, 2.99792458e10
    w2 = np.linalg.eigvalsh(H) * ev / ang**2 / (m * amu)
    cm1 = np.sign(w2) * np.sqrt(np.abs(w2)) / (2 * np.pi * c)     # imaginary modes as negative
    return dict(frequencies_cm1=[float(w) for w in cm1], delta_A=delta,
                n_imaginary=int(sum(w < -50.0 for w in cm1)))       # |w| < 50 cm-1: numerical noise


def save(path: Path, record: dict, atoms: Atoms | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if atoms is not None:
        record["structure"] = dict(symbols=atoms.get_chemical_symbols(), positions=atoms.positions.tolist(),
                                   cell=atoms.cell.tolist())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(path)                    # the output appears only when complete


def scratch(name: str) -> Path:
    base = Path(os.environ.get("_CONDOR_SCRATCH_DIR") or os.environ.get("TMPDIR") or "/tmp")
    d = base / f"qe_{name}_{os.getpid()}"
    if d.exists():
        shutil.rmtree(d)
    return d


def timer() -> float:
    return time.time()
