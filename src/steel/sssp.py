"""SSSP 1.3.0 PBE efficiency pseudopotentials (Prandini et al., npj Comput. Mater. 4, 72 (2018)).

Pinned from the official SSSP download (sssp.materialscloud.org/download, "1.3.0 (stable)",
PBE efficiency, cutoffs file SSSP_1.3.0_PBE_efficiency.json): file name, md5 and the
recommended cutoffs (Ry) for every element this project uses. `verify` checks a pseudo
directory against these md5 sums, so a run can never silently use a different potential.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

VERSION = "SSSP_1.3.0_PBE_efficiency"
BASE_URL = "https://raw.githubusercontent.com/materialscloud-org/discover-sssp-react/refs/heads/main/data/v1.3.0/"
TARBALL_URL = BASE_URL + VERSION + ".tar.gz"
CUTOFFS_URL = BASE_URL + VERSION + ".json"

# element: (filename, md5, ecutwfc Ry, ecutrho Ry, library)
TABLE = {
    "Fe": ("Fe.pbe-spn-kjpaw_psl.0.2.1.UPF", "e86618425769142926afa95317d90200", 90, 1080, "031PAW"),
    "H": ("H.pbe-rrkjus_psl.1.0.0.UPF", "f52b6d4d1c606e5624b1dc7b2218f220", 60, 480, "100US"),
    "C": ("C.pbe-n-kjpaw_psl.1.0.0.UPF", "5d2aebdfa2cae82b50a7e79e9516da0f", 45, 360, "100PAW"),
    "N": ("N.pbe-n-radius_5.UPF", "16739722b17309cd8fe442a2ace49922", 60, 480, "THEOS"),
    "Mn": ("mn_pbe_v1.5.uspp.F.UPF", "82ef2b46521d7a7d9e736dc3972e4928", 65, 780, "GBRV-1.5"),
    "Cr": ("cr_pbe_v1.5.uspp.F.UPF", "0d52af634a40206e4dee301ad30da4bf", 40, 320, "GBRV-1.5"),
    "Ni": ("ni_pbe_v1.4.uspp.F.UPF", "1ee80287db30b12d2bc1f57a5b5d6409", 45, 360, "GBRV-1.4"),
    "Mo": ("Mo_ONCV_PBE-1.0.oncvpsp.upf", "1b5d28e075c9ccadda658a603575cd1f", 35, 140, "SG15"),
    "Si": ("Si.pbe-n-rrkjus_psl.1.0.0.UPF", "0b0bb1205258b0d07b9f9672cf965d36", 30, 240, "100US"),
    "Cu": ("Cu.paw.z_11.ld1.psl.v1.0.0-low.upf", "619f40885d92a09a85a8b37550532d0c", 90, 720, "100PAW-low"),
    "Nb": ("Nb.pbe-spn-kjpaw_psl.0.3.0.UPF", "411d72ad547312f8017e2943ceca08cc", 40, 320, "031PAW"),
    "V": ("v_pbe_v1.4.uspp.F.UPF", "22b79981416ebb76fdaf5b1b8640f6fb", 35, 280, "GBRV-1.4"),
    "Ti": ("ti_pbe_v1.4.uspp.F.UPF", "88a00a6731bd790ddea75d31a80cb452", 35, 280, "GBRV-1.4"),
}


def pseudo_dir() -> Path:
    d = os.environ.get("SSSP_DIR")
    if not d:
        raise RuntimeError("SSSP_DIR is not set (jobs/hpc/env.sh sets it; see jobs/hpc/setup_qe.sh)")
    return Path(d)


def pseudopotentials(elements) -> dict[str, str]:
    return {e: TABLE[e][0] for e in elements}


def cutoffs(elements) -> tuple[float, float]:
    """Plane-wave cutoffs for a calculation: the largest recommended value over its elements.
    Fe sets 90 / 1080 Ry; using one cutoff for every calculation keeps energy differences consistent."""
    return max(TABLE[e][2] for e in elements), max(TABLE[e][3] for e in elements)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def verify(directory: Path | None = None, elements=None) -> dict[str, str]:
    d = directory or pseudo_dir()
    bad = {}
    for e in elements or TABLE:
        f = d / TABLE[e][0]
        if not f.exists():
            bad[e] = "missing"
        elif md5(f) != TABLE[e][1]:
            bad[e] = f"md5 {md5(f)} != {TABLE[e][1]}"
    if bad:
        raise RuntimeError(f"pseudopotentials in {d} do not match {VERSION}: {bad}")
    return {e: TABLE[e][0] for e in elements or TABLE}


if __name__ == "__main__":
    import sys

    print("\n".join(f"{e:3s} {f}" for e, f in verify(Path(sys.argv[1]) if len(sys.argv) > 1 else None).items()))
    print(f"all {len(TABLE)} pseudopotentials match {VERSION}")
