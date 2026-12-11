"""Line-pipe steel classes by grade and vintage, and the hydrogen traps each class contains.

Source for the classification (statements, not invented numbers): Battelle for INGAA, "Integrity
Characteristics of Vintage Pipelines" (hosted by PHMSA; data/raw/references/), with report page
(and PDF page) references:
  C-4 (pdf 53)  "Historically, most Grade B through Grade X56 pipe was manufactured from semi-killed
                steels that typically contained limited amounts of deoxidizers and other alloying
                elements with resultant higher levels of free solutes. Grade X60 and higher strength
                line pipe were typically manufactured from killed microalloyed steels" (V, Nb, Ti).
  D-2 (pdf 64)  before 1960: higher strength by more carbon and manganese, higher residual impurity
                levels; 1960s-1970s: microalloyed steels (Nb, V, ...) with controlled rolling and
                improved impurity control.
  G-2 (pdf 95)  pre-1960s welds were often on high carbon-equivalent material (IIW CE > ~0.45).
  pdf 28        hard spots above Rc 35 (~325 BHN) are prone to hydrogen stress cracking.
  H-3 (pdf 101) "1960s: Use of microalloyed pipeline steels began."

The report gives no tabulated wt% compositions; numeric composition enters M4 as ranges, never as
point values presented as measured.

Each class lists the hydrogen trap types its microstructure contains; the trap energies come from
M2 (src/steel: lattice, vacancy, Mn/Nb/V/Ti/... solutes, C), the populations from M4.
"""
from __future__ import annotations

from dataclasses import dataclass

SOURCE = "Battelle/INGAA, Integrity Characteristics of Vintage Pipelines (PHMSA), pp. C-4, D-2, G-2, H-3"


@dataclass(frozen=True)
class SteelClass:
    name: str
    description: str
    grades: tuple[str, ...]
    deoxidation: str
    microalloyed: bool
    high_carbon_equivalent: bool        # IIW CE > ~0.45 (pre-1960s, report p. G-2)
    traps: tuple[str, ...]              # M2 trap labels present in this microstructure
    source_pages: str


CLASSES = {
    "vintage_semikilled_CMn": SteelClass(
        "vintage_semikilled_CMn", "pre-1960 semi-killed C-Mn steel, strength from C and Mn",
        ("A25", "A", "B", "X42", "X46", "X52", "X56"), "semi-killed", False, True,
        ("lattice", "vacancy", "Mn", "Si", "C", "dislocation", "cementite_interface", "inclusion"),
        "C-4, D-2, G-2"),
    "transition_semikilled_CMn": SteelClass(
        "transition_semikilled_CMn", "1960-1979 Grade B-X56: mostly semi-killed C-Mn (microalloying begins)",
        ("A", "B", "X42", "X46", "X52", "X56"), "semi-killed", False, False,
        ("lattice", "vacancy", "Mn", "Si", "C", "dislocation", "cementite_interface"),
        "C-4, D-2, H-3"),
    "microalloyed_HSLA": SteelClass(
        "microalloyed_HSLA", "killed microalloyed (Nb, V, Ti) controlled-rolled steel: X60+, or any grade from 1980",
        ("X60", "X65", "X70", "X80"), "killed (Si/Al)", True, False,
        ("lattice", "vacancy", "Mn", "Nb", "V", "Ti", "Mo", "C", "dislocation", "carbide_interface"),
        "C-4, D-2, H-3"),
}


def classify(grade: str | None, install_year: float | None) -> str | None:
    """Steel class from grade and installation year (report pp. C-4, D-2, H-3)."""
    hi = grade in ("X60", "X65", "X70", "X80")
    if install_year is None or install_year != install_year:      # NaN
        return "microalloyed_HSLA" if hi else None
    if hi or install_year >= 1980:
        return "microalloyed_HSLA"
    return "vintage_semikilled_CMn" if install_year < 1960 else "transition_semikilled_CMn"


def class_shares_from_decades(decade_share: dict) -> dict:
    """Operator mileage by decade (PHMSA Part J) -> share of each steel class, for grade-unknown
    segments: < 1960 vintage, 1960-1979 transition, >= 1980 microalloyed (unknown decade excluded)."""
    v = sum(decade_share.get(k, 0.0) for k in ("PRE1940", "194049", "195059"))
    t = sum(decade_share.get(k, 0.0) for k in ("196069", "197079"))
    m = sum(decade_share.get(k, 0.0) for k in ("198089", "199099", "200009", "201019", "202029"))
    tot = v + t + m or 1.0
    return {"vintage_semikilled_CMn": v / tot, "transition_semikilled_CMn": t / tot, "microalloyed_HSLA": m / tot}
