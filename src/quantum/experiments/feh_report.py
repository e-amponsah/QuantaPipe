"""Aggregate FeH validation points into tables and slide-ready figures.

Usage:
  python -m src.quantum.experiments.feh_report --run results/feh/feh_local
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..analysis import analyse_curve
from ..constants import FEH_D0_EXP_EV, FEH_D0_EXP_UNC_EV, HARTREE_TO_KCAL, fe_atom_spin_orbit_lowering_ev


def load_points(run: Path) -> dict:
    pts = {p.stem: json.loads(p.read_text()) for p in sorted((run / "points").glob("*.json"))}
    # H is a one-electron system: every correlated method, and every composite, equals ROHF
    # (exact within the basis). Fill the composite keys so the composite rows are reported.
    if "H" in pts:
        comp = {k for v in pts.values() for k in v
                if k.startswith(("composite[", "NEVPT2[")) or k in ("CASSCF", "CASSCF-NEVPT2")}
        for k in comp:
            pts["H"].setdefault(k, pts["H"]["CCSD(T)"])
    return pts


def method_names(points: dict) -> list[str]:
    feh = [v for v in points.values() if v["species"] == "FeH"]
    names = [k for k in feh[0] if not k.startswith("_") and isinstance(feh[0][k], (float, int, type(None)))
             and k not in ("r", "spin", "nao", "seconds")]
    return names


def spectroscopy_table(points: dict, eq_window=(1.3, 2.0)) -> pd.DataFrame:
    so = fe_atom_spin_orbit_lowering_ev()
    feh = sorted([v for v in points.values() if v["species"] == "FeH"], key=lambda v: v["r"])
    h, fe = points["H"], points["Fe"]
    rows = []
    for m in method_names(points):
        if any(v.get(m) is None for v in feh) or h.get(m) is None or fe.get(m) is None:
            continue
        sel = [v for v in feh if eq_window[0] <= v["r"] <= eq_window[1]]
        res = analyse_curve([v["r"] for v in sel], [v[m] for v in sel], fe[m] + h[m])
        if "De_ev" not in res:  # minimum outside the grid: nothing to report
            continue
        ok = res["ok"]
        res["D0_ev"] = res["D0_noSO_ev"] + so if ok else float("nan")
        res["D0_minus_exp_ev"] = res["D0_ev"] - FEH_D0_EXP_EV
        rows.append(dict(method=m, **res))
    return pd.DataFrame(rows).set_index("method")


def correlation_table(points: dict) -> pd.DataFrame:
    rows = []
    for v in sorted([v for v in points.values() if v["species"] == "FeH"], key=lambda v: v["r"]):
        c = v["_cas"]
        err = lambda e: 1e3 * (e - v["CASCI"]) if e is not None else float("nan")
        row = dict(r=v["r"], hf_weight=c["hf_weight"], ccsd_t_err_mEh=err(c["ccsd_t_cas"]),
                   ccsd_err_mEh=err(c["ccsd_cas"]))
        for s in ("_sqd_ucj", "_skqd"):
            if s in v:
                row[f"{s[1:]}_err_mEh"] = v[s]["err_mEh"]
                row[f"{s[1:]}_dim"] = v[s]["dim"]
                row[f"{s[1:]}_fraction"] = v[s]["dim"] / c["fci_dim"]
        row["fci_dim"] = c["fci_dim"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("r")


def figures(run: Path, spec: pd.DataFrame, corr: pd.DataFrame) -> None:
    # 1) D0 by method vs experiment
    d = spec.sort_values("D0_ev")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1.5))
    colors = ["#c0392b" if m.startswith("DFT") else ("#1f6feb" if (m.startswith(("composite[", "NEVPT2[")) and "exact" not in m) else "#555")
              for m in d.index]
    ax.barh(d.index, d.D0_ev, color=colors)
    ax.axvspan(FEH_D0_EXP_EV - FEH_D0_EXP_UNC_EV, FEH_D0_EXP_EV + FEH_D0_EXP_UNC_EV, color="green", alpha=0.2,
               label=f"experiment {FEH_D0_EXP_EV} ± {FEH_D0_EXP_UNC_EV} eV")
    ax.set_xlabel("FeH D0 (eV)")
    ax.set_title("FeH bond energy: DFT (red), classical wavefunction (grey), quantum-solver methods (blue)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(run / "feh_D0_by_method.png", dpi=170)

    # 2) where classical correlation fails
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(corr.index, corr.ccsd_t_err_mEh * HARTREE_TO_KCAL / 1e3, "o-", color="#c0392b", label="CCSD(T) error")
    for col, lab, c in (("sqd_ucj_err_mEh", "SQD (CCSD-seeded UCJ)", "#8e44ad"), ("skqd_err_mEh", "SKQD (Krylov)", "#1f6feb")):
        if col in corr:
            ax1.plot(corr.index, corr[col] * HARTREE_TO_KCAL / 1e3, "s-", color=c, label=lab)
    ax1.axhline(1.0, ls=":", color="gray", label="chemical accuracy")
    ax1.set_yscale("symlog", linthresh=0.1)
    ax1.set_ylim(bottom=0)
    ax1.set_xlabel("Fe-H distance (Å)")
    ax1.set_ylabel("error vs exact, active space (kcal/mol)")
    ax2 = ax1.twinx()
    ax2.plot(corr.index, corr.hf_weight, "--", color="black", alpha=0.5, label="HF weight")
    ax2.set_ylabel("weight of HF determinant")
    ax2.set_ylim(0, 1.05)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    ax1.set_title("Breaking the Fe-H bond: classical gold standard degrades as correlation grows")
    fig.tight_layout()
    fig.savefig(run / "feh_correlation_breakdown.png", dpi=170)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    pts = load_points(run)
    spec = spectroscopy_table(pts)
    corr = correlation_table(pts)
    spec.to_csv(run / "feh_spectroscopy.csv")
    corr.to_csv(run / "feh_correlation.csv")
    pd.set_option("display.width", 200)
    print(spec[["re_ang", "we_cm1", "zpe_ev", "zpe_harmonic_ev", "edge_probability", "De_ev", "D0_ev",
                "D0_minus_exp_ev"]].round(4).to_string())
    if not spec.ok.all():
        print("\nNOTE: D0 withheld where the vibrational grid clips the v=0 wavefunction "
              "(extend r_grid to longer bonds).")
    print()
    print(corr.round(3).to_string())
    figures(run, spec, corr)
    print(f"\nfigures in {run}")


if __name__ == "__main__":
    main()
