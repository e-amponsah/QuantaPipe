"""PHMSA gas transmission data: incident reports (2010-present) and operators' annual reports.

Sources (public, downloaded from phmsa.dot.gov, "Distribution, Transmission & Gathering, LNG, and
Liquid Accident and Incident Data" and "Gas Distribution, Gas Gathering, Gas Transmission ... Annual
Report Data"; PHMSA blocks scripted downloads, so the zips are fetched with a browser):
  data/raw/phmsa/incident_gas_transmission_gathering_jan2010_present.zip   (form PHMSA F 7100.2)
  data/raw/phmsa/annual_gas_transmission_gathering_2010_present.zip        (form PHMSA F 7100.2-1)

incidents()          one row per incident: location, pipe attributes (SMYS, grade, vintage, seam,
                     diameter, wall), operating pressure vs MOP, cause, earth-movement and
                     hydrogen-stress-cracking flags
operator_profile()   an operator's reported mileage in one state by decade of installation (Part J),
                     by hoop stress as % SMYS (Part K) and by diameter (Part H)
"""
from __future__ import annotations

import re
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "phmsa"
INCIDENT_ZIP = RAW / "incident_gas_transmission_gathering_jan2010_present.zip"
ANNUAL_ZIP = RAW / "annual_gas_transmission_gathering_2010_present.zip"
INCIDENT_TXT = "incident_gas_transmission_gathering_jan2010_present.txt"

# API 5L grade -> SMYS (psi). Grade A25/A/B and the X grades are defined by their SMYS.
GRADE_SMYS_PSI = {"A25": 25000, "A": 30000, "B": 35000, "X42": 42000, "X46": 46000, "X52": 52000,
                  "X56": 56000, "X60": 60000, "X65": 65000, "X70": 70000, "X80": 80000}
SMYS_GRADE = {v: k for k, v in GRADE_SMYS_PSI.items()}
DECADES = ["PRE1940", "194049", "195059", "196069", "197079", "198089", "199099", "200009", "201019", "202029"]
DECADE_MID = {"PRE1940": 1930, "194049": 1945, "195059": 1955, "196069": 1965, "197079": 1975,
              "198089": 1985, "199099": 1995, "200009": 2005, "201019": 2015, "202029": 2025}
SMYS_CLASSES = {"20LESS": (0, 20), "2029": (20, 30), "3040": (30, 41), "4150": (41, 51), "5160": (51, 61),
                "6172": (61, 73), "7380": (73, 81), "80MORE": (81, 100)}


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def grade_from_spec(spec: str | float, smys: float | None) -> str | None:
    """API 5L grade from the free-text specification, else from the reported SMYS."""
    if isinstance(spec, str):
        m = re.search(r"X\s*-?\s*(42|46|52|56|60|65|70|80)\b", spec.upper())
        if m:
            return f"X{m.group(1)}"
        if re.search(r"\bGR(ADE)?\.?\s*B\b", spec.upper()):
            return "B"
    if smys is not None and not np.isnan(smys):
        return SMYS_GRADE.get(int(round(smys / 1000.0)) * 1000)
    return None


@lru_cache(maxsize=1)
def incidents() -> pd.DataFrame:
    with zipfile.ZipFile(INCIDENT_ZIP) as z, z.open(INCIDENT_TXT) as f:
        raw = pd.read_csv(f, sep="\t", encoding="latin-1", low_memory=False)
    d = pd.DataFrame({
        "report_number": raw["REPORT_NUMBER"],
        "year": _num(raw["IYEAR"]).astype("Int64"),
        "operator_id": _num(raw["OPERATOR_ID"]).astype("Int64"),
        "operator": raw["NAME"].str.strip(),
        "state": raw["ONSHORE_STATE_ABBREVIATION"],
        "lat": _num(raw["LOCATION_LATITUDE"]),
        "lon": _num(raw["LOCATION_LONGITUDE"]),
        "system_part": raw["SYSTEM_PART_INVOLVED"],
        "smys_psi": _num(raw["PIPE_SMYS"]),
        "pipe_spec": raw["PIPE_SPECIFICATION"],
        "seam": raw["PIPE_SEAM_TYPE"],
        "manufacturer": raw["PIPE_MANUFACTURER"],
        "install_year": _num(raw["INSTALLATION_YEAR"]),
        "diameter_in": _num(raw["PIPE_DIAMETER"]),
        "wall_in": _num(raw["PIPE_WALL_THICKNESS"]),
        "accident_pressure_vs_maop": raw["ACCIDENT_PRESSURE"],      # categorical on form 7100.2
        "mop_psig": _num(raw["MOP_PSIG"]).where(lambda x: x > 0),
        "class_location": raw["CLASS_LOCATION_TYPE"],
        "cause": raw["CAUSE"],
        "cause_details": raw["CAUSE_DETAILS"],
        "earth_subtype": raw["EARTH_SUBTYPE"],
        "hydrogen_stress_cracking": raw["PWF_ENV_HYDROGEN_STRESS_IND"].eq("YES"),
        "fatalities": _num(raw["FATAL"]).fillna(0),
        "injuries": _num(raw["INJURE"]).fillna(0),
        "cost_usd": _num(raw["TOTAL_COST_CURRENT"]) if "TOTAL_COST_CURRENT" in raw else np.nan,
    })
    d["install_year"] = d["install_year"].where(d["install_year"].between(1880, 2030))
    d["grade"] = [grade_from_spec(s, m) for s, m in zip(d["pipe_spec"], d["smys_psi"])]
    # hoop stress at the maximum operating pressure, as % SMYS (Barlow: S = P D / 2t)
    hoop = d["mop_psig"] * d["diameter_in"] / (2 * d["wall_in"])
    d["hoop_pct_smys"] = (100 * hoop / d["smys_psi"]).where(lambda x: x.between(0, 150))
    d["onshore_line_pipe"] = d["system_part"].str.startswith("ONSHORE PIPELINE", na=False)
    d["subsidence_or_earth_movement"] = d["earth_subtype"].isin(["SUBSIDENCE", "LANDSLIDE", "EARTHQUAKE", "OTHER"]) & \
        d["cause"].eq("NATURAL FORCE DAMAGE")
    return d


ANNUAL_CACHE = ROOT / "data" / "processed" / "phmsa_annual"      # committed: the zip exceeds GitHub's file limit


@lru_cache(maxsize=32)
def _annual_part(year: int, part: str) -> pd.DataFrame:
    """One annual-report sheet. Read from the PHMSA zip when present (and cached as Parquet),
    else from the committed cache, so a clean clone reproduces the model without the 109 MB zip."""
    cache = ANNUAL_CACHE / f"{year}_{part.replace(' ', '_')}.parquet"
    if not ANNUAL_ZIP.exists() and cache.exists():
        return pd.read_parquet(cache)
    with zipfile.ZipFile(ANNUAL_ZIP) as z, z.open(f"annual_gas_transmission_gathering_{year}.xlsx") as f:
        df = pd.read_excel(f, sheet_name=f"GT AR {part}", header=2)
    ANNUAL_CACHE.mkdir(parents=True, exist_ok=True)
    df.astype({c: str for c in df.columns if df[c].dtype == object}).to_parquet(cache, index=False)
    return df


def operator_profile(operator_id: int, state: str, year: int = 2025) -> dict:
    """Onshore transmission mileage of one operator in one state (annual report `year`):
    miles by decade of installation (Part J), by hoop stress %SMYS class (Part K, class locations
    1-4 summed) and by nominal diameter (Part H)."""
    out: dict = dict(operator_id=operator_id, state=state, report_year=year)
    for part, prefix, keys in (("Part J", "PARTJTON", DECADES + ["UNKWN"]),
                               ("Part K", "PARTK", list(SMYS_CLASSES) + ["UNKNOWN"]),
                               ("Part H", "PARTHON", None)):
        df = _annual_part(year, part)
        rows = df[(df["OPERATOR_ID"] == operator_id) & (df["STATE_NAME"].str.upper() == state.upper())]
        if "PARTA5COMMODITY" in rows:
            rows = rows[rows["PARTA5COMMODITY"].astype(str).str.contains("Natural Gas", case=False, na=True)]
        if part == "Part J":
            out["miles_by_decade"] = {k: float(_num(rows[f"{prefix}{k}"]).sum()) for k in keys}
        elif part == "Part K":
            out["miles_by_pct_smys"] = {k: float(sum(_num(rows[f"PARTK{k}C{c}"]).sum() for c in range(1, 5))) for k in keys}
        else:
            cols = [c for c in rows.columns if re.fullmatch(r"PARTHON(\d+|4LESS|58OVER)", c)]
            out["miles_by_diameter"] = {c.replace("PARTHON", ""): float(_num(rows[c]).sum()) for c in cols}
    out["onshore_miles"] = sum(out["miles_by_decade"].values())
    return out


def operator_ids(name_pattern: str, year: int = 2025) -> pd.DataFrame:
    df = _annual_part(year, "Part J")
    m = df["PARTA2NAMEOFCOMP"].astype(str).str.contains(name_pattern, case=False, regex=True)
    return df.loc[m, ["OPERATOR_ID", "PARTA2NAMEOFCOMP", "STATE_NAME", "PARTJTONTOTAL"]]
