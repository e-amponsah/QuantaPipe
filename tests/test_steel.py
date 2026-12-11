"""M2 (hydrogen traps in bcc Fe): structures, pw.x inputs and the analysis pipeline.

pw.x itself runs only on the cluster; here it is replaced by an analytic model with known answers,
which checks everything around it (task list, relax -> vibrations -> JSON -> binding energies).
"""
import json
import types

import numpy as np
import pytest
from ase.calculators.singlepoint import SinglePointCalculator

from src.steel import h_traps, qe, sssp, structures
from src.steel.structures import all_configs

A = 2.833
K_H = 3.0         # eV/A^2: harmonic well for H in the model
SITE_E = {"T": 0.20, "O": 0.33, "TT": 0.29, "vac": -0.35, "sol": -0.05}


def test_site_geometry():
    cs = all_configs(A)
    assert len(cs) == 86 and len(h_traps.task_names(3)) == len(h_traps.task_names(4)) == 43
    assert h_traps.task_names(3)[:6] == ["bulk_n3", "H_T_n3", "H_O_n3", "H_TT_n3", "vac_n3", "vac_H_n3"]
    near = lambda c: sorted(c.atoms.get_distances(c.h_indices[0], range(len(c.atoms) - 1), mic=True))
    t, o = near(cs["H_T_n4"]), near(cs["H_O_n4"])
    assert np.allclose(t[:4], A * np.sqrt(5) / 4) and t[4] > t[3] + 0.5
    assert np.allclose(o[:2], A / 2) and np.allclose(o[2:6], A / np.sqrt(2))
    # T-T saddle: midway between two T sites a*sqrt(2)/4 apart, i.e. on the face shared by the
    # two tetrahedra, equidistant from that face's 3 Fe atoms
    tt = near(cs["H_TT_n4"])
    assert np.allclose(tt[:3], tt[0]) and tt[3] > tt[2] + 0.3
    assert cs["H_O_n4"].atoms.constraints and not cs["H_T_n4"].atoms.constraints
    assert len(cs["vac_n4"].atoms) == 127 and len(cs["bulk_n3"].atoms) == 54
    assert {"Mn_n4_par", "Mn_n4_anti", "Cr_H1_n4_anti"} <= set(cs)


def test_sssp_table_and_inputs(tmp_path, monkeypatch):
    assert sssp.cutoffs(["Fe", "H", "Mn"]) == (90, 1080)
    (tmp_path / sssp.TABLE["H"][0]).write_text("not a pseudopotential")
    with pytest.raises(RuntimeError, match="md5"):
        sssp.verify(tmp_path, ["H"])
    monkeypatch.setenv("SSSP_DIR", str(tmp_path))
    c = all_configs(A)["Cr_H1_n4_anti"]
    at = c.atoms.copy()
    at.set_initial_magnetic_moments([c.start_mag.get(s, 0) for s in at.get_chemical_symbols()])
    qe.write_input(tmp_path / "x.in", at, qe.input_data(at, "scf", c.start_mag, "pw", "out"),
                   sssp.pseudopotentials(["Cr", "Fe", "H"]), qe.kmesh(at))
    txt = (tmp_path / "x.in").read_text()
    assert "&IONS" not in txt and "&CELL" not in txt and "&FCP" not in txt
    assert "starting_magnetization(2) = -0.3" in txt and "3 3 3" in txt


_R0 = {}       # model state: relaxed H positions per configuration (survives 'job' restarts)


def _model_pw(atoms, workdir, calculation, start_mag, kpts, ncpu, extra=None, restart=False, max_seconds=None):
    """Stand-in for pw.x: E = per-atom constants + site energy + K_H |r_H - r_relaxed|^2 per H."""
    at = atoms.copy()
    if calculation == "vc-relax":
        at.set_cell(at.cell * (A / at.cell.lengths()[0]), scale_atoms=True)
    syms = at.get_chemical_symbols()
    e = -8.0 * syms.count("Fe") - 7.0 * (len(syms) - syms.count("Fe") - syms.count("H"))
    f = np.zeros((len(at), 3))
    name = workdir.name
    if "H" in syms:
        for i in [i for i, s in enumerate(syms) if s == "H"]:
            if calculation in ("relax", "vc-relax"):
                _R0[(workdir.name, i)] = at.positions[i].copy()
            r0 = _R0[(workdir.name, i)]    # relaxed position of this configuration's H
            e += -2.25 + K_H * np.sum((at.positions[i] - r0) ** 2)
            f[i] = -2 * K_H * (at.positions[i] - r0)
        if "_H" in name:                   # scratch dir qe_<config>: H in Fe (not the H2 molecule)
            site = next((k for k in ("TT", "T", "O") if f"_H_{k}_" in name), None)
            e += SITE_E["vac"] if "vac" in name else SITE_E["sol"] if site is None else SITE_E[site]
    at.calc = SinglePointCalculator(at, energy=e, forces=f, magmoms=np.where(np.array(syms) == "Fe", 2.2, 0.0))
    return at


def test_pipeline_with_model_pw(tmp_path, monkeypatch):
    monkeypatch.setattr(h_traps, "OUT", tmp_path)
    monkeypatch.setattr(h_traps, "REF", tmp_path / "reference")
    monkeypatch.setattr(h_traps, "PTS", tmp_path / "configs")
    monkeypatch.setattr(h_traps, "RELAXED", tmp_path / "relaxed")
    monkeypatch.setattr(h_traps, "CKPT", tmp_path / "checkpoints")
    monkeypatch.setattr(qe, "run_pw", _model_pw)
    monkeypatch.setattr(sssp, "verify", lambda *a, **k: {})
    monkeypatch.setattr(qe, "scratch", lambda name: tmp_path / "scratch" / f"qe_{name}")
    monkeypatch.setenv("NCPU", "4")
    h_traps.cmd_reference(types.SimpleNamespace(what="a0"))
    assert abs(h_traps.lattice_constant() - A) < 1e-9
    h_traps.cmd_reference(types.SimpleNamespace(what="h2"))
    for name in ("bulk_n4", "H_T_n4", "H_O_n4", "vac_n4", "vac_H_n4", "Ni_n4", "Ni_H1_n4"):
        h_traps.cmd_run(types.SimpleNamespace(config=name))
    rec = json.loads((tmp_path / "configs" / "H_T_n4.json").read_text())
    # harmonic model: 3 degenerate H modes, omega = sqrt(2 K_H / m_H)
    w = np.sqrt(2 * K_H * 1.602176634e-19 / 1e-20 / (1.00782503207 * 1.66053906660e-27)) / (2 * np.pi * 2.99792458e10)
    assert np.allclose(rec["vib"]["frequencies_cm1"], w, rtol=1e-3)
    s = h_traps.summarise()
    assert s["solution"]["T_n4"]["E_sol_eV"] == pytest.approx(SITE_E["T"] - 2.25 - 0.5 * (-2 * 2.25), abs=1e-9)
    assert s["saddles"]["O-T_n4"]["dE_eV"] == pytest.approx(SITE_E["O"] - SITE_E["T"], abs=1e-9)
    assert s["traps"]["vacancy_H_n4"]["E_b_eV"] == pytest.approx(SITE_E["T"] - SITE_E["vac"], abs=1e-9)
    assert s["traps"]["Ni_H1_n4"]["E_b_eV"] == pytest.approx(SITE_E["T"] - SITE_E["sol"], abs=1e-9)
    assert s["experiment"]["vacancy_binding"]["exp"] == 0.63


def test_parse_magnetization_both_formats():
    """pw.x site moments, QE 7.x and 6.x layouts; the last SCF block wins."""
    new = """
     total magnetization       =     9.99 Bohr mag/cell
     Magnetic moment per site  (integrated on atomic sphere of radius R)
     atom    1 (R=0.165)  charge=  1.0000  magn=  9.9999
     atom    2 (R=0.165)  charge=  1.0000  magn=  9.9999
     total magnetization       =     4.43 Bohr mag/cell
     absolute magnetization    =     4.67 Bohr mag/cell
     Magnetic moment per site  (integrated on atomic sphere of radius R)
     atom    1 (R=0.165)  charge= 13.3486  magn=  2.3146
     atom    2 (R=0.165)  charge=  0.9500  magn= -0.0412

     the Fermi energy is    17.0 ev
"""
    m = qe.parse_magnetization(new, ["Fe", "H"])
    assert m == dict(total_magnetization=4.43, absolute_magnetization=4.67, site_moments=[2.3146, -0.0412])
    old = """
     total magnetization       =     4.40 Bohr mag/cell
     Magnetic moment per site:
     atom:    1    charge:   13.3486    magn:    2.2000    constr:    0.0000
     atom:    2    charge:   13.3486    magn:    2.2000    constr:    0.0000
"""
    assert qe.parse_magnetization(old, ["Fe", "Fe"])["site_moments"] == [2.2, 2.2]
    from ase.build import bulk
    at = bulk("Fe", "bcc", a=2.83, cubic=True)
    at.info["magnetization"] = qe.parse_magnetization(old, ["Fe", "Fe"])
    assert qe.magnetic_summary(at)["moment_Fe"] == [2.2, 2.2]


def test_interrupted_task_resumes(tmp_path, monkeypatch):
    """A task that runs out of wall time keeps its work: relaxation from the last geometry, then
    the finite-difference displacements one by one, across three 'jobs'; the final record equals
    an uninterrupted run, and summarise reports relaxed energies while the ZPE is pending."""
    test_pipeline_with_model_pw(tmp_path / "ref", monkeypatch)        # references + uninterrupted run
    full = json.loads((tmp_path / "ref" / "configs" / "H_T_n4.json").read_text())
    for k, d in (("OUT", ""), ("REF", "ref/reference"), ("PTS", "configs"), ("RELAXED", "relaxed"),
                 ("CKPT", "checkpoints")):
        monkeypatch.setattr(h_traps, k, tmp_path / d if d else tmp_path)
    calls = dict(relax=0, scf=0)

    def flaky(atoms, workdir, calculation, *a, max_seconds=None, **k):
        calls[calculation] = calls.get(calculation, 0) + 1
        if calculation == "relax" and calls["relax"] == 1:      # job 1: stops mid-relaxation
            raise qe.Interrupted("max_seconds", _model_pw(atoms, workdir, "relax", *a, **k))
        if calculation == "scf" and calls["scf"] == 3:          # job 2: stops at the 3rd displacement
            raise qe.Interrupted("max_seconds")
        return _model_pw(atoms, workdir, calculation, *a, **k)
    h_traps.cmd_run(types.SimpleNamespace(config="bulk_n4"))  # still the uninterrupted model here
    monkeypatch.setattr(qe, "run_pw", flaky)
    run = types.SimpleNamespace(config="H_T_n4")
    h_traps.cmd_run(run)                                        # job 1
    assert json.loads((tmp_path / "checkpoints" / "H_T_n4.json").read_text())["stage"] == "relax"
    assert not (tmp_path / "configs" / "H_T_n4.json").exists()
    h_traps.cmd_run(run)                                        # job 2: relax done, 2 displacements
    ck = json.loads((tmp_path / "checkpoints" / "H_T_n4.json").read_text())
    assert ck["stage"] == "vib" and len(ck["done"]) == 2 and (tmp_path / "relaxed" / "H_T_n4.json").exists()
    s = h_traps.summarise()
    assert "H_T_n4" in s["status"]["zpe_pending"] and s["solution"]["T_n4"]["E_sol_zpe_eV"] is None
    assert s["solution"]["T_n4"]["E_sol_eV"] == pytest.approx(full["energy_eV"] - (-8.0 * 128) - 0.5 * (-2 * 2.25))
    h_traps.cmd_run(run)                                        # job 3: the remaining 4 displacements
    assert calls["scf"] == 7                                    # 6 displacements + the interrupted one
    rec = json.loads((tmp_path / "configs" / "H_T_n4.json").read_text())
    assert np.allclose(rec["vib"]["frequencies_cm1"], full["vib"]["frequencies_cm1"])
    assert rec["energy_eV"] == pytest.approx(full["energy_eV"])
    assert h_traps.summarise()["solution"]["T_n4"]["E_sol_zpe_eV"] is not None


def test_job_wall_time_from_condor_ad(tmp_path, monkeypatch):
    ad = tmp_path / "ad"
    ad.write_text('JobFlavour = "testmatch"\nMaxRuntime = 259200\n')
    monkeypatch.delenv("JOB_MAX_SECONDS", raising=False)
    monkeypatch.setenv("_CONDOR_JOB_AD", str(ad))
    assert h_traps.job_seconds() == 259200
    assert qe._pools(16, 54, (4, 4, 4)) == 4 and qe._pools(16, 128, (3, 3, 3)) == 2 and qe._pools(8, 2, (1, 1, 1)) == 1


def test_cluster_tasks_and_geometry():
    from src.steel import cluster_correction as cc
    keys = [t.key for t in cc.tasks()]
    assert keys[0] == "H2" and {"T_k1_FeH", "T_k1_Fe", "T_k2_FeH", "O_k1_FeH", "vac_k1_Fe"} <= set(keys)
    n_fe = {k: sum(a[0] == "Fe" for a in cc.task_atoms(t)[0]) for t in cc.tasks() for k in [t.key]}
    assert (n_fe["T_k1_FeH"], n_fe["O_k1_FeH"], n_fe["TT_k1_FeH"], n_fe["vac_k1_FeH"], n_fe["T_k2_Fe"]) == (4, 6, 5, 5, 8)
    atoms, src = cc.task_atoms(next(t for t in cc.tasks() if t.key == "T_k1_FeH"))
    d = sorted(np.linalg.norm(x) for s, x in atoms if s == "Fe")
    assert np.allclose(d, d[0], atol=0.02)                           # 4 equivalent Fe around the T site
    if "relaxed" not in src and "configs" not in src:                # ideal lattice: 4 Fe at a*sqrt(5)/4
        assert abs(d[0] - 2.8305 * np.sqrt(5) / 4) < 1e-3
    else:                                                            # relaxed M2 geometry: outward relaxation
        assert 1.58 < d[0] < 1.75
    assert cc.spin_candidates(4, False) == [8, 10, 12, 14] and cc.spin_candidates(4, True) == [7, 9, 11, 13, 15]
    assert all(s % 2 == 1 for s in cc.spin_candidates(6, True)) and cc.spin_candidates(0, True) == [0]
