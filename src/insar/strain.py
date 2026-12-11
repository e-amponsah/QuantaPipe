"""Horizontal ground motion and horizontal ground strain from one InSAR line of sight.

Aquifer-system compaction (the San Joaquin subsidence) is volume loss at depth. In a homogeneous
elastic half-space a centre of dilatation at depth d (Mogi 1958; Geertsma 1973 for reservoir
compaction) displaces the surface by
    u_z = A d / R^3,     u_h = A r_vec / R^3,      R^2 = r^2 + d^2,
so the horizontal kernel is -grad_h(1/R) and the vertical one is d/R^3. Their 2-D Fourier
transforms are -i k_vec 2 pi e^{-kd}/k and 2 pi e^{-kd}, hence, for every depth and therefore for
any distribution of compacting sources,
    u_h_hat(k) = -i (k_vec / k) u_z_hat(k)          (2-D Riesz transform of u_z),
    eps_ij_hat(k) = (k_i k_j / k) u_z_hat(k)        (horizontal strain tensor, eps = sym grad u_h).
The elastic constants and the source depths cancel; no horizontal-to-vertical ratio is assumed.
Validity: compaction/dilatation sources in an elastic half-space (not faults, landslides or
tectonic shear); layering and anisotropy change the ratio and are not modelled.

GNSS check (src/insar/gnss.py): in the San Joaquin Valley the measured horizontal motion of
subsiding stations is a small fraction of this prediction (compaction of laterally extensive,
confined aquifer layers moves the surface almost vertically), so the Riesz field is used only as the
spatial pattern of horizontal strain, scaled to the GNSS upper bound, and the vertical velocity is
LOS/e_up (validated against GNSS). invert_vertical() is kept (and tested) for the full model:
The same relation lets the single descending LOS be inverted for the vertical motion consistently:
    LOS = e_up u_z + e_h . u_h   ->   L/e_up = u_z + a(x) . R[u_z],   a = e_h / e_up,
solved with the frame-mean a in Fourier space and a fixed-point correction for the spatial
variation of a (contraction factor |a - a_mean| / |1 - i a_mean.k^| < 0.2 here).

Noise: the strain operator k_i k_j / k amplifies pixel noise like a first derivative; at 90 m the
noise of the velocity (its per-pixel standard error) gives strain noise larger than the signal.
Compaction at depth d has a surface spectrum ~ e^{-kd}, so the field is smoothed by upward
continuation e^{-kh}. h is chosen from the data: the smallest h in H_GRID whose Monte-Carlo strain
noise (white noise with each pixel's standard error, N_MC realisations) has a 99th percentile at most
NOISE_MAX_FRAC of the signal's 99th percentile.

Gaps (pixels rejected by the velocity quality mask) are filled by harmonic (Laplace) inpainting
before the transform, and the grid is reflect-padded against wrap-around; strain is reported only
at pixels that passed the mask.
"""
from __future__ import annotations

import numpy as np

from .disp import FRAME, PROCESSED, RAW

PAD = 256           # pixels of reflect padding on each side
N_FIX = 12          # fixed-point iterations for the spatial variation of the LOS vector
H_GRID = (90.0, 180.0, 300.0, 500.0, 800.0, 1200.0)   # upward-continuation heights tried (m)
NOISE_MAX_FRAC = 0.05
N_MC = 3


def _wavenumbers(shape: tuple[int, int], dx: float, dy: float):
    """kx along columns (x east), ky along rows; rows run in the direction of decreasing y if dy < 0."""
    kx = 2 * np.pi * np.fft.fftfreq(shape[1], d=dx)[None, :]
    ky = 2 * np.pi * np.fft.fftfreq(shape[0], d=dy)[:, None]
    k = np.hypot(kx, ky)
    k0 = k == 0
    k[k0] = 1.0
    return kx, ky, k, k0


def riesz_horizontal(uz: np.ndarray, dx: float, dy: float, h: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(u_east, u_north) of a vertical displacement field on a regular grid (same units), optionally
    upward-continued by h."""
    kx, ky, k, k0 = _wavenumbers(uz.shape, dx, dy)
    U = np.fft.fft2(uz) * np.exp(-k * h)
    ue = np.fft.ifft2(-1j * kx / k * U).real
    un = np.fft.ifft2(-1j * ky / k * U).real
    return ue, un


def riesz_strain(uz: np.ndarray, dx: float, dy: float, h: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Horizontal strain (eps_ee, eps_nn, eps_en) of u_h = R[u_z], upward-continued by h (same units
    as dx); units of uz per unit of dx."""
    kx, ky, k, k0 = _wavenumbers(uz.shape, dx, dy)
    U = np.fft.fft2(uz) * np.exp(-k * h)
    U[k0] = 0.0
    f = lambda m: np.fft.ifft2(m * U).real
    return f(kx * kx / k), f(ky * ky / k), f(kx * ky / k)


def inpaint(a: np.ndarray, iters: int = 400) -> np.ndarray:
    """Fill NaNs harmonically: nearest-value start, then Jacobi relaxation of Laplace's equation on
    the gaps with the valid pixels held fixed. A coarse-grid pass first speeds up large holes."""
    from scipy import ndimage
    bad = ~np.isfinite(a)
    if not bad.any():
        return a.copy()
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    out = a[tuple(idx)].astype("f8")
    for _ in range(iters):
        p = np.pad(out, 1, mode="edge")
        avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        out[bad] = avg[bad]
    return out


def _pad(a: np.ndarray) -> np.ndarray:
    return np.pad(a, PAD, mode="reflect")


def _crop(a: np.ndarray) -> np.ndarray:
    return a[PAD:-PAD, PAD:-PAD]


def invert_vertical(l_over_up: np.ndarray, a_e: np.ndarray, a_n: np.ndarray, dx: float, dy: float,
                    n_iter: int = N_FIX) -> tuple[np.ndarray, float]:
    """Solve L/e_up = u_z + a_e R_e[u_z] + a_n R_n[u_z] for u_z (gap-free inputs on the padded grid).
    Returns u_z and the last relative update (convergence check)."""
    kx, ky, k, k0 = _wavenumbers(l_over_up.shape, dx, dy)
    ae0, an0 = float(np.mean(a_e)), float(np.mean(a_n))
    den = 1.0 - 1j * (ae0 * kx + an0 * ky) / k
    den[k0] = 1.0
    da_e, da_n = a_e - ae0, a_n - an0
    uz = np.fft.ifft2(np.fft.fft2(l_over_up) / den).real
    rel = np.inf
    for _ in range(n_iter):
        ue, un = riesz_horizontal(uz, dx, dy)
        new = np.fft.ifft2(np.fft.fft2(l_over_up - da_e * ue - da_n * un) / den).real
        rel = float(np.linalg.norm(new - uz) / max(np.linalg.norm(new), 1e-30))
        uz = new
    return uz, rel


def compute() -> dict:
    """Compaction-model (Riesz) horizontal velocity and horizontal strain-rate tensor of the
    LOS/e_up vertical velocity -> data/processed/insar_strain_<FRAME>.npz. These are the half-space
    predictions; their amplitude is calibrated against GNSS in src/insar/gnss.py before use."""
    z = np.load(PROCESSED / f"insar_velocity_{FRAME}.npz", allow_pickle=False)
    v, x, y = z["v_mm_yr"].astype("f8"), z["x"], z["y"]
    if str(z["kind"]) != "vertical":
        raise RuntimeError("velocity map must be LOS / e_up (run: python -m src.insar.disp velocity)")
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])          # dy < 0: rows run south
    ok = np.isfinite(v)
    uz = _pad(inpaint(v))

    def emax(e):
        return np.fmax(np.abs(_crop(e[0])), np.abs(_crop(e[1])))[ok] * 1e-3

    se = z["se_mm_yr"].astype("f8")
    rng = np.random.default_rng(0)
    noise = [_pad(np.where(ok, se * rng.standard_normal(se.shape), 0.0)) for _ in range(N_MC)]
    trials = []
    for h in H_GRID:
        sig = float(np.percentile(emax(riesz_strain(uz, dx, dy, h)), 99))
        nz = float(np.percentile(np.concatenate([emax(riesz_strain(n, dx, dy, h)) for n in noise]), 99))
        trials.append(dict(h_m=h, signal_p99=sig, noise_p99=nz))
    h = next((t["h_m"] for t in trials if t["noise_p99"] <= NOISE_MAX_FRAC * t["signal_p99"]), H_GRID[-1])
    ue, un = riesz_horizontal(uz, dx, dy, h)
    e_ee, e_nn, e_en = riesz_strain(uz, dx, dy, h)
    mm_per_m = 1e-3
    out = dict(ve_mm_yr=_crop(ue), vn_mm_yr=_crop(un), eps_ee_per_yr=_crop(e_ee) * mm_per_m,
               eps_nn_per_yr=_crop(e_nn) * mm_per_m, eps_en_per_yr=_crop(e_en) * mm_per_m)
    for kk in out:
        out[kk] = np.where(ok, out[kk], np.nan).astype("f4")
    np.savez_compressed(PROCESSED / f"insar_strain_{FRAME}.npz", x=x, y=y, crs=z["crs"], h_m=h, **out)
    a = np.hypot(out["ve_mm_yr"], out["vn_mm_yr"])
    em = np.fmax(np.abs(out["eps_ee_per_yr"]), np.abs(out["eps_nn_per_yr"]))
    return dict(h_m=h, filter_trials=trials, horiz_speed_p99=float(np.nanpercentile(a, 99)),
                strain_rate_p99=float(np.nanpercentile(em, 99)), strain_rate_max=float(np.nanmax(em)))


if __name__ == "__main__":
    import json
    print(json.dumps(compute(), indent=1))
