#!/usr/bin/env python3
"""Fully self-contained reproduction script for all Python-derivable products in data/derived/.

Reads ONLY irreducible upstream inputs from data/ (XSPEC multi-epoch fit parameters,
2D Delta-chi2 scan grids, and 36x36 compPSc + reflect/ireflect radiative-transfer maps)
and deterministically regenerates all 5 derived products in data/derived/:

  1. data/derived/contours_1sigma_sources.json
  2. data/derived/contours_1sigma_summary.csv
  3. data/derived/hbm_2d_posteriors_v3_arrays.npz
  4. data/derived/hbm_2d_posteriors_v3_summary.json
  5. data/derived/ireflect_sensitivity_summary.json

Usage (from the repository root):
    python scripts/reproduce_derived_data.py                # regenerate all 5 derived files
    python scripts/reproduce_derived_data.py --only contours
    python scripts/reproduce_derived_data.py --only hbm
    python scripts/reproduce_derived_data.py --only ireflect

Requires only standard scientific Python (numpy, scipy, matplotlib); no XSPEC or compPSc binary needed.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.tri import Triangulation
import numpy as np
from scipy.interpolate import LinearNDInterpolator, RectBivariateSpline
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.special import kn, logsumexp

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
RT_DIR = DATA / "rt_maps"
DERIVED = DATA / "derived"


# ---------------------------------------------------------------------------
# Shared relativistic Compton-y and radiative-transfer equilibrium model
# ---------------------------------------------------------------------------
def y_slab(kTe_keV, tau):
    th = np.asarray(kTe_keV, dtype=float) / 510.99895
    return 4.0 * th * np.asarray(tau, dtype=float) * (kn(3, 1.0 / th) / kn(2, 1.0 / th))


def tau_for_y(kTe_keV, y_val: float):
    th = np.asarray(kTe_keV, dtype=float) / 510.99895
    return y_val / (4.0 * th * (kn(3, 1.0 / th) / kn(2, 1.0 / th)))


def _load_rt_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    kTe = np.array([float(x.split("_")[-1]) for x in rows[0][1:]], dtype=float)
    tau = np.array([float(r[0]) for r in rows[1:]], dtype=float)
    mat = np.array([[float(x) for x in r[1:]] for r in rows[1:]], dtype=float)
    return kTe, tau, mat


class SlabEquilibriumModel:
    """Bicubic-spline interpolator and exact root finder for patchy slab radiative equilibrium."""

    def __init__(self, seed_eV: int = 5, albedo_csv: Path | None = None):
        self.seed_eV = seed_eV
        self.kTe, self.tau, self.A = _load_rt_csv(RT_DIR / f"A_{seed_eV}eV_36x36.csv")
        _, _, self.eta = _load_rt_csv(RT_DIR / f"eta_{seed_eV}eV_36x36.csv")
        _, _, self.psc = _load_rt_csv(RT_DIR / f"psc_{seed_eV}eV_36x36.csv")
        alb_path = albedo_csv or (RT_DIR / f"albedo_reflect_{seed_eV}eV_36x36.csv")
        _, _, self.a = _load_rt_csv(alb_path)
        self.lkte = np.log10(self.kTe)
        self.ltau = np.log10(self.tau)
        self._spl_logA = RectBivariateSpline(self.ltau, self.lkte, np.log(self.A), kx=3, ky=3)
        self._spl_eta = RectBivariateSpline(self.ltau, self.lkte, self.eta, kx=3, ky=3)
        self._spl_psc = RectBivariateSpline(self.ltau, self.lkte, self.psc, kx=3, ky=3)
        self._spl_a = RectBivariateSpline(self.ltau, self.lkte, self.a, kx=3, ky=3)

    def eval_fields(self, ltau, lkte):
        A = np.exp(self._spl_logA(ltau, lkte, grid=False))
        eta = np.clip(self._spl_eta(ltau, lkte, grid=False), 1e-6, 1.0 - 1e-6)
        psc = np.clip(self._spl_psc(ltau, lkte, grid=False), 1e-6, 1.0 - 1e-6)
        a = np.clip(self._spl_a(ltau, lkte, grid=False), 0.0, 0.999)
        return A, eta, psc, a

    def solve_tau(self, kTe_keV: float, d_loc: float, g: float) -> float:
        lk = math.log10(kTe_keV)

        def f_root(lt: float) -> float:
            A, eta, psc, a = self.eval_fields(lt, lk)
            A_req = (1.0 + psc * d_loc) / (g * (1.0 - a) * eta + d_loc * (1.0 - g * a * eta * psc))
            return float(np.log(A) - np.log(A_req))

        lo, hi = float(self.ltau[0]), float(self.ltau[-1])
        flo, fhi = f_root(lo), f_root(hi)
        if flo * fhi > 0:
            return float("nan")
        return 10.0 ** brentq(f_root, lo, hi, xtol=1e-7)


# ---------------------------------------------------------------------------
# Stage 1: Extract closed 2D 1-sigma contours & summary CSV from 2D grids
# ---------------------------------------------------------------------------
def _safe_dir_name(idx: int, src: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9.+_-]+", "_", src.strip()).strip("_")
    return f"{idx:02d}_{clean}"


def _group_short(row: dict) -> str:
    if row.get("in_core_nls1", row.get("in_core_nls1_5")) == "True":
        return "Core NLS1"
    if row.get("is_disputed_nls1") == "True":
        return "Disputed NLS1/BLS1"
    return "Strict BLS1"


def _polygon_log_moments_multi(polys_lin: list[np.ndarray]) -> dict:
    tot_area = 0.0
    cx_num = 0.0
    cy_num = 0.0
    valid = []
    for p in polys_lin:
        u = np.log10(p[:, 0])
        v = np.log10(p[:, 1])
        cross = u[:-1] * v[1:] - u[1:] * v[:-1]
        area = 0.5 * float(np.sum(cross))
        if abs(area) < 1e-14:
            continue
        if area < 0:
            u, v = u[::-1], v[::-1]
            cross = u[:-1] * v[1:] - u[1:] * v[:-1]
            area = -area
        cx = float(np.sum((u[:-1] + u[1:]) * cross)) / (6.0 * area)
        cy = float(np.sum((v[:-1] + v[1:]) * cross)) / (6.0 * area)
        tot_area += area
        cx_num += cx * area
        cy_num += cy * area
        valid.append((u, v, cross))
    if tot_area <= 0:
        return {}
    cx_all = cx_num / tot_area
    cy_all = cy_num / tot_area
    ixx = iyy = ixy = 0.0
    for u, v, cross in valid:
        dx0, dx1 = u[:-1] - cx_all, u[1:] - cx_all
        dy0, dy1 = v[:-1] - cy_all, v[1:] - cy_all
        ixx += float(np.sum((dx0**2 + dx0 * dx1 + dx1**2) * cross) / 12.0)
        iyy += float(np.sum((dy0**2 + dy0 * dy1 + dy1**2) * cross) / 12.0)
        ixy += float(np.sum((dx0 * dy1 + 2.0 * dx0 * dy0 + 2.0 * dx1 * dy1 + dx1 * dy0) * cross) / 24.0)
    scale = 4.0 / 2.30
    var_u = max(scale * (ixx / tot_area), 1e-12)
    var_v = max(scale * (iyy / tot_area), 1e-12)
    cov_uv = scale * (ixy / tot_area)
    rho = float(np.clip(cov_uv / math.sqrt(var_u * var_v), -0.9999, 0.9999))
    return {
        "centroid_log10_kTe": round(cx_all, 5),
        "centroid_log10_tau": round(cy_all, 5),
        "sigma_log10_kTe": round(math.sqrt(var_u), 5),
        "sigma_log10_tau": round(math.sqrt(var_v), 5),
        "rho_logkTe_logtau": round(rho, 5),
        "area_log10_dex2": round(tot_area, 6),
    }


def _extract_closed_1sigma_from_points(
    pts: np.ndarray,
    best_kTe: float,
    best_tau: float,
    n_grid: int = 220,
    smooth_sigma: float = 1.5,
) -> list[np.ndarray]:
    """Extract the single smooth closed Delta-chi2 = 2.30 contour around (best_kTe, best_tau).

    Interpolates the lower-envelope profile-likelihood surface in valley-aligned normalized
    (log10 kTe, log10 y_slab) coordinates on a regular grid so narrow constant-y degeneracy
    valleys (aspect ratios up to 30:1) are not pinched by isotropic Delaunay triangles and
    minor local-minimum grid ripples are suppressed, then keeps strictly the single connected
    1-sigma island containing the global best-fit point.
    """
    arr = np.asarray(pts, dtype=float)
    kTe, tau, dchi = arr[:, 0], arr[:, 1], np.maximum(0.0, arr[:, 2])
    dchi = dchi - dchi.min()

    u = np.log10(kTe)
    w = np.log10(y_slab(kTe, tau))
    u0 = math.log10(best_kTe)
    w0 = math.log10(float(y_slab(best_kTe, best_tau)))

    in_box = dchi <= 4.0
    if in_box.sum() < 10:
        in_box = dchi <= np.percentile(dchi, 30)
    du = max(float(np.ptp(u[in_box])), 0.01)
    dw = max(float(np.ptp(w[in_box])), 0.005)
    su = max(0.5 * du, 0.005)
    sw = max(0.5 * dw, 0.003)

    # Lower-envelope cell deduplication in normalized (un, wn) removes stalled local-minimum points
    cell = 0.045
    un = (u - u0) / su
    wn = (w - w0) / sw
    bins: dict[tuple[int, int], tuple[float, float, float]] = {}
    for ui, wi, di in zip(un, wn, dchi):
        key = (int(math.floor(ui / cell)), int(math.floor(wi / cell)))
        if key not in bins or di < bins[key][2]:
            bins[key] = (float(ui), float(wi), float(di))
    bins[(0, 0)] = (0.0, 0.0, 0.0)
    b_arr = np.array(list(bins.values()), dtype=float)

    interp = LinearNDInterpolator(b_arr[:, :2], b_arr[:, 2])
    pad_u = 0.25 * du
    pad_w = 0.25 * dw
    ug = np.linspace(
        max(float(u.min()), float(u[in_box].min()) - pad_u),
        min(float(u.max()), float(u[in_box].max()) + pad_u),
        n_grid,
    )
    wg = np.linspace(
        max(float(w.min()), float(w[in_box].min()) - pad_w),
        min(float(w.max()), float(w[in_box].max()) + pad_w),
        n_grid,
    )
    UU, WW = np.meshgrid(ug, wg, indexing="xy")
    Z = interp((UU - u0) / su, (WW - w0) / sw)
    valid = np.isfinite(Z)
    if smooth_sigma > 0:
        Z_num = gaussian_filter(np.where(valid, Z, 0.0), sigma=smooth_sigma)
        W_den = gaussian_filter(valid.astype(float), sigma=smooth_sigma)
        Z_sm = np.where(valid & (W_den > 0.5), Z_num / np.maximum(W_den, 1e-6), 50.0)
    else:
        Z_sm = np.where(valid, Z, 50.0)

    fig, ax = plt.subplots()
    cs = ax.contour(UU, WW, Z_sm, levels=[2.30])
    segs = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig)

    candidates: list[tuple[bool, float, np.ndarray]] = []
    for s in segs:
        if len(s) < 6:
            continue
        if np.hypot(*(s[0] - s[-1])) >= 1e-2:
            continue
        if not np.allclose(s[0], s[-1]):
            s = np.vstack([s, s[0]])
        contains = bool(MplPath(s).contains_point((u0, w0)))
        kt_p = 10.0 ** s[:, 0]
        tau_p = tau_for_y(kt_p, 10.0 ** s[:, 1])
        lin = np.column_stack([kt_p, tau_p])
        x0, y0, x1, y1 = s[:-1, 0], s[:-1, 1], s[1:, 0], s[1:, 1]
        area = abs(0.5 * float(np.sum(x0 * y1 - x1 * y0)))
        candidates.append((contains, area, lin))

    containing = [c for c in candidates if c[0]]
    if containing:
        return [max(containing, key=lambda c: c[1])[2]]
    if candidates:
        return [max(candidates, key=lambda c: c[1])[2]]
    return []


def reproduce_contours() -> None:
    t0 = time.perf_counter()
    sample_rows = list(csv.DictReader((DATA / "sample_classification_and_groups.csv").open()))
    grids_src = json.loads(gzip.open(DATA / "all_2d_chi2_grids.json.gz", "rt").read())["sources"]

    # Preserve original 27 dir_name indices if sample27 exists
    orig_idx = {}
    s27_path = DATA / "sample27_classification_and_groups.csv"
    if s27_path.exists():
        for r in csv.DictReader(s27_path.open()):
            orig_idx[r["source"]] = int(r["index"])

    json_entries = []
    csv_rows = []
    n_closed = 0

    for row in sample_rows:
        src = row["source"]
        idx = int(row["index"])
        kt_b = float(row["kTe_keV"])
        tau_b = float(row["tau_T"])
        y_b = float(row["y_slab"])
        chi2_b = float(row["chi2"])
        dof_b = int(float(row["dof"]))
        grp = _group_short(row)
        batch = row.get("sample_batch", "original_27")
        dname = _safe_dir_name(orig_idx[src], src) if src in orig_idx else _safe_dir_name(idx, src)

        if src in grids_src:
            pts = np.asarray(grids_src[src]["points"], dtype=float)
            polys = _extract_closed_1sigma_from_points(pts, kt_b, tau_b)
            assert polys, f"Failed to extract closed 1-sigma contour for {src}"
            n_closed += 1
            best_pt = np.array([math.log10(kt_b), math.log10(tau_b)])
            inside = any(
                MplPath(np.column_stack([np.log10(p[:, 0]), np.log10(p[:, 1])])).contains_point(best_pt)
                for p in polys
            )
            all_v = np.vstack(polys)
            ys_v = y_slab(all_v[:, 0], all_v[:, 1])
            kt_lo, kt_hi = float(all_v[:, 0].min()), float(all_v[:, 0].max())
            tau_lo, tau_hi = float(all_v[:, 1].min()), float(all_v[:, 1].max())
            y_lo, y_hi = float(ys_v.min()), float(ys_v.max())
            bounds = {
                "kTe_lo": round(kt_lo, 4),
                "kTe_hi": round(kt_hi, 4),
                "kTe_err_minus": round(max(0.0, kt_b - kt_lo), 4),
                "kTe_err_plus": round(max(0.0, kt_hi - kt_b), 4),
                "tau_lo": round(tau_lo, 6),
                "tau_hi": round(tau_hi, 6),
                "tau_err_minus": round(max(0.0, tau_b - tau_lo), 6),
                "tau_err_plus": round(max(0.0, tau_hi - tau_b), 6),
                "y_lo": round(y_lo, 5),
                "y_hi": round(y_hi, 5),
                "y_err_minus": round(max(0.0, y_b - y_lo), 5),
                "y_err_plus": round(max(0.0, y_hi - y_b), 5),
            }
            mom = _polygon_log_moments_multi(polys)
            n_vert = int(sum(len(p) for p in polys))
            status = row.get("contour_status", "closed_refined")
            json_entries.append({
                "index": idx,
                "source": src,
                "acc_key": src,
                "dir_name": dname,
                "group_short": grp,
                "best_kTe": round(kt_b, 5),
                "best_tau": round(tau_b, 6),
                "best_y_slab": round(y_b, 5),
                "chi2": round(chi2_b, 5),
                "dof": dof_b,
                "delta_chi2_level": 2.3,
                "confidence": "68.3% (2D 1-sigma)",
                "closed": True,
                "best_fit_strictly_inside": bool(inside),
                "n_polygons": len(polys),
                "n_vertices": n_vert,
                "n_grid_points": int(len(pts)),
                "bounds_1sigma": bounds,
                "polygon_moments": mom,
                "polygons_kTe_tau": [[[round(float(x), 5), round(float(y), 6)] for x, y in p] for p in polys],
                "has_2d_contour": True,
                "contour_status": status,
                "sample_batch": batch,
            })
            csv_rows.append({
                "index": idx,
                "source": src,
                "group": grp,
                "has_2d_contour": True,
                "contour_status": status,
                "kTe_keV": f"{kt_b:.2f}",
                "kTe_lo": f"{kt_lo:.2f}",
                "kTe_hi": f"{kt_hi:.2f}",
                "kTe_err_minus": f"{bounds['kTe_err_minus']:.2f}",
                "kTe_err_plus": f"{bounds['kTe_err_plus']:.2f}",
                "tau_T": f"{tau_b:.4f}",
                "tau_lo": f"{tau_lo:.4f}",
                "tau_hi": f"{tau_hi:.4f}",
                "tau_err_minus": f"{bounds['tau_err_minus']:.4f}",
                "tau_err_plus": f"{bounds['tau_err_plus']:.4f}",
                "y_slab": f"{y_b:.4f}",
                "y_lo": f"{y_lo:.4f}",
                "y_hi": f"{y_hi:.4f}",
                "y_err_minus": f"{bounds['y_err_minus']:.4f}",
                "y_err_plus": f"{bounds['y_err_plus']:.4f}",
                "rho_logkTe_logtau": f"{mom['rho_logkTe_logtau']:.4f}",
                "n_vertices": n_vert,
                "n_grid_points": int(len(pts)),
                "chi2": f"{chi2_b:.2f}",
                "dof": dof_b,
            })
        else:
            status = row.get("contour_status", "pending_2d_scan")
            json_entries.append({
                "index": idx,
                "source": src,
                "acc_key": src,
                "dir_name": dname,
                "group_short": grp,
                "best_kTe": round(kt_b, 5),
                "best_tau": round(tau_b, 6),
                "best_y_slab": round(y_b, 5),
                "chi2": round(chi2_b, 5),
                "dof": dof_b,
                "delta_chi2_level": 2.3,
                "confidence": "pending_2d_scan",
                "closed": False,
                "best_fit_strictly_inside": False,
                "n_polygons": 0,
                "n_vertices": 0,
                "n_grid_points": 0,
                "bounds_1sigma": {},
                "polygon_moments": {},
                "polygons_kTe_tau": [],
                "has_2d_contour": False,
                "contour_status": status,
                "sample_batch": batch,
            })
            csv_rows.append({
                "index": idx,
                "source": src,
                "group": grp,
                "has_2d_contour": False,
                "contour_status": status,
                "kTe_keV": f"{kt_b:.2f}",
                "kTe_lo": "", "kTe_hi": "", "kTe_err_minus": "", "kTe_err_plus": "",
                "tau_T": f"{tau_b:.4f}",
                "tau_lo": "", "tau_hi": "", "tau_err_minus": "", "tau_err_plus": "",
                "y_slab": f"{y_b:.4f}",
                "y_lo": "", "y_hi": "", "y_err_minus": "", "y_err_plus": "",
                "rho_logkTe_logtau": "",
                "n_vertices": 0,
                "n_grid_points": 0,
                "chi2": f"{chi2_b:.2f}",
                "dof": dof_b,
            })

    DERIVED.mkdir(parents=True, exist_ok=True)
    out_json = DERIVED / "contours_1sigma_sources.json"
    out_csv = DERIVED / "contours_1sigma_summary.csv"
    out_json.write_text(json.dumps({
        "description": "Derived 2D 1-sigma (Delta chi2 = 2.30) closed contours and best-fit coordinates",
        "n_sources": len(json_entries),
        "n_closed_contours": n_closed,
        "sources": json_entries,
    }, indent=2) + "\n")
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"[1/3 Contours] Extracted {n_closed}/{len(json_entries)} closed 1-sigma contours in {time.perf_counter()-t0:.2f}s -> {DERIVED}")


# ---------------------------------------------------------------------------
# Stage 2: Exact 2D Profile-Likelihood HBM from data/all_2d_chi2_grids.json.gz
# ---------------------------------------------------------------------------
def _fit_quadratic_wall(u, w, dchi, u0, w0):
    sel = (dchi > 0.05) & (dchi <= 8.0)
    if sel.sum() < 12:
        sel = (dchi > 0.01) & (dchi <= np.percentile(dchi, 50))
    du, dw, y = u[sel] - u0, w[sel] - w0, dchi[sel]
    X = np.column_stack([du * du, 2.0 * du * dw, dw * dw])
    wt = 1.0 / np.maximum(y, 0.25)
    coef, *_ = np.linalg.lstsq(X * wt[:, None], y * wt, rcond=None)
    M = np.array([[float(coef[0]), float(coef[1])], [float(coef[1]), float(coef[2])]], dtype=float)
    evals, evecs = np.linalg.eigh(M)
    in1 = dchi <= 2.30
    su = max(float(np.std(u[in1])) if in1.sum() >= 3 else 0.05, 1e-3)
    sw = max(float(np.std(w[in1])) if in1.sum() >= 3 else 0.02, 1e-3)
    evals = np.maximum(evals, np.array([0.2 / (su * su + sw * sw)] * 2))
    return evecs @ np.diag(evals) @ evecs.T


def _sample_2d_likelihood(grid_entry: dict, n_samples: int = 2000, seed: int = 20261208):
    rng = np.random.default_rng(seed)
    pts = np.asarray(grid_entry["points"], dtype=float)
    kTe, tau, dchi = pts[:, 0], pts[:, 1], np.maximum(0.0, pts[:, 2])
    u, w = np.log10(kTe), np.log10(y_slab(kTe, tau))
    imin = int(np.argmin(dchi))
    u0, w0 = float(u[imin]), float(w[imin])

    in1 = dchi <= 2.30
    su = max(float(0.5 * (u[in1].max() - u[in1].min())) if in1.sum() >= 3 else 0.05, 0.005)
    sw = max(float(0.5 * (w[in1].max() - w[in1].min())) if in1.sum() >= 3 else 0.02, 0.003)
    M_wall = _fit_quadratic_wall(u, w, dchi, u0, w0)

    un, wn = (u - u0) / su, (w - w0) / sw
    interp = LinearNDInterpolator(np.column_stack([un, wn]), dchi)
    hull_tree = cKDTree(np.column_stack([un, wn]))

    in3 = dchi <= 9.21
    u_lo = min(float(u[in3].min()) if in3.sum() >= 3 else u0 - 3 * su, u0 - 4.5 * su)
    u_hi = max(float(u[in3].max()) if in3.sum() >= 3 else u0 + 3 * su, u0 + 4.5 * su)
    w_lo = min(float(w[in3].min()) if in3.sum() >= 3 else w0 - 3 * sw, w0 - 4.5 * sw)
    w_hi = max(float(w[in3].max()) if in3.sum() >= 3 else w0 + 3 * sw, w0 + 4.5 * sw)

    nu, nw = 140, 140
    ug, wg = np.linspace(u_lo, u_hi, nu), np.linspace(w_lo, w_hi, nw)
    UU, WW = np.meshgrid(ug, wg, indexing="ij")
    UN, WN = (UU - u0) / su, (WW - w0) / sw
    dc_grid = interp(UN, WN)
    outside = np.isnan(dc_grid)
    if np.any(outside):
        du_o, dw_o = UU[outside] - u0, WW[outside] - w0
        q_o = M_wall[0, 0] * du_o**2 + 2.0 * M_wall[0, 1] * du_o * dw_o + M_wall[1, 1] * dw_o**2
        _, nn_idx = hull_tree.query(np.column_stack([UN[outside], WN[outside]]))
        dc_grid[outside] = np.maximum(q_o, dchi[nn_idx])

    dc_grid = np.maximum(0.0, dc_grid)
    dc_grid -= dc_grid.min()
    logw = -0.5 * dc_grid
    logw -= logw.max()
    prob = np.exp(logw)
    prob /= float(prob.sum())

    cdf = np.cumsum(prob.ravel())
    cdf[-1] = 1.0
    u_draws = (np.arange(n_samples) + rng.random(n_samples)) / n_samples
    iu_s, iw_s = np.unravel_index(np.searchsorted(cdf, u_draws), (nu, nw))
    u_s = ug[iu_s] + (rng.random(n_samples) - 0.5) * (ug[1] - ug[0])
    w_s = wg[iw_s] + (rng.random(n_samples) - 0.5) * (wg[1] - wg[0])
    cov_uw = np.cov(np.vstack([u_s, w_s]))
    return u_s, w_s, float(u_s.mean()), float(w_s.mean()), cov_uw


def _trapz_weights(x: np.ndarray) -> np.ndarray:
    w = np.empty_like(x, dtype=np.float64)
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    w[1:-1] = 0.5 * (x[2:] - x[:-2])
    return w


def _weighted_quantiles(x: np.ndarray, weights: np.ndarray, qs=(0.05, 0.16, 0.50, 0.84, 0.95)):
    order = np.argsort(x)
    xs, ws = x[order], weights[order]
    cdf = np.cumsum(ws)
    cdf /= cdf[-1]
    return [float(np.interp(q, cdf, xs)) for q in qs]


def _credible_levels(pdf_2d: np.ndarray, mass_2d: np.ndarray, probs=(0.6827, 0.9545)):
    flat_p = pdf_2d.ravel()
    flat_m = mass_2d.ravel()
    order = np.argsort(flat_p)[::-1]
    cum = np.cumsum(flat_m[order])
    return [float(flat_p[order[min(int(np.searchsorted(cum, pr)), len(order) - 1)]]) for pr in probs]


def _precompute_weq_grid(model: SlabEquilibriumModel, dloc_arr: np.ndarray, g_arr: np.ndarray, u_nodes: np.ndarray):
    ltau_fine = np.linspace(model.ltau[0], model.ltau[-1], 260)
    UU, TT = np.meshgrid(u_nodes, ltau_fine, indexing="ij")
    A_tab, eta_tab, psc_tab, a_tab = model.eval_fields(TT, UU)
    logA_tab = np.log(A_tab)
    th = (10.0 ** u_nodes) / 510.99895
    log10_ypt = np.log10(4.0 * th * (kn(3, 1.0 / th) / kn(2, 1.0 / th)))

    nd, ng, nu = len(dloc_arr), len(g_arr), len(u_nodes)
    weq = np.empty((nd, ng, nu), dtype=np.float64)
    for idl, d_loc in enumerate(dloc_arr):
        num_tab = 1.0 + psc_tab * d_loc
        for ig, g in enumerate(g_arr):
            den_tab = g * (1.0 - a_tab) * eta_tab + d_loc * (1.0 - g * a_tab * eta_tab * psc_tab)
            diff = logA_tab - np.log(num_tab / den_tab)
            pos = diff >= 0.0
            has_pos = pos.any(axis=1)
            has_neg = (~pos).any(axis=1)
            idx = np.argmax(pos, axis=1)
            for iu in range(nu):
                if has_pos[iu] and has_neg[iu]:
                    j = int(idx[iu])
                    if j == 0:
                        lt_r = ltau_fine[0]
                    else:
                        d0, d1 = diff[iu, j - 1], diff[iu, j]
                        lt_r = ltau_fine[j - 1] + (-d0 / (d1 - d0) if d1 != d0 else 0.0) * (ltau_fine[j] - ltau_fine[j - 1])
                elif not has_pos[iu]:
                    slope = (diff[iu, -1] - diff[iu, -5]) / (ltau_fine[-1] - ltau_fine[-5])
                    lt_r = ltau_fine[-1] - diff[iu, -1] / max(slope, 0.2)
                else:
                    slope = (diff[iu, 4] - diff[iu, 0]) / (ltau_fine[4] - ltau_fine[0])
                    lt_r = ltau_fine[0] - diff[iu, 0] / max(slope, 0.2)
                weq[idl, ig, iu] = lt_r + log10_ypt[iu]
    return weq


def _eval_one_source_logL(args):
    i0, fr, wi, weq, inv_2s2, log_norm = args
    nd, ng, _ = weq.shape
    ns = len(inv_2s2)
    out = np.empty((nd, ng, ns), dtype=np.float64)
    for idl in range(nd):
        w0 = weq[idl, :, :][:, i0]
        w1 = weq[idl, :, :][:, i0 + 1]
        weq_m = w0 + (w1 - w0) * fr[None, :]
        r2 = (wi[None, :] - weq_m) ** 2
        for isig in range(ns):
            out[idl, :, isig] = logsumexp(-r2 * inv_2s2[isig], axis=1) + log_norm[isig]
    return out


def _compute_loglike_cube(U_all, W_all, u_nodes, weq, sig_arr):
    N, M = U_all.shape
    nu = len(u_nodes)
    pos = (U_all - float(u_nodes[0])) / float(u_nodes[1] - u_nodes[0])
    idx0 = np.clip(np.floor(pos).astype(np.int32), 0, nu - 2)
    frac = pos - idx0
    inv_2s2 = 0.5 / (sig_arr ** 2)
    log_norm = -0.5 * np.log(2.0 * np.pi * (sig_arr ** 2)) - np.log(M)
    n_workers = min(8, os.cpu_count() or 4)
    tasks = [(idx0[i], frac[i], W_all[i], weq, inv_2s2, log_norm) for i in range(N)]
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        return np.stack(list(ex.map(_eval_one_source_logL, tasks)), axis=0)


def _summarize_posterior(logL_sub, dloc_arr, g_arr, sig_arr, prior_name: str):
    wd, wg, ws = _trapz_weights(dloc_arr), _trapz_weights(g_arr), _trapz_weights(sig_arr)
    DD, GG = np.meshgrid(dloc_arr, g_arr, indexing="ij")
    if prior_name == "fiducial":
        log_prior = np.zeros_like(DD)
    elif prior_name == "log_g":
        log_prior = -np.log(GG)
    elif prior_name == "global_Cg":
        log_prior = np.log(GG) - 2.0 * np.log(DD + GG)
    else:
        raise ValueError(prior_name)

    log_mass = logL_sub + log_prior[:, :, None] + np.log(wd)[:, None, None] + np.log(wg)[None, :, None] + np.log(ws)[None, None, :]
    logZ = float(logsumexp(log_mass))
    mass3d = np.exp(log_mass - logZ)
    mass_2d = mass3d.sum(axis=2)
    pdf_2d = mass_2d / (wd[:, None] * wg[None, :])
    m_d, m_g, m_s = mass_2d.sum(axis=1), mass_2d.sum(axis=0), mass3d.sum(axis=(0, 1))

    floc_arr = 1.0 / (1.0 + dloc_arr)
    pdf_floc_g = pdf_2d * ((1.0 + DD) ** 2)
    i_map = np.unravel_index(int(np.argmax(pdf_2d)), pdf_2d.shape)

    fglob_ub = GG / (DD + GG)
    enh_lb = 1.0 / (DD + GG)
    return {
        "prior": prior_name,
        "logZ_relative": logZ,
        "MAP_dloc_g": [float(dloc_arr[i_map[0]]), float(g_arr[i_map[1]])],
        "map_d_loc": float(dloc_arr[i_map[0]]),
        "map_f_loc": float(1.0 / (1.0 + dloc_arr[i_map[0]])),
        "map_g": float(g_arr[i_map[1]]),
        "d_loc_q": [round(x, 4) for x in _weighted_quantiles(dloc_arr, m_d)],
        "f_loc_q": [round(x, 4) for x in _weighted_quantiles(floc_arr, m_d)],
        "g_q": [round(x, 4) for x in _weighted_quantiles(g_arr, m_g)],
        "sigma_int_dex_q": [round(x, 4) for x in _weighted_quantiles(sig_arr, m_s)],
        "f_glob_upper_bound_q": [round(x, 4) for x in _weighted_quantiles(fglob_ub.ravel(), mass_2d.ravel())],
        "heating_enh_lower_bound_q": [round(x, 4) for x in _weighted_quantiles(enh_lb.ravel(), mass_2d.ravel())],
        "P_g_lt_0p2": round(float(mass_2d[:, g_arr < 0.2].sum()), 4),
        "P_g_lt_0p3": round(float(mass_2d[:, g_arr < 0.3].sum()), 4),
        "P_g_lt_0p5": round(float(mass_2d[:, g_arr < 0.5].sum()), 4),
        "P_floc_gt_0p7": round(float(m_d[floc_arr > 0.7].sum()), 4),
        "P_floc_gt_0p8": round(float(m_d[floc_arr > 0.8].sum()), 4),
        "levels_dg": _credible_levels(pdf_2d, mass_2d),
        "levels_fg": _credible_levels(pdf_floc_g, mass_2d),
        "pdf_2d": pdf_2d,
        "pdf_floc_g": pdf_floc_g,
        "mass_2d": mass_2d,
        "m_s": m_s,
    }


def _build_importance_samples():
    sample_rows = list(csv.DictReader((DATA / "sample_classification_and_groups.csv").open()))
    grids_src = json.loads(gzip.open(DATA / "all_2d_chi2_grids.json.gz", "rt").read())["sources"]
    sources, U_list, W_list, audit = [], [], [], []
    in_non, in_core, is_disp = [], [], []
    for i, row in enumerate(sample_rows):
        src = row["source"]
        if src not in grids_src:
            continue
        u_s, w_s, mu_u, mu_w, cov_uw = _sample_2d_likelihood(grids_src[src], n_samples=2000, seed=20261208 + i)
        sources.append(src)
        U_list.append(u_s)
        W_list.append(w_s)
        audit.append({"source": src, "mean_u": mu_u, "mean_w": mu_w, "cov_uw": cov_uw.tolist()})
        in_non.append(row.get("in_non_nls1_incl_disputed", row.get("in_non_nls1", row.get("in_non_nls1_22"))) == "True")
        in_core.append(row.get("in_core_nls1", row.get("in_core_nls1_5")) == "True")
        is_disp.append(row.get("is_disputed_nls1") == "True")
    return (
        sources,
        np.asarray(U_list, dtype=np.float64),
        np.asarray(W_list, dtype=np.float64),
        audit,
        np.asarray(in_non, dtype=bool),
        np.asarray(in_core, dtype=bool),
        np.asarray(is_disp, dtype=bool),
    )


def reproduce_hbm():
    t0 = time.perf_counter()
    sources, U_all, W_all, audit, in_non, in_core, is_disp = _build_importance_samples()
    subsamples = {
        "all27": np.arange(len(sources)),
        "non_nls1_22": np.where(in_non)[0],
        "strict_bls1_19": np.where(in_non & (~is_disp))[0],
        "core_nls1_5": np.where(in_core)[0],
    }
    sample_counts = {k: int(len(v)) for k, v in subsamples.items()}

    dloc_arr = np.unique(np.concatenate([np.linspace(0.0, 0.04, 21), np.geomspace(0.04, 0.50, 50), np.geomspace(0.50, 5.00, 40)]))
    g_arr = np.unique(np.concatenate([np.geomspace(0.01, 0.25, 55), np.linspace(0.25, 1.00, 45)]))
    sig_arr = np.unique(np.concatenate([np.linspace(0.002, 0.05, 18), np.linspace(0.05, 0.20, 26), np.linspace(0.20, 0.45, 16)]))
    u_nodes = np.linspace(np.log10(10.0), np.log10(500.0), 81)

    model5 = SlabEquilibriumModel(seed_eV=5)
    weq5 = _precompute_weq_grid(model5, dloc_arr, g_arr, u_nodes)
    logL_5eV = _compute_loglike_cube(U_all, W_all, u_nodes, weq5, sig_arr)

    priors = ["fiducial", "log_g", "global_Cg"]
    results_json = {
        "sample_counts": sample_counts,
        "grid": {"d_loc": dloc_arr.tolist(), "g": g_arr.tolist(), "sigma_int": sig_arr.tolist()},
        "main_5eV": {},
        "cross_checks": {},
    }
    save_arrays = {"d_loc": dloc_arr, "g": g_arr, "sigma_int": sig_arr}

    for sname, sidx in subsamples.items():
        logL_sub = logL_5eV[sidx].sum(axis=0)
        results_json["main_5eV"][sname] = {}
        for pname in priors:
            res = _summarize_posterior(logL_sub, dloc_arr, g_arr, sig_arr, pname)
            key = f"{sname}__{pname}"
            save_arrays[f"pdf2d__{key}"] = res.pop("pdf_2d")
            save_arrays[f"pdffg__{key}"] = res.pop("pdf_floc_g")
            save_arrays[f"mass2d__{key}"] = res.pop("mass_2d")
            save_arrays[f"ms__{key}"] = res.pop("m_s")
            results_json["main_5eV"][sname][pname] = res

    # Cross-check 1: 10 eV seed
    model10 = SlabEquilibriumModel(seed_eV=10)
    weq10 = _precompute_weq_grid(model10, dloc_arr, g_arr, u_nodes)
    logL_10eV = _compute_loglike_cube(U_all, W_all, u_nodes, weq10, sig_arr)
    results_json["cross_checks"]["seed_10eV_fiducial"] = {}
    for sname, sidx in subsamples.items():
        res = _summarize_posterior(logL_10eV[sidx].sum(axis=0), dloc_arr, g_arr, sig_arr, "fiducial")
        save_arrays[f"pdf2d_10eV__{sname}"] = res.pop("pdf_2d")
        save_arrays[f"pdffg_10eV__{sname}"] = res.pop("pdf_floc_g")
        save_arrays[f"mass2d_10eV__{sname}"] = res.pop("mass_2d")
        save_arrays[f"ms_10eV__{sname}"] = res.pop("m_s")
        results_json["cross_checks"]["seed_10eV_fiducial"][sname] = res

    # Cross-check 2: Scheme B (2D Gaussian covariance in u-w)
    rng_b = np.random.default_rng(20261202)
    U_gauss = np.zeros_like(U_all)
    W_gauss = np.zeros_like(W_all)
    for i, m in enumerate(audit):
        draws = rng_b.multivariate_normal([m["mean_u"], m["mean_w"]], m["cov_uw"], size=U_all.shape[1])
        U_gauss[i], W_gauss[i] = draws[:, 0], draws[:, 1]
    logL_5eV_B = _compute_loglike_cube(U_gauss, W_gauss, u_nodes, weq5, sig_arr)
    results_json["cross_checks"]["scheme_B_2d_gaussian_fiducial"] = {}
    for sname, sidx in subsamples.items():
        res = _summarize_posterior(logL_5eV_B[sidx].sum(axis=0), dloc_arr, g_arr, sig_arr, "fiducial")
        for k_drop in ("pdf_2d", "pdf_floc_g", "mass_2d", "m_s"):
            res.pop(k_drop)
        results_json["cross_checks"]["scheme_B_2d_gaussian_fiducial"][sname] = res

    # Global C=g (f_glob, g) plane
    fglob_grid = np.linspace(0.02, 1.0, 99)
    g_fg_grid = np.unique(np.concatenate([np.geomspace(0.01, 0.25, 45), np.linspace(0.25, 1.0, 35)]))
    ltau_fine = np.linspace(model5.ltau[0], model5.ltau[-1], 240)
    UU, TT = np.meshgrid(u_nodes, ltau_fine, indexing="ij")
    A_tab, eta_tab, psc_tab, a_tab = model5.eval_fields(TT, UU)
    logA_tab = np.log(A_tab)
    th = (10.0 ** u_nodes) / 510.99895
    log10_ypt = np.log10(4.0 * th * (kn(3, 1.0 / th) / kn(2, 1.0 / th)))
    weq_fg = np.empty((len(fglob_grid), len(g_fg_grid), len(u_nodes)), dtype=np.float64)
    for ifg, fgl in enumerate(fglob_grid):
        for ig, g in enumerate(g_fg_grid):
            d_loc = g * (1.0 - fgl) / fgl
            diff = logA_tab - np.log((1.0 + psc_tab * d_loc) / (g * (1.0 - a_tab) * eta_tab + d_loc * (1.0 - g * a_tab * eta_tab * psc_tab)))
            pos = diff >= 0.0
            has_pos, has_neg = pos.any(axis=1), (~pos).any(axis=1)
            idx = np.argmax(pos, axis=1)
            for iu in range(len(u_nodes)):
                if has_pos[iu] and has_neg[iu]:
                    j = int(idx[iu])
                    lt_r = ltau_fine[0] if j == 0 else ltau_fine[j - 1] + (-diff[iu, j - 1] / (diff[iu, j] - diff[iu, j - 1])) * (ltau_fine[j] - ltau_fine[j - 1])
                elif not has_pos[iu]:
                    slope = (diff[iu, -1] - diff[iu, -5]) / (ltau_fine[-1] - ltau_fine[-5])
                    lt_r = ltau_fine[-1] - diff[iu, -1] / max(slope, 0.2)
                else:
                    slope = (diff[iu, 4] - diff[iu, 0]) / (ltau_fine[4] - ltau_fine[0])
                    lt_r = ltau_fine[0] - diff[iu, 0] / max(slope, 0.2)
                weq_fg[ifg, ig, iu] = lt_r + log10_ypt[iu]
    logL_fglob = _compute_loglike_cube(U_all, W_all, u_nodes, weq_fg, sig_arr)
    wf, wg2, ws = _trapz_weights(fglob_grid), _trapz_weights(g_fg_grid), _trapz_weights(sig_arr)
    save_arrays["fglob_grid"] = fglob_grid
    save_arrays["g_fg_grid"] = g_fg_grid
    results_json["global_Cg_fglob_plane"] = {}
    for sname, sidx in subsamples.items():
        lsub = logL_fglob[sidx].sum(axis=0)
        lm = lsub + np.log(wf)[:, None, None] + np.log(wg2)[None, :, None] + np.log(ws)[None, None, :]
        lz = float(logsumexp(lm))
        m2d = np.exp(lm - lz).sum(axis=2)
        p2d = m2d / (wf[:, None] * wg2[None, :])
        save_arrays[f"pdffglob__{sname}"] = p2d
        save_arrays[f"massfglob__{sname}"] = m2d
        results_json["global_Cg_fglob_plane"][sname] = {
            "f_glob_q": [round(x, 4) for x in _weighted_quantiles(fglob_grid, m2d.sum(axis=1))],
            "g_q": [round(x, 4) for x in _weighted_quantiles(g_fg_grid, m2d.sum(axis=0))],
            "levels": _credible_levels(p2d, m2d),
        }

    DERIVED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DERIVED / "hbm_2d_posteriors_v3_arrays.npz", **save_arrays)
    (DERIVED / "hbm_2d_posteriors_v3_summary.json").write_text(json.dumps(results_json, indent=2) + "\n")
    non_fid = results_json["main_5eV"]["strict_bls1_19"]["fiducial"]
    print(f"[2/3 HBM] Reproduced 3D-quadrature posteriors (N={sample_counts['all27']}, Strict Non-NLS1={sample_counts['strict_bls1_19']}: "
          f"d={non_fid['d_loc_q'][2]:.3f}, g={non_fid['g_q'][2]:.3f} <{non_fid['g_q'][4]:.3f}, sig={non_fid['sigma_int_dex_q'][2]:.3f} dex) "
          f"in {time.perf_counter()-t0:.2f}s -> {DERIVED}")
    return (sources, U_all, W_all, in_non & (~is_disp), dloc_arr, g_arr, sig_arr, results_json)


# ---------------------------------------------------------------------------
# Stage 3: Ionized ireflect vs neutral reflect sensitivity summary
# ---------------------------------------------------------------------------
def reproduce_ireflect(hbm_state=None) -> None:
    t0 = time.perf_counter()
    if hbm_state is None:
        sources, U_all, W_all, _, in_non, _, is_disp = _build_importance_samples()
        in_strict = in_non & (~is_disp)
        hbm_v3 = json.loads((DERIVED / "hbm_2d_posteriors_v3_summary.json").read_text())
        hbm_arr = np.load(DERIVED / "hbm_2d_posteriors_v3_arrays.npz")
        dloc_arr, g_arr, sig_arr = hbm_arr["d_loc"], hbm_arr["g"], hbm_arr["sigma_int"]
    else:
        sources, U_all, W_all, in_strict, dloc_arr, g_arr, sig_arr, hbm_v3 = hbm_state

    idx_non = np.where(in_strict)[0]
    m_base = SlabEquilibriumModel(seed_eV=5)

    # Compute empirical Strict Non-NLS1 ridge y and HBM median (d, g) dynamically
    sample_rows = list(csv.DictReader((DATA / "sample_classification_and_groups.csv").open()))
    strict_y = [float(r["y_slab"]) for r in sample_rows
                if (r.get("in_non_nls1") == "True") and (r.get("is_disputed_nls1") != "True")]
    y_ridge = float(np.mean(strict_y))
    ref_fid = hbm_v3["main_5eV"]["strict_bls1_19"]["fiducial"]
    ref_cg = hbm_v3["main_5eV"]["strict_bls1_19"]["global_Cg"]
    d_med = float(ref_fid["d_loc_q"][2])
    g_med = float(ref_fid["g_q"][2])

    kt_ridge = np.geomspace(15.0, 450.0, 80)
    tau_ridge = tau_for_y(kt_ridge, y_ridge)
    lk_r, lt_r = np.log10(kt_ridge), np.log10(tau_ridge)
    a_ref_ridge = np.clip(m_base._spl_a(lt_r, lk_r, grid=False), 0.0, 1.0)

    ref_curves = {
        lbl: np.array([m_base.solve_tau(k, d_v, g_v) for k in kt_ridge])
        for lbl, d_v, g_v in [("non_nls1_med", d_med, g_med), ("passive_g02", 0.0, 0.20), ("moderate_d05_g03", 0.5, 0.3)]
    }

    cases_meta = [
        ("xi10_T5p8e4", 5.8e4, 10.0),
        ("xi100_T5p8e4", 5.8e4, 100.0),
        ("xi100_T3e4", 3.0e4, 100.0),
        ("xi100_T3e5", 3.0e5, 100.0),
        ("xi100_T1e6", 1.0e6, 100.0),
        ("xi500_T5p8e4", 5.8e4, 500.0),
        ("xi1000_T5p8e4", 5.8e4, 1000.0),
    ]
    hbm_cases = {"xi100_T5p8e4", "xi100_T3e5", "xi100_T1e6", "xi1000_T5p8e4"}
    u_nodes = np.linspace(np.log10(10.0), np.log10(500.0), 81)

    summary = {
        "ridge_y_slab": round(y_ridge, 4),
        "ref_d_g_median": [round(d_med, 4), round(g_med, 4)],
        "ridge_kTe_range_keV": [15.0, 450.0],
        "n_non_nls1_hbm": int(len(idx_non)),
        "reflect_ridge_albedo": {
            "min": float(a_ref_ridge.min()),
            "median": float(np.median(a_ref_ridge)),
            "max": float(a_ref_ridge.max()),
        },
        "reflect_hbm_non_nls1": {
            "fiducial": {k: ref_fid[k] for k in ("d_loc_q", "g_q", "sigma_int_dex_q")},
            "global_Cg": {
                "d_loc_q": ref_cg["d_loc_q"],
                "g_q": ref_cg["g_q"],
                "sigma_int_dex_q": ref_cg["sigma_int_dex_q"],
                "f_glob_q": ref_cg["f_glob_upper_bound_q"],
            },
        },
        "cases": {},
    }

    for cname, t_k, xi_v in cases_meta:
        m_i = SlabEquilibriumModel(seed_eV=5, albedo_csv=RT_DIR / f"albedo_ireflect_{cname}_5eV_36x36.csv")
        a_i_ridge = np.clip(m_i._spl_a(lt_r, lk_r, grid=False), 0.0, 1.0)
        da = a_i_ridge - a_ref_ridge
        rel_1ma = ((1.0 - a_i_ridge) / (1.0 - a_ref_ridge) - 1.0) * 100.0

        eq_shifts = {}
        for lbl, d_v, g_v in [("non_nls1_med", d_med, g_med), ("passive_g02", 0.0, 0.20), ("moderate_d05_g03", 0.5, 0.3)]:
            ti = np.array([m_i.solve_tau(k, d_v, g_v) for k in kt_ridge])
            dlogt = np.log10(ti / ref_curves[lbl])
            eq_shifts[lbl] = {
                "max_abs_dlog10_tau": float(np.max(np.abs(dlogt))),
                "median_dlog10_tau": float(np.median(dlogt)),
                "max_pct_tau": float(np.max(np.abs(ti / ref_curves[lbl] - 1.0)) * 100.0),
            }

        entry = {
            "T_disc_K": t_k,
            "xi": xi_v,
            "ridge_albedo": {"min": float(a_i_ridge.min()), "median": float(np.median(a_i_ridge)), "max": float(a_i_ridge.max())},
            "ridge_delta_a": {"min": float(da.min()), "median": float(np.median(da)), "max": float(da.max())},
            "ridge_rel_change_1_minus_a_pct": {"min": float(rel_1ma.min()), "median": float(np.median(rel_1ma)), "max": float(rel_1ma.max())},
            "full_grid_max_abs_delta_a": float(np.max(np.abs(m_i.a - m_base.a))),
            "eq_curve_shifts": eq_shifts,
        }
        if cname in hbm_cases:
            weq_i = _precompute_weq_grid(m_i, dloc_arr, g_arr, u_nodes)
            logL_sum = _compute_loglike_cube(U_all[idx_non], W_all[idx_non], u_nodes, weq_i, sig_arr).sum(axis=0)
            p_fid = _summarize_posterior(logL_sum, dloc_arr, g_arr, sig_arr, "fiducial")
            p_cg = _summarize_posterior(logL_sum, dloc_arr, g_arr, sig_arr, "global_Cg")
            entry["hbm_non_nls1_fiducial"] = {k: p_fid[k] for k in ("d_loc_q", "g_q", "sigma_int_dex_q")}
            entry["hbm_non_nls1_global_Cg"] = {
                "d_loc_q": p_cg["d_loc_q"],
                "g_q": p_cg["g_q"],
                "sigma_int_dex_q": p_cg["sigma_int_dex_q"],
                "f_glob_q": p_cg["f_glob_upper_bound_q"],
            }
        summary["cases"][cname] = entry

    (DERIVED / "ireflect_sensitivity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[3/3 ireflect] Reproduced 7 ionized-albedo sensitivity checks (N_Non-NLS1={len(idx_non)}) in {time.perf_counter()-t0:.2f}s -> {DERIVED}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Regenerate all Python-derivable products in data/derived/ from upstream data/.")
    ap.add_argument("--only", choices=["contours", "hbm", "ireflect"], default=None, help="Run only one stage.")
    args = ap.parse_args()

    t_all = time.perf_counter()
    hbm_state = None
    if args.only in (None, "contours"):
        reproduce_contours()
    if args.only in (None, "hbm"):
        hbm_state = reproduce_hbm()
    if args.only in (None, "ireflect"):
        reproduce_ireflect(hbm_state=hbm_state)
    print(f"\nAll requested derived data regenerated cleanly in {time.perf_counter()-t_all:.2f}s.")


if __name__ == "__main__":
    main()
