#!/usr/bin/env python3
"""Reusable, idempotent synchronization pipeline merging the locked 27-source baseline
with completed fits and 2D contour surfaces from SilkRiver's extra13_20261207 campaign.

Usage:
    python3 manuscript_v3/scripts/sync_extra13_into_v3.py          # use local reproduction/extra13_sync
    python3 manuscript_v3/scripts/sync_extra13_into_v3.py --pull   # pull fresh JSONs from SilkRiver first

Outputs (all in manuscript_v3/data/, sample-size-agnostic and future-proof as 39 -> 40):
  - sample_classification_and_groups.csv
  - contours_1sigma_sources.json
  - contours_1sigma_summary.csv
  - all_2d_chi2_grids.json.gz
  - all_2d_likelihood_samples.npz
  - all_2d_likelihood_audit.json
  - sources_broadband_ratios.json
  - extra13_sync_manifest.json
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.tri import Triangulation
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from scipy.special import kn

ROOT = Path(__file__).resolve().parents[2]
BASE27 = ROOT / "manuscript_v3/data/baseline_27sources"
SYNC_DIR = ROOT / "reproduction/extra13_sync"
OUT_DIR = ROOT / "manuscript_v3/data"
CONT_FIG_DIR = ROOT / "manuscript_v3/figures/contours_1sigma"

# Confirmed optical taxonomy from reproduction/classification_audit_20261120/audit_extra13_NLS1_CLAGN_zh.md
EXTRA13_AUDIT = {
    "2MASX J19373299-0613046": dict(
        optical_subtype="NLS1", class_detail="Core_NLS1", clagn_status="None",
        in_non_nls1=False, in_core_nls1=True, is_disputed_nls1=False,
    ),
    "MCG -06-30-015": dict(
        optical_subtype="NLS1 (boundary Sy 1.2)", class_detail="Core_NLS1", clagn_status="Unverified_J20_tag",
        in_non_nls1=False, in_core_nls1=True, is_disputed_nls1=False,
    ),
    "NGC 3516": dict(
        optical_subtype="Sy 1 <-> Sy 1.9/2", class_detail="BLS1_CLAGN", clagn_status="Confirmed_optical_CLAGN",
        in_non_nls1=True, in_core_nls1=False, is_disputed_nls1=False,
    ),
    "NGC 2992": dict(
        optical_subtype="Sy 1.5-1.9 <-> Sy 2", class_detail="BLS1_CLAGN", clagn_status="Confirmed_optical_CLAGN",
        in_non_nls1=True, in_core_nls1=False, is_disputed_nls1=False,
    ),
    "HE 1136-2304": dict(
        optical_subtype="Sy 1.95 -> Sy 1.5 (2014)", class_detail="BLS1_CLAGN", clagn_status="Confirmed_optical_CLAGN",
        in_non_nls1=True, in_core_nls1=False, is_disputed_nls1=False,
    ),
    "NGC 5273": dict(
        optical_subtype="Sy 1 <-> Sy 1.8/1.9", class_detail="BLS1_CLAGN", clagn_status="Confirmed_optical_CLAGN",
        in_non_nls1=True, in_core_nls1=False, is_disputed_nls1=False,
    ),
    "ESO 362-18": dict(
        optical_subtype="Sy 1.5 (BLS1)", class_detail="BLS1_Xray_obscuring_wind", clagn_status="Obscuration_CL_AG14",
        in_non_nls1=True, in_core_nls1=False, is_disputed_nls1=False,
    ),
    "NGC 7314": dict(
        optical_subtype="Sy 1.9 (obscured NLS1 cand.)", class_detail="Disputed_NLS1", clagn_status="Candidate_CLAGN",
        in_non_nls1=True, in_core_nls1=False, is_disputed_nls1=True,
    ),
    "Mrk 841": dict(
        optical_subtype="Sy 1.5 (BLS1)", class_detail="Pure_BLS1", clagn_status="Mild_state_change_M23",
        in_non_nls1=True, in_core_nls1=False, is_disputed_nls1=False,
    ),
    "MCG +08-11-011": dict(
        optical_subtype="Sy 1.5 (BLS1)", class_detail="Pure_BLS1", clagn_status="None",
        in_non_nls1=True, in_core_nls1=False, is_disputed_nls1=False,
    ),
    "ESO 141- G 055": dict(
        optical_subtype="Sy 1.0 (bare BLS1)", class_detail="Pure_BLS1", clagn_status="None",
        in_non_nls1=True, in_core_nls1=False, is_disputed_nls1=False,
    ),
    "WKK 1263": dict(
        optical_subtype="Sy 1.5 (BLS1)", class_detail="Pure_BLS1", clagn_status="None",
        in_non_nls1=True, in_core_nls1=False, is_disputed_nls1=False,
    ),
    "AX J1737.4-2907": dict(
        optical_subtype="Sy 1.9 (BLS1)", class_detail="Pure_BLS1", clagn_status="None",
        in_non_nls1=True, in_core_nls1=False, is_disputed_nls1=False,
    ),
}


def y_slab(kTe, tau):
    kTe = np.asarray(kTe, dtype=float)
    tau = np.asarray(tau, dtype=float)
    th = kTe / 510.99895
    return 4.0 * th * tau * (kn(3, 1.0 / th) / kn(2, 1.0 / th))


def safe_dir_name(idx: int, src: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._+-]+", "_", src.strip()).strip("_")
    return f"{idx:02d}_{s}"


def group_short_label(in_core_nls1: bool, is_disputed: bool) -> str:
    if in_core_nls1:
        return "Core NLS1"
    if is_disputed:
        return "Disputed NLS1/BLS1"
    return "Strict BLS1"


def polygon_log_moments_multi(polys_lin: list[np.ndarray]) -> dict:
    """Exact area-weighted uniform-interior 2D moments in (log10 kTe, log10 tau) via Green's theorem."""
    tot_area = 0.0
    sum_cx = 0.0
    sum_cy = 0.0
    poly_data = []
    for poly_lin in polys_lin:
        u = np.log10(poly_lin[:, 0])
        v = np.log10(poly_lin[:, 1])
        if u[0] != u[-1] or v[0] != v[-1]:
            u = np.append(u, u[0])
            v = np.append(v, v[0])
        x0, y0, x1, y1 = u[:-1], v[:-1], u[1:], v[1:]
        cross = x0 * y1 - x1 * y0
        area = 0.5 * float(np.sum(cross))
        if area < 0:
            u, v = u[::-1], v[::-1]
            x0, y0, x1, y1 = u[:-1], v[:-1], u[1:], v[1:]
            cross = x0 * y1 - x1 * y0
            area = 0.5 * float(np.sum(cross))
        if area <= 0:
            continue
        cx = float(np.sum((x0 + x1) * cross) / (6.0 * area))
        cy = float(np.sum((y0 + y1) * cross) / (6.0 * area))
        tot_area += area
        sum_cx += area * cx
        sum_cy += area * cy
        poly_data.append((x0, y0, x1, y1, cross, area))
    cx_all = sum_cx / tot_area
    cy_all = sum_cy / tot_area
    ixx = iyy = ixy = 0.0
    for x0, y0, x1, y1, cross, area in poly_data:
        dx0, dy0 = x0 - cx_all, y0 - cy_all
        dx1, dy1 = x1 - cx_all, y1 - cy_all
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
    }


def extract_closed_contour_from_extra_dir(cdir: Path, best_kTe: float, best_tau: float, best_chi2: float):
    """Gather all (kTe, tau, chi2) grid points from an extra13 contours_2d/{idx} directory
    that has a completed surface*.json, and extract closed Delta-chi2 = 2.30 polygons."""
    surf_file = None
    for cand in ["surface_refined2.json", "surface_refined.json", "surface.json"]:
        if (cdir / cand).exists():
            surf_file = cdir / cand
            break
    if surf_file is None:
        return None

    pts_map: dict[tuple[float, float], float] = {(round(best_kTe, 6), round(best_tau, 8)): best_chi2}
    for stg in ["coarse", "fine", "refine", "refine2"]:
        for jf in sorted(cdir.glob(f"{stg}_*.json")):
            d = json.loads(jf.read_text())
            kv = float(d["kTe"])
            for tv, cv in zip(d.get("tau", []), d.get("chi2", [])):
                if cv is None or not np.isfinite(cv):
                    continue
                key = (round(kv, 6), round(float(tv), 8))
                if key not in pts_map or float(cv) < pts_map[key]:
                    pts_map[key] = float(cv)

    arr = np.array([[k, t, c] for (k, t), c in pts_map.items()], dtype=float)
    min_c2 = float(arr[:, 2].min())
    dchi = np.maximum(0.0, arr[:, 2] - min_c2)
    lk = np.log10(arr[:, 0])
    lt = np.log10(arr[:, 1])

    tri = Triangulation(lk, lt)
    fig, ax = plt.subplots()
    cs = ax.tricontour(tri, dchi, levels=[2.30])
    segs = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig)

    polys_lin = []
    closed_flags = []
    for s in segs:
        if len(s) < 5:
            continue
        is_c = bool(np.hypot(*(s[0] - s[-1])) < 1e-4)
        closed_flags.append(is_c)
        lin = np.column_stack([10.0 ** s[:, 0], 10.0 ** s[:, 1]])
        polys_lin.append(lin)

    if not polys_lin or not all(closed_flags):
        return None

    best_pt = np.array([math.log10(best_kTe), math.log10(best_tau)])
    inside_best = any(
        MplPath(np.column_stack([np.log10(p[:, 0]), np.log10(p[:, 1])])).contains_point(best_pt)
        for p in polys_lin
    )
    all_v = np.vstack(polys_lin)
    ys_v = y_slab(all_v[:, 0], all_v[:, 1])
    best_y = float(y_slab(best_kTe, best_tau))
    bounds = {
        "kTe_lo": round(float(all_v[:, 0].min()), 4),
        "kTe_hi": round(float(all_v[:, 0].max()), 4),
        "kTe_err_minus": round(float(best_kTe - all_v[:, 0].min()), 4),
        "kTe_err_plus": round(float(all_v[:, 0].max() - best_kTe), 4),
        "tau_lo": round(float(all_v[:, 1].min()), 6),
        "tau_hi": round(float(all_v[:, 1].max()), 6),
        "tau_err_minus": round(float(best_tau - all_v[:, 1].min()), 6),
        "tau_err_plus": round(float(all_v[:, 1].max() - best_tau), 6),
        "y_lo": round(float(ys_v.min()), 5),
        "y_hi": round(float(ys_v.max()), 5),
        "y_err_minus": round(float(best_y - ys_v.min()), 5),
        "y_err_plus": round(float(ys_v.max() - best_y), 5),
    }
    moments = polygon_log_moments_multi(polys_lin)
    grid_pts = [[round(float(k), 5), round(float(t), 7), round(float(dc), 5)]
                for k, t, dc in zip(arr[:, 0], arr[:, 1], dchi)]
    return {
        "surf_file": surf_file.name,
        "polys_lin": [[[round(float(x), 5), round(float(y), 6)] for x, y in p] for p in polys_lin],
        "n_polygons": len(polys_lin),
        "n_vertices": int(sum(len(p) for p in polys_lin)),
        "n_grid_points": len(arr),
        "best_fit_strictly_inside": bool(inside_best),
        "bounds_1sigma": bounds,
        "polygon_moments": moments,
        "grid_points": grid_pts,
    }


def fit_quadratic_wall(u, w, dchi, u0, w0):
    sel = (dchi > 0.05) & (dchi <= 8.0)
    if sel.sum() < 12:
        sel = (dchi > 0.01) & (dchi <= np.percentile(dchi, 50))
    du = u[sel] - u0
    dw = w[sel] - w0
    y = dchi[sel]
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


def build_2d_likelihood_samples_for_grid(name: str, grid_entry: dict, n_samples: int = 2000, seed: int = 20261208):
    """Exact same 2D profile-likelihood importance sampler as build_2d_likelihood_samples.py."""
    rng = np.random.default_rng(seed)
    pts = np.asarray(grid_entry["points"], dtype=float)
    kTe, tau, dchi = pts[:, 0], pts[:, 1], np.maximum(0.0, pts[:, 2])
    ys = y_slab(kTe, tau)
    u = np.log10(kTe)
    w = np.log10(ys)
    imin = int(np.argmin(dchi))
    u0, w0 = float(u[imin]), float(w[imin])

    in1 = dchi <= 2.30
    su = max(float(0.5 * (u[in1].max() - u[in1].min())) if in1.sum() >= 3 else 0.05, 0.005)
    sw = max(float(0.5 * (w[in1].max() - w[in1].min())) if in1.sum() >= 3 else 0.02, 0.003)
    M_wall = fit_quadratic_wall(u, w, dchi, u0, w0)

    un = (u - u0) / su
    wn = (w - w0) / sw
    interp = LinearNDInterpolator(np.column_stack([un, wn]), dchi)
    hull_tree = cKDTree(np.column_stack([un, wn]))

    in3 = dchi <= 9.21
    u_lo = min(float(u[in3].min()) if in3.sum() >= 3 else u0 - 3 * su, u0 - 4.5 * su)
    u_hi = max(float(u[in3].max()) if in3.sum() >= 3 else u0 + 3 * su, u0 + 4.5 * su)
    w_lo = min(float(w[in3].min()) if in3.sum() >= 3 else w0 - 3 * sw, w0 - 4.5 * sw)
    w_hi = max(float(w[in3].max()) if in3.sum() >= 3 else w0 + 3 * sw, w0 + 4.5 * sw)

    nu, nw = 140, 140
    ug = np.linspace(u_lo, u_hi, nu)
    wg = np.linspace(w_lo, w_hi, nw)
    UU, WW = np.meshgrid(ug, wg, indexing="ij")
    UN = (UU - u0) / su
    WN = (WW - w0) / sw

    dc_grid = interp(UN, WN)
    outside = np.isnan(dc_grid)
    if np.any(outside):
        du_o = UU[outside] - u0
        dw_o = WW[outside] - w0
        q_o = M_wall[0, 0] * du_o**2 + 2.0 * M_wall[0, 1] * du_o * dw_o + M_wall[1, 1] * dw_o**2
        _, nn_idx = hull_tree.query(np.column_stack([UN[outside], WN[outside]]))
        dc_grid[outside] = np.maximum(q_o, dchi[nn_idx])

    dc_grid = np.maximum(0.0, dc_grid)
    dc_grid -= dc_grid.min()
    logw = -0.5 * dc_grid
    logw -= logw.max()
    prob = np.exp(logw)
    prob /= float(prob.sum())
    outside_mass = float(prob[outside].sum())

    flat_p = prob.ravel()
    cdf = np.cumsum(flat_p)
    cdf[-1] = 1.0
    # Stratified systematic draws with sub-cell jitter
    u_draws = (np.arange(n_samples) + rng.random(n_samples)) / n_samples
    idx_flat = np.searchsorted(cdf, u_draws)
    iu_s, iw_s = np.unravel_index(idx_flat, (nu, nw))
    du_cell = ug[1] - ug[0]
    dw_cell = wg[1] - wg[0]
    u_s = ug[iu_s] + (rng.random(n_samples) - 0.5) * du_cell
    w_s = wg[iw_s] + (rng.random(n_samples) - 0.5) * dw_cell
    cov_uw = np.cov(np.vstack([u_s, w_s]))
    return u_s, w_s, {
        "source": name,
        "u0": round(u0, 5),
        "w0": round(w0, 5),
        "mean_u": float(u_s.mean()),
        "mean_w": float(w_s.mean()),
        "cov_uw": cov_uw.tolist(),
        "u_std": round(float(u_s.std()), 5),
        "w_std": round(float(w_s.std()), 5),
        "rho_uw": round(float(np.corrcoef(u_s, w_s)[0, 1]), 5),
        "outside_mass": round(outside_mass, 5),
        "n_grid_points": int(len(pts)),
    }


def pull_from_silkriver():
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    cmd = (
        "ssh SilkRiver 'cd /public/home/xuhaichao/agn-sample-20261102/extra13_20261207 && "
        "tar czf - sources13.json tasks13.json extra12_broadband_ratios.json "
        "fits_bat157m/*/comp/result.json fits_bat157m/4/comp/seed_*/checkpoint.json contours_2d/*/*.json 2>/dev/null' "
        f"| tar xzf - -C {SYNC_DIR}"
    )
    print("Pulling fresh extra13 JSONs from SilkRiver...")
    subprocess.run(cmd, shell=True, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", action="store_true", help="Pull fresh JSONs from SilkRiver before syncing")
    args = ap.parse_args()
    if args.pull:
        pull_from_silkriver()

    # 1. Load frozen 27-source baseline
    base_sample = list(csv.DictReader((BASE27 / "sample27_classification_and_groups.csv").open()))
    base_cont_json = json.loads((BASE27 / "contours_1sigma_27sources.json").read_text())
    base_cont_by_src = {x["source"]: x for x in base_cont_json["sources"]}
    base_cont_csv = {r["source"]: r for r in csv.DictReader((BASE27 / "contours_1sigma_summary.csv").open())}
    with gzip.open(BASE27 / "all27_2d_chi2_grids.json.gz", "rt") as f:
        base_grids = json.load(f)["sources"]
    base_bb = json.loads((BASE27 / "sources27_broadband_ratios.json").read_text())

    # Load existing 27-source HBM likelihood samples so those 27 are bit-for-bit preserved
    npz27 = np.load(ROOT / "reproduction/dloc_g_posterior_20261202/all27_2d_likelihood_samples.npz", allow_pickle=True)
    audit27 = json.loads((ROOT / "reproduction/dloc_g_posterior_20261202/all27_2d_likelihood_audit.json").read_text())
    lik27_by_src = {}
    for i, sname in enumerate(list(npz27["sources"])):
        lik27_by_src[str(sname)] = (npz27["U"][i], npz27["W"][i])
    audit27_by_src = {x["source"]: x for x in (audit27 if isinstance(audit27, list) else audit27.get("sources", []))}

    # 2. Load extra13 sync metadata & converged fits
    s13 = json.loads((SYNC_DIR / "sources13.json").read_text())
    t13 = {x["index"]: x for x in json.loads((SYNC_DIR / "tasks13.json").read_text())}
    extra_bb_path = SYNC_DIR / "extra12_broadband_ratios.json"
    extra_bb = json.loads(extra_bb_path.read_text()) if extra_bb_path.exists() else {"fixed_5eV": [], "ssd_kTbb": []}
    extra_bb5_by_src = {x["source"]: x for x in extra_bb.get("fixed_5eV", [])}
    extra_bbssd_by_src = {x["source"]: x for x in extra_bb.get("ssd_kTbb", [])}

    # Build unified source records
    merged_rows = []
    for r in base_sample:
        row = dict(r)
        row["in_all"] = "True"
        row["in_non_nls1"] = row["in_non_nls1_22"]
        row["in_core_nls1"] = row["in_core_nls1_5"]
        row["has_2d_contour"] = "True"
        row["contour_status"] = "closed_refined"
        row["sample_batch"] = "original_27"
        merged_rows.append(row)

    extra_synced = []
    extra_pending_fit = []
    extra_contour_complete = []
    extra_contour_pending = []
    extra_cont_entries = {}
    extra_grid_entries = {}
    extra_alerts = []

    for sr in s13:
        idx13 = sr["index"]
        name = sr["source"]
        rp = SYNC_DIR / "fits_bat157m" / str(idx13) / "comp" / "result.json"
        if not rp.exists():
            extra_pending_fit.append(name)
            continue
        res = json.loads(rp.read_text())
        aud = EXTRA13_AUDIT[name]
        kTe = float(res["kTe"])
        tau = float(res["tau"])
        yv = float(y_slab(kTe, tau))
        chi2 = float(res["stat"])
        dof = int(res["dof"])
        c_bat = float(res.get("C_BAT", np.nan))

        eps = t13[idx13]["epochs"]
        n_ep = len(eps)
        n_nu = sum(1 for e in eps if any("nustar" in str(x).lower() for x in (e if isinstance(e, list) else e.values())))
        n_xm = sum(1 for e in eps if any("xmm" in str(x).lower() for x in (e if isinstance(e, list) else e.values())))
        n_su = sum(1 for e in eps if any("suzaku" in str(x).lower() for x in (e if isinstance(e, list) else e.values())))

        cdir = SYNC_DIR / "contours_2d" / str(idx13)
        # Check for deeper minimum alert on any scanned slices
        if cdir.exists():
            min_slice_c2 = chi2
            min_slice_info = None
            for jf in sorted(cdir.glob("*.json")):
                if jf.name in ("validated.json", "surface.json", "surface_refined.json", "surface_refined2.json"):
                    continue
                d = json.loads(jf.read_text())
                kv = float(d["kTe"])
                for tv, cv in zip(d.get("tau", []), d.get("chi2", [])):
                    if cv is not None and np.isfinite(cv) and float(cv) < min_slice_c2:
                        min_slice_c2 = float(cv)
                        min_slice_info = (kv, float(tv), float(cv), jf.name)
            if min_slice_info and (chi2 - min_slice_c2) > 2.0:
                extra_alerts.append({
                    "source": name,
                    "extra_index": idx13,
                    "result_chi2": round(chi2, 2),
                    "grid_min_chi2": round(min_slice_c2, 2),
                    "delta_chi2": round(min_slice_c2 - chi2, 2),
                    "grid_min_kTe": round(min_slice_info[0], 2),
                    "grid_min_tau": round(min_slice_info[1], 5),
                    "grid_min_y": round(float(y_slab(min_slice_info[0], min_slice_info[1])), 4),
                    "slice_file": min_slice_info[3],
                })

        c_ext = extract_closed_contour_from_extra_dir(cdir, kTe, tau, chi2) if cdir.exists() else None
        has_cont = c_ext is not None
        if has_cont:
            extra_contour_complete.append(name)
            extra_cont_entries[name] = c_ext
            extra_grid_entries[name] = {
                "acc_key": name,
                "best_kTe": kTe,
                "best_tau": tau,
                "best_y_slab": round(yv, 5),
                "chi2_locked": round(chi2, 5),
                "dof": dof,
                "n_grid_points": c_ext["n_grid_points"],
                "points": c_ext["grid_points"],
            }
        else:
            extra_contour_pending.append(name)

        extra_synced.append(name)
        merged_rows.append({
            "index": -1,  # assigned after alphabetical sort
            "source": name,
            "bass_id": str(sr["bass_id"]),
            "bass_seyfert": str(sr["bass_seyfert"]),
            "z": f"{float(sr['z']):.6f}",
            "logMBH": f"{float(sr['logMBH']):.2f}",
            "logEdd": f"{float(sr['logEdd']):.2f}",
            "logNH": f"{float(sr['logNH']):.2f}",
            "NH_status": str(sr["NH_status"]),
            "fpma_snr_10_78": f"{float(sr['fpma_snr_10_78']):.1f}",
            "n_epochs": str(n_ep),
            "n_nustar": str(n_nu),
            "n_xmm": str(n_xm),
            "n_suzaku": str(n_su),
            "bat_157m": "Yes",
            "optical_subtype": aud["optical_subtype"],
            "class_detail": aud["class_detail"],
            "clagn_status": aud["clagn_status"],
            "in_all27": "False",
            "in_non_nls1_22": str(aud["in_non_nls1"]),
            "in_strict_bls1_19": str(aud["in_non_nls1"] and not aud["is_disputed_nls1"]),
            "in_core_nls1_5": str(aud["in_core_nls1"]),
            "is_disputed_nls1": str(aud["is_disputed_nls1"]),
            "in_all": "True",
            "in_non_nls1": str(aud["in_non_nls1"]),
            "in_core_nls1": str(aud["in_core_nls1"]),
            "has_2d_contour": str(has_cont),
            "contour_status": "closed_refined" if has_cont else "pending_2d_scan",
            "sample_batch": "extra_13",
            "kTe_keV": f"{kTe:.4f}",
            "tau_T": f"{tau:.6f}",
            "y_slab": f"{yv:.5f}",
            "chi2": f"{chi2:.4f}",
            "dof": str(dof),
            "chi2_red": f"{chi2 / dof:.4f}",
            "C_BAT": f"{c_bat:.4f}",
        })

    # Sort alphabetically by source name for clean table/plot ordering
    merged_rows.sort(key=lambda r: r["source"].lower())
    for i, r in enumerate(merged_rows):
        r["index"] = str(i)

    # 3. Write sample_classification_and_groups.csv
    fieldnames = [
        "index", "source", "bass_id", "bass_seyfert", "z", "logMBH", "logEdd", "logNH", "NH_status",
        "fpma_snr_10_78", "n_epochs", "n_nustar", "n_xmm", "n_suzaku", "bat_157m",
        "optical_subtype", "class_detail", "clagn_status",
        "in_all", "in_non_nls1", "in_core_nls1", "is_disputed_nls1",
        "has_2d_contour", "contour_status", "sample_batch",
        "in_all27", "in_non_nls1_22", "in_strict_bls1_19", "in_core_nls1_5",
        "kTe_keV", "tau_T", "y_slab", "chi2", "dof", "chi2_red", "C_BAT",
    ]
    sample_out = OUT_DIR / "sample_classification_and_groups.csv"
    with sample_out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(merged_rows)

    # 4. Write contours_1sigma_sources.json, contours_1sigma_summary.csv, all_2d_chi2_grids.json.gz
    cont_sources_list = []
    cont_summary_rows = []
    merged_grids = {}
    lik_sources = []
    lik_u = []
    lik_w = []
    lik_in_non = []
    lik_in_core = []
    lik_is_disp = []
    lik_audit_list = []

    for i, r in enumerate(merged_rows):
        name = r["source"]
        kTe = float(r["kTe_keV"])
        tau = float(r["tau_T"])
        yv = float(r["y_slab"])
        chi2 = float(r["chi2"])
        dof = int(r["dof"])
        in_core = r["in_core_nls1"] == "True"
        in_non = r["in_non_nls1"] == "True"
        is_disp = r["is_disputed_nls1"] == "True"
        gshort = group_short_label(in_core, is_disp)

        if name in base_cont_by_src:
            entry = dict(base_cont_by_src[name])
            entry["index"] = i
            entry["has_2d_contour"] = True
            entry["contour_status"] = "closed_refined"
            entry["sample_batch"] = "original_27"
            cont_sources_list.append(entry)

            sr_c = dict(base_cont_csv[name])
            sr_c["index"] = str(i)
            sr_c["has_2d_contour"] = "True"
            sr_c["contour_status"] = "closed_refined"
            cont_summary_rows.append(sr_c)

            g_ent = dict(base_grids[name])
            g_ent["index"] = i
            merged_grids[name] = g_ent

            u_s, w_s = lik27_by_src[name]
            lik_sources.append(name)
            lik_u.append(u_s)
            lik_w.append(w_s)
            lik_in_non.append(in_non)
            lik_in_core.append(in_core)
            lik_is_disp.append(is_disp)
            if name in audit27_by_src:
                lik_audit_list.append(audit27_by_src[name])
        elif name in extra_cont_entries:
            c_ext = extra_cont_entries[name]
            entry = {
                "index": i,
                "source": name,
                "acc_key": name,
                "dir_name": safe_dir_name(i, name),
                "group_short": gshort,
                "best_kTe": round(kTe, 5),
                "best_tau": round(tau, 6),
                "best_y_slab": round(yv, 5),
                "chi2": round(chi2, 5),
                "dof": dof,
                "delta_chi2_level": 2.3,
                "confidence": "68.3% (2D 1-sigma)",
                "closed": True,
                "has_2d_contour": True,
                "contour_status": "closed_refined",
                "sample_batch": "extra_13",
                "best_fit_strictly_inside": c_ext["best_fit_strictly_inside"],
                "n_polygons": c_ext["n_polygons"],
                "n_vertices": c_ext["n_vertices"],
                "n_grid_points": c_ext["n_grid_points"],
                "bounds_1sigma": c_ext["bounds_1sigma"],
                "polygon_moments": c_ext["polygon_moments"],
                "polygons_kTe_tau": c_ext["polys_lin"],
            }
            cont_sources_list.append(entry)

            b = c_ext["bounds_1sigma"]
            m = c_ext["polygon_moments"]
            cont_summary_rows.append({
                "index": str(i),
                "source": name,
                "group": gshort,
                "has_2d_contour": "True",
                "contour_status": "closed_refined",
                "kTe_keV": f"{kTe:.2f}",
                "kTe_lo": f"{b['kTe_lo']:.2f}",
                "kTe_hi": f"{b['kTe_hi']:.2f}",
                "kTe_err_minus": f"{b['kTe_err_minus']:.2f}",
                "kTe_err_plus": f"{b['kTe_err_plus']:.2f}",
                "tau_T": f"{tau:.4f}",
                "tau_lo": f"{b['tau_lo']:.4f}",
                "tau_hi": f"{b['tau_hi']:.4f}",
                "tau_err_minus": f"{b['tau_err_minus']:.4f}",
                "tau_err_plus": f"{b['tau_err_plus']:.4f}",
                "y_slab": f"{yv:.4f}",
                "y_lo": f"{b['y_lo']:.4f}",
                "y_hi": f"{b['y_hi']:.4f}",
                "y_err_minus": f"{b['y_err_minus']:.4f}",
                "y_err_plus": f"{b['y_err_plus']:.4f}",
                "rho_logkTe_logtau": f"{m['rho_logkTe_logtau']:.4f}",
                "n_vertices": str(c_ext["n_vertices"]),
                "n_grid_points": str(c_ext["n_grid_points"]),
                "chi2": f"{chi2:.2f}",
                "dof": str(dof),
            })

            g_ent = dict(extra_grid_entries[name])
            g_ent["index"] = i
            merged_grids[name] = g_ent

            u_s, w_s, aud_lik = build_2d_likelihood_samples_for_grid(name, g_ent, n_samples=2000, seed=20261208 + i)
            lik_sources.append(name)
            lik_u.append(u_s)
            lik_w.append(w_s)
            lik_in_non.append(in_non)
            lik_in_core.append(in_core)
            lik_is_disp.append(is_disp)
            lik_audit_list.append(aud_lik)
        else:
            # Converged best fit, 2D contour scan still running on SilkRiver
            entry = {
                "index": i,
                "source": name,
                "acc_key": name,
                "dir_name": safe_dir_name(i, name),
                "group_short": gshort,
                "best_kTe": round(kTe, 5),
                "best_tau": round(tau, 6),
                "best_y_slab": round(yv, 5),
                "chi2": round(chi2, 5),
                "dof": dof,
                "delta_chi2_level": 2.3,
                "confidence": "pending_2d_scan",
                "closed": False,
                "has_2d_contour": False,
                "contour_status": "pending_2d_scan",
                "sample_batch": "extra_13",
                "best_fit_strictly_inside": False,
                "n_polygons": 0,
                "n_vertices": 0,
                "n_grid_points": 0,
                "bounds_1sigma": None,
                "polygon_moments": None,
                "polygons_kTe_tau": [],
            }
            cont_sources_list.append(entry)
            cont_summary_rows.append({
                "index": str(i),
                "source": name,
                "group": gshort,
                "has_2d_contour": "False",
                "contour_status": "pending_2d_scan",
                "kTe_keV": f"{kTe:.2f}",
                "kTe_lo": "", "kTe_hi": "", "kTe_err_minus": "", "kTe_err_plus": "",
                "tau_T": f"{tau:.4f}",
                "tau_lo": "", "tau_hi": "", "tau_err_minus": "", "tau_err_plus": "",
                "y_slab": f"{yv:.4f}",
                "y_lo": "", "y_hi": "", "y_err_minus": "", "y_err_plus": "",
                "rho_logkTe_logtau": "",
                "n_vertices": "0", "n_grid_points": "0",
                "chi2": f"{chi2:.2f}", "dof": str(dof),
            })

    n_total = len(merged_rows)
    n_closed = sum(1 for x in cont_sources_list if x["has_2d_contour"])
    n_pending = n_total - n_closed

    (OUT_DIR / "contours_1sigma_sources.json").write_text(json.dumps({
        "description": (
            f"Unified {n_total}-source primary Seyfert 1 coronal contours (27 original + {len(extra_synced)} synced extra13): "
            f"{n_closed} closed 2D 1-sigma contours and {n_pending} converged best-fit points pending 2D grid completion."
        ),
        "n_sources": n_total,
        "n_closed_contours": n_closed,
        "n_pending_contours": n_pending,
        "all_closed": (n_pending == 0),
        "all_best_fits_inside": all(x["best_fit_strictly_inside"] for x in cont_sources_list if x["has_2d_contour"]),
        "sources": cont_sources_list,
    }, indent=2))

    cont_csv_fields = [
        "index", "source", "group", "has_2d_contour", "contour_status",
        "kTe_keV", "kTe_lo", "kTe_hi", "kTe_err_minus", "kTe_err_plus",
        "tau_T", "tau_lo", "tau_hi", "tau_err_minus", "tau_err_plus",
        "y_slab", "y_lo", "y_hi", "y_err_minus", "y_err_plus",
        "rho_logkTe_logtau", "n_vertices", "n_grid_points", "chi2", "dof",
    ]
    with (OUT_DIR / "contours_1sigma_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cont_csv_fields)
        w.writeheader()
        w.writerows(cont_summary_rows)

    with gzip.open(OUT_DIR / "all_2d_chi2_grids.json.gz", "wt") as f:
        json.dump({
            "description": f"Full 2D Delta-chi2 grids for all {n_closed} contour-complete primary Seyfert 1 AGNs.",
            "n_sources": n_closed,
            "sources": merged_grids,
        }, f)

    lik_classes = [
        "NLS1" if c else ("Disputed" if d else "BLS1")
        for c, d in zip(lik_in_core, lik_is_disp)
    ]
    np.savez_compressed(
        OUT_DIR / "all_2d_likelihood_samples.npz",
        sources=np.array(lik_sources, dtype=object),
        classes=np.array(lik_classes, dtype=object),
        U=np.asarray(lik_u, dtype=np.float64),
        W=np.asarray(lik_w, dtype=np.float64),
        u_samples=np.asarray(lik_u, dtype=np.float64),
        w_samples=np.asarray(lik_w, dtype=np.float64),
        in_non_nls1=np.asarray(lik_in_non, dtype=bool),
        in_core_nls1=np.asarray(lik_in_core, dtype=bool),
        is_disputed_nls1=np.asarray(lik_is_disp, dtype=bool),
    )
    (OUT_DIR / "all_2d_likelihood_audit.json").write_text(json.dumps(lik_audit_list, indent=2))

    # 5. Merge broadband ratios (exact compPSc + reflect for 27 + synced extra)
    merged_bb = {"fixed_5eV": [], "ssd_kTbb": []}
    base_bb5 = {x["source"]: x for x in base_bb["fixed_5eV"]}
    base_bbssd = {x["source"]: x for x in base_bb["ssd_kTbb"]}
    for r in merged_rows:
        name = r["source"]
        if name in base_bb5:
            merged_bb["fixed_5eV"].append(base_bb5[name])
            merged_bb["ssd_kTbb"].append(base_bbssd[name])
        elif name in extra_bb5_by_src:
            merged_bb["fixed_5eV"].append(extra_bb5_by_src[name])
            merged_bb["ssd_kTbb"].append(extra_bbssd_by_src[name])
    (OUT_DIR / "sources_broadband_ratios.json").write_text(json.dumps(merged_bb, indent=2))

    # 6. Write sync manifest
    manifest = {
        "synced_utc": datetime.now(timezone.utc).isoformat(),
        "n_total": n_total,
        "n_original": 27,
        "n_extra_synced": len(extra_synced),
        "n_extra_pending_fit": len(extra_pending_fit),
        "extra_pending_fit": extra_pending_fit,
        "n_closed_2d_contours": n_closed,
        "n_pending_2d_contours": n_pending,
        "extra_contour_complete": extra_contour_complete,
        "extra_contour_pending": extra_contour_pending,
        "counts_all": {
            "All": n_total,
            "Non_NLS1": sum(1 for r in merged_rows if r["in_non_nls1"] == "True"),
            "Core_NLS1": sum(1 for r in merged_rows if r["in_core_nls1"] == "True"),
            "Confirmed_CLAGN": sum(1 for r in merged_rows if r["clagn_status"].startswith("Confirmed")),
            "Disputed_NLS1": sum(1 for r in merged_rows if r["is_disputed_nls1"] == "True"),
        },
        "counts_hbm_2d": {
            "All": len(lik_sources),
            "Non_NLS1": int(sum(lik_in_non)),
            "Core_NLS1": int(sum(lik_in_core)),
            "Disputed_NLS1": int(sum(lik_is_disp)),
        },
        "broadband_ratios_count": len(merged_bb["fixed_5eV"]),
        "alerts": extra_alerts,
    }
    (OUT_DIR / "extra13_sync_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
