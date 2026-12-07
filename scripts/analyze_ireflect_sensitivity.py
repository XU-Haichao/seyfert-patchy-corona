#!/usr/bin/env python3
"""Assemble 36x36 XSPEC ireflect albedo maps from SilkRiver rows, verify neutral reflect
reproduction, quantify shifts in albedo and equilibrium curves across 7 (T_disc, xi) cases,
run exact 2D HBM sensitivity cross-checks, and render a clean comparison figure.
"""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.special import kn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduction/dloc_g_equilibrium_20261202"))
sys.path.insert(0, str(ROOT / "manuscript_v3/scripts"))

from plot_style import apply_mnras_style
from equilibrium_dloc_g import SlabEquilibriumModel, tau_for_yslab
from run_hbm_v3 import precompute_weq_grid, compute_loglike_cube, summarize_posterior

MAP_DIR = ROOT / "reproduction/slab_rt_maps_20261202"
ROWS_DIR = MAP_DIR / "ireflect_rows"
OUT_JSON = ROOT / "manuscript_v3/data/ireflect_sensitivity_summary.json"
FIG_STEM = MAP_DIR / "ireflect_vs_reflect_5eV"

CASES = [
    ("xi10_T5p8e4",   58022.6,   10.0, r"$\xi=10,\ T=5.8\times10^4\,\mathrm{K}$"),
    ("xi100_T5p8e4",  58022.6,  100.0, r"$\xi=100,\ T=5.8\times10^4\,\mathrm{K}$"),
    ("xi500_T5p8e4",  58022.6,  500.0, r"$\xi=500,\ T=5.8\times10^4\,\mathrm{K}$"),
    ("xi1000_T5p8e4", 58022.6, 1000.0, r"$\xi=1000,\ T=5.8\times10^4\,\mathrm{K}$"),
    ("xi100_T3e4",    30000.0,  100.0, r"$\xi=100,\ T=3\times10^4\,\mathrm{K}$"),
    ("xi100_T3e5",   300000.0,  100.0, r"$\xi=100,\ T=3\times10^5\,\mathrm{K}$"),
    ("xi100_T1e6",  1000000.0,  100.0, r"$\xi=100,\ T=10^6\,\mathrm{K}$"),
]


def save_csv_matrix(path: Path, tau: np.ndarray, kTe: np.ndarray, Z: np.ndarray, prefix: str) -> None:
    hdr = ["tau_T"] + [f"{prefix}_kTe_{k:g}" for k in kTe]
    lines = [",".join(hdr)]
    for it, tv in enumerate(tau):
        vals = [f"{tv:.12g}"] + [f"{Z[it, ik]:.12g}" for ik in range(len(kTe))]
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    # 1. Load all 36 JSON rows
    rows = [json.loads((ROWS_DIR / f"row_{i:02d}.json").read_text()) for i in range(36)]
    kTe = np.array([r["kTe_keV"] for r in rows], dtype=float)
    tau = np.array([p["tau_T"] for p in rows[0]["points"]], dtype=float)

    # Assemble matrices (ntau, nkTe)
    mats: dict[str, np.ndarray] = {"reflect": np.zeros((36, 36))}
    for cname, _, _, _ in CASES:
        mats[cname] = np.zeros((36, 36))

    for ik, r in enumerate(rows):
        for it, p in enumerate(r["points"]):
            for key in mats:
                mats[key][it, ik] = float(p["albedos"][key])

    # Cross-check against existing albedo_reflect_5eV_36x36.csv
    m_base = SlabEquilibriumModel(seed_eV=5)
    max_ref_diff = float(np.max(np.abs(mats["reflect"] - m_base.a)))
    print(f"Neutral reflect cross-check max |diff| vs albedo_reflect_5eV_36x36.csv: {max_ref_diff:.3e}")
    assert max_ref_diff < 1e-5, f"Reflect mismatch: {max_ref_diff}"

    # Write all 7 ireflect CSV maps in identical format
    for cname, _, _, _ in CASES:
        out_csv = MAP_DIR / f"albedo_ireflect_{cname}_5eV_36x36.csv"
        save_csv_matrix(out_csv, tau, kTe, mats[cname], f"albedo_ireflect_{cname}")

    # 2. Evaluate albedo and equilibrium curve shifts along the empirical Non-NLS1 ridge (y=0.629)
    kt_ridge = np.geomspace(15.0, 450.0, 120)
    tau_ridge = tau_for_yslab(kt_ridge, 0.629)
    lt_r = np.log10(tau_ridge)
    lk_r = np.log10(kt_ridge)

    a_ref_ridge = np.clip(m_base._spl_a(lt_r, lk_r, grid=False), 0.0, 1.0)
    # Reference equilibrium curves at Non-NLS1 fiducial median (d=0.116, g=0.106) and (d=0.0, g=0.20)
    ref_curves = {}
    for label, d_v, g_v in [("non_nls1_med", 0.116, 0.106), ("passive_g02", 0.0, 0.20), ("moderate_d05_g03", 0.5, 0.3)]:
        c = m_base.solve_curve(d_v, g_v, kt_ridge)
        ref_curves[label] = np.array([p["tau_T"] for p in c])

    summary = {
        "neutral_reflect_crosscheck_max_diff": max_ref_diff,
        "ridge_y_slab": 0.629,
        "ridge_kTe_range_keV": [15.0, 450.0],
        "reflect_ridge_albedo": {
            "min": float(a_ref_ridge.min()),
            "median": float(np.median(a_ref_ridge)),
            "max": float(a_ref_ridge.max()),
        },
        "cases": {},
    }

    # Prepare HBM inputs (Non-NLS1 N=22 and All N=27)
    sample_rows = list(csv.DictReader((ROOT / "manuscript_v3/data/sample27_classification_and_groups.csv").open()))
    npz = np.load(ROOT / "reproduction/dloc_g_posterior_20261202/all27_2d_likelihood_samples.npz")
    sources_npz = [str(s) for s in npz["sources"]]
    s_by_name = {r["source"]: r for r in sample_rows}
    idx_non = np.array([i for i, s in enumerate(sources_npz) if s_by_name[s]["in_non_nls1_22"] == "True"], dtype=int)
    idx_all = np.arange(len(sources_npz), dtype=int)
    U_all = npz["U"]
    W_all = npz["W"]

    # Use exact same HBM grid as run_hbm_v3.py
    hbm_ref = np.load(ROOT / "manuscript_v3/data/hbm_2d_posteriors_v3_arrays.npz")
    dloc_arr = hbm_ref["d_loc"]
    g_arr = hbm_ref["g"]
    sig_arr = hbm_ref["sigma_int"]
    u_nodes = np.linspace(np.log10(10.0), np.log10(500.0), 160)

    # Read baseline reflect HBM directly from hbm_2d_posteriors_v3_summary.json
    hbm_v3 = json.loads((ROOT / "manuscript_v3/data/hbm_2d_posteriors_v3_summary.json").read_text())
    ref_fid = hbm_v3["main_5eV"]["non_nls1_22"]["fiducial"]
    ref_cg  = hbm_v3["main_5eV"]["non_nls1_22"]["global_Cg"]
    summary["reflect_hbm_non_nls1"] = {
        "fiducial": {k: ref_fid[k] for k in ("d_loc_q", "g_q", "sigma_int_dex_q")},
        "global_Cg": {
            "d_loc_q": ref_cg["d_loc_q"],
            "g_q": ref_cg["g_q"],
            "sigma_int_dex_q": ref_cg["sigma_int_dex_q"],
            "f_glob_q": ref_cg["f_glob_upper_bound_q"],
        },
    }
    print(f"  [reflect BASE ] Non-NLS1 Fiducial: d={ref_fid['d_loc_q'][2]:.3f}, g={ref_fid['g_q'][2]:.3f} (<{ref_fid['g_q'][4]:.3f}), sig={ref_fid['sigma_int_dex_q'][2]:.3f} | C=g f={ref_cg['f_glob_upper_bound_q'][2]:.3f}", flush=True)

    HBM_CASES = {"xi100_T5p8e4", "xi100_T3e5", "xi100_T1e6", "xi1000_T5p8e4"}

    # Evaluate each ireflect case
    for cname, t_k, xi_v, _ in CASES:
        m_i = SlabEquilibriumModel(seed_eV=5)
        m_i.a = mats[cname]
        m_i._spl_a = RectBivariateSpline(m_i.ltau, m_i.lkte, m_i.a, kx=3, ky=3)

        a_i_ridge = np.clip(m_i._spl_a(lt_r, lk_r, grid=False), 0.0, 1.0)
        da = a_i_ridge - a_ref_ridge
        rel_1ma = ((1.0 - a_i_ridge) / (1.0 - a_ref_ridge) - 1.0) * 100.0

        eq_shifts = {}
        for label, d_v, g_v in [("non_nls1_med", 0.116, 0.106), ("passive_g02", 0.0, 0.20), ("moderate_d05_g03", 0.5, 0.3)]:
            ci = m_i.solve_curve(d_v, g_v, kt_ridge)
            ti = np.array([p["tau_T"] for p in ci])
            dlogt = np.log10(ti / ref_curves[label])
            eq_shifts[label] = {
                "max_abs_dlog10_tau": float(np.max(np.abs(dlogt))),
                "median_dlog10_tau": float(np.median(dlogt)),
                "max_pct_tau": float(np.max(np.abs(ti / ref_curves[label] - 1.0)) * 100.0),
            }

        entry = {
            "T_disc_K": t_k,
            "xi": xi_v,
            "ridge_albedo": {"min": float(a_i_ridge.min()), "median": float(np.median(a_i_ridge)), "max": float(a_i_ridge.max())},
            "ridge_delta_a": {"min": float(da.min()), "median": float(np.median(da)), "max": float(da.max())},
            "ridge_rel_change_1_minus_a_pct": {"min": float(rel_1ma.min()), "median": float(np.median(rel_1ma)), "max": float(rel_1ma.max())},
            "full_grid_max_abs_delta_a": float(np.max(np.abs(mats[cname] - m_base.a))),
            "eq_curve_shifts": eq_shifts,
        }

        hbm_str = ""
        if cname in HBM_CASES:
            weq_i = precompute_weq_grid(m_i, dloc_arr, g_arr, u_nodes)
            logL_sum = compute_loglike_cube(U_all[idx_non], W_all[idx_non], u_nodes, weq_i, sig_arr).sum(axis=0)
            p_fid = summarize_posterior(logL_sum, dloc_arr, g_arr, sig_arr, "fiducial")
            p_cg  = summarize_posterior(logL_sum, dloc_arr, g_arr, sig_arr, "global_Cg")
            entry["hbm_non_nls1_fiducial"] = {k: p_fid[k] for k in ("d_loc_q", "g_q", "sigma_int_dex_q")}
            entry["hbm_non_nls1_global_Cg"] = {
                "d_loc_q": p_cg["d_loc_q"],
                "g_q": p_cg["g_q"],
                "sigma_int_dex_q": p_cg["sigma_int_dex_q"],
                "f_glob_q": p_cg["f_glob_upper_bound_q"],
            }
            hbm_str = (f" | HBM Fid: d={p_fid['d_loc_q'][2]:.3f} g={p_fid['g_q'][2]:.3f} "
                       f"(<{p_fid['g_q'][4]:.3f}) sig={p_fid['sigma_int_dex_q'][2]:.3f} | C=g f={p_cg['f_glob_upper_bound_q'][2]:.3f}")

        summary["cases"][cname] = entry
        print(
            f"  [{cname:13s}] ridge a={np.median(a_i_ridge):.3f} (ref={np.median(a_ref_ridge):.3f}, max da={da.max():+.3f}) | "
            f"eq max|dlog tau|={eq_shifts['non_nls1_med']['max_abs_dlog10_tau']:.4f} dex ({eq_shifts['non_nls1_med']['max_pct_tau']:.1f}%)"
            + hbm_str,
            flush=True,
        )

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print("\nSaved summary JSON:", OUT_JSON)

    # 3. Render clean 3-panel diagnostic figure (7.2 x 2.85 in)
    apply_mnras_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.85))
    fig.subplots_adjust(left=0.072, right=0.985, top=0.89, bottom=0.18, wspace=0.31)

    # Panel (a): 2D delta_a map for canonical Seyfert xi=100, T=5.8e4 K
    def geom_edges(c):
        lc = np.log(c); le = np.empty(len(c) + 1)
        le[1:-1] = 0.5 * (lc[:-1] + lc[1:])
        le[0] = 2 * lc[0] - le[1]; le[-1] = 2 * lc[-1] - le[-2]
        return np.exp(le)

    ke, te = geom_edges(kTe), geom_edges(tau)
    diff_100 = mats["xi100_T5p8e4"] - m_base.a
    im = ax1.pcolormesh(ke, te, diff_100, cmap="magma", vmin=0.0, vmax=0.06, shading="flat", rasterized=True)
    ax1.plot(kt_ridge, tau_ridge, "-", color="black", lw=1.3, zorder=4)
    ax1.plot(kt_ridge, tau_ridge, "--", color="white", lw=0.75, zorder=5)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(kTe[0], kTe[-1]); ax1.set_ylim(tau[0], tau[-1])
    ax1.set_xlabel(r"$kT_{\rm e}\ (\mathrm{keV})$", fontsize=8.8)
    ax1.set_ylabel(r"$\tau_{\rm T}$", fontsize=9.0)
    ax1.set_title(r"(a) $\Delta a$ ($\xi=100,\ 5.8\times10^4\,\mathrm{K}$)", fontsize=8.0, pad=4)
    cb = fig.colorbar(im, ax=ax1, pad=0.025, aspect=20)
    cb.set_label(r"$a_{\rm irefl}-a_{\rm refl}$", fontsize=7.8)
    cb.ax.tick_params(labelsize=6.8)

    # Panel (b): Albedo along empirical ridge y=0.629 vs kTe
    ax2.plot(kt_ridge, a_ref_ridge, color="#111111", lw=1.7, label="reflect (neutral)", zorder=6)
    ridge_specs = [
        ("xi10_T5p8e4",   "#2b8cbe", "--", 1.15, r"$\xi=10,\ 5.8\times10^4\,$K"),
        ("xi100_T5p8e4",  "#1f5a99", "-",  1.35, r"$\xi=100,\ 5.8\times10^4\,$K"),
        ("xi100_T3e5",    "#1b9e77", "-.", 1.25, r"$\xi=100,\ 3\times10^5\,$K"),
        ("xi100_T1e6",    "#e67e22", ":",  1.35, r"$\xi=100,\ 10^6\,$K"),
        ("xi500_T5p8e4",  "#d95f0e", "--", 1.25, r"$\xi=500,\ 5.8\times10^4\,$K"),
        ("xi1000_T5p8e4", "#cb181d", "-",  1.35, r"$\xi=1000,\ 5.8\times10^4\,$K"),
    ]
    for cname, col, ls, lw, lbl in ridge_specs:
        m_i = SlabEquilibriumModel(seed_eV=5)
        m_i._spl_a = RectBivariateSpline(m_i.ltau, m_i.lkte, mats[cname], kx=3, ky=3)
        ai = np.clip(m_i._spl_a(lt_r, lk_r, grid=False), 0.0, 1.0)
        ax2.plot(kt_ridge, ai, color=col, ls=ls, lw=lw, label=lbl)
    ax2.set_xscale("log"); ax2.set_xlim(15.0, 450.0); ax2.set_ylim(0.0, 0.22)
    ax2.set_xlabel(r"$kT_{\rm e}\ (\mathrm{keV})$", fontsize=8.8)
    ax2.set_ylabel(r"Effective albedo $a$", fontsize=8.8)
    ax2.set_title(r"(b) Albedo along $y_{\rm slab}=0.63$", fontsize=8.2, pad=4)
    ax2.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax2.legend(loc="upper left", fontsize=5.3, frameon=True, facecolor="white", edgecolor="#cccccc",
               handlelength=1.4, borderpad=0.22, labelspacing=0.16)

    # Panel (c): Resulting equilibrium log10(tau_irefl / tau_refl) shift at (d=0.116, g=0.106)
    ax3.axhline(0.0, color="#111111", lw=1.0, ls="-", zorder=1)
    ax3.axhspan(-0.09, 0.09, color="#e8eef5", alpha=0.7, zorder=0, label=r"$\pm\sigma_{\rm int}$ ($0.09\,$dex)")
    for cname, col, ls, lw, lbl in ridge_specs:
        m_i = SlabEquilibriumModel(seed_eV=5)
        m_i.a = mats[cname]
        m_i._spl_a = RectBivariateSpline(m_i.ltau, m_i.lkte, mats[cname], kx=3, ky=3)
        ci = m_i.solve_curve(0.116, 0.106, kt_ridge)
        ti = np.array([p["tau_T"] for p in ci])
        ax3.plot(kt_ridge, np.log10(ti / ref_curves["non_nls1_med"]), color=col, ls=ls, lw=lw)
    ax3.set_xscale("log"); ax3.set_xlim(15.0, 450.0); ax3.set_ylim(-0.02, 0.10)
    ax3.set_xlabel(r"$kT_{\rm e}\ (\mathrm{keV})$", fontsize=8.8)
    ax3.set_ylabel(r"$\Delta\log_{10}\tau_{\rm eq}$ (dex)", fontsize=8.8)
    ax3.set_title(r"(c) Equilibrium shift ($d=0.12,\,g=0.11$)", fontsize=8.0, pad=4)
    ax3.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax3.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#cccccc", borderpad=0.24)

    for a in (ax1, ax2, ax3):
        a.tick_params(labelsize=7.6)

    for ext, kw in ((".pdf", {"format": "pdf"}), (".png", {"format": "png", "dpi": 300})):
        buf = io.BytesIO()
        fig.savefig(buf, **kw)
        p = Path(f"{FIG_STEM}{ext}")
        if p.exists():
            p.unlink()
        p.write_bytes(buf.getvalue())
    plt.close(fig)
    print(f"Rendered {FIG_STEM}.{{pdf,png}}")


if __name__ == "__main__":
    main()
