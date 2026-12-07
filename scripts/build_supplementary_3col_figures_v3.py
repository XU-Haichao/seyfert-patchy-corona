#!/usr/bin/env python3
"""Render the four 3-column candidate figures at exact plot_style.py double-column width (7.2 in)
in manuscript_v3/figures/:
  1) hbm_sample_comparison_dloc_floc_g.{pdf,png}  [7.2 x 2.75 in]
  2) hbm_marginals_sigma_and_C_fglob.{pdf,png}    [7.2 x 2.75 in]
  3) gamma_contours_and_dg_intersections.{pdf,png} [7.2 x 2.85 in]
  4) kappa_2_10_vs_vasudevan07.{pdf,png}          [7.2 x 2.85 in]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduction/dloc_g_equilibrium_20261202"))
from plot_style import apply_mnras_style, get_double_column_size
from equilibrium_dloc_g import SlabEquilibriumModel

FIG_OUT = ROOT / "manuscript_v3/figures"
DATA_DIR = ROOT / "manuscript_v3/data"
SAMPLE_CSV = DATA_DIR / "sample27_classification_and_groups.csv"
HBM_NPZ = DATA_DIR / "hbm_2d_posteriors_v3_arrays.npz"
HBM_JSON = DATA_DIR / "hbm_2d_posteriors_v3_summary.json"
GAMMA_JSON = ROOT / "reproduction/gamma_contours_20261203/gamma_24x24_grid.json"
KAPPA_SUM = ROOT / "reproduction/kappa_2_10_20261203/kappa_2_10_analysis_summary.json"
KAPPA_RATIOS = ROOT / "reproduction/kappa_2_10_20261203/sources27_broadband_ratios.json"


def save_fig(fig: plt.Figure, name: str) -> None:
    stem = FIG_OUT / name
    for ext in (".pdf", ".png"):
        p = Path(f"{stem}{ext}")
        if p.exists():
            p.unlink()
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Rendered {stem}.{{pdf,png}}")


def classify_4way(row: dict) -> str:
    if row["in_core_nls1_5"] == "True":
        return "NLS1"
    if row["is_disputed_nls1"] == "True":
        return "Disputed"
    if row["clagn_status"].startswith("Confirmed"):
        return "CLAGN"
    return "BLS1"


# ---------------------------------------------------------------------------
# 1) 3-panel core comparison: (d, g), (f_loc, g), Global C=g (f, g) + R_X
# ---------------------------------------------------------------------------
def make_hbm_3panel(arr, summ) -> None:
    d_loc = arr["d_loc"]
    g_arr = arr["g"]
    DD, GG = np.meshgrid(d_loc, g_arr, indexing="ij")
    FF = 1.0 / (1.0 + DD)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=get_double_column_size(row_height_scale=0.95))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.18, wspace=0.30)

    overlay = [
        ("non_nls1_22", "Non-NLS1 (22)", "#1f5a99", True),
        ("all27",       "All 27",        "#756bb1", False),
        ("core_nls1_5", "Core NLS1 (5)", "#cb181d", True),
    ]
    for sname, _, col, do_fill in overlay:
        key = f"{sname}__fiducial"
        pdf_dg = arr[f"pdf2d__{key}"]
        pdf_fg = arr[f"pdffg__{key}"]
        meta = summ["main_5eV"][sname]["fiducial"]
        l68_d, l95_d = meta["levels_dg"]
        l68_f, l95_f = meta["levels_fg"]
        if do_fill:
            ax1.contourf(DD, GG, pdf_dg, levels=[l95_d, l68_d, float(pdf_dg.max()) * 1.01],
                         colors=[col, col], alpha=[0.13, 0.28])
            ax2.contourf(FF, GG, pdf_fg, levels=[l95_f, l68_f, float(pdf_fg.max()) * 1.01],
                         colors=[col, col], alpha=[0.13, 0.28])
        ax1.contour(DD, GG, pdf_dg, levels=[l95_d, l68_d], colors=[col, col],
                    linewidths=[0.9, 1.4], linestyles=["--", "-"])
        ax2.contour(FF, GG, pdf_fg, levels=[l95_f, l68_f], colors=[col, col],
                    linewidths=[0.9, 1.4], linestyles=["--", "-"])

    pdf10_d = arr["pdf2d_10eV__non_nls1_22"]
    pdf10_f = arr["pdffg_10eV__non_nls1_22"]
    m10 = summ["cross_checks"]["seed_10eV_fiducial"]["non_nls1_22"]
    ax1.contour(DD, GG, pdf10_d, levels=[m10["levels_dg"][0]], colors=["#e67e22"], linewidths=[1.2], linestyles=[":"])
    ax2.contour(FF, GG, pdf10_f, levels=[m10["levels_fg"][0]], colors=["#e67e22"], linewidths=[1.2], linestyles=[":"])

    ax1.set_xlim(0.0, 0.65); ax1.set_ylim(0.01, 1.0)
    ax1.set_xlabel(r"$d = C(1-f)/f$", fontsize=9.2)
    ax1.set_ylabel(r"$g$", fontsize=9.5)
    ax1.set_title(r"(a) $(d,\,g)$ posterior", fontsize=8.8, pad=4)
    ax1.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax1.legend(handles=[
        Line2D([0], [0], color="#1f5a99", lw=1.4, label="Non-NLS1 (22)"),
        Line2D([0], [0], color="#756bb1", lw=1.2, label="All 27"),
        Line2D([0], [0], color="#cb181d", lw=1.4, label="Core NLS1 (5)"),
        Line2D([0], [0], color="#e67e22", lw=1.2, ls=":", label="10 eV (68%)"),
    ], loc="upper right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#cccccc", handlelength=1.3, borderpad=0.25)

    ax2.set_xlim(0.50, 1.00); ax2.set_ylim(0.01, 1.0)
    ax2.set_xlabel(r"$1/(1+d)$", fontsize=9.2)
    ax2.set_ylabel(r"$g$", fontsize=9.5)
    ax2.set_title(r"(b) Local fraction vs $g$", fontsize=8.8, pad=4)
    ax2.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax2.legend(handles=[
        Line2D([0], [0], color="#333333", lw=1.4, ls="-", label="68%"),
        Line2D([0], [0], color="#333333", lw=0.9, ls="--", label="95%"),
    ], loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#cccccc", handlelength=1.3, borderpad=0.25)

    fgl = arr["fglob_grid"]
    gg2 = arr["g_fg_grid"]
    FGL, GG2 = np.meshgrid(fgl, gg2, indexing="ij")
    eta_r, psc_r = 0.53, 0.67
    RX_map = (1.0 - eta_r) * (FGL + psc_r * GG2 * (1.0 - FGL)) / (1.0 - psc_r * GG2 * eta_r)
    ax3.contourf(FGL, GG2, RX_map, levels=[0.10, 0.25], colors=["#fdae6b"], alpha=0.28, zorder=1)
    ax3.contour(FGL, GG2, RX_map, levels=[0.10, 0.25], colors=["#d95f0e"], linewidths=[0.85, 0.85], linestyles=["-.", "-."], zorder=2)

    for sname, col, do_fill in [("non_nls1_22", "#1f5a99", True), ("all27", "#756bb1", False), ("core_nls1_5", "#cb181d", True)]:
        p2d = arr[f"pdffglob__{sname}"]
        l68, l95 = summ["global_Cg_fglob_plane"][sname]["levels"]
        if do_fill:
            ax3.contourf(FGL, GG2, p2d, levels=[l95, l68, float(p2d.max()) * 1.01],
                         colors=[col, col], alpha=[0.14, 0.30], zorder=3)
        ax3.contour(FGL, GG2, p2d, levels=[l95, l68], colors=[col, col],
                    linewidths=[0.9, 1.4], linestyles=["--", "-"], zorder=4)

    ax3.set_xlim(0.02, 1.0); ax3.set_ylim(0.01, 1.0)
    ax3.set_xlabel(r"Global $f$", fontsize=9.2)
    ax3.set_ylabel(r"$g = C$", fontsize=9.5)
    ax3.set_title(r"(c) $C=g$ + $\mathcal{R}_{\rm X}$ band", fontsize=8.8, pad=4)
    ax3.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax3.legend(handles=[
        Line2D([0], [0], color="#1f5a99", lw=1.4, label="Non-NLS1 (22)"),
        Line2D([0], [0], color="#756bb1", lw=1.2, label="All 27"),
        Line2D([0], [0], color="#cb181d", lw=1.4, label="Core NLS1 (5)"),
        Patch(facecolor="#fdae6b", edgecolor="#d95f0e", alpha=0.45, label=r"$\mathcal{R}_{\rm X}\in[0.1,0.25]$"),
    ], loc="upper left", fontsize=5.7, frameon=True, facecolor="white", edgecolor="#cccccc", handlelength=1.2, borderpad=0.24)

    for a in (ax1, ax2, ax3):
        a.tick_params(labelsize=8.0)

    save_fig(fig, "hbm_sample_comparison_dloc_floc_g")


# ---------------------------------------------------------------------------
# 2) 3-panel 1D marginals (sigma_int, g) & (f, C) + R_X inversion
# ---------------------------------------------------------------------------
def make_hbm_marginals(arr, summ) -> None:
    d_loc = arr["d_loc"]
    g_arr = arr["g"]
    sig_arr = arr["sigma_int"]
    DD, GG = np.meshgrid(d_loc, g_arr, indexing="ij")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=get_double_column_size(row_height_scale=0.95))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.18, wspace=0.31)

    ws = np.empty_like(sig_arr)
    ws[0] = 0.5 * (sig_arr[1] - sig_arr[0])
    ws[-1] = 0.5 * (sig_arr[-1] - sig_arr[-2])
    ws[1:-1] = 0.5 * (sig_arr[2:] - sig_arr[:-2])

    for sname, lbl, col, ls in [
        ("non_nls1_22", "Non-NLS1 (22)", "#1f5a99", "-"),
        ("all27",       "All 27",        "#756bb1", "-."),
        ("core_nls1_5", "Core NLS1 (5)", "#cb181d", ":"),
    ]:
        ms = arr[f"ms__{sname}__fiducial"]
        ps = ms / ws
        med = summ["main_5eV"][sname]["fiducial"]["sigma_int_dex_q"][2]
        ax1.plot(sig_arr, ps, color=col, ls=ls, lw=1.4, label=f"{lbl}: {med:.3f}")
        ax1.fill_between(sig_arr, 0, ps, color=col, alpha=0.08)

    ax1.set_xlim(0.0, 0.35); ax1.set_ylim(bottom=0.0)
    ax1.set_xlabel(r"$\sigma_{\rm int}$ (dex)", fontsize=9.2)
    ax1.set_ylabel("Posterior density", fontsize=9.2)
    ax1.set_title(r"(a) Intrinsic scatter $\sigma_{\rm int}$", fontsize=8.8, pad=4)
    ax1.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax1.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#cccccc", handlelength=1.4, borderpad=0.25)

    wg = np.empty_like(g_arr)
    wg[0] = 0.5 * (g_arr[1] - g_arr[0])
    wg[-1] = 0.5 * (g_arr[-1] - g_arr[-2])
    wg[1:-1] = 0.5 * (g_arr[2:] - g_arr[:-2])
    for sname, pname, lbl, col, ls in [
        ("non_nls1_22", "fiducial",  "Non-NLS1 | Null",  "#1f5a99", "-"),
        ("non_nls1_22", "log_g",     "Non-NLS1 | Log-g", "#2b8cbe", "--"),
        ("non_nls1_22", "global_Cg", "Non-NLS1 | C=g",   "#1b7837", "-."),
        ("all27",       "fiducial",  "All 27 | Null",    "#756bb1", ":"),
    ]:
        mg = arr[f"mass2d__{sname}__{pname}"].sum(axis=0)
        pg = mg / wg
        q95 = summ["main_5eV"][sname][pname]["g_q"][4]
        ax2.plot(g_arr, pg, color=col, ls=ls, lw=1.35, label=f"{lbl} (<{q95:.2f})")

    ax2.set_xlim(0.0, 0.60); ax2.set_ylim(bottom=0.0)
    ax2.set_xlabel(r"$g$ (bound on $C\leq g$)", fontsize=9.0)
    ax2.set_ylabel("Posterior density", fontsize=9.2)
    ax2.set_title(r"(b) Marginal $p(g)$", fontsize=8.8, pad=4)
    ax2.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax2.legend(loc="upper right", fontsize=5.6, frameon=True, facecolor="white", edgecolor="#cccccc", handlelength=1.4, borderpad=0.24)

    # Panel C: (f, C) with R_X in [0.10, 0.25], C <= g
    mass_2d = arr["mass2d__non_nls1_22__fiducial"]
    rng = np.random.default_rng(42)
    flat_m = mass_2d.ravel()
    idx_draw = rng.choice(len(flat_m), size=40000, p=flat_m / flat_m.sum())
    d_draw = DD.ravel()[idx_draw]
    g_draw = GG.ravel()[idx_draw]
    rx_draw = rng.uniform(0.10, 0.25, size=40000)
    eta_r, psc_r = 0.53, 0.67
    fglob_rx = np.clip((rx_draw / (1.0 - eta_r)) * ((1.0 - psc_r * g_draw * eta_r) / (1.0 + psc_r * d_draw)), 1e-6, 0.9999)
    C_rx = d_draw * fglob_rx / (1.0 - fglob_rx)
    valid = C_rx <= g_draw
    fg_v, C_v = fglob_rx[valid], C_rx[valid]

    H, xe, ye = np.histogram2d(fg_v, C_v, bins=[45, 45], range=[[0.14, 0.58], [0.0, 0.18]])
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    ax3.pcolormesh(xe, ye, H.T / max(H.max(), 1.0), cmap="Blues", shading="auto", rasterized=True)

    flat_h = H.ravel()
    ord_h = np.argsort(flat_h)[::-1]
    cum_h = np.cumsum(flat_h[ord_h]) / max(flat_h.sum(), 1.0)
    h68 = flat_h[ord_h[min(int(np.searchsorted(cum_h, 0.6827)), len(ord_h) - 1)]]
    h95 = flat_h[ord_h[min(int(np.searchsorted(cum_h, 0.9545)), len(ord_h) - 1)]]
    if h95 < h68:
        ax3.contour(xc, yc, H.T, levels=[h95, h68], colors=["#1f5a99", "#111111"],
                    linewidths=[0.9, 1.3], linestyles=["--", "-"])

    fg_ref = np.linspace(0.14, 0.58, 100)
    ax3.plot(fg_ref, fg_ref / 5.0, "--", color="#e67e22", lw=1.1, label=r"$f/C=5$")
    ax3.plot(fg_ref, fg_ref, ":", color="#cb181d", lw=1.1, label=r"$f/C=1$")

    fq = np.percentile(fg_v, [16, 50, 84])
    cq = np.percentile(C_v, [16, 50, 84, 95])
    ax3.text(0.96, 0.95,
             rf"$f={fq[1]:.2f}^{{+{fq[2]-fq[1]:.2f}}}_{{-{fq[1]-fq[0]:.2f}}}$" + "\n"
             rf"$C={cq[1]:.3f}^{{+{cq[2]-cq[1]:.3f}}}_{{-{cq[1]-cq[0]:.3f}}}$",
             transform=ax3.transAxes, ha="right", va="top", fontsize=6.0,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax3.set_xlim(0.14, 0.58); ax3.set_ylim(0.0, 0.18)
    ax3.set_xlabel(r"Global $f$", fontsize=9.2)
    ax3.set_ylabel(r"Covering factor $C$", fontsize=9.2)
    ax3.set_title(r"(c) Implied $(f, C)$ + $\mathcal{R}_{\rm X}$", fontsize=8.8, pad=4)
    ax3.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax3.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#cccccc", handlelength=1.3, borderpad=0.24)

    for a in (ax1, ax2, ax3):
        a.tick_params(labelsize=8.0)

    save_fig(fig, "hbm_marginals_sigma_and_C_fglob")


# ---------------------------------------------------------------------------
# 3) 3-panel Gamma_{2-10} contours & (d, g) intersections [7.2 x 2.85 in]
# ---------------------------------------------------------------------------
def make_gamma_3panel(sample_rows, summ) -> None:
    gdata = json.loads(GAMMA_JSON.read_text())
    r27_5 = json.loads(KAPPA_RATIOS.read_text())["fixed_5eV"]
    r27_by_src = {r["source"]: r for r in r27_5}

    def build_spl(pts, field):
        kt_a = np.array(sorted(set(r["kTe"] for r in pts)), dtype=float)
        ta_a = np.array(sorted(set(r["tau"] for r in pts)), dtype=float)
        G = np.full((len(ta_a), len(kt_a)), np.nan)
        for r in pts:
            G[r["it"], r["ik"]] = float(r[field])
        return kt_a, ta_a, RectBivariateSpline(np.log10(ta_a), np.log10(kt_a), G, kx=3, ky=3)

    kt_g, ta_g, spl_g5 = build_spl(gdata, "gamma_mu05_5eV")
    _, _, spl_g10 = build_spl(gdata, "gamma_mu05_10eV")
    m5 = SlabEquilibriumModel(seed_eV=5)
    m10 = SlabEquilibriumModel(seed_eV=10)

    d_cg = summ["main_5eV"]["non_nls1_22"]["global_Cg"]["d_loc_q"][2]
    g_cg = summ["main_5eV"]["non_nls1_22"]["global_Cg"]["g_q"][2]
    d_fd = summ["main_5eV"]["non_nls1_22"]["fiducial"]["d_loc_q"][2]
    g_fd = summ["main_5eV"]["non_nls1_22"]["fiducial"]["g_q"][2]
    d_all = summ["main_5eV"]["all27"]["global_Cg"]["d_loc_q"][2]
    g_all = summ["main_5eV"]["all27"]["global_Cg"]["g_q"][2]

    kt_dense = np.geomspace(10.0, 500.0, 220)
    curves_spec = [
        ("Non-NLS1 C=g", d_cg, g_cg, "#1f5a99", "-", 1.6),
        ("Non-NLS1 Null", d_fd, g_fd, "#1b9e77", "--", 1.2),
        ("Passive (d=0)", 0.0, 0.20, "#222222", "-.", 1.1),
        ("All 27 C=g", d_all, g_all, "#756bb1", ":", 1.3),
    ]
    diag = {}
    for name, dl, gg, col, ls, lw in curves_spec:
        c5 = m5.solve_curve(dl, gg, kt_dense)
        kts = np.array([p["kTe_keV"] for p in c5])
        taus = np.array([p["tau_T"] for p in c5])
        gam5 = np.array([float(spl_g5(np.log10(t), np.log10(k), grid=False)) for k, t in zip(kts, taus)])
        c10 = m10.solve_curve(dl, gg, kt_dense)
        kt10 = np.array([p["kTe_keV"] for p in c10])
        t10 = np.array([p["tau_T"] for p in c10])
        gam10 = np.array([float(spl_g10(np.log10(t), np.log10(k), grid=False)) for k, t in zip(kt10, t10)])
        diag[name] = dict(kTe=kts, tau=taus, gam5=gam5, kt10=kt10, gam10=gam10)

    fig = plt.figure(figsize=get_double_column_size(row_height_scale=0.98))
    # Explicit positions to give generous clearance around panel (a)'s colorbar
    ax1 = fig.add_axes([0.070, 0.18, 0.225, 0.71])
    cax = fig.add_axes([0.302, 0.18, 0.012, 0.71])
    ax2 = fig.add_axes([0.415, 0.18, 0.240, 0.71])
    ax3 = fig.add_axes([0.745, 0.18, 0.240, 0.71])

    kt_m = np.geomspace(10.0, 500.0, 120)
    ta_m = np.geomspace(0.015, 8.0, 120)
    KK, TT = np.meshgrid(kt_m, ta_m)
    GG_m = spl_g5(np.log10(ta_m), np.log10(kt_m), grid=True)
    cs = ax1.contour(KK, TT, GG_m, levels=[1.4, 1.6, 1.8, 2.0, 2.2, 2.4], colors="#888888", linewidths=0.65, alpha=0.75, zorder=2)
    ax1.clabel(cs, inline=True, fontsize=5.8, fmt=r"%.1f", inline_spacing=2)

    for name, dl, gg, col, ls, lw in curves_spec:
        c = diag[name]
        ax1.plot(c["kTe"], c["tau"], color=col, ls=ls, lw=lw, zorder=5, label=name)

    ledds = np.array([10.0 ** float(r["logEdd"]) for r in sample_rows])
    norm = LogNorm(vmin=float(ledds.min()), vmax=float(ledds.max()))
    cmap = plt.get_cmap("viridis")
    mk_map = {"BLS1": "o", "CLAGN": "s", "Disputed": "D", "NLS1": "^"}
    for r in sample_rows:
        cls = classify_4way(r)
        mk = mk_map[cls]
        ledd = 10.0 ** float(r["logEdd"])
        ax1.scatter(float(r["kTe_keV"]), float(r["tau_T"]), c=[ledd], cmap=cmap, norm=norm, marker=mk,
                    s=14 if mk != "^" else 18, edgecolors="#111111", linewidths=0.4, zorder=7)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array(ledds)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"$\lambda_{\rm Edd}$", fontsize=8.0, labelpad=1.5)
    cb.ax.tick_params(labelsize=6.6, pad=1.5)

    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(10.0, 500.0); ax1.set_ylim(0.015, 8.0)
    ax1.set_xlabel(r"$kT_{\rm e}\ (\mathrm{keV})$", fontsize=9.0)
    ax1.set_ylabel(r"$\tau_{\rm T}$", fontsize=9.2)
    ax1.set_title(r"(a) $\Gamma_{2-10}$ contours", fontsize=8.6, pad=4)
    ax1.legend(loc="lower left", fontsize=5.5, frameon=True, facecolor="white", edgecolor="#cccccc", handlelength=1.4, borderpad=0.22)

    # Panel (b)
    for name, dl, gg, col, ls, lw in curves_spec:
        c = diag[name]
        ax2.plot(c["kTe"], c["gam5"], color=col, ls=ls, lw=lw, label=name)
    ax2.plot(diag["Non-NLS1 C=g"]["kt10"], diag["Non-NLS1 C=g"]["gam10"], color="#e67e22", ls="--", lw=1.1, label="10 eV")
    ax2.axvspan(10.0, 45.0, color="#eeeeee", alpha=0.65, zorder=0)
    for r in sample_rows:
        cls = classify_4way(r)
        mk = mk_map[cls]
        rr = r27_by_src[r["source"]]
        ax2.scatter(float(r["kTe_keV"]), float(rr["gamma_2_10"]), c=[10.0 ** float(r["logEdd"])], cmap=cmap, norm=norm,
                    marker=mk, s=14 if mk != "^" else 18, edgecolors="#111111", linewidths=0.4, alpha=0.9, zorder=6)
    ax2.set_xscale("log"); ax2.set_xlim(10.0, 500.0); ax2.set_ylim(1.45, 2.35)
    ax2.set_xlabel(r"$kT_{\rm e}\ (\mathrm{keV})$", fontsize=9.0)
    ax2.set_ylabel(r"$\Gamma_{2-10}$", fontsize=9.2)
    ax2.set_title(r"(b) $\Gamma_{2-10}(kT_{\rm e})$", fontsize=8.6, pad=4)
    ax2.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax2.legend(loc="upper right", fontsize=5.4, frameon=True, facecolor="white", edgecolor="#cccccc", handlelength=1.3, borderpad=0.22)

    # Panel (c)
    col_map = {"BLS1": "#111111", "CLAGN": "#111111", "Disputed": "#f1c40f", "NLS1": "#d62728"}
    for r in sample_rows:
        cls = classify_4way(r)
        mec = "white" if col_map[cls] == "#111111" else "black"
        ax3.scatter(10.0 ** float(r["logEdd"]), float(r["kTe_keV"]), c=col_map[cls], marker=mk_map[cls],
                    s=15 if cls != "NLS1" else 19, edgecolors=mec, linewidths=0.4, zorder=5)

    lam_g = np.geomspace(3e-3, 0.8, 300)
    def inv_branch(curv, a0, b0, kt_lo=45.0, kt_hi=420.0):
        sel = (curv["kTe"] >= kt_lo) & (curv["kTe"] <= kt_hi)
        km, gm = curv["kTe"][sel], curv["gam5"][sel]
        order = np.argsort(gm)
        gi, lki = gm[order], np.log10(km[order])
        gp = a0 + b0 * np.log10(lam_g)
        ok = (gp >= gi[0]) & (gp <= gi[-1])
        return lam_g[ok], 10.0 ** np.interp(gp[ok], gi, lki)

    for lbl, a0, b0, col, ls in [
        ("T+17 (0.16)", 2.04, 0.16, "#1f5a99", "-"),
        ("B+13 (0.34)", 2.34, 0.34, "#d95f0e", "--"),
        ("S+08 (0.31)", 2.24, 0.31, "#1b9e77", "-."),
    ]:
        lx, ky = inv_branch(diag["Non-NLS1 C=g"], a0, b0)
        if len(lx) >= 2:
            ax3.plot(lx, ky, color=col, ls=ls, lw=1.4, zorder=6, label=lbl)
            ax3.scatter(lx[-1], ky[-1], c=col, s=16, edgecolors="#111111", linewidths=0.45, zorder=7)
    ax3.axhspan(10.0, 45.0, color="#eeeeee", alpha=0.55, zorder=0)
    ax3.set_xscale("log"); ax3.set_yscale("log")
    ax3.set_xlim(3e-3, 0.7); ax3.set_ylim(10.0, 500.0)
    ax3.set_xlabel(r"$\lambda_{\rm Edd}$", fontsize=9.0)
    ax3.set_ylabel(r"$kT_{\rm e}\ (\mathrm{keV})$", fontsize=9.0)
    ax3.set_title(r"(c) $kT_{\rm e}(\lambda_{\rm Edd})$", fontsize=8.6, pad=4)
    ax3.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax3.legend(loc="lower left", fontsize=5.6, frameon=True, facecolor="white", edgecolor="#cccccc", handlelength=1.4, borderpad=0.22)

    for a in (ax1, ax2, ax3):
        a.tick_params(labelsize=7.8)

    save_fig(fig, "gamma_contours_and_dg_intersections")


# ---------------------------------------------------------------------------
# 4) Left: Spectral factor; Right (stacked): f(lambda_Edd) & C(lambda_Edd)
#    under Gupta et al. (2024, BASS) and Duras et al. (2020) [7.2 x 3.55 in]
# ---------------------------------------------------------------------------
def make_kappa_3panel(sample_rows, arr, summ) -> None:
    krat = json.loads(KAPPA_RATIOS.read_text())
    r5 = krat["fixed_5eV"]
    s_by_src = {r["source"]: r for r in sample_rows}

    fig = plt.figure(figsize=(7.2, 3.55))
    # Left full-height panel (a); Right vertically stacked panels (b) f and (c) C sharing x-axis
    ax1 = fig.add_axes([0.075, 0.14, 0.395, 0.78])
    ax2 = fig.add_axes([0.570, 0.545, 0.410, 0.375])
    ax3 = fig.add_axes([0.570, 0.140, 0.410, 0.375], sharex=ax2)

    mk_map = {"BLS1": "o", "CLAGN": "s", "Disputed": "D", "NLS1": "^"}
    col_map = {"BLS1": "#111111", "CLAGN": "#111111", "Disputed": "#f1c40f", "NLS1": "#d62728"}
    for s5 in r5:
        cls = classify_4way(s_by_src[s5["source"]])
        c = col_map[cls]
        mk = mk_map[cls]
        mec = "white" if c == "#111111" else "black"
        ax1.scatter(s5["lambda_Edd"], s5["ratio_Lcomp_over_L210_mu05_comp_refl"],
                    c=c, marker=mk, s=22 if cls != "NLS1" else 26, edgecolors=mec, linewidths=0.45, zorder=5)

    non5 = [x for x in r5 if s_by_src[x["source"]]["in_non_nls1_22"] == "True"]
    lx = np.log10([x["lambda_Edd"] for x in non5])
    ly = np.array([x["ratio_Lcomp_over_L210_mu05_comp_refl"] for x in non5])
    coef = np.polyfit(lx, ly, 1)
    xg = np.geomspace(4e-3, 0.55, 100)
    ax1.plot(xg, coef[0] * np.log10(xg) + coef[1], color="#1f5a99", ls="--", lw=1.35, alpha=0.88)
    rn, pn = spearmanr(lx, ly)
    ax1.text(0.04, 0.05, rf"Non-NLS1: $\rho={rn:+.2f}$ ($p={pn:.3f}$)", transform=ax1.transAxes,
             ha="left", va="bottom", fontsize=7.6,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax1.set_xscale("log"); ax1.set_xlim(3.0e-3, 0.70); ax1.set_ylim(3.7, 7.2)
    ax1.set_xlabel(r"$\lambda_{\rm Edd}$", fontsize=9.8)
    ax1.set_ylabel(r"$L_{\rm comp}^\uparrow / L_{2-10}$", fontsize=9.8)
    ax1.set_title(r"(a) Broadband spectral factor ($kT_{\rm bb}=5\,\mathrm{eV}$)", fontsize=9.2, pad=5)
    ax1.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax1.legend(handles=[
        Line2D([0], [0], marker="o", color="w", mfc="#111111", ms=4.5, label="BLS1"),
        Line2D([0], [0], marker="s", color="w", mfc="#111111", ms=4.3, label="CLAGN"),
        Line2D([0], [0], marker="D", color="w", mfc="#f1c40f", mec="black", mew=0.45, ms=4.3, label="Disputed"),
        Line2D([0], [0], marker="^", color="w", mfc="#d62728", mec="black", mew=0.45, ms=4.8, label="Core NLS1"),
    ], loc="upper right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#cccccc", borderpad=0.28)

    # Right panels (b) & (c): Non-NLS1 HBM (d, g) posterior combined with Gupta+24 (BASS) & Duras+20
    # Use exact deterministic weighted quantiles over the full 2D (d, g) grid (zero Monte Carlo jitter)
    d_loc = arr["d_loc"]
    g_arr = arr["g"]
    DD, GG = np.meshgrid(d_loc, g_arr, indexing="ij")
    d_grid = DD.ravel()
    g_grid = GG.ravel()
    w_grid = arr["mass2d__non_nls1_22__fiducial"].ravel()
    w_grid = w_grid / w_grid.sum()

    eta_m = float(np.median([x["eta"] for x in non5]))
    psc_m = float(np.median([x["p_sc"] for x in non5]))

    def kappa_gupta(lam):
        ll = np.log10(lam)
        return 10.0 ** (1.54 + 0.31 * ll + 0.05 * ll ** 2)

    def kappa_duras(lam):
        return 7.51 * (1.0 + (lam / 0.05) ** 0.61)

    def w_quantiles(vals, weights, qs=(0.16, 0.50, 0.84)):
        order = np.argsort(vals)
        v = vals[order]
        cw = np.cumsum(weights[order])
        cw /= cw[-1]
        return np.interp(qs, cw, v)

    def invert_fC(rx_val, eta_v, psc_v, min_mass=0.008):
        f_s = (rx_val / (1.0 - eta_v)) * ((1.0 - psc_v * g_grid * eta_v) / (1.0 + psc_v * d_grid))
        in_b = (f_s > 0.0) & (f_s < 0.985)
        C_s = np.where(in_b, d_grid * f_s / np.maximum(1.0 - f_s, 1e-6), np.inf)
        valid = in_b & (C_s <= g_grid)
        w_tot = float(w_grid[valid].sum())
        if w_tot < min_mass:
            return None
        wv = w_grid[valid]
        return w_quantiles(f_s[valid], wv), w_quantiles(C_s[valid], wv)

    lam_grid = np.geomspace(4.0e-3, 0.60, 120)
    models_spec = [
        ("Gupta et al. (2024, BASS)", kappa_gupta, "#1f5a99", "-", "o"),
        ("Duras et al. (2020)",       kappa_duras, "#d95f0e", "--", "s"),
    ]

    for m_lbl, kfn, col, ls, mk in models_spec:
        lg_ok, f16, f50, f84, c16, c50, c84 = [], [], [], [], [], [], []
        for lam in lam_grid:
            S_sm = float(coef[0] * np.log10(lam) + coef[1])
            res = invert_fC(S_sm / kfn(lam), eta_m, psc_m, min_mass=0.015)
            if res is None:
                continue
            fq, cq = res
            lg_ok.append(lam)
            f16.append(fq[0]); f50.append(fq[1]); f84.append(fq[2])
            c16.append(cq[0]); c50.append(cq[1]); c84.append(cq[2])
        lg_ok = np.array(lg_ok)
        ax2.plot(lg_ok, f50, color=col, ls=ls, lw=1.6, label=m_lbl, zorder=4)
        ax2.fill_between(lg_ok, f16, f84, color=col, alpha=0.14, lw=0, zorder=2)
        ax3.plot(lg_ok, c50, color=col, ls=ls, lw=1.6, label=m_lbl, zorder=4)
        ax3.fill_between(lg_ok, c16, c84, color=col, alpha=0.15, lw=0, zorder=2)

        # Individual 22 Non-NLS1 sources evaluated at each source's exact (S_i, eta_i, p_sc,i)
        sx, sf, sc = [], [], []
        for x in non5:
            res = invert_fC(x["ratio_Lcomp_over_L210_mu05_comp_refl"] / kfn(x["lambda_Edd"]),
                            x["eta"], x["p_sc"], min_mass=0.005)
            if res is None:
                continue
            fq, cq = res
            sx.append(x["lambda_Edd"]); sf.append(fq[1]); sc.append(cq[1])
        ax2.scatter(sx, sf, c=col, marker=mk, s=16, edgecolors="white", linewidths=0.35, alpha=0.90, zorder=5)
        ax3.scatter(sx, sc, c=col, marker=mk, s=16, edgecolors="white", linewidths=0.35, alpha=0.90, zorder=5)

    # Static-slab ceiling f = 1 reference line on Panel (b)
    ax2.axhline(1.0, color="#666666", ls=":", lw=0.9, zorder=1)
    ax2.text(0.97, 0.87, r"$f=1$ (static-slab ceiling)", transform=ax2.transAxes,
             ha="right", va="top", fontsize=6.6, color="#555555",
             bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

    ax2.set_xscale("log"); ax2.set_xlim(3.0e-3, 0.70); ax2.set_ylim(0.12, 1.09)
    ax2.set_ylabel(r"Global $f$", fontsize=9.6)
    ax2.set_title(r"(b) Implied $f(\lambda_{\rm Edd})$ and $C(\lambda_{\rm Edd})$ (Non-NLS1)", fontsize=9.0, pad=5)
    ax2.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax2.tick_params(labelbottom=False)
    ax2.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#cccccc",
               handlelength=1.8, borderpad=0.25)

    ax3.set_xscale("log"); ax3.set_xlim(3.0e-3, 0.70); ax3.set_ylim(0.0, 0.245)
    ax3.set_xlabel(r"$\lambda_{\rm Edd}$", fontsize=9.8)
    ax3.set_ylabel(r"Covering factor $C$", fontsize=9.6)
    ax3.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax3.text(0.97, 0.90, r"$f/C \approx 6$" + "\u2013" + r"$7$ (68% HBM bands)", transform=ax3.transAxes,
             ha="right", va="top", fontsize=7.0, color="#333333",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.90))

    for a in (ax1, ax2, ax3):
        a.tick_params(labelsize=8.2)

    save_fig(fig, "spectral_factor_and_fC_evolution")


def main() -> None:
    apply_mnras_style()
    sample_rows = list(csv.DictReader(SAMPLE_CSV.open()))
    arr = np.load(HBM_NPZ)
    summ = json.loads(HBM_JSON.read_text())

    make_hbm_3panel(arr, summ)
    make_hbm_marginals(arr, summ)
    make_gamma_3panel(sample_rows, summ)
    make_kappa_3panel(sample_rows, arr, summ)
    print("All 4 supplementary figures rendered at exact 7.2 in MNRAS width!")


if __name__ == "__main__":
    main()
