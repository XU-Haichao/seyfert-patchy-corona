#!/usr/bin/env python3
"""Generate finalized MNRAS publication figures (Figs. 1–7 + Fig. B1) strictly following
plot_style.py physical dimensions (single-column = 3.5 in, double-column = 7.2 in):

  Fig. 1:  fig1_kTe_tau_27sources.{pdf,png}                 [double-column 7.2 x 3.25 in, Left=(kTe,tau)+Gamma contours, Right=Gamma hist]
  Fig. 2:  fig2_y_hist_and_kTe_y.{pdf,png}                  [double-column 7.2 x 3.25 in]
  Fig. 3:  fig3_kTe_lambdaEdd_mass_split.{pdf,png}          [double-column 7.2 x 4.25 in, Left=All, Right=Low/High M_BH]
  Fig. 4:  fig4_dloc_g_equilibrium_2panel.{pdf,png}         [double-column 7.2 x 3.25 in]
  Fig. 5:  fig5_hbm_posteriors_2x3.{pdf,png}                [double-column 7.2 x 5.20 in]
  Fig. 6:  fig6_pair_balance_27sources.{pdf,png}            [double-column 7.2 x 3.30 in]
  Fig. 7:  fig7_spectral_factor_and_fC_evolution.{pdf,png}  [double-column 7.2 x 2.95 in, 3-col]
  Fig. B1: figB1_rt_maps_5eV_2x2.{pdf,png}                  [double-column 7.2 x 6.00 in]
"""
from __future__ import annotations

import csv
import io
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.special import kn
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduction/dloc_g_equilibrium_20261202"))
from plot_style import apply_mnras_style, get_double_column_size, get_single_column_size
from equilibrium_dloc_g import SlabEquilibriumModel, y_slab

FIG_OUT = ROOT / "manuscript_v3/figures"
DATA_DIR = ROOT / "manuscript_v3/data"
MAP_DIR = ROOT / "reproduction/slab_rt_maps_20261202"

SAMPLE_CSV = DATA_DIR / "sample_classification_and_groups.csv"
CONT_JSON = DATA_DIR / "contours_1sigma_sources.json"
CONT_CSV = DATA_DIR / "contours_1sigma_summary.csv"
HBM_NPZ = DATA_DIR / "hbm_2d_posteriors_v3_arrays.npz"
HBM_JSON = DATA_DIR / "hbm_2d_posteriors_v3_summary.json"
PAIR_CSV = DATA_DIR / "dloc_g_pair_balance_5eV.csv"
HEMI_CSV = DATA_DIR / "hemisphere_pair_balance_5eV.csv"
KAPPA_RATIOS = DATA_DIR / "sources_broadband_ratios.json"
GAMMA_JSON = ROOT / "reproduction/gamma_contours_20261203/gamma_24x24_grid.json"

# 4-class visual grammar for colorful class-distinguishing figures (Figs. 1, 2, 3)
CLASS_STYLE = {
    "BLS1":     {"marker": "o", "color": "#1f5a99", "ms": 2.5, "label": r"BLS1 ($N=12$)"},
    "CLAGN":    {"marker": "s", "color": "#1b9e77", "ms": 2.4, "label": r"CLAGN ($N=7$)"},
    "Disputed": {"marker": "D", "color": "#e67e22", "ms": 2.4, "label": r"Disputed ($N=3$)"},
    "NLS1":     {"marker": "^", "color": "#d62728", "ms": 2.8, "label": r"Core NLS1 ($N=5$)"},
}
# High-contrast scheme for Figs. 4 & 6 (overlaid on colored theory curves):
# BLS1 & CLAGN = black (distinct symbols o / s), Disputed = yellow (D), Core NLS1 = red (^)
CURVE_PT_STYLE = {
    "BLS1":     {"marker": "o", "color": "#111111", "ms": 2.5, "label": r"BLS1 ($N=12$)"},
    "CLAGN":    {"marker": "s", "color": "#111111", "ms": 2.4, "label": r"CLAGN ($N=7$)"},
    "Disputed": {"marker": "D", "color": "#f1c40f", "ms": 2.6, "label": r"Disputed ($N=3$)"},
    "NLS1":     {"marker": "^", "color": "#d62728", "ms": 2.9, "label": r"Core NLS1 ($N=5$)"},
}
CLASS_ORDER = ("BLS1", "CLAGN", "Disputed", "NLS1")


def classify_4way(row: dict) -> str:
    if row.get("in_core_nls1", row.get("in_core_nls1_5")) == "True":
        return "NLS1"
    if row["is_disputed_nls1"] == "True":
        return "Disputed"
    if row["clagn_status"].startswith("Confirmed"):
        return "CLAGN"
    return "BLS1"


def is_non_nls1(row: dict) -> bool:
    return row.get("in_non_nls1", row.get("in_non_nls1_22")) == "True"


def tau_for_y(kTe_arr: np.ndarray, y_val: float) -> np.ndarray:
    th = np.asarray(kTe_arr, dtype=float) / 510.99895
    ypt = 4.0 * th * (kn(3, 1.0 / th) / kn(2, 1.0 / th))
    return y_val / ypt


def geom_edges(centers: np.ndarray) -> np.ndarray:
    lc = np.log(centers)
    le = np.empty(len(centers) + 1)
    le[1:-1] = 0.5 * (lc[:-1] + lc[1:])
    le[0] = 2.0 * lc[0] - le[1]
    le[-1] = 2.0 * lc[-1] - le[-2]
    return np.exp(le)


def save_fig(fig: plt.Figure, name: str) -> None:
    stem = FIG_OUT / name
    for ext, kw in ((".pdf", {"format": "pdf"}), (".png", {"format": "png", "dpi": 300})):
        buf = io.BytesIO()
        fig.savefig(buf, **kw)
        p = Path(f"{stem}{ext}")
        if p.exists():
            p.unlink()
        p.write_bytes(buf.getvalue())
    plt.close(fig)
    print(f"Rendered {stem}.{{pdf,png}}")


# ---------------------------------------------------------------------------
# Fig. 1: Double-column (7.2 x 3.25 in) Left = 27-source (kTe, tau_T) with
#         Gamma_{2-10} contours & lambda_Edd colorbar; Right = Gamma_{2-10} histogram
# ---------------------------------------------------------------------------
def make_fig1(sample_rows: list[dict], cont_data: dict) -> None:
    sample_by_src = {r["source"]: r for r in sample_rows}
    ledd_all = np.array([10.0 ** float(r["logEdd"]) for r in sample_rows])

    # Load exact compPSc Gamma_{2-10}(kTe, tau_T) grid & per-source Gamma_{2-10}
    gdata = json.loads(GAMMA_JSON.read_text())
    kt_g = np.array(sorted(set(r["kTe"] for r in gdata)), dtype=float)
    ta_g = np.array(sorted(set(r["tau"] for r in gdata)), dtype=float)
    G_mat = np.full((len(ta_g), len(kt_g)), np.nan)
    for r in gdata:
        G_mat[r["it"], r["ik"]] = float(r["gamma_mu05_5eV"])
    spl_g5 = RectBivariateSpline(np.log10(ta_g), np.log10(kt_g), G_mat, kx=3, ky=3)

    r5 = json.loads(KAPPA_RATIOS.read_text())["fixed_5eV"]
    gamma_by_src = {x["source"]: float(x["gamma_2_10"]) for x in r5}
    g_all = np.array([gamma_by_src[r["source"]] for r in sample_rows])
    g_non = np.array([gamma_by_src[r["source"]] for r in sample_rows if is_non_nls1(r)])

    fig = plt.figure(figsize=get_double_column_size(row_height_scale=1.08))
    axL = fig.add_axes([0.080, 0.165, 0.365, 0.785])
    cax = fig.add_axes([0.453, 0.165, 0.015, 0.785])
    axR = fig.add_axes([0.635, 0.165, 0.352, 0.785])

    cmap = plt.get_cmap("viridis")
    norm = LogNorm(vmin=float(ledd_all.min()), vmax=float(ledd_all.max()))

    # Constant-Gamma_{2-10} contours from exact compPSc grid (1.6, 1.8, 2.0, 2.2)
    kt_m = np.geomspace(10.0, 500.0, 140)
    ta_m = np.geomspace(0.012, 6.8, 140)
    KK, TT = np.meshgrid(kt_m, ta_m)
    GG_m = spl_g5(np.log10(ta_m), np.log10(kt_m), grid=True)
    g_specs = [
        (1.6, "-.", 0.80, r"$\Gamma=1.6$"),
        (1.8, "--", 0.90, r"$\Gamma=1.8$"),
        (2.0, ":",  0.90, r"$\Gamma=2.0$"),
        (2.2, "-",  0.70, r"$\Gamma=2.2$"),
    ]
    for gv, ls, lw, _ in g_specs:
        axL.contour(KK, TT, GG_m, levels=[gv], colors=["#555555"], linewidths=[lw], linestyles=[ls], alpha=0.85, zorder=1)

    for item in cont_data["sources"]:
        sr = sample_by_src[item["source"]]
        cls = classify_4way(sr)
        st = CLASS_STYLE[cls]
        ledd = 10.0 ** float(sr["logEdd"])
        col = cmap(norm(ledd))
        for p in item["polygons_kTe_tau"]:
            arr = np.asarray(p, dtype=float)
            axL.fill(arr[:, 0], arr[:, 1], facecolor=col, alpha=0.09, zorder=3)
            axL.plot(arr[:, 0], arr[:, 1], ls="-", color=col, lw=0.40, alpha=0.92, zorder=4)
        axL.plot(
            item["best_kTe"], item["best_tau"],
            marker=st["marker"], color=col, mec="black", mew=0.30,
            ms=st["ms"] - 0.3, zorder=5,
        )

    axL.set_xscale("log")
    axL.set_yscale("log")
    axL.set_xlim(10.0, 500.0)
    axL.set_ylim(0.012, 6.8)
    axL.set_xlabel(r"$kT_{\rm e}\ (\mathrm{keV})$")
    axL.set_ylabel(r"$\tau_{\rm T}$")

    handles = [
        Line2D([0], [0], marker="o", color="#3b528b", mec="black", mew=0.35, ms=3.2, lw=0.7, label="BLS1"),
        Line2D([0], [0], marker="s", color="#2c728e", mec="black", mew=0.35, ms=3.0, lw=0.7, label="CLAGN"),
        Line2D([0], [0], marker="D", color="#27ad81", mec="black", mew=0.35, ms=3.0, lw=0.7, label="Disputed"),
        Line2D([0], [0], marker="^", color="#75d054", mec="black", mew=0.35, ms=3.4, ls="-", lw=0.7, label="Core NLS1"),
    ]
    leg_sym = axL.legend(handles=handles, loc="lower left", fontsize=7.2, frameon=True,
                         facecolor="white", edgecolor="#cccccc", handlelength=1.25, borderpad=0.26, labelspacing=0.18)
    axL.add_artist(leg_sym)

    g_handles = [Line2D([0], [0], color="#555555", ls=ls, lw=lw + 0.15, label=lbl) for _, ls, lw, lbl in g_specs]
    axL.legend(handles=g_handles, loc="upper right", fontsize=7.2, frameon=True,
               facecolor="white", edgecolor="#cccccc", handlelength=1.5, borderpad=0.26, labelspacing=0.18)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array(ledd_all)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"$\lambda_{\rm Edd}$")

    # Right panel: Gamma_{2-10} histogram (dynamic range covering all synced sources; NO vertical mean lines)
    g_hi = math.ceil(float(g_all.max()) * 10.0) / 10.0 + 0.001
    g_bins = np.arange(1.60, max(2.301, g_hi), 0.10)
    mean_g_all, std_g_all = float(g_all.mean()), float(g_all.std(ddof=1))
    mean_g_non, std_g_non = float(g_non.mean()), float(g_non.std(ddof=1))
    c_all_g, _ = np.histogram(g_all, bins=g_bins)
    axR.hist(
        g_all, bins=g_bins, histtype="stepfilled", color="#b8c4d4", edgecolor="none", alpha=0.80, zorder=2,
        label=rf"All ($N={len(g_all)}$, $\langle\Gamma\rangle={mean_g_all:.3f}$, $\sigma={std_g_all:.3f}$)",
    )
    axR.hist(
        g_non, bins=g_bins, histtype="step", color="#1f5a99", ls="-", lw=2.3, zorder=4,
        label=rf"Non-NLS1 ($N={len(g_non)}$, $\langle\Gamma\rangle={mean_g_non:.3f}$, $\sigma={std_g_non:.3f}$)",
    )
    ymax_g = int(math.ceil((int(c_all_g.max()) + 4) / 3.0) * 3)
    axR.set_xlim(1.55, max(2.35, float(g_bins[-1]) + 0.05))
    axR.set_ylim(0, ymax_g + 1.2)
    step_y = 3 if ymax_g <= 18 else 4
    axR.set_yticks(list(range(0, ymax_g + 1, step_y)))
    axR.set_xlabel(r"$\Gamma_{2-10}$")
    axR.set_ylabel("Number of AGNs")
    axR.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cccccc", borderpad=0.30)

    save_fig(fig, "fig1_kTe_tau_27sources")


# ---------------------------------------------------------------------------
# Fig. 2: Double-column (7.2 x 3.25 in) y_slab histogram (NO shaded bands) + 2D (kTe, y_slab) contours
# ---------------------------------------------------------------------------
def make_fig2(sample_rows: list[dict], cont_data: dict) -> None:
    sample_by_src = {r["source"]: r for r in sample_rows}
    fig, (axL, axR) = plt.subplots(1, 2, figsize=get_double_column_size(row_height_scale=1.08))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.955, bottom=0.165, wspace=0.24)

    y_all = np.array([float(r["y_slab"]) for r in sample_rows])
    y_non = np.array([float(r["y_slab"]) for r in sample_rows if is_non_nls1(r)])

    mean_all = float(np.mean(y_all))
    sig_all = float(np.std(np.log10(y_all), ddof=1))
    mean_non = float(np.mean(y_non))
    sig_non = float(np.std(np.log10(y_non), ddof=1))

    # Left panel: y histogram (Delta y = 0.10, covering all synced sources, NO shaded band)
    y_hi_bin = max(0.901, math.ceil(float(y_all.max()) * 10.0) / 10.0 + 0.001)
    bins = np.arange(0.20, y_hi_bin, 0.10)
    c_all_y, _ = np.histogram(y_all, bins=bins)
    axL.hist(
        y_all, bins=bins, histtype="stepfilled", color="#b8c4d4", edgecolor="none", alpha=0.80, zorder=2,
        label=rf"All ($N={len(y_all)}$, $\langle y\rangle={mean_all:.3f}$, ${sig_all:.3f}$ dex)",
    )
    axL.hist(
        y_non, bins=bins, histtype="step", color="#1f5a99", ls="-", lw=2.5, zorder=4,
        label=rf"Non-NLS1 ($N={len(y_non)}$, $\langle y\rangle={mean_non:.3f}$, ${sig_non:.3f}$ dex)",
    )
    axL.axvline(mean_all, color="#555555", ls="--", lw=1.25, zorder=5)
    axL.axvline(mean_non, color="#1f5a99", ls="-", lw=1.4, zorder=5)

    axL.set_xlim(0.15, max(0.95, float(bins[-1]) + 0.05))
    axL.set_ylim(0, max(11.5, float(c_all_y.max()) + 3.5))
    axL.set_xlabel(r"$y$")
    axL.set_ylabel("Number of AGNs")
    axL.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#cccccc", borderpad=0.30)

    # Right panel: exact 2D 1-sigma closed contours in (kTe, y_slab) (NO shaded band, NO colorbar)
    axR.axhline(mean_all, color="#555555", ls="--", lw=1.1, alpha=0.85, zorder=1)
    axR.axhline(mean_non, color="#1f5a99", ls="-", lw=1.25, alpha=0.90, zorder=1)

    for item in cont_data["sources"]:
        sr = sample_by_src[item["source"]]
        cls = classify_4way(sr)
        st = CLASS_STYLE[cls]
        for p in item["polygons_kTe_tau"]:
            arr = np.asarray(p, dtype=float)
            kt_v = arr[:, 0]
            y_v = y_slab(kt_v, arr[:, 1])
            axR.fill(kt_v, y_v, facecolor=st["color"], alpha=0.10, zorder=3)
            axR.plot(kt_v, y_v, ls="-", color=st["color"], lw=0.45, alpha=0.92, zorder=4)
        kt_b = float(item["best_kTe"])
        y_b = float(y_slab(kt_b, float(item["best_tau"])))
        axR.plot(
            [kt_b], [y_b],
            marker=st["marker"], color=st["color"], mfc=st["color"], mec="black", mew=0.35,
            ms=st["ms"], zorder=5,
        )

    axR.set_xscale("log")
    axR.set_xlim(9.5, 560.0)
    axR.set_ylim(0.02, 1.08)
    axR.set_xlabel(r"$kT_{\rm e}\ (\mathrm{keV})$")
    axR.set_ylabel(r"$y$")

    short_lbl = {"BLS1": "BLS1", "CLAGN": "CLAGN", "Disputed": "Disputed", "NLS1": "Core NLS1"}
    sym_handles = [
        Line2D([0], [0], marker=CLASS_STYLE[c]["marker"], color=CLASS_STYLE[c]["color"],
               mec="black", mew=0.45, ms=CLASS_STYLE[c]["ms"] + 0.6, ls="none", label=short_lbl[c])
        for c in CLASS_ORDER
    ]
    leg_sym = axR.legend(handles=sym_handles, loc="lower left", ncol=2, fontsize=7.8, frameon=True,
                         facecolor="white", edgecolor="#cccccc", columnspacing=0.75, borderpad=0.28, labelspacing=0.20)
    axR.add_artist(leg_sym)

    line_handles = [
        Line2D([0], [0], color="#1f5a99", ls="-", lw=1.35, label=r"Non-NLS1 $\langle y\rangle$"),
        Line2D([0], [0], color="#555555", ls="--", lw=1.20, label=r"All $\langle y\rangle$"),
    ]
    axR.legend(handles=line_handles, loc="upper left", fontsize=7.8, frameon=True,
               facecolor="white", edgecolor="#cccccc", handlelength=1.5, borderpad=0.28, labelspacing=0.20)

    save_fig(fig, "fig2_y_hist_and_kTe_y")


# ---------------------------------------------------------------------------
# Fig. 3: Double-column (7.2 x 4.25 in) Left = Full sample;
#         Right stacked = Low-mass (top) & High-mass (bottom) kTe–lambda_Edd
# ---------------------------------------------------------------------------
def make_fig3(sample_rows: list[dict], cont_rows: list[dict]) -> None:
    cont_by_src = {r["source"]: r for r in cont_rows}
    mbh_med = float(np.median([float(r["logMBH"]) for r in sample_rows]))  # 7.41

    fig = plt.figure(figsize=(7.2, 4.25))
    ax_all = fig.add_axes([0.085, 0.115, 0.410, 0.810])
    ax_lo  = fig.add_axes([0.585, 0.555, 0.398, 0.370])
    ax_hi  = fig.add_axes([0.585, 0.115, 0.398, 0.370], sharex=ax_lo)

    panels = [
        (ax_all, sample_rows, r"(a) Full Sample", 7.4, (5.5, 920.0), True),
        (ax_lo,  [r for r in sample_rows if float(r["logMBH"]) < mbh_med],
         rf"(b) Low-Mass ($\log M_{{\rm BH}}/M_\odot < {mbh_med:.2f}$)", 6.4, (5.2, 720.0), False),
        (ax_hi,  [r for r in sample_rows if float(r["logMBH"]) >= mbh_med],
         rf"(c) High-Mass ($\log M_{{\rm BH}}/M_\odot \geq {mbh_med:.2f}$)", 6.4, (5.2, 720.0), True),
    ]

    for ax, sub_all, title, leg_fs, ylim, show_x in panels:
        sub_non = [r for r in sub_all if is_non_nls1(r)]

        for r in sub_all:
            cls = classify_4way(r)
            st = CLASS_STYLE[cls]
            cr = cont_by_src[r["source"]]
            ledd = 10.0 ** float(r["logEdd"])
            kt = float(r["kTe_keV"])
            ms_p = st["ms"] + (0.45 if ax is ax_all else 0.20)
            if cr.get("kTe_err_minus"):
                kt_m, kt_p = float(cr["kTe_err_minus"]), float(cr["kTe_err_plus"])
                ax.errorbar(
                    [ledd], [kt], yerr=[[kt_m], [kt_p]],
                    fmt=st["marker"], color=st["color"], mfc=st["color"], mec="black", mew=0.45,
                    ms=ms_p, ecolor=st["color"], elinewidth=0.85, alpha=0.93, zorder=5,
                )
            else:
                ax.plot(
                    [ledd], [kt], marker=st["marker"], color=st["color"], mfc=st["color"],
                    mec="black", mew=0.55, ms=ms_p, ls="none", alpha=0.90, zorder=5,
                )

        trend_handles = []
        for tag, sub, col, ls, lw in [
            ("All", sub_all, "#333333", "--", 1.30),
            ("Non-NLS1", sub_non, "#1f5a99", "-", 1.55),
        ]:
            lx = np.array([float(r["logEdd"]) for r in sub])
            ly = np.log10(np.array([float(r["kTe_keV"]) for r in sub]))
            slope, icpt = np.polyfit(lx, ly, 1)
            lx_line = np.linspace(lx.min() - 0.08, lx.max() + 0.08, 100)
            ax.plot(10.0 ** lx_line, 10.0 ** (slope * lx_line + icpt), color=col, ls=ls, lw=lw, alpha=0.92, zorder=3)
            sign_b = "+" if icpt >= 0 else "-"
            lbl = rf"{tag}: $\log kT_{{\rm e}}={slope:+.2f}\log\lambda_{{\rm Edd}}{sign_b}{abs(icpt):.2f}$"
            trend_handles.append(Line2D([0], [0], color=col, ls=ls, lw=lw, label=lbl))

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.0028, 2.2)
        ax.set_ylim(*ylim)
        ax.set_ylabel(r"$kT_{\rm e}\ (\mathrm{keV})$", fontsize=9.4)
        if show_x:
            ax.set_xlabel(r"$\lambda_{\rm Edd}$", fontsize=9.6)
        else:
            ax.tick_params(labelbottom=False)
        ax.set_title(title, fontsize=9.2, pad=4)
        ax.grid(True, which="major", ls=":", lw=0.4, alpha=0.4)
        ax.tick_params(labelsize=8.2)
        leg_t = ax.legend(handles=trend_handles, loc="lower left", fontsize=leg_fs, frameon=True,
                          facecolor="white", edgecolor="#cccccc", handlelength=1.25, borderpad=0.25, labelspacing=0.18)
        ax.add_artist(leg_t)

    sym_handles = [
        Line2D([0], [0], marker=CLASS_STYLE[c]["marker"], color=CLASS_STYLE[c]["color"],
               mec="black", mew=0.45, ms=CLASS_STYLE[c]["ms"] + 0.65, ls="none",
               label={"BLS1": "BLS1", "CLAGN": "CLAGN", "Disputed": "Disputed", "NLS1": "Core NLS1"}[c])
        for c in CLASS_ORDER
    ]
    ax_all.legend(handles=sym_handles, loc="upper right", ncol=2, fontsize=7.6, frameon=True,
                  facecolor="white", edgecolor="#cccccc", borderpad=0.28, labelspacing=0.22,
                  columnspacing=0.8, handletextpad=0.35)

    save_fig(fig, "fig3_kTe_lambdaEdd_mass_split")


# ---------------------------------------------------------------------------
# Fig. 4: Double-column (7.2 x 3.25 in) (kTe, tau) & (kTe, y_slab) equilibrium curves
# ---------------------------------------------------------------------------
def make_fig4(sample_rows: list[dict]) -> None:
    model = SlabEquilibriumModel(seed_eV=5)
    kt_grid = np.geomspace(10.0, 500.0, 95)

    d_specs = [
        (0.0, "#e6a817", r"$d=0$"),
        (0.5, "#c0395b", r"$d=0.5$"),
        (2.0, "#5e1791", r"$d=2.0$"),
    ]
    g_specs = [
        (0.1, ":", 1.15, r"$g=0.1$"),
        (0.3, "--", 1.20, r"$g=0.3$"),
        (1.0, "-", 1.30, r"$g=1.0$"),
    ]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=get_double_column_size(row_height_scale=1.08))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.955, bottom=0.165, wspace=0.22)

    for d_val, d_col, _ in d_specs:
        for g_val, ls, lw, _ in g_specs:
            kts, taus, ys = [], [], []
            for kt in kt_grid:
                sol = model.solve_tau_at_kTe(float(kt), d_val, g_val)
                if sol is not None:
                    kts.append(sol["kTe_keV"])
                    taus.append(sol["tau_T"])
                    ys.append(sol["y_slab"])
            if len(kts) >= 2:
                axL.plot(kts, taus, color=d_col, ls=ls, lw=lw, alpha=0.93, zorder=2)
                axR.plot(kts, ys, color=d_col, ls=ls, lw=lw, alpha=0.93, zorder=2)

    for r in sample_rows:
        cls = classify_4way(r)
        st = CURVE_PT_STYLE[cls]
        kt = float(r["kTe_keV"])
        tau = float(r["tau_T"])
        yv = float(r["y_slab"])
        mec = "white" if st["color"] == "#111111" else "black"
        axL.scatter([kt], [tau], marker=st["marker"], s=st["ms"] ** 2 + 2.5,
                    c=st["color"], edgecolors=mec, linewidths=0.35, zorder=5)
        axR.scatter([kt], [yv], marker=st["marker"], s=st["ms"] ** 2 + 2.5,
                    c=st["color"], edgecolors=mec, linewidths=0.35, zorder=5)

    axL.set_xscale("log")
    axL.set_yscale("log")
    axL.set_xlim(9.5, 560.0)
    axL.set_ylim(0.015, 7.2)
    axL.set_xlabel(r"$kT_{\rm e}\ (\mathrm{keV})$")
    axL.set_ylabel(r"$\tau_{\rm T}$")

    axR.set_xscale("log")
    axR.set_xlim(9.5, 560.0)
    axR.set_ylim(0.05, 1.38)
    axR.set_xlabel(r"$kT_{\rm e}\ (\mathrm{keV})$")
    axR.set_ylabel(r"$y$")

    curve_handles = [Line2D([0], [0], color=c, lw=1.4, label=lbl) for _, c, lbl in d_specs]
    curve_handles += [Line2D([0], [0], color="#333333", ls=ls, lw=1.25, label=lbl) for _, ls, _, lbl in g_specs]
    axL.legend(handles=curve_handles, loc="lower left", ncol=2, fontsize=8.0, frameon=True,
               facecolor="white", edgecolor="#cccccc", columnspacing=0.75, handlelength=1.4, borderpad=0.28, labelspacing=0.20)

    short_lbl = {"BLS1": "BLS1", "CLAGN": "CLAGN", "Disputed": "Disputed", "NLS1": "Core NLS1"}
    sym_handles = [
        Line2D([0], [0], marker=CURVE_PT_STYLE[c]["marker"], color=CURVE_PT_STYLE[c]["color"],
               mec="black", mew=0.45, ms=CURVE_PT_STYLE[c]["ms"] + 0.6, ls="none", label=short_lbl[c])
        for c in CLASS_ORDER
    ]
    axR.legend(handles=sym_handles, loc="upper left", ncol=2, fontsize=8.0, frameon=True,
               facecolor="white", edgecolor="#cccccc", columnspacing=0.75, borderpad=0.28, labelspacing=0.20)

    save_fig(fig, "fig4_dloc_g_equilibrium_2panel")


# ---------------------------------------------------------------------------
# Fig. 5: Double-column (7.2 x 5.20 in) 2x3 HBM (d, g) posteriors
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    arr = np.load(HBM_NPZ)
    summ = json.loads(HBM_JSON.read_text())
    d_loc = arr["d_loc"]
    g_arr = arr["g"]
    DD, GG = np.meshgrid(d_loc, g_arr, indexing="ij")

    rows_spec = [
        ("fiducial",  "Null Hypothesis\n$g$"),
        ("global_Cg", "Global $C=g$\n$g$"),
    ]
    sc = summ.get("sample_counts", {"all27": 27, "non_nls1_22": 22, "core_nls1_5": 5})
    cols_spec = [
        ("all27",       rf"All 2D-Complete ($N={sc['all27']}$)", "Purples", "#54278f", 0.35),
        ("non_nls1_22", rf"Non-NLS1 ($N={sc['non_nls1_22']}$)",  "Blues",   "#1f5a99", 0.35),
        ("core_nls1_5", rf"Core NLS1 ($N={sc['core_nls1_5']}$)", "Reds",    "#cb181d", 0.85),
    ]

    fig, axes = plt.subplots(2, 3, figsize=get_double_column_size(row_height_scale=1.72), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.935, bottom=0.11, wspace=0.14, hspace=0.18)

    for r_idx, (pname, ylabel_str) in enumerate(rows_spec):
        for c_idx, (sname, col_lbl, cmap_name, line_col, dmax) in enumerate(cols_spec):
            ax = axes[r_idx, c_idx]
            key = f"{sname}__{pname}"
            pdf = arr[f"pdf2d__{key}"]
            res = summ["main_5eV"][sname][pname]
            l68, l95 = res["levels_dg"]
            p_norm = pdf / max(float(pdf.max()), 1e-30)

            ax.pcolormesh(DD, GG, p_norm, cmap=cmap_name, shading="auto", vmin=0.0, vmax=1.0, alpha=0.88, rasterized=True)
            if l95 < l68:
                ax.contour(DD, GG, pdf, levels=[l95, l68], colors=[line_col, "#111111"],
                           linewidths=[1.0, 1.4], linestyles=["--", "-"])
            ax.plot(res["MAP_dloc_g"][0], res["MAP_dloc_g"][1], marker="*", ms=6.2,
                    color="#ffcc00", mec="#111111", mew=0.45, zorder=6)

            dq = res["d_loc_q"]
            gq = res["g_q"]
            sq = res["sigma_int_dex_q"]
            txt = (
                rf"$d = {dq[2]:.3f}^{{+{dq[3]-dq[2]:.3f}}}_{{-{dq[2]-dq[1]:.3f}}}$" + "\n"
                rf"$g = {gq[2]:.3f}^{{+{gq[3]-gq[2]:.3f}}}_{{-{gq[2]-gq[1]:.3f}}}$" + "\n"
                rf"$\sigma_{{\rm int}} = {sq[2]:.3f}$ dex"
            )
            if pname == "global_Cg":
                fgq = summ["global_Cg_fglob_plane"][sname]["f_glob_q"]
                txt += "\n" + rf"$f = {fgq[2]:.2f}^{{+{fgq[3]-fgq[2]:.2f}}}_{{-{fgq[2]-fgq[1]:.2f}}}$"

            ax.text(
                0.96, 0.96, txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=7.6, bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.92),
            )

            ax.set_xlim(0.0, dmax)
            ax.set_ylim(0.01, 1.0)
            ax.tick_params(labelsize=9.0)
            ax.grid(True, ls=":", lw=0.4, alpha=0.35)
            if r_idx == 0:
                ax.set_title(col_lbl, fontsize=10.0, pad=5)
            if r_idx == 1:
                ax.set_xlabel(r"$d = C(1-f)/f$", fontsize=10.0)
            if c_idx == 0:
                ax.set_ylabel(ylabel_str, fontsize=10.0)

    leg_h = [
        Line2D([0], [0], color="#111111", lw=1.4, ls="-", label="68%"),
        Line2D([0], [0], color="#555555", lw=1.0, ls="--", label="95%"),
        Line2D([0], [0], marker="*", color="#ffcc00", mec="#111111", mew=0.45, ms=6.0, ls="none", label="MAP"),
    ]
    axes[0, 0].legend(handles=leg_h, loc="lower left", fontsize=7.6, frameon=True,
                      facecolor="white", edgecolor="#cccccc", handlelength=1.4, borderpad=0.26, labelspacing=0.18)

    save_fig(fig, "fig5_hbm_posteriors_2x3")


# ---------------------------------------------------------------------------
# Fig. 6: Double-column (7.2 x 3.30 in) Pair balance (NO colorbar; black/yellow/red points)
# ---------------------------------------------------------------------------
def make_fig6(sample_rows: list[dict], cont_rows: list[dict]) -> None:
    sample_by_src = {r["source"]: r for r in sample_rows}
    cont_by_src = {r["source"]: r for r in cont_rows}
    pair_rows = list(csv.DictReader(PAIR_CSV.open()))

    fig, (axL, axR) = plt.subplots(1, 2, figsize=get_double_column_size(row_height_scale=1.10), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.955, bottom=0.165, wspace=0.055)

    d_colors = {0.0: "#f4b942", 0.5: "#c0395b", 2.0: "#5e1791"}
    g_styles = {0.1: ":", 0.3: "--", 1.0: "-"}
    for d_val in (0.0, 0.5, 2.0):
        for g_val in (0.1, 0.3, 1.0):
            sub = [
                r for r in pair_rows
                if abs(float(r["d_loc"]) - d_val) < 1e-6
                and abs(float(r["g"]) - g_val) < 1e-6
                and abs(math.log(max(float(r["A_model"]), 1e-30) / max(float(r["A_required"]), 1e-30))) < 0.05
            ]
            sub.sort(key=lambda r: float(r["kTe_keV"]))
            kts = np.array([float(r["kTe_keV"]) for r in sub])
            taus = np.array([float(r["tau_T"]) for r in sub])
            ls = np.array([float(r["l_diss_local"]) for r in sub])
            mask = np.isfinite(ls) & (ls > 0)
            axL.plot(kts[mask], ls[mask], color=d_colors[d_val], ls=g_styles[g_val], lw=1.15, alpha=0.95, zorder=2)
            axR.plot(taus[mask], ls[mask], color=d_colors[d_val], ls=g_styles[g_val], lw=1.15, alpha=0.95, zorder=2)

    if HEMI_CSV.exists():
        h_rows = list(csv.DictReader(HEMI_CSV.open()))
        h_rows.sort(key=lambda r: float(r["kTe_keV"]))
        h_kt = np.array([float(r["kTe_keV"]) for r in h_rows])
        h_tau = np.array([float(r["tau_T"]) for r in h_rows])
        h_lflux = np.array([float(r["l_diss_flux"]) for r in h_rows])
        h_ok = np.isfinite(h_lflux) & (h_lflux > 0)
        axL.plot(h_kt[h_ok], h_lflux[h_ok], "-", color="#111111", lw=1.45, zorder=4)
        axR.plot(h_tau[h_ok], h_lflux[h_ok], "-", color="#111111", lw=1.45, zorder=4)

    COEFF_FID = 3672.0 * 1.0 * 0.1 / 30.0
    for src, sr in sample_by_src.items():
        cls = classify_4way(sr)
        st = CURVE_PT_STYLE[cls]
        cr = cont_by_src[src]
        kt = float(sr["kTe_keV"])
        tau = float(sr["tau_T"])
        has_err = bool(cr.get("kTe_err_minus"))
        kt_m = float(cr["kTe_err_minus"]) if has_err else 0.0
        kt_p = float(cr["kTe_err_plus"]) if has_err else 0.0
        tau_m = float(cr["tau_err_minus"]) if has_err else 0.0
        tau_p = float(cr["tau_err_plus"]) if has_err else 0.0
        l_fid = COEFF_FID * (10.0 ** float(sr["logEdd"]))
        ecol = "#333333" if st["color"] == "#111111" else ("#b7950b" if st["color"] == "#f1c40f" else st["color"])
        mec = "white" if st["color"] == "#111111" else "black"

        for ax_p, xv, xm, xp in [(axL, kt, kt_m, kt_p), (axR, tau, tau_m, tau_p)]:
            if has_err:
                ax_p.errorbar(
                    [xv], [l_fid], xerr=[[xm], [xp]],
                    fmt=st["marker"], color=st["color"], mfc=st["color"], mec=mec, mew=0.45,
                    ms=st["ms"] + 0.2, ecolor=ecol, elinewidth=0.85, alpha=0.93, zorder=5,
                )
            else:
                ax_p.plot(
                    [xv], [l_fid], marker=st["marker"], color=st["color"], mfc=st["color"],
                    mec=mec, mew=0.50, ms=st["ms"] + 0.2, ls="none", alpha=0.90, zorder=5,
                )

    for a in (axL, axR):
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_ylim(0.03, 1000.0)

    axL.set_xlim(9.5, 550.0)
    axR.set_xlim(0.020, 7.5)
    axL.set_xlabel(r"$kT_{\rm e}\ (\mathrm{keV})$")
    axL.set_ylabel(r"$l_{\rm diss,local}$")
    axR.set_xlabel(r"$\tau_{\rm T}$")

    axL.text(11.5, 0.044, "No Pair\n(e–p dominated)", fontsize=8.0, color="#222222", ha="left", va="bottom")
    axL.text(320.0, 140.0, "No Pair\nBalance", fontsize=8.0, color="#222222", ha="center", va="center")
    axR.text(2.6, 0.044, "No Pair\n(e–p dominated)", fontsize=8.0, color="#222222", ha="center", va="bottom")
    axR.text(0.022, 320.0, "No Pair\nBalance", fontsize=7.8, color="#222222", ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82), zorder=6)

    curve_handles = [
        Line2D([0], [0], color=d_colors[0.0], lw=1.3, label=r"$d=0$"),
        Line2D([0], [0], color=d_colors[0.5], lw=1.3, label=r"$d=0.5$"),
        Line2D([0], [0], color=d_colors[2.0], lw=1.3, label=r"$d=2.0$"),
        Line2D([0], [0], color="#111111", lw=1.45, label=r"Hemi."),
        Line2D([0], [0], color="#333333", ls=":", lw=1.2, label=r"$g=0.1$"),
        Line2D([0], [0], color="#333333", ls="--", lw=1.2, label=r"$g=0.3$"),
        Line2D([0], [0], color="#333333", ls="-", lw=1.2, label=r"$g=1.0$"),
    ]
    axL.legend(handles=curve_handles, loc="upper left", ncol=2, fontsize=7.6, frameon=True,
               facecolor="white", edgecolor="#cccccc", columnspacing=0.65, handlelength=1.4, borderpad=0.28, labelspacing=0.18)

    short_lbl = {"BLS1": "BLS1", "CLAGN": "CLAGN", "Disputed": "Disputed", "NLS1": "Core NLS1"}
    sym_handles = [
        Line2D([0], [0], marker=CURVE_PT_STYLE[c]["marker"], color=CURVE_PT_STYLE[c]["color"],
               mec="black", mew=0.45, ms=CURVE_PT_STYLE[c]["ms"] + 0.6, ls="none", label=short_lbl[c])
        for c in CLASS_ORDER
    ]
    axR.legend(handles=sym_handles, loc="upper right", fontsize=8.0, frameon=True,
               facecolor="white", edgecolor="#cccccc", borderpad=0.28, labelspacing=0.20)

    save_fig(fig, "fig6_pair_balance_27sources")


# ---------------------------------------------------------------------------
# Fig. 7: 3-column (7.2 x 2.95 in) Broadband spectral factor + f(lambda_Edd)
#         & C(lambda_Edd) under Gupta et al. (2024, BASS) & Duras et al. (2020)
# ---------------------------------------------------------------------------
def make_fig7(sample_rows: list[dict]) -> None:
    arr = np.load(HBM_NPZ)
    r5 = json.loads(KAPPA_RATIOS.read_text())["fixed_5eV"]
    s_by_src = {r["source"]: r for r in sample_rows}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.95))
    fig.subplots_adjust(left=0.070, right=0.988, top=0.895, bottom=0.175, wspace=0.31)

    mk_map = {"BLS1": "o", "CLAGN": "s", "Disputed": "D", "NLS1": "^"}
    col_map = {"BLS1": "#111111", "CLAGN": "#111111", "Disputed": "#f1c40f", "NLS1": "#d62728"}
    y_top_a = 7.65
    for s5 in r5:
        cls = classify_4way(s_by_src[s5["source"]])
        c = col_map[cls]
        mk = mk_map[cls]
        mec = "white" if c == "#111111" else "black"
        yv = s5["ratio_Lcomp_over_L210_mu05_comp_refl"]
        if yv <= y_top_a:
            ax1.scatter(s5["lambda_Edd"], yv,
                        c=c, marker=mk, s=18 if cls != "NLS1" else 22, edgecolors=mec, linewidths=0.4, zorder=5)
        else:
            ax1.annotate(
                "", xy=(s5["lambda_Edd"], y_top_a - 0.04), xytext=(s5["lambda_Edd"], y_top_a - 0.42),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=c, lw=1.1),
                zorder=6,
            )
            ax1.text(s5["lambda_Edd"] * 0.84, y_top_a - 0.16, rf"${yv:.1f}$",
                     color=c, fontsize=6.6, ha="right", va="top", fontweight="bold", zorder=6)

    non5 = [x for x in r5 if is_non_nls1(s_by_src[x["source"]])]
    lx = np.log10([x["lambda_Edd"] for x in non5])
    ly = np.array([x["ratio_Lcomp_over_L210_mu05_comp_refl"] for x in non5])
    coef = np.polyfit(lx, ly, 1)
    xg = np.geomspace(2.2e-3, 1.5, 120)
    fit_line, = ax1.plot(xg, coef[0] * np.log10(xg) + coef[1], color="#1f5a99", ls="--", lw=1.25, alpha=0.88)
    ax1.set_xscale("log"); ax1.set_xlim(1.7e-3, 2.2); ax1.set_ylim(3.55, y_top_a)
    ax1.set_xlabel(r"$\lambda_{\rm Edd}$", fontsize=9.2)
    ax1.set_ylabel(r"$L_{\rm comp}^\uparrow / L_{2-10}$", fontsize=9.2)
    ax1.set_title(r"(a) Spectral factor ($5\,\mathrm{eV}$)", fontsize=8.8, pad=4)
    ax1.grid(True, ls=":", lw=0.4, alpha=0.4)
    leg_cls = ax1.legend(handles=[
        Line2D([0], [0], marker="o", color="w", mfc="#111111", ms=3.9, label="BLS1"),
        Line2D([0], [0], marker="s", color="w", mfc="#111111", ms=3.7, label="CLAGN"),
        Line2D([0], [0], marker="D", color="w", mfc="#f1c40f", mec="black", mew=0.4, ms=3.8, label="Disputed"),
        Line2D([0], [0], marker="^", color="w", mfc="#d62728", mec="black", mew=0.4, ms=4.2, label="Core NLS1"),
    ], loc="upper right", fontsize=6.3, frameon=True, facecolor="white", edgecolor="#cccccc",
               borderpad=0.24, labelspacing=0.20, handletextpad=0.35)
    ax1.add_artist(leg_cls)
    ax1.legend(handles=[
        Line2D([0], [0], color="#1f5a99", ls="--", lw=1.25,
               label=rf"${coef[0]:.2f}\log\lambda_{{\rm Edd}}+{coef[1]:.2f}$"),
    ], loc="lower left", fontsize=6.2, frameon=True, facecolor="white", edgecolor="#cccccc",
               handlelength=1.4, borderpad=0.24, handletextpad=0.4)

    d_loc = arr["d_loc"]
    g_arr = arr["g"]
    pdf_non = arr["pdf2d__non_nls1_22__fiducial"]
    # Refine the 2D posterior onto a dense grid (especially near d=0 where f->1 clips d<=0.02)
    # so the C<=g boundary integral has zero discrete grid stair-stepping.
    spl_pdf = RectBivariateSpline(d_loc, g_arr, pdf_non, kx=3, ky=3)
    d_fine = 0.45 * (np.linspace(0.0, 1.0, 360) ** 1.7)
    g_fine = np.linspace(float(g_arr[0]), 0.55, 280)
    wd_f = np.gradient(d_fine)
    wg_f = np.gradient(g_fine)
    pdf_fine = np.maximum(spl_pdf(d_fine, g_fine, grid=True), 0.0)
    DD, GG = np.meshgrid(d_fine, g_fine, indexing="ij")
    d_grid = DD.ravel()
    g_grid = GG.ravel()
    w_grid = (pdf_fine * np.outer(wd_f, wg_f)).ravel()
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

    def invert_f_uncon(rx_val, eta_v, psc_v):
        f_s = (rx_val / (1.0 - eta_v)) * ((1.0 - psc_v * g_grid * eta_v) / (1.0 + psc_v * d_grid))
        return w_quantiles(f_s, w_grid)

    def invert_C_phys(rx_val, eta_v, psc_v, min_mass=0.05):
        f_s = (rx_val / (1.0 - eta_v)) * ((1.0 - psc_v * g_grid * eta_v) / (1.0 + psc_v * d_grid))
        in_b = (f_s > 0.0) & (f_s < 0.9999)
        C_s = np.where(in_b, d_grid * f_s / np.maximum(1.0 - f_s, 1e-12), np.inf)
        valid = in_b & (C_s <= g_grid)
        if float(w_grid[valid].sum()) < min_mass:
            return None
        return w_quantiles(C_s[valid], w_grid[valid])

    # Shade unphysical f > 1 static-slab region on Panel (b)
    ax2.axhspan(1.0, 1.50, color="#d9d9d9", alpha=0.58, zorder=0)
    ax2.axhline(1.0, color="#555555", ls=":", lw=0.95, zorder=2)
    ax2.text(0.95, 0.91, r"$f > 1$", transform=ax2.transAxes,
             ha="right", va="top", fontsize=7.6, color="#444444", fontweight="bold")

    lam_grid = np.geomspace(4.0e-3, 1.50, 140)
    models_spec = [
        ("Gupta+24 (BASS)", kappa_gupta, "#1f5a99", "-", "o"),
        ("Duras+20",        kappa_duras, "#d95f0e", "--", "s"),
    ]
    for m_lbl, kfn, col, ls, mk in models_spec:
        # Panel (b): Global f over full range (including f > 1)
        f16_all, f50_all, f84_all = [], [], []
        # Panel (c): Covering factor C over physical f < 1 & C <= g region
        lg_c, c16, c50, c84 = [], [], [], []
        for lam in lam_grid:
            S_sm = float(coef[0] * np.log10(lam) + coef[1])
            rx_sm = S_sm / kfn(lam)
            fq = invert_f_uncon(rx_sm, eta_m, psc_m)
            f16_all.append(fq[0]); f50_all.append(fq[1]); f84_all.append(fq[2])
            cq = invert_C_phys(rx_sm, eta_m, psc_m, min_mass=0.05)
            if cq is not None:
                lg_c.append(lam)
                c16.append(cq[0]); c50.append(cq[1]); c84.append(cq[2])

        ax2.plot(lam_grid, f50_all, color=col, ls=ls, lw=1.5, label=m_lbl, zorder=4)
        ax2.fill_between(lam_grid, f16_all, f84_all, color=col, alpha=0.14, lw=0, zorder=2)

        lg_c = np.array(lg_c)
        ax3.plot(lg_c, c50, color=col, ls=ls, lw=1.5, label=m_lbl, zorder=4)
        ax3.fill_between(lg_c, c16, c84, color=col, alpha=0.16, lw=0, zorder=2)

        # Individual 22 Non-NLS1 sources
        sx_f, sf_pts = [], []
        sx_c, sc_pts = [], []
        for x in non5:
            rx_i = x["ratio_Lcomp_over_L210_mu05_comp_refl"] / kfn(x["lambda_Edd"])
            fq = invert_f_uncon(rx_i, x["eta"], x["p_sc"])
            sx_f.append(x["lambda_Edd"]); sf_pts.append(fq[1])
            cq = invert_C_phys(rx_i, x["eta"], x["p_sc"], min_mass=0.05)
            if cq is not None:
                sx_c.append(x["lambda_Edd"]); sc_pts.append(cq[1])
        ax2.scatter(sx_f, sf_pts, c=col, marker=mk, s=14, edgecolors="white", linewidths=0.35, alpha=0.90, zorder=5)
        ax3.scatter(sx_c, sc_pts, c=col, marker=mk, s=14, edgecolors="white", linewidths=0.35, alpha=0.90, zorder=5)

    ax2.set_xscale("log"); ax2.set_xlim(3.0e-3, 2.2); ax2.set_ylim(0.10, 1.48)
    ax2.set_xlabel(r"$\lambda_{\rm Edd}$", fontsize=9.2)
    ax2.set_ylabel(r"Global $f$", fontsize=9.2)
    ax2.set_title(r"(b) Implied $f(\lambda_{\rm Edd})$", fontsize=8.8, pad=4)
    ax2.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax2.legend(loc="lower left", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#cccccc",
               handlelength=1.6, borderpad=0.24, labelspacing=0.22)

    ax3.set_xscale("log"); ax3.set_xlim(3.0e-3, 2.2); ax3.set_ylim(0.0, 0.245)
    ax3.set_xlabel(r"$\lambda_{\rm Edd}$", fontsize=9.2)
    ax3.set_ylabel(r"Covering factor $C$", fontsize=9.2)
    ax3.set_title(r"(c) Implied $C(\lambda_{\rm Edd})$", fontsize=8.8, pad=4)
    ax3.grid(True, ls=":", lw=0.4, alpha=0.4)
    ax3.text(0.96, 0.94, r"$f/C \approx 6$" + "\u2013" + r"$7$" + "\n(68% HBM bands)", transform=ax3.transAxes,
             ha="right", va="top", fontsize=6.4, color="#333333",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.92))

    for a in (ax1, ax2, ax3):
        a.tick_params(labelsize=8.0)

    save_fig(fig, "fig7_spectral_factor_and_fC_evolution")


# ---------------------------------------------------------------------------
# Fig. B1 (Appendix B): Double-column (7.2 x 6.0 in) 2x2 radiative-transfer maps
# ---------------------------------------------------------------------------
def make_figB1(sample_rows: list[dict]) -> None:
    def load_csv(path: Path):
        with path.open() as f:
            hdr = f.readline().strip().split(",")[1:]
        kTe = np.array([float(h.split("_kTe_")[-1]) for h in hdr], dtype=float)
        rows = np.loadtxt(path, delimiter=",", skiprows=1)
        return rows[:, 0], kTe, rows[:, 1:]

    tau, kTe, A = load_csv(MAP_DIR / "A_5eV_36x36.csv")
    _, _, eta = load_csv(MAP_DIR / "eta_5eV_36x36.csv")
    _, _, psc = load_csv(MAP_DIR / "psc_5eV_36x36.csv")
    _, _, alb = load_csv(MAP_DIR / "albedo_reflect_5eV_36x36.csv")

    ke = geom_edges(kTe)
    te = geom_edges(tau)
    y_non = np.array([float(r["y_slab"]) for r in sample_rows if is_non_nls1(r)])
    y_mean = float(np.mean(y_non))
    sig_logy = float(np.std(np.log10(y_non), ddof=1))
    k_line = np.geomspace(kTe[0], kTe[-1], 300)
    t_mid = tau_for_y(k_line, y_mean)
    t_lo = tau_for_y(k_line, y_mean * 10.0 ** (-sig_logy))
    t_hi = tau_for_y(k_line, y_mean * 10.0 ** (+sig_logy))

    fig, axes = plt.subplots(2, 2, figsize=get_double_column_size(row_height_scale=2.0))
    fig.subplots_adjust(left=0.09, right=0.935, top=0.955, bottom=0.085, wspace=0.30, hspace=0.28)

    specs = [
        (axes[0, 0], np.maximum(A, 1e-2), r"(a) Amplification factor $A$", r"$A$", True, 0.02, 5e4),
        (axes[0, 1], eta, r"(b) Downward fraction $\eta$", r"$\eta$", False, 0.49, 0.65),
        (axes[1, 0], psc, r"(c) Scattering probability $p_{\rm sc}$", r"$p_{\rm sc}$", False, 0.0, 1.0),
        (axes[1, 1], np.maximum(alb, 1e-4), r"(d) Cold-disc albedo $a$", r"$a$", True, 1e-3, 0.40),
    ]

    for ax, Z, title, cblab, is_log, vmin, vmax in specs:
        norm = LogNorm(vmin=vmin, vmax=vmax) if is_log else None
        im = ax.pcolormesh(ke, te, Z, cmap="viridis", norm=norm,
                           vmin=None if is_log else vmin, vmax=None if is_log else vmax,
                           shading="flat", rasterized=True)
        mask = (t_mid >= tau[0]) & (t_mid <= tau[-1])
        ax.fill_between(k_line, np.clip(t_lo, tau[0], tau[-1]), np.clip(t_hi, tau[0], tau[-1]),
                        color="white", alpha=0.22, zorder=3)
        ax.plot(k_line[mask], t_mid[mask], "-", color="black", lw=1.3, zorder=4)
        ax.plot(k_line[mask], t_mid[mask], "--", color="white", lw=0.75, zorder=5)

        for r in sample_rows:
            cls = classify_4way(r)
            st = CURVE_PT_STYLE[cls]
            fc = "white" if cls in ("BLS1", "CLAGN") else ("#f1c40f" if cls == "Disputed" else "#ff4d4d")
            ax.scatter([float(r["kTe_keV"])], [float(r["tau_T"])],
                       marker=st["marker"], s=8 if cls != "NLS1" else 10,
                       c=fc, edgecolors="black", linewidths=0.35, alpha=0.92, zorder=6)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(kTe[0], kTe[-1])
        ax.set_ylim(tau[0], tau[-1])
        ax.set_title(title, fontsize=9.8, pad=4)
        ax.set_xlabel(r"$kT_{\rm e}\ (\mathrm{keV})$", fontsize=9.5)
        ax.set_ylabel(r"$\tau_{\rm T}$", fontsize=9.5)
        ax.tick_params(labelsize=8.5)
        cb = fig.colorbar(im, ax=ax, pad=0.025, aspect=22)
        cb.set_label(cblab, fontsize=9.5)
        cb.ax.tick_params(labelsize=8.0)

    leg_h = [
        Line2D([0], [0], marker="o", color="white", mec="black", mew=0.45, ms=4.0, ls="none", label="BLS1"),
        Line2D([0], [0], marker="s", color="white", mec="black", mew=0.45, ms=3.8, ls="none", label="CLAGN"),
        Line2D([0], [0], marker="D", color="#f1c40f", mec="black", mew=0.45, ms=4.0, ls="none", label="Disputed"),
        Line2D([0], [0], marker="^", color="#ff4d4d", mec="black", mew=0.45, ms=4.4, ls="none", label="Core NLS1"),
    ]
    axes[0, 0].legend(handles=leg_h, loc="lower left", fontsize=8.0, frameon=True,
                      facecolor="white", edgecolor="#cccccc", borderpad=0.28, labelspacing=0.20)

    save_fig(fig, "figB1_rt_maps_5eV_2x2")


def main() -> None:
    apply_mnras_style()
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    sample_rows = list(csv.DictReader(SAMPLE_CSV.open()))
    cont_rows = list(csv.DictReader(CONT_CSV.open()))
    cont_data = json.loads(CONT_JSON.read_text())

    counts = {c: sum(1 for r in sample_rows if classify_4way(r) == c) for c in CLASS_ORDER}
    print(f"Loaded {len(sample_rows)} synced primary AGNs: {counts}")

    make_fig1(sample_rows, cont_data)
    make_fig2(sample_rows, cont_data)
    make_fig3(sample_rows, cont_rows)
    make_fig4(sample_rows)
    make_fig5()
    make_fig6(sample_rows, cont_rows)
    make_fig7(sample_rows)
    make_figB1(sample_rows)
    print("All 8 MNRAS-sized publication figures (Figs. 1-7 + Fig. B1) rendered successfully!")


if __name__ == "__main__":
    main()
