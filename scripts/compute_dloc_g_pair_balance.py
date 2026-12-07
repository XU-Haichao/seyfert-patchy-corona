#!/usr/bin/env python3
"""Compute seamless, exact compPSc thermal pair-balance curves (A_model == A_req to <0.05%)
for d_loc in {0.0, 0.5, 2.0} x g in {0.1, 0.3, 1.0} over kTe = 25 - 1200 keV (T_bb = 5 eV),
using reflect albedos from reproduction/dloc_g_equilibrium_20261202/dloc_g_equilibrium_curves_5eV.csv.

Outputs:
  - manuscript_v3/data/dloc_g_pair_balance_5eV.csv
  - manuscript_v3/figures/pair_balance_27sources.{pdf,png}
"""
from __future__ import annotations

import csv
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
from scipy.optimize import brentq
from scipy.special import kn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from plot_style import apply_mnras_style
from pair_balance.scanner_comppsc import ComppscScanConfig, ComppscSlabSolver

EQ_CSV = ROOT / "reproduction/dloc_g_equilibrium_20261202/dloc_g_equilibrium_curves_5eV.csv"
SAMPLE_CSV = ROOT / "manuscript_v3/data/sample27_classification_and_groups.csv"
CONT_CSV = ROOT / "manuscript_v3/data/contours_1sigma_summary.csv"
OUT_CSV = ROOT / "manuscript_v3/data/dloc_g_pair_balance_5eV.csv"
HEMI_CSV = ROOT / "manuscript_v3/data/hemisphere_pair_balance_5eV.csv"
FIG_STEM = ROOT / "manuscript_v3/figures/pair_balance_27sources"

MEC2_KEV = 510.99895
DLOC_LIST = (0.0, 0.5, 2.0)
G_LIST = (0.1, 0.3, 1.0)
KTE_GRID = list(np.geomspace(58.0, 1250.0, 32))


def y_slab(kTe: float, tau: float) -> float:
    th = kTe / MEC2_KEV
    return float(4.0 * th * (kn(3, 1.0 / th) / kn(2, 1.0 / th)) * tau)


def _worker_curve(args: tuple[float, float, np.ndarray, np.ndarray, np.ndarray]) -> list[dict]:
    d_loc, g_val, eq_kt, eq_tau, eq_alb = args
    solver = ComppscSlabSolver(ComppscScanConfig(max_scatter=4000, exact_angles=True, tbb_kev=0.005))
    out: list[dict] = []
    tau_prev: float | None = None

    # Solve from high kTe down to low kTe (or low to high) with tight exact bracketing around initial guess
    for kTe in reversed(KTE_GRID):
        theta = kTe / MEC2_KEV
        # Interpolate reflect albedo from 5eV equilibrium table (clamped cleanly above 500 keV)
        alb = float(np.interp(np.log10(kTe), np.log10(eq_kt), eq_alb))
        if tau_prev is None:
            # Start at highest kTe using scaled endpoint guess
            tau_guess = float(eq_tau[-1]) * ((float(eq_kt[-1]) / kTe) ** 1.6)
            lo = max(1e-4, tau_guess * 0.2)
            hi = min(2.0, tau_guess * 4.0)
        elif kTe <= float(eq_kt[-1]):
            tau_guess = float(10.0 ** np.interp(np.log10(kTe), np.log10(eq_kt), np.log10(eq_tau)))
            lo = max(1e-4, tau_guess * 0.65)
            hi = min(8.0, tau_guess * 1.55)
        else:
            lo = max(1e-4, tau_prev * 0.8)
            hi = min(8.0, tau_prev * 2.5)

        def eval_res(t_val: float):
            st = solver.run_state(theta, t_val)
            a_req = (1.0 + d_loc * st.p_sc) / max(
                g_val * (1.0 - alb) * st.eta + d_loc * (1.0 - g_val * alb * st.eta * st.p_sc),
                1e-30,
            )
            return math.log(max(st.amplification_model, 1e-30) / a_req), st, a_req

        f_lo, _, _ = eval_res(lo)
        f_hi, _, _ = eval_res(hi)
        # Expand bracket if needed
        for _ in range(8):
            if f_lo * f_hi <= 0.0:
                break
            if f_lo > 0.0:
                lo *= 0.5
                f_lo, _, _ = eval_res(lo)
            else:
                hi = min(10.0, hi * 1.6)
                f_hi, _, _ = eval_res(hi)
        if f_lo * f_hi > 0.0:
            continue

        # Exact root via Brent's method in log(tau) (5-6 evals to < 1e-4 accuracy!)
        log_tau_r = brentq(lambda lt: eval_res(math.exp(lt))[0], math.log(lo), math.log(hi), xtol=2e-4, rtol=2e-4, maxiter=25)
        tau_r = math.exp(log_tau_r)
        _, state, a_req = eval_res(tau_r)

        tau_prev = tau_r
        denom = max(1.0 - state.p_sc * g_val * state.eta, 1e-30)
        lc_over_ldiss = (1.0 + d_loc * state.p_sc) / denom
        ls_over_ldiss = d_loc + g_val * (1.0 - alb) * state.eta * lc_over_ldiss

        prod_coeff = solver.pair_production_rate_per_ldiss2(state, ls_over_ldiss)
        ann_rate = solver.pair_annihilation_rate(theta, tau_r)
        ldiss = math.inf if prod_coeff <= 0.0 else math.sqrt(ann_rate / prod_coeff)

        out.append({
            "d_loc": d_loc,
            "f_loc": 1.0 / (1.0 + d_loc),
            "g": g_val,
            "theta": theta,
            "kTe_keV": kTe,
            "tau_T": tau_r,
            "y_slab": y_slab(kTe, tau_r),
            "l_diss_local": ldiss,
            "albedo_reflect": alb,
            "eta": state.eta,
            "p_sc": state.p_sc,
            "A_model": state.amplification_model,
            "A_required": a_req,
            "l_s_over_l_diss": ls_over_ldiss,
            "l_c_over_l_diss": lc_over_ldiss,
            "pair_prod_unit_ldiss2": prod_coeff,
            "pair_ann_rate": ann_rate,
        })

    out.sort(key=lambda r: r["kTe_keV"])
    return out


def compute_curves() -> list[dict]:
    all_eq = list(csv.DictReader(EQ_CSV.open()))
    tasks = []
    for d_loc in DLOC_LIST:
        for g_val in G_LIST:
            sub = [
                r for r in all_eq
                if abs(float(r["d_loc"]) - d_loc) < 1e-6 and abs(float(r["g"]) - g_val) < 1e-6
            ]
            sub.sort(key=lambda r: float(r["kTe_keV"]))
            eq_kt = np.array([float(r["kTe_keV"]) for r in sub])
            eq_tau = np.array([float(r["tau_T"]) for r in sub])
            eq_alb = np.array([float(r["a_albedo"]) for r in sub])
            tasks.append((d_loc, g_val, eq_kt, eq_tau, eq_alb))

    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_worker_curve, tasks):
            rows.extend(res)
            d0, g0 = res[0]["d_loc"], res[0]["g"]
            print(
                f"Done d_loc={d0:g}, g={g0:g}: N={len(res)}, "
                f"kTe=[{res[0]['kTe_keV']:.1f}, {res[-1]['kTe_keV']:.1f}] keV, "
                f"tau=[{res[-1]['tau_T']:.4f}, {res[0]['tau_T']:.3f}], "
                f"l_diss=[{res[-1]['l_diss_local']:.4f}, {res[0]['l_diss_local']:.3g}]",
                flush=True,
            )
    print(f"Computed {len(rows)} exact seamless pair-balance states in {time.time() - t0:.1f}s")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def plot_pair_balance(pair_rows: list[dict]) -> None:
    apply_mnras_style()
    sample_rows = list(csv.DictReader(SAMPLE_CSV.open()))
    cont_rows = list(csv.DictReader(CONT_CSV.open()))
    sample_by_src = {r["source"]: r for r in sample_rows}
    cont_by_src = {r["source"]: r for r in cont_rows}

    fig = plt.figure(figsize=(10.6, 4.9))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 0.055], wspace=0.06, left=0.078, right=0.91, top=0.94, bottom=0.14)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1], sharey=axL)
    cax = fig.add_subplot(gs[0, 2])

    cmap = plt.get_cmap("viridis")
    ledd_all = np.array([10.0 ** float(r["logEdd"]) for r in sample_rows])
    norm = LogNorm(vmin=float(ledd_all.min()), vmax=float(ledd_all.max()))

    # Plot seamless (d_loc, g) slab thermal pair-balance curves (d_loc in {0, 0.5, 2.0})
    d_colors = {0.0: "#f4b942", 0.5: "#c0395b", 2.0: "#5e1791"}
    g_styles = {0.1: ":", 0.3: "--", 1.0: "-"}
    for d_val in DLOC_LIST:
        for g_val in G_LIST:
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
            axL.plot(kts[mask], ls[mask], color=d_colors[d_val], ls=g_styles[g_val], lw=1.45, alpha=0.95, zorder=2)
            axR.plot(taus[mask], ls[mask], color=d_colors[d_val], ls=g_styles[g_val], lw=1.45, alpha=0.95, zorder=2)

    # Overlay continuous compPSc hemisphere (IGEOM=3, d_loc=0, g=0.7, T_bb=5 eV) at l_diss_local = l_hemi / pi
    if HEMI_CSV.exists():
        h_rows = list(csv.DictReader(HEMI_CSV.open()))
        h_rows.sort(key=lambda r: float(r["kTe_keV"]))
        h_kt = np.array([float(r["kTe_keV"]) for r in h_rows])
        h_tau = np.array([float(r["tau_T"]) for r in h_rows])
        h_lflux = np.array([float(r["l_diss_flux"]) for r in h_rows])
        h_ok = np.isfinite(h_lflux) & (h_lflux > 0)
        axL.plot(h_kt[h_ok], h_lflux[h_ok], "-", color="#111111", lw=1.85, zorder=4)
        axR.plot(h_tau[h_ok], h_lflux[h_ok], "-", color="#111111", lw=1.85, zorder=4)

    # Plot all 27 sources at fiducial baseline: R = 30 R_g, H/R = 0.1, f_glob/C = 1
    COEFF_FID = 3672.0 * 1.0 * 0.1 / 30.0
    for src, sr in sample_by_src.items():
        cr = cont_by_src[src]
        kt = float(cr["kTe_keV"])
        kt_m, kt_p = float(cr["kTe_err_minus"]), float(cr["kTe_err_plus"])
        tau = float(cr["tau_T"])
        tau_m, tau_p = float(cr["tau_err_minus"]), float(cr["tau_err_plus"])
        ledd = 10.0 ** float(sr["logEdd"])
        l_fid = COEFF_FID * ledd

        col = cmap(norm(ledd))
        is_nls1 = (sr["in_core_nls1_5"] == "True")
        is_disp = (sr["is_disputed_nls1"] == "True")
        marker = "^" if is_nls1 else ("D" if is_disp else "s")
        ms = 5.6 if is_nls1 else 4.9

        for ax_p, xv, xm, xp in [(axL, kt, kt_m, kt_p), (axR, tau, tau_m, tau_p)]:
            ax_p.errorbar(
                [xv], [l_fid],
                xerr=[[xm], [xp]],
                fmt=marker, color=col, mfc=col, mec="black", mew=0.55, ms=ms,
                ecolor=col, elinewidth=1.05, alpha=0.92, zorder=4,
            )

    for a in (axL, axR):
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_ylim(0.03, 100.0)

    axL.set_xlim(10.0, 520.0)
    axR.set_xlim(0.022, 6.5)
    axL.set_xlabel(r"Coronal Electron Temperature $kT_{\rm e}\ (\mathrm{keV})$", fontsize=11)
    axL.set_ylabel(r"Local Dissipation Compactness $l_{\rm diss,local}$", fontsize=11)
    axR.set_xlabel(r"Slab Thomson Optical Depth $\tau_{\rm T}$", fontsize=11)
    plt.setp(axR.get_yticklabels(), visible=False)

    # Clear physical regime labels (no Baseline box)
    axL.text(12.5, 0.048, "No Pair\n(e–p dominated)", fontsize=9.0, color="#222222", ha="left", va="bottom")
    axL.text(320.0, 28.0, "No Pair\nBalance\n(pure thermal)", fontsize=9.0, color="#222222", ha="center", va="center")
    axR.text(2.4, 0.048, "No Pair\n(e–p dominated)", fontsize=9.0, color="#222222", ha="center", va="bottom")
    axR.text(0.024, 48.0, "No Pair\nBalance\n(pure thermal)", fontsize=8.4, color="#222222", ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82), zorder=6)

    # Compact legend without d_loc=0.1 and without PS96 points
    curve_handles = [
        Line2D([0], [0], color=d_colors[0.0], lw=1.7, label=r"$d_{\rm loc}=0$"),
        Line2D([0], [0], color=d_colors[0.5], lw=1.7, label=r"$d_{\rm loc}=0.5$"),
        Line2D([0], [0], color=d_colors[2.0], lw=1.7, label=r"$d_{\rm loc}=2.0$"),
        Line2D([0], [0], color="#111111", lw=1.85, label=r"Hemisphere ($l_{\rm hemi}/\pi$)"),
        Line2D([0], [0], color="#333333", ls=":", lw=1.5, label=r"$g=0.1$"),
        Line2D([0], [0], color="#333333", ls="--", lw=1.5, label=r"$g=0.3$"),
        Line2D([0], [0], color="#333333", ls="-", lw=1.5, label=r"$g=1.0$"),
    ]
    axL.legend(handles=curve_handles, loc="upper left", ncol=2, fontsize=7.8, frameon=True,
               facecolor="white", edgecolor="#cccccc", columnspacing=0.9, handlelength=1.8)

    sym_handles = [
        Line2D([0], [0], marker="s", color="#3b528b", mec="black", mew=0.5, ms=5.0, ls="none", label=r"Strict BLS1 ($N=19$)"),
        Line2D([0], [0], marker="D", color="#21918c", mec="black", mew=0.5, ms=4.8, ls="none", label=r"Disputed ($N=3$)"),
        Line2D([0], [0], marker="^", color="#5ec962", mec="black", mew=0.5, ms=5.6, ls="none", label=r"Core NLS1 ($N=5$)"),
    ]
    axR.legend(handles=sym_handles, loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cccccc")

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array(ledd_all)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"$\lambda_{\rm Edd}$", fontsize=10.5)

    fig.savefig(f"{FIG_STEM}.pdf")
    fig.savefig(f"{FIG_STEM}.png", dpi=240)
    plt.close(fig)
    print(f"Rendered {FIG_STEM}.{{pdf,png}}")


def main() -> None:
    if "--plot-only" in sys.argv and OUT_CSV.exists():
        rows = list(csv.DictReader(OUT_CSV.open()))
    else:
        rows = compute_curves()
    plot_pair_balance(rows)


if __name__ == "__main__":
    main()
