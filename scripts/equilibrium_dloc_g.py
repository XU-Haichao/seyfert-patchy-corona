#!/usr/bin/env python3
"""Compute and plot two-phase slab-corona equilibrium curves in (kTe, tau)
for any (d_loc, g) using the 36x36 compPSc + reflect radiative-transfer maps.

Physical energy balance (unified local/global patchy-corona formulation):
    L_s = g (1 - a) eta L_h + C (1 - f_glob) Q_diss
    L_h = f_glob Q_diss + p_sc [L_s + g a eta L_h]

Defining the local disc-to-corona intrinsic dissipation ratio inside the active regions:
    d_loc = L_{s,int} / L_c = C (1 - f_glob) / f_glob = (1 - f_loc) / f_loc,
the required Compton amplification factor reduces identically to:
    A_req(d_loc, g) = (1 + p_sc * d_loc) / [g (1 - a) eta + d_loc (1 - g a eta p_sc)].
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq
from scipy.special import kn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
MAP_DIR = ROOT / "reproduction/slab_rt_maps_20261202"
SAMPLE_JSON = ROOT / "reproduction/priority_joint/sample27_overview_20261201/summary_27sources.json"
OUT_DIR = Path(__file__).resolve().parent

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"
plt.rcParams["xtick.top"] = True
plt.rcParams["ytick.right"] = True


def y_slab(kTe_keV, tau):
    kTe_keV = np.asarray(kTe_keV, dtype=float)
    tau = np.asarray(tau, dtype=float)
    th = kTe_keV / 510.99895
    return 4.0 * th * tau * (kn(3, 1.0 / th) / kn(2, 1.0 / th))


def tau_for_yslab(kTe_keV, y_val):
    kTe_keV = np.asarray(kTe_keV, dtype=float)
    th = kTe_keV / 510.99895
    return y_val / (4.0 * th * (kn(3, 1.0 / th) / kn(2, 1.0 / th)))


class SlabEquilibriumModel:
    """Bicubic-spline interpolator and exact root finder for (d_loc, g) equilibrium curves."""

    def __init__(self, seed_eV: int = 5, map_dir: Path = MAP_DIR):
        if seed_eV not in (5, 10):
            raise ValueError("seed_eV must be 5 or 10")
        self.seed_eV = seed_eV
        tag = f"{seed_eV}eV_36x36.csv"
        self.tau, self.kTe, self.A = self._load_grid(map_dir / f"A_{tag}")
        _, _, self.eta = self._load_grid(map_dir / f"eta_{tag}")
        _, _, self.psc = self._load_grid(map_dir / f"psc_{tag}")
        _, _, self.a = self._load_grid(map_dir / f"albedo_reflect_{tag}")

        self.ltau = np.log10(self.tau)
        self.lkte = np.log10(self.kTe)

        # Interpolate log10(A) for strict positivity and smooth exponential scaling
        self._spl_logA = RectBivariateSpline(self.ltau, self.lkte, np.log10(self.A), kx=3, ky=3)
        self._spl_eta = RectBivariateSpline(self.ltau, self.lkte, self.eta, kx=3, ky=3)
        self._spl_psc = RectBivariateSpline(self.ltau, self.lkte, self.psc, kx=3, ky=3)
        self._spl_a = RectBivariateSpline(self.ltau, self.lkte, self.a, kx=3, ky=3)

    @staticmethod
    def _load_grid(path: Path):
        with path.open() as f:
            hdr = f.readline().strip().split(",")[1:]
        kTe = np.array([float(h.split("_kTe_")[-1]) for h in hdr], dtype=float)
        rows = np.loadtxt(path, delimiter=",", skiprows=1)
        tau = rows[:, 0]
        return tau, kTe, rows[:, 1:]

    def eval_fields(self, ltau, lkte):
        A = 10.0 ** self._spl_logA(ltau, lkte, grid=False)
        eta = np.clip(self._spl_eta(ltau, lkte, grid=False), 0.0, 1.0)
        psc = np.clip(self._spl_psc(ltau, lkte, grid=False), 0.0, 1.0)
        a = np.clip(self._spl_a(ltau, lkte, grid=False), 0.0, 1.0)
        return A, eta, psc, a

    @staticmethod
    def A_required(d_loc: float, g: float, eta, psc, a):
        den = g * (1.0 - a) * eta + d_loc * (1.0 - g * a * eta * psc)
        return (1.0 + psc * d_loc) / den

    def solve_tau_at_kTe(self, kTe_keV: float, d_loc: float, g: float) -> dict | None:
        if d_loc < 0.0 or not (0.0 < g <= 1.0):
            raise ValueError("Require d_loc >= 0 and 0 < g <= 1")
        lkte = float(np.log10(kTe_keV))
        if lkte < self.lkte[0] - 1e-12 or lkte > self.lkte[-1] + 1e-12:
            return None
        lkte = float(np.clip(lkte, self.lkte[0], self.lkte[-1]))

        # Coarse scan to bracket any root(s) in log10(tau) in [-2, 1]
        lt_scan = np.linspace(self.ltau[0], self.ltau[-1], 240)
        A_s, eta_s, psc_s, a_s = self.eval_fields(lt_scan, np.full_like(lt_scan, lkte))
        Areq_s = self.A_required(d_loc, g, eta_s, psc_s, a_s)
        diff = np.log(A_s) - np.log(Areq_s)

        sign_changes = np.where(np.sign(diff[:-1]) * np.sign(diff[1:]) <= 0)[0]
        if len(sign_changes) == 0:
            return None

        # Use the primary root (monotone crossing)
        idx = int(sign_changes[0])
        def f_root(lt):
            A_v, e_v, p_v, a_v = self.eval_fields(lt, lkte)
            return float(np.log(A_v) - np.log(self.A_required(d_loc, g, e_v, p_v, a_v)))

        lt_root = brentq(f_root, float(lt_scan[idx]), float(lt_scan[idx + 1]), xtol=1e-12, rtol=1e-12)
        tau_root = 10.0 ** lt_root
        A_v, e_v, p_v, a_v = self.eval_fields(lt_root, lkte)
        return {
            "kTe_keV": float(kTe_keV),
            "tau_T": float(tau_root),
            "y_slab": float(y_slab(kTe_keV, tau_root)),
            "A": float(A_v),
            "eta": float(e_v),
            "p_sc": float(p_v),
            "a_albedo": float(a_v),
            "n_roots": int(len(sign_changes)),
        }

    def solve_curve(self, d_loc: float, g: float, kTe_grid: np.ndarray) -> list[dict]:
        out = []
        for kt in kTe_grid:
            res = self.solve_tau_at_kTe(float(kt), d_loc, g)
            if res is not None:
                res["d_loc"] = float(d_loc)
                res["f_loc"] = float(1.0 / (1.0 + d_loc))
                res["g"] = float(g)
                res["seed_eV"] = int(self.seed_eV)
                out.append(res)
        return out


def export_curve_library(model: SlabEquilibriumModel, dloc_list, g_list, kTe_grid: np.ndarray, csv_path: Path):
    rows = []
    summary = []
    for d_loc in dloc_list:
        for g in g_list:
            pts = model.solve_curve(d_loc, g, kTe_grid)
            rows.extend(pts)
            if pts:
                ys = np.array([p["y_slab"] for p in pts])
                kts = np.array([p["kTe_keV"] for p in pts])
                taus = np.array([p["tau_T"] for p in pts])
                summary.append({
                    "seed_eV": model.seed_eV,
                    "d_loc": d_loc,
                    "f_loc": round(1.0 / (1.0 + d_loc), 4),
                    "g": g,
                    "n_pts": len(pts),
                    "kTe_range_keV": [round(float(kts[0]), 2), round(float(kts[-1]), 2)],
                    "tau_range": [round(float(taus.min()), 4), round(float(taus.max()), 4)],
                    "y_min": round(float(ys.min()), 4),
                    "y_median": round(float(np.median(ys)), 4),
                    "y_max": round(float(ys.max()), 4),
                    "max_roots": max(p["n_roots"] for p in pts),
                })
    fieldnames = ["seed_eV", "d_loc", "f_loc", "g", "kTe_keV", "tau_T", "y_slab", "A", "eta", "p_sc", "a_albedo", "n_roots"]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return summary


def _sample_group(cls: str) -> str:
    if cls == "NLS1":
        return "NLS1"
    if cls.startswith("Disputed"):
        return "Disputed"
    return "BLS1"


def plot_sample_points(ax, samples, mode="kTe_tau"):
    """Overlay the locked 27 primary AGN sources with asymmetric 1-sigma error bars."""
    styles = {
        "BLS1": dict(color="#1f4e79", marker="o", s=36, zorder=6, alpha=0.92),
        "NLS1": dict(color="#d62728", marker="^", s=48, zorder=7, alpha=0.95),
        "Disputed": dict(color="#e67e22", marker="D", s=40, zorder=8, alpha=0.96),
    }
    for r in samples:
        grp = _sample_group(r.get("class", "BLS1"))
        st = styles[grp]
        x = r["kTe"]
        xerr = [[max(0.0, x - r["kTe_lo"])], [max(0.0, r["kTe_hi"] - x)]]
        if mode == "kTe_tau":
            y = r["tau"]
            yerr = [[max(0.0, y - r["tau_lo"])], [max(0.0, r["tau_hi"] - y)]]
        else:
            y = r["y_slab"]
            yerr = [[max(0.0, y - r["y_lo"])], [max(0.0, r["y_hi"] - y)]]
        ax.errorbar(
            x, y, xerr=xerr, yerr=yerr, fmt="none",
            ecolor=st["color"], elinewidth=0.85, alpha=0.45, capsize=0, zorder=st["zorder"] - 1,
        )
        ax.scatter(
            x, y, c=st["color"], marker=st["marker"], s=st["s"],
            edgecolors="white", linewidths=0.45, zorder=st["zorder"], alpha=st["alpha"],
        )


def make_main_figure(model5: SlabEquilibriumModel, samples: list[dict]):
    kTe_grid = np.geomspace(10.0, 500.0, 120)
    dloc_plot = [0.0, 0.1, 0.3, 1.0]
    g_plot = [0.1, 0.2, 0.5, 1.0]

    colors = {
        0.0: "#111111",
        0.1: "#1b9e77",
        0.3: "#2b6cb0",
        1.0: "#c0392b",
    }
    lstyles = {
        0.1: "-",
        0.2: "--",
        0.5: "-.",
        1.0: ":",
    }
    lwidths = {
        0.1: 2.0,
        0.2: 1.75,
        0.5: 1.5,
        1.0: 1.5,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"wspace": 0.22})

    # Constant-y reference band for the 22 non-core-NLS1 sources (20 BLS1/CLAGN + 2 disputed)
    non_nls1 = [s for s in samples if _sample_group(s.get("class", "BLS1")) != "NLS1"]
    y_mean = float(np.mean([s["y_slab"] for s in non_nls1]))
    log_y_std = float(np.std(np.log10([s["y_slab"] for s in non_nls1]), ddof=1))
    y_lo_band = 10.0 ** (np.log10(y_mean) - log_y_std)
    y_hi_band = 10.0 ** (np.log10(y_mean) + log_y_std)

    ax1.fill_between(
        kTe_grid, tau_for_yslab(kTe_grid, y_lo_band), tau_for_yslab(kTe_grid, y_hi_band),
        color="#d9e6f2", alpha=0.55, zorder=1,
    )
    ax1.plot(kTe_grid, tau_for_yslab(kTe_grid, y_mean), color="#4a6572", lw=1.25, ls=(0, (5, 3)), zorder=2)

    ax2.axhspan(y_lo_band, y_hi_band, color="#d9e6f2", alpha=0.55, zorder=1)
    ax2.axhline(y_mean, color="#4a6572", lw=1.25, ls=(0, (5, 3)), zorder=2)

    for d_loc in dloc_plot:
        for g in g_plot:
            pts = model5.solve_curve(d_loc, g, kTe_grid)
            if len(pts) < 2:
                continue
            kts = np.array([p["kTe_keV"] for p in pts])
            taus = np.array([p["tau_T"] for p in pts])
            ys = np.array([p["y_slab"] for p in pts])
            ax1.plot(kts, taus, color=colors[d_loc], ls=lstyles[g], lw=lwidths[g], alpha=0.92, zorder=4)
            ax2.plot(kts, ys, color=colors[d_loc], ls=lstyles[g], lw=lwidths[g], alpha=0.92, zorder=4)

    plot_sample_points(ax1, samples, mode="kTe_tau")
    plot_sample_points(ax2, samples, mode="kTe_y")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(10.0, 500.0)
    ax1.set_ylim(0.015, 8.0)
    ax1.set_xlabel(r"$kT_{\mathrm{e}}\ (\mathrm{keV})$", fontsize=12)
    ax1.set_ylabel(r"Vertical Thomson optical depth $\tau_{\mathrm{T}}$", fontsize=12)
    ax1.set_title(r"Equilibrium loci in $kT_{\mathrm{e}}\mathrm{-}\tau_{\mathrm{T}}$ ($kT_{\mathrm{bb}} = 5\ \mathrm{eV}$)", fontsize=12)
    ax1.grid(True, which="major", ls=":", lw=0.5, alpha=0.4)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(10.0, 500.0)
    ax2.set_ylim(0.08, 2.2)
    ax2.set_xlabel(r"$kT_{\mathrm{e}}\ (\mathrm{keV})$", fontsize=12)
    ax2.set_ylabel(r"Effective slab Compton parameter $y_{\mathrm{slab}}$", fontsize=12)
    ax2.set_title(r"Equilibrium loci in $kT_{\mathrm{e}}\mathrm{-}y_{\mathrm{slab}}$ ($kT_{\mathrm{bb}} = 5\ \mathrm{eV}$)", fontsize=12)
    ax2.grid(True, which="major", ls=":", lw=0.5, alpha=0.4)

    color_handles = [
        Line2D([0], [0], color=colors[d], lw=2.0, label=rf"$d_{{\mathrm{{loc}}}}={d:g}\ (f_{{\mathrm{{loc}}}}={1/(1+d):.2f})$")
        for d in dloc_plot
    ]
    style_handles = [
        Line2D([0], [0], color="#333333", ls=lstyles[g], lw=lwidths[g], label=rf"$g={g:g}$")
        for g in g_plot
    ]
    sample_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f4e79", markersize=6.5, label="BLS1 / CLAGN (20)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#d62728", markersize=7.0, label="Core NLS1 (5)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#e67e22", markersize=6.2, label="Disputed NLS1 (2)"),
        Line2D([0], [0], color="#4a6572", ls=(0, (5, 3)), lw=1.3, label=rf"Non-NLS1 $\langle y_{{\mathrm{{slab}}}}\rangle={y_mean:.3f}$"),
    ]

    leg1 = ax1.legend(handles=color_handles, loc="lower left", fontsize=8.5, frameon=True, framealpha=0.92, title="Local disc/corona ratio", title_fontsize=8.7)
    ax1.add_artist(leg1)
    ax1.legend(handles=style_handles, loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92, title="Feedback factor", title_fontsize=8.7)
    ax2.legend(handles=sample_handles, loc="lower left", fontsize=8.4, frameon=True, framealpha=0.92, ncol=2)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.12)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"dloc_g_equilibrium_kTe_tau_5eV.{ext}", dpi=220)
    plt.close(fig)


def make_seed_comparison_figure(model5: SlabEquilibriumModel, model10: SlabEquilibriumModel, samples: list[dict]):
    kTe_grid = np.geomspace(10.0, 500.0, 120)
    cases = [
        (0.0, 0.1, "#111111"),
        (0.0, 0.2, "#1b9e77"),
        (0.0, 0.5, "#2b6cb0"),
        (0.0, 1.0, "#7f8c8d"),
        (0.1, 0.2, "#e67e22"),
        (0.25, 0.1, "#8e44ad"),
        (0.5, 0.2, "#c0392b"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"wspace": 0.23})

    for d_loc, g, col in cases:
        p5 = model5.solve_curve(d_loc, g, kTe_grid)
        p10 = model10.solve_curve(d_loc, g, kTe_grid)
        if len(p5) < 2 or len(p10) < 2:
            continue
        kt5 = np.array([p["kTe_keV"] for p in p5])
        y5 = np.array([p["y_slab"] for p in p5])
        kt10 = np.array([p["kTe_keV"] for p in p10])
        y10 = np.array([p["y_slab"] for p in p10])
        lbl = rf"$d_{{\mathrm{{loc}}}}={d_loc:g},\ g={g:g}$"
        ax1.plot(kt5, y5, color=col, ls="-", lw=1.7, label=lbl)
        ax1.plot(kt10, y10, color=col, ls="--", lw=1.5, alpha=0.85)

        # Common kTe grid for relative shift (tau_10 / tau_5 - 1) == (y_10 / y_5 - 1)
        m5 = {round(p["kTe_keV"], 6): p["tau_T"] for p in p5}
        m10 = {round(p["kTe_keV"], 6): p["tau_T"] for p in p10}
        common = sorted(set(m5) & set(m10))
        if len(common) >= 2:
            rel_pct = 100.0 * np.array([m10[k] / m5[k] - 1.0 for k in common])
            ax2.plot(common, rel_pct, color=col, lw=1.65, label=lbl)

    plot_sample_points(ax1, samples, mode="kTe_y")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(10.0, 500.0)
    ax1.set_ylim(0.12, 1.8)
    ax1.set_xlabel(r"$kT_{\mathrm{e}}\ (\mathrm{keV})$", fontsize=12)
    ax1.set_ylabel(r"Equilibrium $y_{\mathrm{slab}}$", fontsize=12)
    ax1.set_title(r"5 eV (solid) vs 10 eV (dashed) equilibrium loci", fontsize=12)
    ax1.grid(True, which="major", ls=":", lw=0.5, alpha=0.4)
    ax1.legend(loc="lower left", fontsize=8.2, frameon=True, framealpha=0.92, ncol=2)

    ax2.axhline(0.0, color="#666666", lw=0.9, ls=":")
    ax2.set_xscale("log")
    ax2.set_xlim(10.0, 500.0)
    ax2.set_ylim(-0.4, 14.5)
    ax2.set_xlabel(r"$kT_{\mathrm{e}}\ (\mathrm{keV})$", fontsize=12)
    ax2.set_ylabel(r"$(\tau_{\mathrm{eq},10\mathrm{eV}} / \tau_{\mathrm{eq},5\mathrm{eV}} - 1)\ (\%)$", fontsize=12)
    ax2.set_title(r"Relative shift of $\tau_{\mathrm{eq}}$ (and $y_{\mathrm{eq}}$): 10 eV vs 5 eV", fontsize=12)
    ax2.grid(True, which="major", ls=":", lw=0.5, alpha=0.4)
    ax2.legend(loc="upper center", fontsize=8.2, frameon=True, framealpha=0.92, ncol=2)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.13)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"dloc_g_seed_5eV_vs_10eV_comparison.{ext}", dpi=220)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = json.loads(SAMPLE_JSON.read_text())
    model5 = SlabEquilibriumModel(seed_eV=5)
    model10 = SlabEquilibriumModel(seed_eV=10)

    kTe_grid = np.geomspace(10.0, 500.0, 100)
    dloc_grid = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    g_grid = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]

    sum5 = export_curve_library(model5, dloc_grid, g_grid, kTe_grid, OUT_DIR / "dloc_g_equilibrium_curves_5eV.csv")
    sum10 = export_curve_library(model10, dloc_grid, g_grid, kTe_grid, OUT_DIR / "dloc_g_equilibrium_curves_10eV.csv")

    (OUT_DIR / "dloc_g_equilibrium_summary.json").write_text(
        json.dumps({"seed_5eV": sum5, "seed_10eV": sum10}, indent=2)
    )

    make_main_figure(model5, samples)
    make_seed_comparison_figure(model5, model10, samples)

    print(f"Exported {len(sum5)} (5 eV) and {len(sum10)} (10 eV) equilibrium curves.")
    print(f"Max simultaneous roots found anywhere: {max(s['max_roots'] for s in sum5 + sum10)}")
    print("\nRepresentative 5 eV equilibrium curves (y_min .. y_median .. y_max):")
    for s in sum5:
        if s["d_loc"] in (0.0, 0.1, 0.25, 0.5, 1.0) and s["g"] in (0.1, 0.2, 0.5, 1.0):
            print(
                f"  d_loc={s['d_loc']:4.2f} (f_loc={s['f_loc']:.2f}), g={s['g']:4.2f} | "
                f"kTe={s['kTe_range_keV'][0]:4.1f}-{s['kTe_range_keV'][1]:5.1f} keV | "
                f"tau={s['tau_range'][0]:.4f}-{s['tau_range'][1]:.3f} | "
                f"y_slab={s['y_min']:.3f} .. {s['y_median']:.3f} .. {s['y_max']:.3f}"
            )


if __name__ == "__main__":
    main()
