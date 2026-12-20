#!/usr/bin/env python3
"""Generate publication-ready LaTeX tables (Tables 1-3) directly from data/ and data/derived/.

Usage (from repository root):
    python scripts/build_tables.py

Outputs:
    tables/table1_sample39_properties.tex   # 39-AGN optical/BASS properties & X-ray epochs
    tables/table2_sample39_fit_results.tex  # 39-AGN compPSc fits & 2D 1-sigma contour bounds
    tables/table3_hbm_posteriors.tex        # 2D profile-likelihood HBM posteriors & cross-checks
"""
from __future__ import annotations

import json
from pathlib import Path

if __package__:
    from .locked_fits import load_broadband
else:
    from locked_fits import load_broadband

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
DERIVED = DATA / "derived"
OUT_DIR = REPO / "tables"


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&")


def _fmt_q(q: list[float], dec: int = 3) -> str:
    med, lo, hi = q[2], q[2] - q[1], q[3] - q[2]
    return rf"${med:.{dec}f}^{{+{hi:.{dec}f}}}_{{-{lo:.{dec}f}}}$"


def _fmt_q_with_95(q: list[float], dec: int = 3) -> str:
    return rf"{_fmt_q(q, dec)} ($<{q[4]:.{dec}f}$)"


def build_table1(df: pd.DataFrame) -> None:
    lines = [
        r"\begin{table*}",
        r"\centering",
        r"\caption{Complete primary sample of 39 radio-quiet Type-1 Seyfert galaxies ($\log\lambda_{\rm Edd} \ge -2.5$) selected from BASS DR2, their optical taxonomy, broad Balmer-line widths, and multi-epoch broadband X-ray datasets.}",
        r"\label{tab:sample39_properties}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular}{rlclcccccc}",
        r"\hline",
        r"\# & Source & BASS Type & Subsample & $z$ & $\log(M_{\rm BH}/M_\odot)$ & $\log\lambda_{\rm Edd}$ & $\log(N_{\rm H}/\mathrm{cm}^{-2})$ & $\mathrm{FWHM}(\mathrm{H}\alpha/\mathrm{H}\beta)$ ($\mathrm{km\,s^{-1}}$) & Epochs (Nu/XMM/Suz) \\",
        r"\hline",
    ]
    for i, r in enumerate(df.sort_values("source").itertuples(index=False), start=1):
        if bool(r.in_core_nls1):
            sub = "Core NLS1"
        elif bool(r.is_disputed_nls1):
            sub = r"Disputed$^{\dagger}$"
        elif str(r.clagn_status).startswith("Confirmed"):
            sub = "CLAGN"
        else:
            sub = "BLS1"
        nh_str = rf"${float(r.logNH):.2f}^{{\rm u}}$" if "upper" in str(r.NH_status).lower() else rf"${float(r.logNH):.2f}$"
        ha = f"{float(r.FWHM_Ha):.0f}" if pd.notna(r.FWHM_Ha) else "---"
        hb = f"{float(r.FWHM_Hb):.0f}" if pd.notna(r.FWHM_Hb) else "---"
        ep_str = f"{int(r.n_epochs)} ({int(r.n_nustar)}/{int(r.n_xmm)}/{int(r.n_suzaku)})"
        lines.append(
            f"{i} & {_tex_escape(str(r.source))} & {_tex_escape(str(r.bass_seyfert))} & {sub} & "
            f"{float(r.z):.4f} & {float(r.logMBH):.2f} & ${float(r.logEdd):+.2f}$ & {nh_str} & "
            f"{ha} / {hb} & {ep_str} \\\\"
        )
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\begin{flushleft}",
        r"\footnotesize Notes: Our primary strict Non-NLS1 sample comprises the 28 non-disputed broad-line Seyfert 1s (18 BLS1 + 10 confirmed optical CLAGN) satisfying $\log\lambda_{\rm Edd} \ge -2.5$, excluding both the 7 Core NLS1s and the 4 optical-classification-disputed objects marked with $^{\dagger}$ (MCG~+04-22-042, Mrk~110, NGC~7314, UGC~06728). Column densities marked $^{\rm u}$ denote BASS DR2 upper limits. Broad Balmer $\mathrm{FWHM}(\mathrm{H}\alpha)$ and $\mathrm{FWHM}(\mathrm{H}\beta)$ are direct BASS DR2 measurements (Mej\'ia-Restrepo et al. 2022); `---' denotes intermediate-type sources without direct broad $\mathrm{H}\beta$ detections.",
        r"\end{flushleft}",
        r"\end{table*}",
        "",
    ]
    p = OUT_DIR / "table1_sample39_properties.tex"
    p.write_text("\n".join(lines))
    print(f"Wrote {p} ({len(df)} sources)")


def build_table2(df: pd.DataFrame, cs: pd.DataFrame, bb: dict) -> None:
    gmap = {x["source"]: float(x["gamma_2_10"]) for x in bb["fixed_5eV"]}
    m = df.merge(
        cs[["source", "kTe_err_minus", "kTe_err_plus", "tau_err_minus", "tau_err_plus",
            "y_err_minus", "y_err_plus", "rho_logkTe_logtau"]],
        on="source",
    ).sort_values("source")

    lines = [
        r"\begin{table*}",
        r"\centering",
        r"\caption{Broadband multi-epoch slab-\texttt{compPSc} spectral-fitting results and exact 2D $1\sigma$ ($\Delta\chi^2=2.30$) contour intervals for all 39 primary Seyfert 1 AGNs ($\log\lambda_{\rm Edd} \ge -2.5$).}",
        r"\label{tab:sample39_fit_results}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{rlccccccc}",
        r"\hline",
        r"\# & Source & $kT_{\rm e}$ (keV) & $\tau_{\rm T}$ & $y$ & $\Gamma_{2-10}$ & $\rho(\log kT_{\rm e},\log\tau_{\rm T})$ & $\chi^2 / \mathrm{dof}$ & $C_{\rm BAT}$ \\",
        r"\hline",
    ]
    for i, r in enumerate(m.itertuples(index=False), start=1):
        gam = gmap[r.source]
        lines.append(
            f"{i} & {_tex_escape(str(r.source))} & "
            rf"${float(r.kTe_keV):.1f}^{{+{float(r.kTe_err_plus):.1f}}}_{{-{float(r.kTe_err_minus):.1f}}}$ & "
            rf"${float(r.tau_T):.3f}^{{+{float(r.tau_err_plus):.3f}}}_{{-{float(r.tau_err_minus):.3f}}}$ & "
            rf"${float(r.y_slab):.3f}^{{+{float(r.y_err_plus):.3f}}}_{{-{float(r.y_err_minus):.3f}}}$ & "
            rf"${gam:.3f}$ & ${float(r.rho_logkTe_logtau):+.3f}$ & "
            f"{float(r.chi2):.1f}/{int(r.dof)} & {float(r.C_BAT):.2f} \\\\"
        )
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\begin{flushleft}",
        r"\footnotesize Notes: $y \equiv 4\theta\,[K_3(1/\theta)/K_2(1/\theta)]\,\tau_{\rm T}$ is the exact relativistic slab Compton-$y$ parameter; $\Gamma_{2-10}$ is the exact 2--10~keV photon index of the slab-\texttt{compPSc} continuum at $\mu = 0.5$ ($kT_{\rm bb}=5$~eV). Uncertainties denote projected $1\sigma$ ($\Delta\chi^2=2.30$) bounds from the closed 2D profile-likelihood contours.",
        r"\end{flushleft}",
        r"\end{table*}",
        "",
    ]
    p = OUT_DIR / "table2_sample39_fit_results.tex"
    p.write_text("\n".join(lines))
    print(f"Wrote {p} ({len(m)} sources)")


def build_table3(h: dict) -> None:
    sc = h["sample_counts"]
    lines = [
        r"\begin{table*}",
        r"\centering",
        r"\caption{Hierarchical Bayesian 2D profile-likelihood posterior constraints on the patchy slab-corona equilibrium parameters ($d = C(1-f)/f$, $g$, $\sigma_{\rm int}$, and implied global $f$ under $C=g$) across subsamples, priors, and systematic cross-checks.}",
        r"\label{tab:hbm_posteriors}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\begin{tabular}{llcccc}",
        r"\hline",
        r"Subsample & Prior / Cross-check & $d = C(1-f)/f$ & $g$ (95\% upper bound) & $\sigma_{\rm int}$ (dex) & Global $f$ ($C=g$) \\",
        r"\hline",
    ]
    blocks = [
        ("strict_bls1_19", f"Strict Non-NLS1 ($N={sc['strict_bls1_19']}$)"),
        ("all27", f"All primary ($N={sc['all27']}$)"),
        ("core_nls1_5", f"Core NLS1 ($N={sc['core_nls1_5']}$)"),
    ]
    priors = [
        ("fiducial", "Null (uniform $d, g$)"),
        ("log_g", r"Scale-invariant ($\log g$)"),
        ("global_Cg", r"Global closure ($C=g$)"),
    ]
    for b_idx, (skey, slbl) in enumerate(blocks):
        if b_idx > 0:
            lines.append(r"\hline")
        for p_idx, (pkey, plbl) in enumerate(priors):
            r = h["main_5eV"][skey][pkey]
            f_str = _fmt_q(h["global_Cg_fglob_plane"][skey]["f_glob_q"], 2) if pkey == "global_Cg" else "---"
            lead = slbl if p_idx == 0 else ""
            lines.append(
                f"{lead} & {plbl} & {_fmt_q(r['d_loc_q'], 3)} & {_fmt_q_with_95(r['g_q'], 3)} & "
                f"{_fmt_q(r['sigma_int_dex_q'], 3)} & {f_str} \\\\"
            )
    # Cross-checks for Strict Non-NLS1
    lines.append(r"\hline")
    cc10 = h["cross_checks"]["seed_10eV_fiducial"]["strict_bls1_19"]
    ccB = h["cross_checks"]["scheme_B_2d_gaussian_fiducial"]["strict_bls1_19"]
    incl = h["main_5eV"]["non_nls1_22"]["fiducial"]
    lines.append(
        f"Strict Non-NLS1 ($N={sc['strict_bls1_19']}$) & $kT_{{\\rm bb}}=10$~eV (Null) & "
        f"{_fmt_q(cc10['d_loc_q'], 3)} & {_fmt_q_with_95(cc10['g_q'], 3)} & {_fmt_q(cc10['sigma_int_dex_q'], 3)} & --- \\\\"
    )
    lines.append(
        f" & Scheme B (1$\\sigma$ Gaussian, Null) & "
        f"{_fmt_q(ccB['d_loc_q'], 3)} & {_fmt_q_with_95(ccB['g_q'], 3)} & {_fmt_q(ccB['sigma_int_dex_q'], 3)} & --- \\\\"
    )
    lines.append(
        f"Non-NLS1 incl. Disputed ($N={sc['non_nls1_22']}$) & Null (uniform $d, g$) & "
        f"{_fmt_q(incl['d_loc_q'], 3)} & {_fmt_q_with_95(incl['g_q'], 3)} & {_fmt_q(incl['sigma_int_dex_q'], 3)} & --- \\\\"
    )
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\begin{flushleft}",
        r"\footnotesize Notes: Posterior medians and 16th--84th percentile credible intervals (with 95th percentile upper bounds in parentheses for $g$, which bounds the covering factor $C \le g$). All entries are computed from full 3D quadrature over the exact 2D XSPEC $\Delta\chi^2$ grids (`scripts/reproduce_derived_data.py`).",
        r"\end{flushleft}",
        r"\end{table*}",
        "",
    ]
    p = OUT_DIR / "table3_hbm_posteriors.tex"
    p.write_text("\n".join(lines))
    print(f"Wrote {p}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA / "sample_classification_and_groups.csv")
    cs = pd.read_csv(DERIVED / "contours_1sigma_summary.csv")
    bb = load_broadband(DATA)
    h = json.loads((DERIVED / "hbm_2d_posteriors_v3_summary.json").read_text())
    build_table1(df)
    build_table2(df, cs, bb)
    build_table3(h)


if __name__ == "__main__":
    main()
