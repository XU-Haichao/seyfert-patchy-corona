#!/usr/bin/env python3
"""Generate publication-grade MNRAS LaTeX tables directly from locked manuscript_v3/data & HBM summaries:
  - manuscript_v3/tables/table1_sample27_properties.tex
  - manuscript_v3/tables/table2_sample27_fit_results.tex
  - manuscript_v3/tables/table3_hbm_posteriors.tex
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAB_OUT = ROOT / "manuscript_v3/tables"
SAMPLE_CSV = ROOT / "manuscript_v3/data/sample27_classification_and_groups.csv"
CONT_CSV = ROOT / "manuscript_v3/data/contours_1sigma_summary.csv"
HBM_JSON = ROOT / "manuscript_v3/data/hbm_2d_posteriors_v3_summary.json"
SCHEMEB_JSON = ROOT / "reproduction/dloc_g_posterior_20261202/hbm_schemeB_polygon_summary.json"


def esc_tex(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&")


def fmt_q(q: list[float], dec: int = 3) -> str:
    """Format [p025, p16, p50, p84, p975] as median^{+hi}_{-lo}."""
    lo, med, hi = q[1], q[2], q[3]
    return f"${med:.{dec}f}^{{+{hi - med:.{dec}f}}}_{{-{med - lo:.{dec}f}}}$"


def build_table1(sample_rows: list[dict]) -> None:
    lines = [
        r"\begin{table*}",
        r"\centering",
        r"\caption{Primary sample of 27 radio-quiet Type-1 Seyfert galaxies selected from BASS DR2 and their broadband X-ray datasets.}",
        r"\label{tab:sample27_properties}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{rlclccccc}",
        r"\hline",
        r"\# & Source & BASS Type & Subsample & $z$ & $\log(M_{\rm BH}/M_\odot)$ & $\log\lambda_{\rm Edd}$ & $\log(N_{\rm H}/\mathrm{cm}^{-2})$ & Pointed Epochs (Nu/XMM/Suz) \\",
        r"\hline",
    ]
    grp_tag = {
        "Strict BLS1": "BLS1",
        "Disputed NLS1/BLS1": "BLS1/NLS1$^{\\dagger}$",
        "Core NLS1": "Core NLS1",
    }
    for i, r in enumerate(sample_rows, 1):
        src = esc_tex(r["source"])
        btype = esc_tex(r["bass_seyfert"])
        # Determine group label cleanly
        if r["in_core_nls1_5"] == "True":
            gtag = "Core NLS1"
        elif r["is_disputed_nls1"] == "True":
            gtag = r"Disputed$^{\dagger}$"
        else:
            gtag = "Strict BLS1"
        cl = r["clagn_status"]
        if cl.startswith("Confirmed"):
            src += r"$^{\star}$"
        elif cl.startswith("Candidate") or cl.startswith("Disputed") or cl.startswith("Unverified"):
            src += r"$^{\ddagger}$"
        z = float(r["z"])
        mbh = float(r["logMBH"])
        ledd = float(r["logEdd"])
        nh = float(r["logNH"])
        nh_str = r"$20.00^{\rm u}$" if r["NH_status"] == "unobscured_catalog_code" else f"${nh:.2f}$"
        ep_str = f"{int(r['n_epochs'])} ({int(r['n_nustar'])}/{int(r['n_xmm'])}/{int(r['n_suzaku'])})"
        lines.append(
            f"{i} & {src} & {btype} & {gtag} & {z:.4f} & {mbh:.2f} & ${ledd:+.2f}$ & {nh_str} & {ep_str} \\\\"
        )
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}",
        r"\footnotesize",
        r"\emph{Notes.} Redshifts ($z$), black-hole masses $\log(M_{\rm BH}/M_\odot)$, Eddington ratios $\log\lambda_{\rm Edd}$, and neutral hydrogen column densities $\log N_{\rm H}$ are taken from BASS DR2 \citep{2022ApJS..261....2K} and BASS DR1 \citep{2017ApJS..233...17R}; entries marked $20.00^{\rm u}$ denote the BASS unobscured catalogue code. All 27 sources additionally include the \textit{Swift}/BAT 157-month spectrum (14--195 keV). Pointed Epochs lists the total number of fitted epochs followed by the breakdown of \textit{NuSTAR}, \textit{XMM--Newton}, and \textit{Suzaku} observations (105 pointed epochs comprising 285 individual pointed spectra in total). $^{\dagger}$Literature-disputed NLS1/BLS1 objects (\textit{MCG +04-22-042}, \textit{Mrk 110}, and \textit{UGC 06728}) included in the primary Non-NLS1 ($N=22$) sample and excluded in the Strict BLS1 ($N=19$) cross-check. $^{\star}$Confirmed historical optical changing-look AGN (7 sources); $^{\ddagger}$candidate/disputed CLAGN or X-ray variable-obscuration tag (4 sources, including \textit{Mrk 110}).",
        r"\end{minipage}",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\end{table*}",
    ]
    (TAB_OUT / "table1_sample27_properties.tex").write_text("\n".join(lines) + "\n")


def build_table2(sample_rows: list[dict], cont_rows: list[dict]) -> None:
    s_by_src = {r["source"]: r for r in sample_rows}
    lines = [
        r"\begin{table*}",
        r"\centering",
        r"\caption{Broadband multi-epoch slab-\texttt{compPSc} spectral-fitting results and 2D $1\sigma$ ($\Delta\chi^2=2.30$) contour bounds for the 27 primary AGNs.}",
        r"\label{tab:sample27_fit_results}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\begin{tabular}{rlcccccc}",
        r"\hline",
        r"\# & Source & $kT_{\rm e}$ (keV) & $\tau_{\rm T}$ & $y_{\rm slab}$ & $\rho(\log kT_{\rm e},\log\tau_{\rm T})$ & $\chi^2 / \mathrm{dof}$ & $C_{\rm BAT}$ \\",
        r"\hline",
    ]
    for i, cr in enumerate(cont_rows, 1):
        src = esc_tex(cr["source"])
        sr = s_by_src[cr["source"]]
        kt = float(cr["kTe_keV"])
        kt_p, kt_m = float(cr["kTe_err_plus"]), float(cr["kTe_err_minus"])
        tau = float(cr["tau_T"])
        tau_p, tau_m = float(cr["tau_err_plus"]), float(cr["tau_err_minus"])
        yv = float(cr["y_slab"])
        yp, ym = float(cr["y_err_plus"]), float(cr["y_err_minus"])
        rho = float(cr["rho_logkTe_logtau"])
        chi2 = float(cr["chi2"])
        dof = int(cr["dof"])
        cbat = float(sr["C_BAT"])
        lines.append(
            f"{i} & {src} & ${kt:.1f}^{{+{kt_p:.1f}}}_{{-{kt_m:.1f}}}$ & "
            f"${tau:.3f}^{{+{tau_p:.3f}}}_{{-{tau_m:.3f}}}$ & "
            f"${yv:.3f}^{{+{yp:.3f}}}_{{-{ym:.3f}}}$ & ${rho:+.3f}$ & "
            f"{chi2:.1f}/{dof} & {cbat:.2f} \\\\"
        )
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}",
        r"\footnotesize",
        r"\emph{Notes.} Best-fitting electron temperatures $kT_{\rm e}$, full vertical slab Thomson optical depths $\tau_{\rm T}$, and effective slab Compton parameters $y_{\rm slab}=4\theta\tau_{\rm T}K_3(1/\theta)/K_2(1/\theta)$ are derived from joint multi-epoch fits with \texttt{compPSc} ($kT_{\rm bb}=5\ \mathrm{eV}$). Uncertainties denote the projected envelopes of the closed 2D $\Delta\chi^2 = 2.30$ ($1\sigma$ joint) contours; $\rho(\log kT_{\rm e},\log\tau_{\rm T})$ is the correlation coefficient computed from the uniform-interior second moments of each closed 2D contour in $(\log_{10} kT_{\rm e}, \log_{10}\tau_{\rm T})$ space. $C_{\rm BAT}$ is the cross-normalization factor of the \textit{Swift}/BAT 157-month spectrum relative to the anchor \textit{NuSTAR}/FPMA epoch.",
        r"\end{minipage}",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\end{table*}",
    ]
    (TAB_OUT / "table2_sample27_fit_results.tex").write_text("\n".join(lines) + "\n")


def build_table3(hbm: dict, sb: dict) -> None:
    lines = [
        r"\begin{table*}",
        r"\centering",
        r"\caption{Hierarchical Bayesian 2D profile-likelihood posterior constraints on the reduced-feedback slab-corona equilibrium parameters across the four nested subsamples, three prior choices, and systematic cross-checks.}",
        r"\label{tab:hbm_posteriors}",
        r"\renewcommand{\arraystretch}{1.20}",
        r"\begin{tabular}{llccccc}",
        r"\hline",
        r"Subsample & Prior / Cross-check & $d_{\rm loc}$ & $f_{\rm loc}$ & $g$ & $\sigma_{\rm int}$ (dex) & $f_{\rm glob}$ \\",
        r"\hline",
    ]
    sample_labels = [
        ("all27", r"All primary ($N=27$)"),
        ("non_nls1_22", r"Non-NLS1 ($N=22$)"),
        ("core_nls1_5", r"Core NLS1 ($N=5$)"),
    ]
    prior_labels = [
        ("fiducial", "Fiducial (uniform $f_{\\rm loc}, g$)"),
        ("log_g", "Log-uniform $g$"),
        ("global_Cg", "Global $C=g$ prior"),
    ]
    for sk, slbl in sample_labels:
        for j, (pk, plbl) in enumerate(prior_labels):
            d = hbm["main_5eV"][sk][pk]
            s_show = slbl if j == 0 else ""
            fglob_str = fmt_q(hbm["global_Cg_fglob_plane"][sk]["f_glob_q"], 3) if pk == "global_Cg" else "---"
            lines.append(
                f"{s_show} & {plbl} & {fmt_q(d['d_loc_q'], 3)} & {fmt_q(d['f_loc_q'], 3)} & "
                f"{fmt_q(d['g_q'], 3)} & {fmt_q(d['sigma_int_dex_q'], 3)} & {fglob_str} \\\\"
            )
        lines.append(r"\hline")

    # Cross-checks for Non-NLS1 (N=22) and All 27
    d10 = hbm["cross_checks"]["seed_10eV_fiducial"]["non_nls1_22"]
    dsb = sb["main_5eV_polygon"]["non_nls1_22"]["fiducial"]
    lines.append(
        f"Non-NLS1 ($N=22$) & Seed $kT_{{\\rm bb}}=10$ eV (fiducial) & {fmt_q(d10['d_loc_q'], 3)} & "
        f"{fmt_q(d10['f_loc_q'], 3)} & {fmt_q(d10['g_q'], 3)} & {fmt_q(d10['sigma_int_dex_q'], 3)} & --- \\\\"
    )
    lines.append(
        f"Non-NLS1 ($N=22$) & Scheme B polygon inversion & {fmt_q(dsb['d_loc_q'], 3)} & "
        f"{fmt_q(dsb['f_loc_q'], 3)} & {fmt_q(dsb['g_q'], 3)} & {fmt_q(dsb['sigma_int_dex_q'], 3)} & --- \\\\"
    )
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\begin{minipage}{0.96\linewidth}",
        r"\footnotesize",
        r"\emph{Notes.} Reported values are posterior medians and 68\% credible intervals (16th--84th percentiles). $d_{\rm loc}=(1-f_{\rm loc})/f_{\rm loc}$ is the local disc-to-corona dissipation ratio beneath active coronal patches, $f_{\rm loc}$ is the local coronal dissipation fraction, $g$ is the effective radiative-feedback factor, and $\sigma_{\rm int}$ is the inferred intrinsic logarithmic scatter normal to the equilibrium curve in $(\log_{10} kT_{\rm e}, \log_{10}\tau_{\rm T})$. Under the global $C=g$ prior, $f_{\rm glob}=C f_{\rm loc}/(1-C+C f_{\rm loc})$ gives the implied global coronal dissipation fraction. Scheme B independently reconstructs each source's 2D Gaussian likelihood directly from its closed $1\sigma$ contour polygon rather than the full 2D $\Delta\chi^2$ grid.",
        r"\end{minipage}",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\end{table*}",
    ]
    (TAB_OUT / "table3_hbm_posteriors.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    sample_rows = list(csv.DictReader(SAMPLE_CSV.open()))
    cont_rows = list(csv.DictReader(CONT_CSV.open()))
    hbm = json.loads(HBM_JSON.read_text())
    sb = json.loads(SCHEMEB_JSON.read_text())
    build_table1(sample_rows)
    build_table2(sample_rows, cont_rows)
    build_table3(hbm, sb)
    print("Generated table1_sample27_properties.tex, table2_sample27_fit_results.tex, table3_hbm_posteriors.tex")


if __name__ == "__main__":
    main()
