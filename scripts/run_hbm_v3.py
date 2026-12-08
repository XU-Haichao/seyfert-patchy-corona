#!/usr/bin/env python3
"""Exact 2D Profile-Likelihood Hierarchical Bayesian Inference for (d_loc, g, sigma_int)
across 4 nested AGN subsamples x 3 priors (+ Scheme B 2D covariance and 10 eV seed cross-checks).

Uses deterministic 3D quadrature over (d_loc, g, sigma_int) with importance-sampled
2D Delta-chi2 surfaces from all 27 locked XSPEC contour grids (M=2000 samples/source).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import kn, logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproduction/dloc_g_equilibrium_20261202"))
from equilibrium_dloc_g import SlabEquilibriumModel, y_slab

SRC_DIR = ROOT / "manuscript_v3/data"
OUT_DIR = ROOT / "manuscript_v3/data"
NPZ_PATH = SRC_DIR / "all_2d_likelihood_samples.npz"
AUDIT_PATH = SRC_DIR / "all_2d_likelihood_audit.json"


def precompute_weq_grid(model: SlabEquilibriumModel, dloc_arr: np.ndarray, g_arr: np.ndarray, u_nodes: np.ndarray):
    """Vectorized high-accuracy equilibrium w_eq(u; d_loc, g) = log10(y_eq) table.
    Returns shape (len(dloc_arr), len(g_arr), len(u_nodes)).
    """
    t0 = time.perf_counter()
    # Evaluate RT splines once on a fine (n_tau=260, n_u=len(u_nodes)) table
    ltau_fine = np.linspace(model.ltau[0], model.ltau[-1], 260)
    UU, TT = np.meshgrid(u_nodes, ltau_fine, indexing="ij")  # (nu, ntau)
    A_tab, eta_tab, psc_tab, a_tab = model.eval_fields(TT, UU)
    logA_tab = np.log(A_tab)

    # y_per_tau(u) for exact conversion from tau_eq to w_eq = log10(y_eq)
    kTe_nodes = 10.0 ** u_nodes
    th = kTe_nodes / 510.99895
    log10_ypt = np.log10(4.0 * th * (kn(3, 1.0 / th) / kn(2, 1.0 / th)))  # (nu,)

    nd, ng, nu = len(dloc_arr), len(g_arr), len(u_nodes)
    weq = np.full((nd, ng, nu), np.nan, dtype=np.float64)

    # Vectorize across all u_nodes for each (d_loc, g)
    for idl, d_loc in enumerate(dloc_arr):
        num_tab = 1.0 + psc_tab * d_loc  # (nu, ntau)
        for ig, g in enumerate(g_arr):
            den_tab = g * (1.0 - a_tab) * eta_tab + d_loc * (1.0 - g * a_tab * eta_tab * psc_tab)
            diff = logA_tab - np.log(num_tab / den_tab)  # strictly increasing in tau
            # Find first index where diff >= 0 for each u
            pos = diff >= 0.0
            has_pos = pos.any(axis=1)
            has_neg = (~pos).any(axis=1)
            valid = has_pos & has_neg
            if not np.all(valid):
                # Clamp out-of-range edges gently if extreme (g very small at high kTe -> tau > 10)
                pass
            idx = np.argmax(pos, axis=1)  # first True
            # Handle boundary cases
            for iu in range(nu):
                if valid[iu]:
                    j = int(idx[iu])
                    if j == 0:
                        lt_r = ltau_fine[0]
                    else:
                        d0, d1 = diff[iu, j - 1], diff[iu, j]
                        frac = -d0 / (d1 - d0) if d1 != d0 else 0.0
                        lt_r = ltau_fine[j - 1] + frac * (ltau_fine[j] - ltau_fine[j - 1])
                    weq[idl, ig, iu] = lt_r + log10_ypt[iu]
                elif not has_pos[iu]:
                    # A_cal < A_req even at tau=10 -> extrapolate linearly in logA vs log tau
                    slope = (diff[iu, -1] - diff[iu, -5]) / (ltau_fine[-1] - ltau_fine[-5])
                    lt_r = ltau_fine[-1] - diff[iu, -1] / max(slope, 0.2)
                    weq[idl, ig, iu] = lt_r + log10_ypt[iu]
                else:
                    # A_cal > A_req even at tau=0.01
                    slope = (diff[iu, 4] - diff[iu, 0]) / (ltau_fine[4] - ltau_fine[0])
                    lt_r = ltau_fine[0] - diff[iu, 0] / max(slope, 0.2)
                    weq[idl, ig, iu] = lt_r + log10_ypt[iu]

    print(f"Precomputed {nd}x{ng}x{nu} w_eq table (seed={model.seed_eV} eV) in {time.perf_counter()-t0:.2f}s")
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
            arg = -r2 * inv_2s2[isig]
            out[idl, :, isig] = logsumexp(arg, axis=1) + log_norm[isig]
    return out


def compute_loglike_cube(U_all: np.ndarray, W_all: np.ndarray, u_nodes: np.ndarray,
                         weq: np.ndarray, sig_arr: np.ndarray):
    """Compute exact per-source log-likelihood cube logL[N_src, nd, ng, nsig]."""
    t0 = time.perf_counter()
    N, M = U_all.shape
    nd, ng, nu = weq.shape
    ns = len(sig_arr)

    u_min, u_max = float(u_nodes[0]), float(u_nodes[-1])
    du = float(u_nodes[1] - u_nodes[0])
    pos = (U_all - u_min) / du
    idx0 = np.clip(np.floor(pos).astype(np.int32), 0, nu - 2)
    frac = pos - idx0

    inv_2s2 = 0.5 / (sig_arr ** 2)
    log_norm = -0.5 * np.log(2.0 * np.pi * (sig_arr ** 2)) - np.log(M)

    n_workers = min(8, os.cpu_count() or 4)
    tasks = [(idx0[i], frac[i], W_all[i], weq, inv_2s2, log_norm) for i in range(N)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res_list = list(ex.map(_eval_one_source_logL, tasks))
    logL = np.stack(res_list, axis=0)

    print(f"Computed exact logL cube shape={logL.shape} in {time.perf_counter()-t0:.2f}s (workers={n_workers})", flush=True)
    return logL


def trapz_weights(x: np.ndarray) -> np.ndarray:
    w = np.empty_like(x)
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    w[1:-1] = 0.5 * (x[2:] - x[:-2])
    return w


def weighted_quantiles(vals: np.ndarray, weights: np.ndarray, qs=(0.05, 0.15865, 0.50, 0.84135, 0.95)):
    order = np.argsort(vals)
    v = vals[order]
    w = weights[order]
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    return [float(np.interp(q, cdf, v)) for q in qs]


def credible_levels(pdf_2d: np.ndarray, cell_mass_2d: np.ndarray, probs=(0.6827, 0.9545)):
    """Find pdf density thresholds enclosing given probability masses."""
    flat_p = pdf_2d.ravel()
    flat_m = cell_mass_2d.ravel()
    order = np.argsort(flat_p)[::-1]
    cum = np.cumsum(flat_m[order])
    cum /= cum[-1]
    levels = []
    for pr in probs:
        idx = int(np.searchsorted(cum, pr))
        idx = min(idx, len(order) - 1)
        levels.append(float(flat_p[order[idx]]))
    return levels


def summarize_posterior(logL_sub: np.ndarray, dloc_arr: np.ndarray, g_arr: np.ndarray,
                        sig_arr: np.ndarray, prior_name: str):
    """Marginalize over sigma_int and return exact 2D posterior + 1D summary stats."""
    wd = trapz_weights(dloc_arr)
    wg = trapz_weights(g_arr)
    ws = trapz_weights(sig_arr)

    # Prior density pi(d_loc, g, sigma_int) in (d_loc, g, sigma_int) coordinates:
    # sigma_int ~ Uniform(0, 0.4) -> constant
    DD, GG = np.meshgrid(dloc_arr, g_arr, indexing="ij")
    if prior_name == "fiducial":
        # f_loc ~ U(0, 1] => pi(d_loc) = 1/(1+d_loc)^2, g ~ U(0.01, 1]
        log_pi_2d = -2.0 * np.log(1.0 + DD)
    elif prior_name == "log_g":
        # f_loc ~ U(0, 1], log10(g) ~ U(-2, 0) => pi(g) propto 1/g
        log_pi_2d = -2.0 * np.log(1.0 + DD) - np.log(GG)
    elif prior_name == "global_Cg":
        # C = g, f_glob ~ U(0, 1] => pi(d_loc | g) = g / (g + d_loc)^2, g ~ U(0.01, 1]
        log_pi_2d = np.log(GG) - 2.0 * np.log(GG + DD)
    else:
        raise ValueError(prior_name)

    # Total unnormalized log-posterior density on 3D grid: (nd, ng, ns)
    log_post_3d = logL_sub + log_pi_2d[:, :, None]
    # Add quadrature log-volumes for marginalization
    log_mass_3d = log_post_3d + np.log(wd)[:, None, None] + np.log(wg)[None, :, None] + np.log(ws)[None, None, :]
    logZ = float(logsumexp(log_mass_3d))
    mass_3d = np.exp(log_mass_3d - logZ)

    # 2D marginal cell mass over (d_loc, g) and continuous density p(d_loc, g)
    mass_2d = mass_3d.sum(axis=2)
    cell_area_2d = wd[:, None] * wg[None, :]
    pdf_2d = mass_2d / cell_area_2d

    # Also continuous density in (f_loc, g): p(f_loc, g) = p(d_loc, g) * (1 + d_loc)^2
    pdf_floc_g = pdf_2d * ((1.0 + DD) ** 2)

    # 1D marginal quantiles
    m_d = mass_2d.sum(axis=1)
    m_g = mass_2d.sum(axis=0)
    m_s = mass_3d.sum(axis=(0, 1))

    floc_arr = 1.0 / (1.0 + dloc_arr)
    fglob_max_2d = GG / (GG + DD)
    enh_min_2d = 1.0 / (GG + DD)  # lower bound on f_glob / C when C <= g (uniform disc diss)

    q_d = weighted_quantiles(dloc_arr, m_d)
    q_floc = weighted_quantiles(floc_arr, m_d)
    q_g = weighted_quantiles(g_arr, m_g)
    q_s = weighted_quantiles(sig_arr, m_s)
    q_fglob_max = weighted_quantiles(fglob_max_2d.ravel(), mass_2d.ravel())
    q_enh_min = weighted_quantiles(enh_min_2d.ravel(), mass_2d.ravel())

    # MAP in (d_loc, g) (both pdf_2d and pdf_floc_g)
    im_d, im_g = np.unravel_index(int(np.argmax(pdf_2d)), pdf_2d.shape)
    im_fd, im_fg = np.unravel_index(int(np.argmax(pdf_floc_g)), pdf_floc_g.shape)

    # Probabilities of key physical hypotheses
    p_g_lt_03 = float(m_g[g_arr < 0.30].sum())
    p_g_lt_05 = float(m_g[g_arr < 0.50].sum())
    p_floc_gt_08 = float(m_d[floc_arr > 0.80].sum())
    p_floc_gt_09 = float(m_d[floc_arr > 0.90].sum())

    # Also evaluate implied (f_glob, C) when combined with typical Seyfert 1 R_X = L_comp^up / L_bol ~ U(0.10, 0.25)
    # Using representative eta=0.53, p_sc=0.67 along ridge (exact formula applied to weighted posterior draws)
    rng = np.random.default_rng(42)
    flat_m = mass_2d.ravel()
    idx_draw = rng.choice(len(flat_m), size=20000, p=flat_m / flat_m.sum())
    d_draw = DD.ravel()[idx_draw]
    g_draw = GG.ravel()[idx_draw]
    rx_draw = rng.uniform(0.10, 0.25, size=20000)
    eta_rep, psc_rep = 0.53, 0.67
    fglob_rx = (rx_draw / (1.0 - eta_rep)) * ((1.0 - psc_rep * g_draw * eta_rep) / (1.0 + psc_rep * d_draw))
    fglob_rx = np.clip(fglob_rx, 1e-6, 0.9999)
    C_rx = d_draw * fglob_rx / (1.0 - fglob_rx)
    valid_rx = C_rx <= g_draw
    frac_consistent_rx = float(valid_rx.mean())
    if valid_rx.sum() > 100:
        q_fglob_rx = [float(np.percentile(fglob_rx[valid_rx], p)) for p in (5, 15.865, 50, 84.135, 95)]
        q_C_rx = [float(np.percentile(C_rx[valid_rx], p)) for p in (5, 15.865, 50, 84.135, 95)]
    else:
        q_fglob_rx = [float("nan")] * 5
        q_C_rx = [float("nan")] * 5

    # 68% and 95% credible density levels in (d_loc, g) and (f_loc, g)
    lev_dg = credible_levels(pdf_2d, mass_2d)
    lev_fg = credible_levels(pdf_floc_g, mass_2d)

    return {
        "prior": prior_name,
        "logZ": round(logZ, 4),
        "d_loc_q": [round(x, 4) for x in q_d],          # [5%, 16%, 50%, 84%, 95%]
        "f_loc_q": [round(x, 4) for x in q_floc],
        "g_q": [round(x, 4) for x in q_g],
        "sigma_int_dex_q": [round(x, 4) for x in q_s],
        "f_glob_upper_bound_q": [round(x, 4) for x in q_fglob_max],
        "heating_enh_lower_bound_q": [round(x, 3) for x in q_enh_min],
        "rx_0p10_0p25_consistent_frac": round(frac_consistent_rx, 4),
        "f_glob_with_RX_q": [round(x, 4) for x in q_fglob_rx],
        "C_with_RX_q": [round(x, 4) for x in q_C_rx],
        "MAP_dloc_g": [round(float(dloc_arr[im_d]), 4), round(float(g_arr[im_g]), 4)],
        "MAP_floc_g": [round(float(1.0 / (1.0 + dloc_arr[im_fd])), 4), round(float(g_arr[im_fg]), 4)],
        "P_g_lt_0p3": round(p_g_lt_03, 4),
        "P_g_lt_0p5": round(p_g_lt_05, 4),
        "P_floc_gt_0p8": round(p_floc_gt_08, 4),
        "P_floc_gt_0p9": round(p_floc_gt_09, 4),
        "levels_dg": lev_dg,
        "levels_fg": lev_fg,
        "pdf_2d": pdf_2d,
        "pdf_floc_g": pdf_floc_g,
        "mass_2d": mass_2d,
        "m_s": m_s,
    }


def main():
    dat = np.load(NPZ_PATH, allow_pickle=True)
    U_all = dat["U"]
    W_all = dat["W"]
    sources = list(dat["sources"])
    classes = list(dat["classes"])
    audit = json.loads(AUDIT_PATH.read_text())

    # Define the 4 subsamples dynamically from boolean flags if present
    idx_all27 = np.arange(len(sources))
    if "in_non_nls1" in dat.files:
        in_non = dat["in_non_nls1"].astype(bool)
        in_core = dat["in_core_nls1"].astype(bool)
        is_disp = dat["is_disputed_nls1"].astype(bool)
        idx_non_nls1_22 = np.where(in_non)[0]
        idx_strict_bls1_19 = np.where(in_non & (~is_disp))[0]
        idx_core_nls1_5 = np.where(in_core)[0]
    else:
        idx_non_nls1_22 = np.array([i for i, c in enumerate(classes) if c != "NLS1"])
        idx_strict_bls1_19 = np.array([i for i, (s, c) in enumerate(zip(sources, classes)) if c != "NLS1" and not c.startswith("Disputed") and s != "UGC 06728"])
        idx_core_nls1_5 = np.array([i for i, c in enumerate(classes) if c == "NLS1"])

    subsamples = {
        "all27": idx_all27,
        "non_nls1_22": idx_non_nls1_22,
        "strict_bls1_19": idx_strict_bls1_19,
        "core_nls1_5": idx_core_nls1_5,
    }
    sample_counts = {
        "all27": int(len(idx_all27)),
        "non_nls1_22": int(len(idx_non_nls1_22)),
        "strict_bls1_19": int(len(idx_strict_bls1_19)),
        "core_nls1_5": int(len(idx_core_nls1_5)),
    }
    print("Subsample sizes:", sample_counts)

    # Fine deterministic 3D grid:
    # d_loc: 0.0 + dense near 0 up to 5.0 (f_loc in [0.167, 1.0])
    dloc_arr = np.unique(np.concatenate([
        np.linspace(0.0, 0.04, 21),
        np.geomspace(0.04, 0.50, 50),
        np.geomspace(0.50, 5.00, 40),
    ]))
    # g: [0.01, 1.0] finely spaced (mix of log + linear so both priors have <0.1% quad error)
    g_arr = np.unique(np.concatenate([
        np.geomspace(0.01, 0.25, 55),
        np.linspace(0.25, 1.00, 45),
    ]))
    sig_arr = np.unique(np.concatenate([
        np.linspace(0.002, 0.05, 18),
        np.linspace(0.05, 0.20, 26),
        np.linspace(0.20, 0.45, 16),
    ]))
    u_nodes = np.linspace(np.log10(10.0), np.log10(500.0), 81)

    print(f"3D grid: nd={len(dloc_arr)}, ng={len(g_arr)}, nsig={len(sig_arr)}")

    # 1. Primary 5 eV model + exact 2D profile likelihood surfaces (Scheme A)
    model5 = SlabEquilibriumModel(seed_eV=5)
    weq5 = precompute_weq_grid(model5, dloc_arr, g_arr, u_nodes)
    logL_5eV = compute_loglike_cube(U_all, W_all, u_nodes, weq5, sig_arr)

    priors = ["fiducial", "log_g", "global_Cg"]
    results_json = {"sample_counts": sample_counts,
                    "grid": {"d_loc": dloc_arr.tolist(), "g": g_arr.tolist(), "sigma_int": sig_arr.tolist()},
                    "main_5eV": {}, "cross_checks": {}}
    save_arrays = {"d_loc": dloc_arr, "g": g_arr, "sigma_int": sig_arr}

    print("\n=== MAIN RESULTS: 5 eV Seed | Exact 2D Profile-Likelihood HBM (4 samples x 3 priors) ===")
    print(f"{'Sample':15s} {'Prior':10s} | {'d_loc [50%, 95%]':>17s} | {'f_loc [5%, 50%]':>16s} | {'g [16%, 50%, 84%, 95%]':>26s} | {'sig_int (dex)':>13s} | {'enh_min[50%]':>12s}")
    for sname, sidx in subsamples.items():
        logL_sub = logL_5eV[sidx].sum(axis=0)
        results_json["main_5eV"][sname] = {}
        for pname in priors:
            res = summarize_posterior(logL_sub, dloc_arr, g_arr, sig_arr, pname)
            key = f"{sname}__{pname}"
            save_arrays[f"pdf2d__{key}"] = res.pop("pdf_2d")
            save_arrays[f"pdffg__{key}"] = res.pop("pdf_floc_g")
            save_arrays[f"mass2d__{key}"] = res.pop("mass_2d")
            save_arrays[f"ms__{key}"] = res.pop("m_s")
            results_json["main_5eV"][sname][pname] = res
            print(
                f"{sname:15s} {pname:10s} | "
                f"{res['d_loc_q'][2]:.3f} (<{res['d_loc_q'][4]:.3f})     | "
                f">{res['f_loc_q'][0]:.3f} ({res['f_loc_q'][2]:.3f})    | "
                f"[{res['g_q'][1]:.3f}, {res['g_q'][2]:.3f}, {res['g_q'][3]:.3f}] (<{res['g_q'][4]:.3f}) | "
                f"{res['sigma_int_dex_q'][2]:.3f}±{0.5*(res['sigma_int_dex_q'][3]-res['sigma_int_dex_q'][1]):.3f}  | "
                f">={res['heating_enh_lower_bound_q'][2]:.2f}x"
            )

    # 2. Cross-check 1: 10 eV seed (Fiducial prior across all 4 samples)
    model10 = SlabEquilibriumModel(seed_eV=10)
    weq10 = precompute_weq_grid(model10, dloc_arr, g_arr, u_nodes)
    logL_10eV = compute_loglike_cube(U_all, W_all, u_nodes, weq10, sig_arr)
    results_json["cross_checks"]["seed_10eV_fiducial"] = {}
    print("\n=== CROSS-CHECK 1: 10 eV Seed (Fiducial prior) ===")
    for sname, sidx in subsamples.items():
        res = summarize_posterior(logL_10eV[sidx].sum(axis=0), dloc_arr, g_arr, sig_arr, "fiducial")
        save_arrays[f"pdf2d_10eV__{sname}"] = res.pop("pdf_2d")
        save_arrays[f"pdffg_10eV__{sname}"] = res.pop("pdf_floc_g")
        save_arrays[f"mass2d_10eV__{sname}"] = res.pop("mass_2d")
        save_arrays[f"ms_10eV__{sname}"] = res.pop("m_s")
        results_json["cross_checks"]["seed_10eV_fiducial"][sname] = res
        print(
            f"  10eV {sname:15s} | d_loc={res['d_loc_q'][2]:.3f} (<{res['d_loc_q'][4]:.3f}) | "
            f"f_loc={res['f_loc_q'][2]:.3f} (>{res['f_loc_q'][0]:.3f}) | "
            f"g={res['g_q'][2]:.3f} [{res['g_q'][1]:.3f},{res['g_q'][3]:.3f}] (<{res['g_q'][4]:.3f}) | "
            f"sig={res['sigma_int_dex_q'][2]:.3f}"
        )

    # 3. Cross-check 2: Scheme B (2D Gaussian covariance in (u, w) instead of exact non-Gaussian 2D profile surface)
    rng_b = np.random.default_rng(20261202)
    U_gauss = np.zeros_like(U_all)
    W_gauss = np.zeros_like(W_all)
    for i, m in enumerate(audit):
        mean_uw = np.array([m["mean_u"], m["mean_w"]])
        cov_uw = np.array(m["cov_uw"])
        draws = rng_b.multivariate_normal(mean_uw, cov_uw, size=U_all.shape[1])
        U_gauss[i] = draws[:, 0]
        W_gauss[i] = draws[:, 1]
    logL_5eV_B = compute_loglike_cube(U_gauss, W_gauss, u_nodes, weq5, sig_arr)
    results_json["cross_checks"]["scheme_B_2d_gaussian_fiducial"] = {}
    print("\n=== CROSS-CHECK 2: Scheme B (2D Gaussian Covariance in u-w, 5 eV Fiducial) ===")
    for sname, sidx in subsamples.items():
        res = summarize_posterior(logL_5eV_B[sidx].sum(axis=0), dloc_arr, g_arr, sig_arr, "fiducial")
        res.pop("pdf_2d"); res.pop("pdf_floc_g"); res.pop("mass_2d"); res.pop("m_s")
        results_json["cross_checks"]["scheme_B_2d_gaussian_fiducial"][sname] = res
        print(
            f"  SchB {sname:15s} | d_loc={res['d_loc_q'][2]:.3f} (<{res['d_loc_q'][4]:.3f}) | "
            f"f_loc={res['f_loc_q'][2]:.3f} (>{res['f_loc_q'][0]:.3f}) | "
            f"g={res['g_q'][2]:.3f} [{res['g_q'][1]:.3f},{res['g_q'][3]:.3f}] (<{res['g_q'][4]:.3f}) | "
            f"sig={res['sigma_int_dex_q'][2]:.3f}"
        )

    # 4. Also compute direct clean 2D posterior on (f_glob, g) plane under Global C=g uniform prior
    fglob_grid = np.linspace(0.02, 1.0, 99)
    g_fg_grid = np.unique(np.concatenate([np.geomspace(0.01, 0.25, 45), np.linspace(0.25, 1.0, 35)]))
    # Map each (f_glob, g) to d_loc = g*(1-f_glob)/f_glob and evaluate via interpolation on logL_5eV
    # Directly compute exact w_eq on (f_glob, g) grid so zero re-interpolation artifacts!
    t0 = time.perf_counter()
    ltau_fine = np.linspace(model5.ltau[0], model5.ltau[-1], 240)
    UU, TT = np.meshgrid(u_nodes, ltau_fine, indexing="ij")
    A_tab, eta_tab, psc_tab, a_tab = model5.eval_fields(TT, UU)
    logA_tab = np.log(A_tab)
    kTe_nodes = 10.0 ** u_nodes
    th = kTe_nodes / 510.99895
    log10_ypt = np.log10(4.0 * th * (kn(3, 1.0 / th) / kn(2, 1.0 / th)))
    weq_fg = np.empty((len(fglob_grid), len(g_fg_grid), len(u_nodes)), dtype=np.float64)
    for ifg, fgl in enumerate(fglob_grid):
        for ig, g in enumerate(g_fg_grid):
            d_loc = g * (1.0 - fgl) / fgl
            diff = logA_tab - np.log((1.0 + psc_tab * d_loc) / (g * (1.0 - a_tab) * eta_tab + d_loc * (1.0 - g * a_tab * eta_tab * psc_tab)))
            pos = diff >= 0.0
            has_pos = pos.any(axis=1)
            has_neg = (~pos).any(axis=1)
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
    logL_fglob = compute_loglike_cube(U_all, W_all, u_nodes, weq_fg, sig_arr)
    wf = trapz_weights(fglob_grid)
    wg2 = trapz_weights(g_fg_grid)
    ws = trapz_weights(sig_arr)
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
        lev = credible_levels(p2d, m2d)
        qf = weighted_quantiles(fglob_grid, m2d.sum(axis=1))
        qg = weighted_quantiles(g_fg_grid, m2d.sum(axis=0))
        results_json["global_Cg_fglob_plane"][sname] = {
            "f_glob_q": [round(x, 4) for x in qf],
            "g_q": [round(x, 4) for x in qg],
            "levels": lev,
        }

    np.savez_compressed(OUT_DIR / "hbm_2d_posteriors_v3_arrays.npz", **save_arrays)
    (OUT_DIR / "hbm_2d_posteriors_v3_summary.json").write_text(json.dumps(results_json, indent=2))
    print(f"\nSaved complete posterior arrays and summary JSON to {OUT_DIR}")


if __name__ == "__main__":
    main()
