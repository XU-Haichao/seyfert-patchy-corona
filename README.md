# seyfert-patchy-corona

Code, radiative-transfer maps, and spectral/Bayesian analysis products for testing patchy slab-corona radiative equilibrium and thermal pair balance in Seyfert 1 AGNs with `compPSc`.

## Interactive Notebooks

Start directly in the browser on GitHub or locally with Jupyter:

1. **[`main.ipynb`](main.ipynb)**
   Fully executable scientific walkthrough presenting the analytical derivations, live calculations, and inline plotting code reproducing all results directly from `data/`: empirical $(kT_{\rm e},\,\tau_{\rm T})$ and $y$ distributions, mass-dependent $kT_{\rm e}$--$\lambda_{\rm Edd}$ cooling, exact `compPSc` slab radiative-transfer maps and equilibrium solver, 2D profile-likelihood HBM inference, thermal pair balance, coordinated $f(\lambda_{\rm Edd})$ and $C(\lambda_{\rm Edd})$ evolution under Gupta et al. (2024, BASS) and Duras et al. (2020), and all systematic sensitivity tests (`ireflect` vs `reflect` across seven $(T_{\rm disc},\,\xi)$ grids, $kT_{\rm bb}=5$ vs $10\,\mathrm{eV}$, multi-prior/Scheme B checks, and a cross-regime $f(\lambda_{\rm Edd})$ comparison with the TDE corona of AT 2019avd (Xu et al. 2025)).
2. **[`source_regions_and_multiepoch_fits.ipynb`](source_regions_and_multiepoch_fits.ipynb)**
   Fully executable source-by-source gallery for all **27 primary Seyfert 1 AGNs**: loads observation logs and locked `compPSc` parameters from `data/`, reads and displays each source's approved extraction regions (**117 pointed observations / 240 detector groups**: 76 *NuSTAR*, 29 *XMM--Newton*, 12 *Suzaku*), multi-epoch unfolded broadband spectral fit, and 2D $(kT_{\rm e},\,\tau_{\rm T})$ $1\sigma$ contour directly from disk, plus live programmatic replotting from raw spectral and 2D $\Delta\chi^2$ archives.

## Repository Structure

```text
seyfert-patchy-corona/
├── main.ipynb                                   # Main results, Figs. 1-7, Fig. B1 & diagnostics
├── source_regions_and_multiepoch_fits.ipynb     # 27-source regions, multi-epoch fits & 1sigma contours
├── data/
│   ├── sample_classification_and_groups.csv     # Unified primary sample (39 synced: 27 + 12 extra13)
│   ├── contours_1sigma_summary.csv              # Exact 1sigma kTe, tau_T, y intervals (30 closed, 9 pending)
│   ├── contours_1sigma_sources.json             # Closed 1sigma contour polygons + best-fit coordinates
│   ├── all_2d_chi2_grids.json.gz                # Full 2D Delta-chi2 grids for all 30 contour-complete AGNs
│   ├── extra13_sync_manifest.json               # Live sync audit & HPC progress manifest
│   ├── unfolded27_plotdata.json.gz              # Multi-epoch unfolded spectra (original 27-source gallery)
│   ├── regions_240groups_manifest.json          # Provenance manifest for original 240 pointed groups
│   ├── hbm_2d_posteriors_v3_summary.json        # Hierarchical Bayesian posterior quantiles (N=30 2D-complete)
│   ├── hbm_2d_posteriors_v3_arrays.npz          # Full 2D HBM posterior density arrays
│   ├── dloc_g_pair_balance_5eV.csv              # Patchy-slab thermal pair-balance tracks
│   ├── hemisphere_pair_balance_5eV.csv          # Hemisphere pair-balance reference curve
│   ├── pair_cooling_ratios.csv                  # Pair vs inverse-Compton cooling diagnostics (39 sources)
│   ├── ireflect_sensitivity_summary.json        # reflect vs ireflect equilibrium & HBM tests
│   ├── sources_broadband_ratios.json            # Exact compPSc+reflect L_comp^up / L_{2-10} ratios (39 sources)
│   └── rt_maps/                                 # 36x36 compPSc maps (A, eta, p_sc, reflect & 7 ireflect)
├── figures/
│   ├── paper/                                   # Publication Figs. 1-7, Fig. B1, 27-source atlases
│   ├── diagnostics/                             # Supplementary & systematic test figures
│   ├── regions/                                 # 27 per-source extraction-region contact sheets
│   ├── unfolded_spectra/                        # 27 individual multi-epoch unfolded spectral fits
│   └── contours_1sigma/                         # 27 individual 2D 1sigma contour plots
├── scripts/                                     # Reproducible analysis, HBM, RT & figure scripts
├── tables/                                      # Publication LaTeX tables (Tables 1-3)
└── requirements.txt
```

## Quick Start

```bash
git clone https://github.com/XU-Haichao/seyfert-patchy-corona.git
cd seyfert-patchy-corona
pip install -r requirements.txt
jupyter notebook main.ipynb
```

## Key Data Highlights

- **Primary sample (39 synced / 40 target)**: 27 original + 12 converged completeness-audit additions (`BLS1`: 18, `CLAGN`: 11, `Disputed`: 4, `Core NLS1`: 6; binary split: `All` $N=39$, `Non-NLS1` $N=33$, `Core NLS1` $N=6$; 1 remaining Core NLS1 `MCG -06-30-015` currently running on HPC). **30 sources** (`27 original + ESO 362-18 + WKK 1263 + NGC 7314`) have completed closed 2D $1\sigma$ contours entering the exact 2D profile-likelihood HBM (`All` $N=30$, `Non-NLS1` $N=25$, `Core NLS1` $N=5$), while the remaining 9 converged sources are plotted at their best-fit points as their 2D contour scans finish.
- **Exact radiative-transfer maps (`data/rt_maps/`)**: $36 \times 36$ logarithmic grids over $kT_{\rm e}\in[10, 500]\,\mathrm{keV}$ and $\tau_{\rm T}\in[0.01, 10]$ computed with the accelerated 2D-DSA GMRES `compPSc` solver (100% convergence, GMRES residual $<10^{-9}$) for $kT_{\rm bb}=5\,\mathrm{eV}$ and $10\,\mathrm{eV}$, plus seven full $36\times 36$ ionized `ireflect` albedo cross-checks ($\xi=10\text{--}1000\,\mathrm{erg\,cm\,s^{-1}}$, $T_{\rm disc}=3\times 10^4\text{--}10^6\,\mathrm{K}$).
