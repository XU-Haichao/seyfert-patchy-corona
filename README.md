# seyfert-patchy-corona

Code, radiative-transfer maps, and spectral/Bayesian analysis products for testing patchy slab-corona radiative equilibrium and thermal pair balance in Seyfert 1 AGNs with `compPSc`.

## Interactive Notebooks

Start directly in the browser on GitHub or locally with Jupyter:

1. **[`notebooks/01_main_results_and_diagnostics.ipynb`](notebooks/01_main_results_and_diagnostics.ipynb)**
   Complete walkthrough of all main paper figures (**Figs. 1–7**, **Fig. B1**), summary tables, and all supplementary/diagnostic sensitivity tests (including multi-prior HBM marginals, $\Gamma_{2-10}$ contours, Vasudevan & Fabian 2007 comparisons, Scheme A vs Scheme B contour checks, pair-balance PS96 benchmarks, $kT_{\rm bb}=5$ vs $10\,\mathrm{eV}$ seed checks, and neutral `reflect` vs ionized `ireflect` across seven $(T_{\rm disc},\,\xi)$ cases).
2. **[`notebooks/02_source_regions_and_multiepoch_fits.ipynb`](notebooks/02_source_regions_and_multiepoch_fits.ipynb)**
   Source-by-source gallery for all **27 primary Seyfert 1 AGNs**: observation logs, approved source/background extraction regions across all **117 pointed observations** (**240 detector groups**: 76 *NuSTAR*, 29 *XMM--Newton*, 12 *Suzaku*), multi-epoch broadband unfolded `compPSc` spectral fits and residuals, and exact 2D $(kT_{\rm e},\,\tau_{\rm T})$ $1\sigma$ contours.

## Repository Structure

```text
seyfert-patchy-corona/
├── notebooks/
│   ├── 01_main_results_and_diagnostics.ipynb
│   └── 02_source_regions_and_multiepoch_fits.ipynb
├── data/
│   ├── sample27_classification_and_groups.csv   # 27-source master table & optical classes
│   ├── contours_1sigma_summary.csv              # Exact 1sigma kTe, tau_T, y_slab intervals
│   ├── contours_1sigma_27sources.json           # Closed 1sigma contour polygons
│   ├── all27_2d_chi2_grids.json.gz              # Full 2D Delta-chi2 profile-likelihood grids
│   ├── unfolded27_plotdata.json.gz              # Multi-epoch unfolded spectra & delchi residuals
│   ├── regions_240groups_manifest.json          # Provenance manifest for all 240 pointed groups
│   ├── hbm_2d_posteriors_v3_summary.json        # Hierarchical Bayesian posterior quantiles
│   ├── hbm_2d_posteriors_v3_arrays.npz          # Full 2D HBM posterior density arrays
│   ├── dloc_g_pair_balance_5eV.csv              # Patchy-slab thermal pair-balance tracks
│   ├── hemisphere_pair_balance_5eV.csv          # Hemisphere pair-balance reference curve
│   ├── pair_cooling_ratios_27sources.csv        # Pair vs inverse-Compton cooling diagnostics
│   ├── ireflect_sensitivity_summary.json        # reflect vs ireflect equilibrium & HBM tests
│   ├── sources27_broadband_ratios.json          # Exact compPSc L_comp^up / L_{2-10} ratios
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
jupyter notebook notebooks/
```

## Key Data Highlights

- **Primary sample**: 27 radio-quiet Type-1 Seyferts (`BLS1`: 12, `CLAGN`: 7, `Disputed`: 3, `Core NLS1`: 5; binary statistical split: `All` $N=27$, `Non-NLS1` $N=22$, `Core NLS1` $N=5$), combining 285 pointed *NuSTAR*, *XMM--Newton*, and *Suzaku* spectra with 157-month *Swift*/BAT hard X-ray data.
- **Exact radiative-transfer maps (`data/rt_maps/`)**: $36 \times 36$ logarithmic grids over $kT_{\rm e}\in[10, 500]\,\mathrm{keV}$ and $\tau_{\rm T}\in[0.01, 10]$ computed with the accelerated 2D-DSA GMRES `compPSc` solver (100% convergence, GMRES residual $<10^{-9}$) for $kT_{\rm bb}=5\,\mathrm{eV}$ and $10\,\mathrm{eV}$, plus seven full $36\times 36$ ionized `ireflect` albedo cross-checks ($\xi=10\text{--}1000\,\mathrm{erg\,cm\,s^{-1}}$, $T_{\rm disc}=3\times 10^4\text{--}10^6\,\mathrm{K}$).
