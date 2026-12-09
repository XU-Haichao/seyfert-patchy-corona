# `comppsc_xspec` — Patched XSPEC Fortran Convolution Model (`compPSc`)

This directory contains the patched XSPEC local Fortran convolution model `compPSc` used for all multi-epoch broadband X-ray spectral fits in this study. It is based on Michał Szanecki's community package [mitsza/compps_conv](https://github.com/mitsza/compps_conv), built upon the iterative-scattering radiative-transfer engine `compPS v4.00*` of Poutanen & Svensson (1996, ApJ, 470, 249).

Only **four minimal numerical range extensions and cache bug fixes** were applied to the upstream Fortran source so that `compPSc` converges accurately for AGN soft seed photons ($kT_{\rm bb} = 5\,\mathrm{eV}$) and optically thick slab coronae ($\tau_{\rm T} \sim 1\text{--}3.8$).

## Exact Patches Relative to Upstream `mitsza/compps_conv`

1. **Extended internal energy grid lower/upper bounds (`compps_conv.f`)**
   - Upstream: `DATA XLMIN/-4.7084209D0/, XLMAX/0.29157910D0/` ($10.0\,\mathrm{eV}\text{--}1\,\mathrm{MeV}$, designed for X-ray binaries).
   - Patched: `DATA XLMIN/-6.7D0/, XLMAX/2.D0/` ($0.1\,\mathrm{eV}\text{--}50\,\mathrm{MeV}$).
   - Why: For a $5\,\mathrm{eV}$ AGN disc blackbody (photon-number peak at $7.97\,\mathrm{eV}$), the $10\,\mathrm{eV}$ cutoff truncates ~32% of seed photons and ~18.5% of seed energy.

2. **Finer optical-depth integration grid (`mscomppsq.inc`)**
   - Upstream: `PARAMETER(MAXTAU=25)`.
   - Patched: `PARAMETER(MAXTAU=60)`.
   - Why: Resolves numerical instability and divergence at $\tau_{\rm T} > 1$ (especially $\tau_{\rm T} \sim 2.8\text{--}3.8$), matching the upstream comment recommending increasing `MAXTAU` for slab optical depths $\tau \gtrsim 2$.

3. **Configurable maximum Compton scattering order (`lmodel_comppsc.dat` param 12 `max_scatter`, `compps_conv.f`)**
   - Upstream: 11 parameters with hardcoded `MAXSC = 50 + INT(4d0*TAU**2)` (only 81 orders at $\tau=2.79$ and 107 at $\tau=3.78$).
   - Patched: Added frozen parameter 12 `max_scatter` (`0` reproduces upstream formula; frozen to `500` in all spectral fits) to prevent premature truncation of the high-energy tail in optically thick sources (`Mrk 1148`, `1H 0419-577`).

4. **Multi-group cache initialization bug fix (`compps_conv.f`)**
   - Added `fl0 = .false.` before the parameter-change check loop and `phnorm = 1d0` before the cache-hit branch, fixing redundant recomputation and uninitialized `phnorm` when fitting multiple data groups sharing a single $(kT_{\rm e},\,\tau_{\rm T})$.

## Ablation Verification Summary ($\Delta\chi^2 = \chi^2_{\rm variant} - \chi^2_{\rm locked}$)

| Source | $kT_{\rm e}$ (keV) | $\tau_{\rm T}$ | `V0` Upstream | `V1` +Cache fix | `V2` +`XLMIN=0.1 eV` | `V3` +`MAXTAU=60` (11p) | `V4` Patched (12p, `max_sc=500`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2MASXi J1802473-145454` | 301.4 | 0.088 | +643.79 | +643.79 | +1.68 | **+0.0000** | **+0.0000** |
| `Ark 120` | 122.9 | 0.291 | +19045.67 | +19045.67 | +45.98 | **+0.0000** | **+0.0000** |
| `MCG +04-22-042` | 66.0 | 0.907 | +549.82 | +549.82 | +190.69 | **+0.0000** | **+0.0000** |
| `Mrk 1148` | 23.0 | 2.792 | $+4.1\times 10^5$ | $+4.1\times 10^5$ | $+6.1\times 10^5$ | +24.07 | **+0.0000** |
| `1H 0419-577` | 15.8 | 3.778 | $+1.0\times 10^8$ | $+1.0\times 10^8$ | $+1.1\times 10^8$ | +27472.45 | **+0.0000** |

## Building & Loading in XSPEC (HEASoft)

```bash
cd models/comppsc_xspec
xspec <<< "initpackage comppsc lmodel_comppsc.dat .
exit"
hmake
```

Then inside any XSPEC session:

```text
XSPEC> lmod comppsc /path/to/seyfert-patchy-corona/models/comppsc_xspec
XSPEC> model comppsc*bbodyrad
```

See `README.upstream` for the original upstream compilation notes and attribution.
