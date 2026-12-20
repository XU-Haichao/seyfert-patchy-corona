"""Cross-check source-indexed products before rendering the release notebooks."""
import csv
import gzip
import json
import math
from pathlib import Path


def _index(rows, label, names=None):
    table = {r['source']: r for r in rows}
    if len(table) != len(rows):
        raise ValueError(f'{label}: duplicate sources')
    if names is not None and set(table) != set(names):
        raise ValueError(f'{label}: source mismatch {sorted(set(table) ^ set(names))}')
    return table


def _check(label, name, field, value, expected, tol=0.0):
    if not math.isclose(float(value), float(expected), rel_tol=0, abs_tol=tol):
        raise ValueError(f'{label}: {name} {field} = {value}, expected {expected}. Rebuild from the locked fit.')


def _csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def check_fits(data, *, unfolded=None, systematics=None):
    """The grid header stores the adopted fit, even if a scan point has a lower statistic."""
    data = Path(data)
    with gzip.open(data/'all_2d_chi2_grids.json.gz', 'rt') as f:
        grid = json.load(f)['sources']
    rows = _index(_csv(data/'sample_classification_and_groups.csv'), 'sample', grid)
    if not grid:
        raise ValueError('Empty fit catalogue')
    # Allow half a printed unit in the rounded release CSV files.
    for product, table, keys, tolerances in [
        ('sample', rows, ('kTe_keV','tau_T','y_slab','chi2','dof'), (5e-5,5e-7,5e-6,5e-5,0)),
        ('contours', _index(_csv(data/'derived/contours_1sigma_summary.csv'), 'contours', grid),
         ('kTe_keV','tau_T','y_slab','chi2','dof'), (.005,.00005,.00005,.005,0)),
        ('unfolded', _index(unfolded['sources'], 'unfolded', grid) if unfolded else {},
         ('kTe','tau','y_slab','chi2','dof'), (0,0,5e-6,.0005,0)),
    ]:
        for name, r in table.items():
            for k, ref, tol in zip(keys, ('best_kTe','best_tau','best_y_slab','chi2_locked','dof'), tolerances):
                _check(product, name, k, r[k], grid[name][ref], tol + 1e-10 if tol else 0)
    contours = json.loads((data/'derived/contours_1sigma_sources.json').read_text())
    for name, row in _index(contours['sources'], 'contour anchors', grid).items():
        for key, tol in [('best_kTe',5.001e-5),('best_tau',5.001e-7),('best_y_slab',5.001e-6)]:
            _check('contour anchors',name,key,row[key],grid[name][key],tol)
    if systematics is not None:
        for model in ('warm_corona','broad_fe'):
            for record in systematics[model]['summaries']:
                name = record['source']
                if name == 'NGC 2992' and name not in rows:
                    continue  # Separate excluded-source diagnostic.
                b = record['baseline_locked']
                for key, sample_key in [('kTe','kTe_keV'),('tau','tau_T'),('y','y_slab'),('stat','chi2'),('dof','dof')]:
                    _check(model, name, key, b[key], rows[name][sample_key], 1e-9)
    return grid


def load_broadband(data):
    """Reject partial, stale, or cross-matched broadband and pair-cooling products."""
    data = Path(data)
    grid = check_fits(data)
    refs = _index(_csv(data/'broadband_inputs.csv'), 'reference', grid)
    pair = _index(_csv(data/'pair_cooling_ratios.csv'), 'pair cooling', grid)
    sample = _index(_csv(data/'sample_classification_and_groups.csv'), 'sample', grid)
    for name, row in pair.items():
        for k in ('kTe_keV','tau_T','y_slab'):
            _check('pair cooling',name,k,row[k],sample[name][k])
    bb = json.loads((data/'sources_broadband_ratios.json').read_text())
    for seed in ('fixed_5eV','ssd_kTbb'):
        for name, r in _index(bb[seed], seed, grid).items():
            ref = refs[name]
            for key in ('kTe','tau','y_slab'):
                _check('reference',name,key,ref[key],grid[name]['best_'+key])
                _check(seed,name,key,r[key],ref[key])
            _check(seed,name,'R_refl',r['R_refl'],ref['R_refl'])
            _check(seed,name,'kT_bb_eV',r['kT_bb_eV'],5 if seed=='fixed_5eV' else ref['kT_ssd_eV'])
            for k in ('logEdd','logMBH'):
                _check(seed,name,k,r[k],sample[name][k])
            _check(seed,name,'lambda_Edd',r['lambda_Edd'],10**float(sample[name]['logEdd']),1e-12)
            for k in ('gamma_2_10','ratio_Lcomp_over_L210_mu05_comp_refl','A','eta','p_sc'):
                if not math.isfinite(r[k]) or r[k] <= 0:
                    raise ValueError(f'{seed}: invalid {k} for {name}')
    return bb


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'data'
    with gzip.open(path/'unfolded39_plotdata.json.gz','rt') as u, gzip.open(path/'systematics_warm_corona_and_broad_fe.json.gz','rt') as s:
        check_fits(path,unfolded=json.load(u),systematics=json.load(s))
    print(f"Validated {len(load_broadband(path)['fixed_5eV'])} locked sources and both seed prescriptions.")
