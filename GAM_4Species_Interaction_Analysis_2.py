#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GAM 4-Species — TENSOR-PRODUCT INTERACTION ANALYSIS (supplementary to v6)
==========================================================================
VERSION v1.2 (2026-12-05)

v1.3 (2026-12-06): named-lake robustness subset for Perch removed —
  the pipeline treats every record homogeneously (no named-lake subsets
  or printouts).

Purpose: test predictor complementarity / emergent interactions.
For each species x response (k, LS) x predictor pair (logArea×AvgDepth,
GDD×AvgDepth) fit an additive model Y ~ s1(X1) + s2(X2) and a bivariate
tensor model Y ~ s1(X1) + s2(X2) + f(X1,X2); the increment dR2 of the
tensor model over the additive model is the interaction component beyond
both main effects (nested-model comparison, Freedman-Lane permutation test,
B = 500, seed = 42).

Blocks:
  1. Interaction_tests — main block, 16 tests, BH within species.
  2. Robustness — influential-lake checks (Bream w/o two deepest lakes).
  3. Robustness_latitude — same 16 tests with latitude as an extra
     additive covariate (geographic-confounding check; second analytical
     family, BH within species).
  4. Exploratory — Pike depth×latitude / GDD×latitude (margin-buffer
     hypothesis); OUTSIDE both families — no BH.
  5. Robustness_dropone_pike — leave-one-out for the two Pike
     interactions from block 3 (both must stay significant).

Status: EXPLORATORY supplementary analysis.
Output: GAM_4Species_Interactions_Results_v1.3.xlsx
  Sheets: Interaction_tests | Robustness | Robustness_latitude |
          Exploratory | Robustness_dropone_pike | Gradient_slopes | Settings

Data: Cleaned_4species_Raw.xlsx (same source as v6; averaging rule identical:
numeric means over Species+Lake, deg flag by OR).
Requirements: numpy, pandas, scipy, statsmodels (all present in Colab).
"""

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.linalg import cho_factor, cho_solve
from statsmodels.gam.api import BSplines

# ---------------------------------------------------------------- config ---
SEED        = 42
N_PERM      = 500
N_BOOT      = 300
DF_SP       = 5
DEGREE      = 3
LAM_GRID    = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
SPECIES     = ['Pike', 'Perch', 'Roach', 'Bream']
RESPONSES   = ['k', 'LS']
PAIRS       = [('logArea', 'AvgDepth'), ('GDD', 'AvgDepth')]
DATA_FILE   = 'Cleaned_4species_Raw.xlsx'
OUT_FILE    = 'GAM_4Species_Interactions_Results_v1.3.xlsx'

# ---------------------------------------------------------------- data -----
raw = pd.read_excel(DATA_FILE)
raw = raw[raw['Species'].astype(str).str.strip() != 'Species'].copy()
raw['Species'] = raw['Species'].astype(str).str.strip()
NUM = ['n_records','lat','Temp','GDD','Area','logArea','AvgDepth',
       'k','L_inf','L_max','Ai','LS']
agg = {c: 'mean' for c in NUM if c in raw.columns}
agg['deg'] = 'max'
df = raw.groupby(['Species', 'Lake'], as_index=False).agg(agg)

# ---------------------------------------------------------------- tools ----
def D2_pen(m):
    D = sparse.diags([np.ones(m-2), -2*np.ones(m-1), np.ones(m)],
                     [0, 1, 2], shape=(m-2, m)).toarray()
    return D.T @ D

def build(d, pair, extra=None):
    cols = list(pair) + ([extra] if extra else [])
    mats, Ps = [], []
    for col in cols:
        b = BSplines(d[col].values, df=DF_SP, degree=DEGREE)
        B = b.transform(d[col].values)
        mats.append(B); Ps.append(D2_pen(B.shape[1]))
    Xa = np.column_stack([np.ones(len(d))] + mats)
    B1, B2 = mats[0], mats[1]
    Bi = np.einsum('ij,ik->ijk', B1, B2).reshape(len(d), -1)
    Xf = np.column_stack([Xa, Bi])
    Pint = np.kron(D2_pen(B1.shape[1]), np.eye(B2.shape[1])) + \
           np.kron(np.eye(B1.shape[1]), D2_pen(B2.shape[1]))
    Pa = sparse.block_diag([np.zeros((1, 1))] +
                           [sparse.csr_matrix(p) for p in Ps]).toarray()
    Pf = sparse.block_diag([np.zeros((1, 1))] +
                           [sparse.csr_matrix(p) for p in Ps] +
                           [sparse.csr_matrix(Pint)]).toarray()
    return Xa, Pa, Xf, Pf

def _chol(X, P, lam):
    A = X.T @ X + lam * P
    A = 0.5 * (A + A.T) + 1e-10 * np.eye(A.shape[0])
    return cho_factor(A)

def fit_pls(X, P, lam, Y):
    cf = _chol(X, P, lam)
    B = cho_solve(cf, X.T @ Y)
    H = X @ B
    rss = ((Y - H) ** 2).sum(axis=0)
    tss = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - rss / np.maximum(tss, 1e-12), H

def gcv_pick(X, P, y):
    n = len(y); best = None
    for lam in LAM_GRID:
        cf = _chol(X, P, lam)
        C = cho_solve(cf, X.T @ y[:, None])
        rss = ((y - (X @ C)[:, 0]) ** 2).sum()
        trH = np.trace(cho_solve(cf, X.T @ X))
        gcv = n * rss / max(n - trH, 1) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, lam)
    return best[1]

def bh(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p); m = len(p)
    q = np.minimum.accumulate((p[order] * m / (np.arange(m) + 1))[::-1])[::-1]
    out = np.empty(m); out[order] = np.clip(q, 0, 1)
    return out

def interaction_test(d, resp, pair, extra=None, n_perm=N_PERM, seed=SEED):
    Xa, Pa, Xf, Pf = build(d, pair, extra=extra)
    y = d[resp].values.astype(float)
    lam_a, lam_f = gcv_pick(Xa, Pa, y), gcv_pick(Xf, Pf, y)
    Y = y[:, None]
    r2a, Ha = fit_pls(Xa, Pa, lam_a, Y)
    r2f, _  = fit_pls(Xf, Pf, lam_f, Y)
    d_obs = float(r2f[0] - r2a[0])
    resid = y - Ha[:, 0]
    rng = np.random.default_rng(seed)
    perm = np.argsort(rng.random((len(y), n_perm)), axis=0)
    Ystar = Ha + resid[perm]
    ra, _ = fit_pls(Xa, Pa, lam_a, Ystar)
    rf, _ = fit_pls(Xf, Pf, lam_f, Ystar)
    p = (1 + np.sum((rf - ra) >= d_obs)) / (n_perm + 1)
    return d_obs, float(p), float(r2a[0]), float(r2f[0])

def fit_full(d, resp, pair):
    Xa, Pa, Xf, Pf = build(d, pair)
    y = d[resp].values.astype(float)
    lam = gcv_pick(Xf, Pf, y)
    cf = _chol(Xf, Pf, lam)
    return Xf, Pf, lam, cho_solve(cf, Xf.T @ y), y

def slopes(d, Xf, C, split_var, grad_var):
    med = d[split_var].median()
    pred = Xf @ C
    out = {}
    for lab, m in [('lo', (d[split_var] <= med).values),
                   ('hi', (d[split_var] > med).values)]:
        out[lab] = stats.linregress(d.loc[m, grad_var].values, pred[m]).slope
    return out, med

def boot_slope_diff(d, resp, pair, split_var, grad_var):
    Xf, Pf, lam, C, y = fit_full(d, resp, pair)
    s0, med = slopes(d, Xf, C, split_var, grad_var)
    d_obs = s0['hi'] - s0['lo']
    resid = y - Xf @ C
    rng = np.random.default_rng(SEED)
    diffs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        yb = Xf @ C + resid[rng.integers(0, len(y), len(y))]
        Cb = cho_solve(_chol(Xf, Pf, lam), Xf.T @ yb)
        sb, _ = slopes(d, Xf, Cb, split_var, grad_var)
        diffs[b] = sb['hi'] - sb['lo']
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return d_obs, lo, hi, s0['lo'], s0['hi'], med

def drop_one(sp, resp, pair, extra='lat'):
    """Leave-one-out: refit both models without each lake (seeded per drop)."""
    d = df[df.Species == sp].reset_index(drop=True)
    rows = []
    for i in range(len(d)):
        ds = d.drop(index=i)
        delta, p, r2a, r2f = interaction_test(ds, resp, pair, extra=extra,
                                            seed=SEED + i)
        rows.append({'dropped_lake': d.loc[i, 'Lake'], 'n': len(ds),
                       'delta_R2': delta, 'p_perm': p})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- main -----
print("=== Tensor-product interaction analysis | v1.3 (2026-12-06) ===")

# 1) main block: 16 tests
rows = []
for sp in SPECIES:
    d = df[df.Species == sp]
    for resp in RESPONSES:
        for pair in PAIRS:
            delta, p, r2a, r2f = interaction_test(d, resp, pair)
            rows.append({'Species': sp, 'Response': resp,
                         'Predictor_1': pair[0], 'Predictor_2': pair[1],
                         'n': len(d), 'R2_additive': r2a, 'R2_tensor': r2f,
                         'delta_R2_interaction': delta, 'p_perm': p})
res = pd.DataFrame(rows)
res['p_BH'] = np.nan
for sp, idx in res.groupby('Species').groups.items():
    res.loc[idx, 'p_BH'] = bh(res.loc[idx, 'p_perm'].values)
res['significant_BH_0.05'] = (res['p_BH'] < 0.05)
print(res.round(4).to_string(index=False))

# 2) robustness: influential lakes
rob = []
dP = df[df.Species == 'Perch']
delta, p, r2a, r2f = interaction_test(dP, 'LS', ('GDD', 'AvgDepth'))
rob.append({'Species': 'Perch', 'Response': 'LS', 'Pair': 'GDD×AvgDepth',
            'subset': 'full', 'n': len(dP), 'delta_R2': delta,
            'R2_additive': r2a, 'R2_tensor': r2f, 'p_perm': p})
dB = df[df.Species == 'Bream']
deep2 = dB.nlargest(2, 'AvgDepth')['Lake'].tolist()
for subset, dsub in [('full', dB), ('no_two_deepest', dB[~dB.Lake.isin(deep2)])]:
    delta, p, r2a, r2f = interaction_test(dsub, 'LS', ('logArea', 'AvgDepth'))
    rob.append({'Species': 'Bream', 'Response': 'LS', 'Pair': 'logArea×AvgDepth',
                'subset': subset, 'n': len(dsub), 'delta_R2': delta,
                'R2_additive': r2a, 'R2_tensor': r2f, 'p_perm': p})
rob = pd.DataFrame(rob)
print("\nRobustness (influential lakes):")
print(rob.round(4).to_string(index=False))

# 3) robustness: latitude covariate (second analytical family)
rows_lat = []
for sp in SPECIES:
    d = df[df.Species == sp]
    for resp in RESPONSES:
        for pair in PAIRS:
            delta, p, r2a, r2f = interaction_test(d, resp, pair, extra='lat')
            rows_lat.append({'Species': sp, 'Response': resp,
                             'Predictor_1': pair[0], 'Predictor_2': pair[1],
                             'latitude_covariate': 'yes',
                             'n': len(d), 'R2_additive': r2a, 'R2_tensor': r2f,
                             'delta_R2_interaction': delta, 'p_perm': p})
res_lat = pd.DataFrame(rows_lat)
res_lat['p_BH'] = np.nan
for sp, idx in res_lat.groupby('Species').groups.items():
    res_lat.loc[idx, 'p_BH'] = bh(res_lat.loc[idx, 'p_perm'].values)
res_lat['significant_BH_0.05'] = (res_lat['p_BH'] < 0.05)
print("\nRobustness_latitude (second family; BH within species):")
print(res_lat.round(4).to_string(index=False))

# 4) exploratory: Pike x latitude (NO BH — outside both families)
expl = []
dPk = df[df.Species == 'Pike']
for resp in ['LS', 'k']:
    delta, p, r2a, r2f = interaction_test(dPk, resp, ('AvgDepth', 'lat'))
    expl.append({'Species': 'Pike', 'Response': resp, 'Predictor_1': 'AvgDepth',
                 'Predictor_2': 'lat', 'n': len(dPk), 'R2_additive': r2a,
                 'R2_tensor': r2f, 'delta_R2_interaction': delta, 'p_perm': p,
                 'note': 'margin-buffer hypothesis; exploratory, no BH'})
delta, p, r2a, r2f = interaction_test(dPk, 'LS', ('GDD', 'lat'))
expl.append({'Species': 'Pike', 'Response': 'LS', 'Predictor_1': 'GDD',
             'Predictor_2': 'lat', 'n': len(dPk), 'R2_additive': r2a,
             'R2_tensor': r2f, 'delta_R2_interaction': delta, 'p_perm': p,
             'note': 'margin-buffer hypothesis; exploratory, no BH'})
expl = pd.DataFrame(expl)
print("\nExploratory (Pike × latitude):")
print(expl.round(4).to_string(index=False))

# 5) drop-one for the two Pike interactions from block 3
print("\nDrop-one (Pike, latitude-controlled interactions) — running 104 fits...")
dro = []
for resp, pair in [('k', ('logArea', 'AvgDepth')), ('LS', ('GDD', 'AvgDepth'))]:
    r = drop_one('Pike', resp, pair, extra='lat')
    r.insert(0, 'Response', resp)
    r.insert(1, 'Pair', f'{pair[0]}×{pair[1]}')
    dro.append(r)
    n_sig = (r['p_perm'] < 0.05).sum()
    print(f"  Pike {resp} {pair[0]}×{pair[1]}: significant in "
          f"{n_sig}/{len(r)} drops; dR2 min {r['delta_R2'].min():.3f}, "
          f"median {r['delta_R2'].median():.3f}")
dro = pd.concat(dro, ignore_index=True)

# 6) gradient geometry + bootstrap CI
gr = []
for sp, resp, pair, sv, gv, unit in [
        ('Perch', 'LS', ('GDD', 'AvgDepth'), 'AvgDepth', 'GDD', 'yr per 1000 GDD'),
        ('Bream', 'LS', ('logArea', 'AvgDepth'), 'logArea', 'AvgDepth', 'yr per m')]:
    d = df[df.Species == sp]
    d_obs, lo, hi, slo, shi, med = boot_slope_diff(d, resp, pair, sv, gv)
    gr.append({'Species': sp, 'Response': resp, 'Pair': f'{pair[0]}×{pair[1]}',
               'split_var': sv, 'median_split': med,
               'slope_lo_group': slo, 'slope_hi_group': shi,
               'diff_hi_minus_lo': d_obs, 'CI95_lo': lo, 'CI95_hi': hi, 'unit': unit})
gr = pd.DataFrame(gr)
print("\nGradient geometry (fitted-surface slopes; diff = hi_group - lo_group):")
print(gr.round(4).to_string(index=False))

settings = pd.DataFrame({
    'parameter': ['script_version', 'date', 'seed', 'n_perm', 'n_boot',
                  'spline_df_per_axis', 'spline_degree', 'lambda_grid',
                  'data_file', 'analytical_records',
                  'family_1', 'family_2', 'family_exploratory'],
    'value': ['v1.3', '2026-12-06', SEED, N_PERM, N_BOOT, DF_SP, DEGREE,
              str(LAM_GRID), DATA_FILE, len(df),
              'Main block: 16 tests, BH within species',
              'Robustness_latitude: same 16 + lat covariate, BH within species '
              '(second family, additional check not independent confirmation)',
              'Exploratory (Pike×latitude): NO BH; drop-one for Pike '
              'latitude-controlled interactions included']})

with pd.ExcelWriter(OUT_FILE) as w:
    res.to_excel(w, sheet_name='Interaction_tests', index=False)
    rob.to_excel(w, sheet_name='Robustness', index=False)
    res_lat.to_excel(w, sheet_name='Robustness_latitude', index=False)
    expl.to_excel(w, sheet_name='Exploratory', index=False)
    dro.to_excel(w, sheet_name='Robustness_dropone_pike', index=False)
    gr.to_excel(w, sheet_name='Gradient_slopes', index=False)
    settings.to_excel(w, sheet_name='Settings', index=False)

print(f"\nDONE. Saved: {OUT_FILE}")