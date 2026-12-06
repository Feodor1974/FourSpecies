#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GAM Synthesis — Unified Analysis of Four Freshwater Fish Species
=================================================================
VERSION v6 (2026-11-27) — built on v5-CORRECTED (2026-11-23).

v6.1 (2026-12-06): lake-specific sensitivity diagnostics removed; every record
  is treated homogeneously (no named-lake subsets, printouts, or exported
  spotlight rows).

v5 corrections (unchanged):
  * BH-FDR applied within each Species x Task block.
  * Multivariate smoothing: full Cartesian GCV grid (p<=3), converged
    multi-start coordinate search (p>3).
  * Freedman-Lane incremental tests use delta_R2 = R2_full - R2_reduced
    for observed statistic AND every permutation (incl. fallback).
  * All bootstrap draws use the seeded generator.
  * ln(k) ~ ln(GDD) reported as descriptive scaling only.
  * Data-quality diagnostics + Perch joint-k sensitivity.

v6 additions (marked '# >>> v6'):
  * Data file list includes Cleaned_4species_Raw.xlsx.
  * New sheet Spearman_rho  : rho for LS~GDD and k~LS per species.
  * New sheet Tertiles      : mean + SD + n per GDD/logArea/AvgDepth tertile
                              for every species x driver x response.
  * New sheet Perch_joint_dropone : Task5-style drop-one deltas of the joint
                              Perch k model (full data).
  * Fallback paths are recorded in table Fallback_log (not only console).
  * SECOND OUTPUT: GAM_4Species_Synthesis_MASTER_v3.xlsx — assembled master:
      Main_results -> Dispersion_bins_main -> Dispersion_sens_main ->
      PD_headline -> Robustness (all summaries behind a 'Table' column) ->
      Significant_BH -> Significant_BH_noDeg1 -> diagnostics.

Run in Colab:
    !pip install pygam
    # upload Cleaned_4species_Raw.xlsx (or Cleaned_4species_FINAL*.xlsx), run.
"""

import glob
import time
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import block_diag, issparse
from itertools import permutations, product

warnings.filterwarnings('ignore')

from pygam import LinearGAM, s

# =============================================================================
# 0. CONFIGURATION
# =============================================================================
SEED        = 42
N_PERM      = 500
N_BOOT      = 1000
N_BOOT_R2   = 2000    # [P2]/[P3] bootstrap replicates
N_BOOT_PAIR = 1000    # [P2] pairwise coupling bootstrap
LAM_GRID_1D = np.logspace(-3, 6, 13)   # univariate observed-fit GCV
LAM_GRID_MD = np.logspace(-3, 6, 7)    # multivariate observed-fit GCV
FULL_GCV_MAX_DIM = 3                   # exact Cartesian grid for p <= 3
MAX_COORD_PASSES = 8                   # converged multi-start search for p > 3
GCV_TOL = 1e-9
rng = np.random.default_rng(SEED)

SPECIES_ORDER = ['Pike', 'Perch', 'Roach', 'Bream']

GUILD_INFO = {
    'Pike' : {'Guild':'Piscivore',   'Mode':'Ambush',  'Size':'Large', 'Trophic':'Top predator'},
    'Perch': {'Guild':'Piscivore',   'Mode':'Pursuit', 'Size':'Small','Trophic':'Pursuit predator'},
    'Bream': {'Guild':'Benthivore',  'Mode':'Benthic', 'Size':'Large', 'Trophic':'Benthivore'},
    'Roach': {'Guild':'Generalist',  'Mode':'General', 'Size':'Small','Trophic':'Omnivore'},
}

DRIVERS     = ['GDD', 'logArea', 'AvgDepth']
RESPONSES   = ['k', 'Ai', 'L_inf', 'L_max', 'LS']

KEY_MODELS = [
    ('Pike',  'LS', ['GDD']),
    ('Pike',  'LS', ['logArea']),
    ('Pike',  'LS', DRIVERS),
    ('Perch', 'LS', ['GDD']),
    ('Perch', 'LS', ['logArea']),
    ('Perch', 'LS', DRIVERS),
    ('Perch', 'k',  ['AvgDepth']),
    ('Perch', 'k',  DRIVERS),
    ('Bream', 'LS', ['GDD']),
    ('Bream', 'LS', ['AvgDepth']),
    ('Bream', 'LS', DRIVERS),
    ('Roach', 'k',  DRIVERS),
    ('Roach', 'LS', ['GDD']),
]

# >>> v6: fallback events are recorded here and exported to Fallback_log
FALLBACK_LOG = []


# =============================================================================
# 1. LOAD & PREPARE DATA
# =============================================================================
SCRIPT_VERSION = 'v6.1-homogeneous (2026-12-06)'
print(f"=== GAM 4-Species Synthesis | {SCRIPT_VERSION} ===", flush=True)

candidates = ['Cleaned_4species_Raw.xlsx',                       # >>> v6
              'Cleaned_4species_FINAL.(2).xlsx',
              'Cleaned_4species_FINAL.(1).xlsx',
              'Cleaned_4species_FINAL..xlsx',
              'Cleaned_4species_FINAL.xlsx'] \
             + sorted(glob.glob('*4species*.xlsx'))
FILE_PATH = next((c for c in candidates if not c.startswith('~$') and glob.glob(c)), None)
if FILE_PATH is None:
    raise FileNotFoundError(
        'Data file not found. Files in the working directory:\n'
        + '\n'.join(sorted(glob.glob('*.xlsx'))) )
print(f"Data file found: {FILE_PATH}", flush=True)

xl = pd.ExcelFile(FILE_PATH)
print(f"Sheets in workbook: {xl.sheet_names}", flush=True)
if 'Averaged_for_GAM_371' in xl.sheet_names:
    SHEET = 'Averaged_for_GAM_371'
else:
    SHEET = xl.sheet_names[0]
    print(f"NOTE: sheet 'Averaged_for_GAM_371' not found; using '{SHEET}'. "
          f"The analytical dataset (n=371) will be built in-code by averaging "
          f"duplicates over Species+Lake.", flush=True)
df_raw = pd.read_excel(FILE_PATH, sheet_name=SHEET)
df_raw.columns = df_raw.columns.str.strip()
df_raw = df_raw[df_raw['Species'].astype(str).str.strip() != 'Species'].reset_index(drop=True)

for c in ['Species', 'Lake', 'Country']:
    if c in df_raw.columns:
        df_raw[c] = df_raw[c].astype(str).str.strip()

required = ['Species', 'Lake'] + DRIVERS + RESPONSES
missing = [c for c in required if c not in df_raw.columns]
assert not missing, f"Missing columns: {missing}"

if SHEET == 'Averaged_for_GAM_371':
    df_gam = df_raw.copy()
else:
    NUM = ['n_records', 'lat', 'Temp', 'GDD', 'Area', 'logArea', 'AvgDepth',
           'k', 'L_inf', 'L_max', 'Ai', 'LS']
    CAT = ['Original name', 'Country', 'Guild', 'Mode', 'Size', 'Trophic']
    agg = {c: 'mean' for c in NUM if c in df_raw.columns}
    for c in CAT:
        if c in df_raw.columns:
            agg[c] = 'first'
    if 'deg' in df_raw.columns:
        agg['deg'] = 'max'     # boundary-fit flag: OR across the group
    df_gam = df_raw.groupby(['Species', 'Lake'], as_index=False).agg(agg)

for c in df_gam.columns:
    if c not in ('Species', 'Lake', 'Original name', 'Country', 'Guild',
                 'Mode', 'Size', 'Trophic'):
        df_gam[c] = pd.to_numeric(df_gam[c], errors='coerce')

print(f"Data file: {FILE_PATH}  (sheet: {SHEET})", flush=True)
print(f"Raw rows: {len(df_raw)} | Analytical (averaged) rows: {len(df_gam)}", flush=True)
for sp in SPECIES_ORDER:
    sub = df_gam[df_gam['Species'] == sp]
    print(f"  {sp:6s}: n = {len(sub)}  (boundary fits deg=1: {int(sub['deg'].sum()) if 'deg' in sub else 'NA'})",
          flush=True)

# Data-quality diagnostics only: no country labels or suspected lake aliases
# are silently repaired. `deg` is the supplied boundary/degenerate-fit flag;
# it is NOT assumed to mean that every flagged value of k equals 0.001.
quality_rows = []
for sp in ['ALL'] + SPECIES_ORDER:
    sub = df_gam if sp == 'ALL' else df_gam[df_gam['Species'] == sp]
    flagged = sub[sub.get('deg', 0) == 1]
    quality_rows.append({
        'Species': sp,
        'n_analytical': len(sub),
        'n_deg1': len(flagged),
        'n_deg1_k_at_0.001': int(np.isclose(flagged['k'], 0.001, atol=1e-12).sum()),
        'deg1_k_min': flagged['k'].min() if len(flagged) else np.nan,
        'deg1_k_median': flagged['k'].median() if len(flagged) else np.nan,
        'deg1_k_max': flagged['k'].max() if len(flagged) else np.nan,
        'deg1_Linf_median_cm': flagged['L_inf'].median() if len(flagged) else np.nan,
        'n_Ai_above_1': int((sub['Ai'] > 1).sum()),
        'max_Ai': sub['Ai'].max(),
        'note': 'deg is a supplied flag, not proof that k == 0.001',
    })
df_data_quality = pd.DataFrame(quality_rows)

deg_detail = df_gam[df_gam.get('deg', 0) == 1].copy()
if not deg_detail.empty:
    deg_detail['k_at_0.001'] = np.isclose(deg_detail['k'], 0.001, atol=1e-12)
    keep = ['Species', 'Lake', 'k', 'L_inf', 'L_max', 'Ai', 'LS', 'deg', 'k_at_0.001']
    df_deg_detail = deg_detail[[c for c in keep if c in deg_detail.columns]]
else:
    df_deg_detail = pd.DataFrame()

country_conflicts = (df_raw.groupby(['Species', 'Lake'])['Country']
                     .agg(lambda z: sorted(set(z.dropna().astype(str))))
                     .reset_index())
country_conflicts['n_country_labels'] = country_conflicts['Country'].map(len)
df_country_conflicts = country_conflicts[country_conflicts['n_country_labels'] > 1].copy()
df_country_conflicts['Country_labels'] = df_country_conflicts['Country'].map(' | '.join)
df_country_conflicts = df_country_conflicts.drop(columns='Country')

# Candidate aliases share species and environmental descriptors, have similar
# latitude (0.1-degree bin), but different supplied lake names. Every candidate
# requires source-level review; proximity alone never triggers a merge.
alias_base = df_gam.dropna(subset=['lat', 'GDD', 'Area', 'AvgDepth']).copy()
alias_base['lat_rounded'] = alias_base['lat'].round(1)
for c in ['GDD', 'Area', 'AvgDepth']:
    alias_base[c + '_rounded'] = alias_base[c].round(4)
alias_keys = ['Species', 'lat_rounded', 'GDD_rounded', 'Area_rounded', 'AvgDepth_rounded']
alias_groups = alias_base.groupby(alias_keys, dropna=False)
alias_frames = []
for key, sub in alias_groups:
    if sub['Lake'].nunique() > 1:
        alias_frames.append(sub)
df_alias_candidates = (pd.concat(alias_frames, ignore_index=True)
                       if alias_frames else pd.DataFrame())
if not df_alias_candidates.empty:
    alias_cols = ['Species', 'Lake', 'Original name', 'Country', 'lat', 'GDD',
                  'Area', 'AvgDepth', 'k', 'L_inf', 'L_max', 'LS', 'n_records']
    df_alias_candidates = df_alias_candidates[[c for c in alias_cols if c in df_alias_candidates.columns]]
    df_alias_candidates['review_required'] = 'Possible duplicate/alias; do not merge automatically'

# =============================================================================
# 2. HELPER FUNCTIONS
# =============================================================================

def get_scalar(x):
    if isinstance(x, dict):
        return list(x.values())[0] if x else np.nan
    elif isinstance(x, (list, tuple)):
        return x[0]
    return x


def r2_of(gam):
    r2 = gam.statistics_['pseudo_r2']
    return float(list(r2.values())[0] if isinstance(r2, dict) else r2)


def adj_r2(r2, n, edof):
    return 1 - (1 - r2) * (n - 1) / max(n - edof, 1)


def build_terms(lam_vec):
    terms = None
    for j, lv in enumerate(lam_vec):
        t = s(j, lam=lv)
        terms = t if terms is None else terms + t
    return terms


def _with_gcv_metadata(gam, lam_vec, search):
    """Attach reproducible smoothing-search diagnostics to a fitted GAM."""
    gam.gcv_lambda_ = np.asarray(lam_vec, dtype=float)
    gam.gcv_value_ = float(gam.statistics_['GCV'])
    gam.gcv_search_ = search
    return gam


def fit_gam(X, y, weights=None):
    """
    Fit a Gaussian GAM with genuine multivariate GCV selection.

    For one predictor, use pygam's one-dimensional grid. For two or three
    predictors, evaluate the FULL Cartesian lambda grid. For four or more,
    use multi-start coordinate descent repeated until convergence; this fixes
    v4's single-pass search, which depended on predictor order and could stop
    far from the minimum. The selected lambda vector and search method are
    stored on the returned object for reporting.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    p = X.shape[1]
    if p == 1:
        gam = LinearGAM(s(0)).gridsearch(
            X, y, lam=LAM_GRID_1D, weights=weights, progress=False)
        lam = [t.lam for t in gam.terms if not t.isintercept]
        return _with_gcv_metadata(gam, lam, '1D_grid')

    def evaluate(lam_vec):
        g = LinearGAM(build_terms(lam_vec)).fit(X, y, weights=weights)
        return g, float(g.statistics_['GCV'])

    if p <= FULL_GCV_MAX_DIM:
        best_gam, best_gcv, best_lam = None, np.inf, None
        for lam_tuple in product(LAM_GRID_MD, repeat=p):
            g, gcv = evaluate(lam_tuple)
            if np.isfinite(gcv) and gcv < best_gcv - GCV_TOL:
                best_gam, best_gcv, best_lam = g, gcv, np.asarray(lam_tuple, float)
        if best_gam is None:
            raise RuntimeError('No finite GCV solution in Cartesian search')
        return _with_gcv_metadata(best_gam, best_lam, f'Cartesian_{len(LAM_GRID_MD)}^{p}')

    # Four or five predictors: several deterministic starts reduce dependence
    # on a single coordinate path while keeping the run computationally viable.
    starts = [np.full(p, lv, dtype=float) for lv in (0.001, 1.0, 1000.0, 1e6)]
    global_gam, global_gcv, global_lam = None, np.inf, None
    for start in starts:
        lam_cur = start.copy()
        local_gam, local_gcv = None, np.inf
        for _ in range(MAX_COORD_PASSES):
            pass_start = local_gcv
            for i in range(p):
                for lv in LAM_GRID_MD:
                    trial = lam_cur.copy()
                    trial[i] = lv
                    g, gcv = evaluate(trial)
                    if np.isfinite(gcv) and gcv < local_gcv - GCV_TOL:
                        local_gam, local_gcv, lam_cur = g, gcv, trial
            if local_gcv >= pass_start - GCV_TOL:
                break
        if local_gam is not None and local_gcv < global_gcv - GCV_TOL:
            global_gam, global_gcv, global_lam = local_gam, local_gcv, lam_cur.copy()
    if global_gam is None:
        raise RuntimeError('No finite GCV solution in multi-start coordinate search')
    return _with_gcv_metadata(global_gam, global_lam, 'multi_start_coordinate')


# ---------------------------------------------------------------------------
# FAST PERMUTATION CORE (closed-form null, ~1000x faster than refitting)
# ---------------------------------------------------------------------------

class FastGAMNull:
    """
    Precomputes basis B (and weights W) plus the Cholesky factor of
    (B'WB + P) from a fitted pygam model, then evaluates R2 for ANY number
    of response vectors at once. W = I unless weights are given ([P7]).

        coef   = (B'WB + P)^-1 B'W Y      (one Cholesky solve, k columns)
        R2_j   = 1 - RSS_j / TSS_j        (weighted if W is given)

    For a Gaussian identity-link GAM this is exactly what converged PIRLS
    computes, so the null distribution equals the refitting-based one.
    """

    def __init__(self, gam, X, weights=None):
        X = np.asarray(X, dtype=float)
        B = gam._modelmat(X)
        if issparse(B):
            B = B.tocsr()
        # --- penalty matrix ---
        P = None
        try:
            if hasattr(gam, '_P') and callable(getattr(gam, '_P')):
                cand = gam._P()
                if cand is not None and cand.shape[0] == B.shape[1]:
                    P = cand.todense() if issparse(cand) else np.asarray(cand, float)
        except Exception:
            P = None
        if P is None:
            blocks = []
            for t in gam.terms:
                if getattr(t, 'isintercept', False):
                    continue
                D = None
                pens = getattr(t, 'penalties', None)
                if pens:
                    D = pens[0]
                    if issparse(D):
                        D = D.todense()
                    D = np.asarray(D, float)
                if D is None:
                    raise RuntimeError('no penalty on term')
                blocks.append(float(getattr(t, 'lam', 1.0)) * D)
            P = np.asarray(block_diag(blocks).todense(), float)

        if P.shape[0] != B.shape[1]:
            raise RuntimeError(f'penalty/basis dim mismatch: {P.shape} vs B {B.shape}')

        Bd = B.toarray() if issparse(B) else np.asarray(B, float)
        self.B = Bd
        self.w = None
        if weights is not None:
            w = np.asarray(weights, dtype=float).ravel()
            if len(w) != X.shape[0]:
                raise RuntimeError('weights length mismatch')
            self.w = w / w.mean()          # normalise for comparability
            Bd = self.w[:, None] * Bd
        A = Bd.T @ B + P
        A = 0.5 * (A + A.T)
        for jitter in (0.0, 1e-10, 1e-8):
            try:
                self.chol = cho_factor(A + jitter * np.eye(A.shape[0]), lower=False)
                break
            except Exception:
                continue
        else:
            raise RuntimeError('Cholesky failed')
        self.m = A.shape[0]
        # right-hand side operator: B'W
        self.BtW = (self.w[:, None] * self.B).T if self.w is not None else self.B.T

    def r2_many(self, Y):
        """R2 for each column of Y (n x k); weighted if weights were given."""
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        if Y.shape[0] != self.B.shape[0]:
            Y = Y.T
        C = cho_solve(self.chol, self.BtW @ Y)
        Yhat = self.B @ C
        E = Y - Yhat
        if self.w is not None:
            rss = (self.w[:, None] * E ** 2).sum(axis=0)
            ybar = (self.w @ Y) / self.w.sum()
            tss = (self.w[:, None] * (Y - ybar) ** 2).sum(axis=0)
        else:
            rss = (E ** 2).sum(axis=0)
            tss = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
        tss[tss <= 0] = np.nan
        return 1.0 - rss / tss

    def resid(self, y):
        """Residuals of y under the closed-form fit (used by Moran's I)."""
        y = np.asarray(y, dtype=float)
        C = cho_solve(self.chol, self.BtW @ y.reshape(-1, 1))
        return y - (self.B @ C).ravel()


def r2_closed_form(gam, X, y, weights=None):
    """Single-vector R2 via the closed form (matches converged PIRLS)."""
    eng = FastGAMNull(gam, X, weights=weights)
    return float(eng.r2_many(np.asarray(y, dtype=float).reshape(-1, 1))[0])


def _perm_indices(n, n_perm):
    """Each column is an independent random permutation of range(n)."""
    return np.argsort(rng.random((n, n_perm)), axis=0)


def _perm_indices_blocked(labels, n_perm):
    """
    Columns shuffle response indices ONLY within blocks given by `labels`
    (e.g. Country). This preserves each block's marginal response values but
    destroys the within-block X-y pairing; it does NOT preserve within-block
    spatial or X-y structure. Inference assumes exchangeability within the
    supplied labels and is only as reliable as their geographic consistency.
    """
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    out = np.empty((len(labels), n_perm), dtype=int)
    for j in range(n_perm):
        col = np.empty(len(labels), dtype=int)
        for lab in uniq:
            ii = np.where(labels == lab)[0]
            col[ii] = ii[rng.permutation(len(ii))]
        out[:, j] = col
    return out


def perm_p_value(r2_obs, null_r2):
    null_r2 = null_r2[~np.isnan(null_r2)]
    if len(null_r2) == 0:
        return np.nan, np.nan
    p = (1.0 + np.sum(null_r2 >= r2_obs)) / (len(null_r2) + 1.0)
    return float(p), float(np.percentile(null_r2, 95))


def _fitbased_null(X, y, lam_vec, n_perm, y_base=None, weights=None):
    """
    Fallback if closed-form machinery unavailable: refit GAM with FIXED
    lambda on permuted responses (still far cheaper than the pre-v3 code,
    because lambda is not re-gridsearched inside the null).
    """
    y = np.asarray(y, dtype=float)
    terms = build_terms(lam_vec) if X.shape[1] > 1 else s(0, lam=lam_vec[0])
    if y_base is None:
        Yp = y[_perm_indices(len(y), n_perm)]
    else:
        y_base = np.asarray(y_base, dtype=float)
        Yp = y_base[:, None] + (y - y_base)[_perm_indices(len(y), n_perm)]
    null = np.empty(n_perm)
    for b in range(n_perm):
        try:
            null[b] = r2_of(LinearGAM(terms).fit(X, Yp[:, b], weights=weights))
        except Exception:
            null[b] = np.nan
    return null


def _fitbased_delta_null(X_full, X_red, y, y_base, lam_full, lam_red, n_perm):
    """Fit-based fallback for the Freedman-Lane delta-R2 null."""
    y = np.asarray(y, dtype=float)
    y_base = np.asarray(y_base, dtype=float)
    terms_full = (build_terms(lam_full) if X_full.shape[1] > 1
                  else s(0, lam=lam_full[0]))
    terms_red = (build_terms(lam_red) if X_red.shape[1] > 1
                 else s(0, lam=lam_red[0]))
    Ystar = y_base[:, None] + (y - y_base)[_perm_indices(len(y), n_perm)]
    null = np.empty(n_perm)
    for b in range(n_perm):
        try:
            rf = r2_of(LinearGAM(terms_full).fit(X_full, Ystar[:, b]))
            rr = r2_of(LinearGAM(terms_red).fit(X_red, Ystar[:, b]))
            null[b] = rf - rr
        except Exception:
            null[b] = np.nan
    return null


def perm_test(X, y, n_perm=N_PERM, weights=None, blocked_labels=None):
    """
    Permutation test on pseudo-R2 with the observed model's lambda fixed
    (Freedman-Lane consistent). Closed-form null; fit-based fallback.
    blocked_labels [P6]: if given, permutations are restricted within blocks.
    Returns (gam_obs, p_perm, null_R2_p95).
    """
    y = np.asarray(y, dtype=float)
    gam_obs = fit_gam(X, y, weights=weights)
    r2_obs = r2_of(gam_obs)

    lam_obs = [t.lam for t in gam_obs.terms if not t.isintercept]
    try:
        engine = FastGAMNull(gam_obs, X, weights=weights)
        if blocked_labels is None:
            Yp = y[_perm_indices(len(y), n_perm)]
        else:
            Yp = y[_perm_indices_blocked(blocked_labels, n_perm)]
        null = engine.r2_many(Yp)
    except Exception as e:
        print(f"    [fallback to fit-based null: {type(e).__name__}]", flush=True)
        # >>> v6: record the fallback in the exportable log
        FALLBACK_LOG.append({
            'procedure': 'perm_test', 'n': len(y), 'p': X.shape[1],
            'detail': f'{type(e).__name__}; n_perm reduced to 200',
        })
        null = _fitbased_null(X, y, lam_obs, n_perm=200, y_base=None, weights=weights)

    p_perm, r2_p95 = perm_p_value(r2_obs, null)
    return gam_obs, p_perm, r2_p95


def perm_test_beyond(X_full, X_red, y, n_perm=N_PERM):
    """
    Freedman-Lane test of an additional model component.

    The statistic is delta_R2 = R2_full - R2_reduced. Reduced-model residuals
    are permuted and added to its fitted values. Crucially, BOTH full and
    reduced models are evaluated on every permuted response and the null is
    formed from their R2 difference. Lambdas remain fixed at observed-fit
    values within the null. Negative observed deltas are retained because
    separately tuned penalized GAMs do not form a strict variance partition.
    """
    X_full = np.asarray(X_full, dtype=float)
    X_red = np.asarray(X_red, dtype=float)
    y = np.asarray(y, dtype=float)
    gam_full = fit_gam(X_full, y)
    gam_red = fit_gam(X_red, y)
    r2_full = r2_of(gam_full)
    r2_red = r2_of(gam_red)
    delta_obs = r2_full - r2_red
    lam_full = [t.lam for t in gam_full.terms if not t.isintercept]
    lam_red = [t.lam for t in gam_red.terms if not t.isintercept]

    fitted_red = gam_red.predict(X_red)
    resid = y - fitted_red
    perm_idx = _perm_indices(len(y), n_perm)
    Ystar = fitted_red[:, None] + resid[perm_idx]
    try:
        engine_full = FastGAMNull(gam_full, X_full)
        engine_red = FastGAMNull(gam_red, X_red)
        null_delta = engine_full.r2_many(Ystar) - engine_red.r2_many(Ystar)
    except Exception as e:
        print(f"    [fallback to fit-based delta null: {type(e).__name__}]", flush=True)
        # >>> v6: record the fallback in the exportable log
        FALLBACK_LOG.append({
            'procedure': 'perm_test_beyond', 'n': len(y),
            'p_full': X_full.shape[1], 'p_red': X_red.shape[1],
            'detail': f'{type(e).__name__}; n_perm reduced to {min(200, n_perm)}',
        })
        null_delta = _fitbased_delta_null(
            X_full, X_red, y, fitted_red, lam_full, lam_red,
            n_perm=min(200, n_perm))

    p_perm, delta_p95 = perm_p_value(delta_obs, null_delta)
    return {
        'gam_full': gam_full,
        'gam_reduced': gam_red,
        'R2_full': r2_full,
        'R2_reduced': r2_red,
        'delta_R2': delta_obs,
        'p_perm': p_perm,
        'delta_R2_null_p95': delta_p95,
        'null_delta_R2': null_delta,
    }


def bh_adjust(pvals):
    """Benjamini-Hochberg adjustment with missing p-values preserved."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    if not finite.any():
        return out
    idx_finite = np.where(finite)[0]
    order = np.argsort(p[finite])
    ranked = p[finite][order]
    m = len(ranked)
    q = ranked * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    adjusted = np.clip(q, 0, 1)
    out[idx_finite[order]] = adjusted
    return out


def apply_bh(res_dict):
    """
    Apply BH-FDR within every Species x Task family (in place).

    v4 iterated over tasks at the top level although results were nested as
    results[species][task], so no per-species table was actually adjusted.
    A flat task dictionary remains supported for isolated tests.
    """
    task_keys = ['Task1', 'Task2', 'Task3', 'Task4', 'Task5', 'Task7']
    nested = bool(res_dict) and all(isinstance(v, dict) for v in res_dict.values())
    containers = res_dict.values() if nested else [res_dict]
    for container in containers:
        for task_key in task_keys:
            df_task = container.get(task_key, pd.DataFrame())
            if not df_task.empty and 'p_perm' in df_task.columns:
                df_task['p_BH'] = bh_adjust(df_task['p_perm'].values)
                df_task['significant_BH_0.05'] = (
                    df_task['p_BH'] < 0.05).map({True: 'TRUE', False: 'FALSE'})
    return res_dict


def aic_null(y):
    g0 = LinearGAM().fit(np.ones((len(y), 1)), np.asarray(y, dtype=float))
    return g0.statistics_['AIC']


def bootstrap_sd_ci(values, n_boot=N_BOOT):
    """Vectorized bootstrap 95% CI for the standard deviation."""
    values = np.asarray(values, dtype=float)
    m = len(values)
    if m < 3:
        return np.nan, np.nan
    idx = rng.integers(0, m, size=(n_boot, m))
    sds = values[idx].std(axis=1, ddof=1)
    return np.percentile(sds, [2.5, 97.5])


def bootstrap_r2_ci(gam, X, y, n_boot=N_BOOT_R2):
    """
    Conditional-on-knots bootstrap CI for R2 [P3]: rows (X_i, y_i) are
    resampled jointly; the basis is re-evaluated on the resampled X with
    the fitted knots and fixed lambda. Returns
    (r2_obs, lo90, hi90, lo95, hi95).
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n = len(y)
    r2_obs = r2_closed_form(gam, X, y)
    idx = rng.integers(0, n, size=(n_boot, n))
    r2s = np.empty(n_boot)
    for b in range(n_boot):
        ii = idx[b]
        try:
            r2s[b] = r2_closed_form(gam, X[ii], y[ii])
        except Exception:
            r2s[b] = np.nan
    lo90, hi90 = np.nanpercentile(r2s, [5, 95])
    lo95, hi95 = np.nanpercentile(r2s, [2.5, 97.5])
    return r2_obs, lo90, hi90, lo95, hi95


def spearman_perm_p(x, y):
    """Exact two-sided permutation p for Spearman (small m, 3-6 bins)."""
    xr = pd.Series(x).rank().values
    yr = np.array(pd.Series(y).rank().values)
    m = len(xr)
    center = m * (m**2 - 1) / 6.0
    d2_obs = np.sum((xr - yr) ** 2)
    cnt, tot = 0, 0
    for perm in permutations(yr):
        d2 = np.sum((xr - np.asarray(perm)) ** 2)
        cnt += abs(d2 - center) >= abs(d2_obs - center) - 1e-9
        tot += 1
    return cnt / tot


def moran_I_1d(resid, coord):
    """1D Moran's I with inverse-distance weights along a single coordinate
    (latitude — the only coordinate available in the dataset [P6])."""
    resid = np.asarray(resid, dtype=float)
    coord = np.asarray(coord, dtype=float)
    d = np.abs(coord[:, None] - coord[None, :])
    W = 1.0 / np.maximum(d, 1e-6)
    np.fill_diagonal(W, 0.0)
    z = resid - resid.mean()
    denom = z @ z
    if denom <= 0:
        return np.nan
    return float((len(z) / W.sum()) * (z @ W @ z) / denom)


def moran_perm_p(resid, coord, n_perm=N_PERM):
    """Permutation p for Moran's I (shuffles residuals across lakes)."""
    I_obs = moran_I_1d(resid, coord)
    idx = _perm_indices(len(resid), n_perm)
    R = np.asarray(resid, dtype=float)[idx]           # n x n_perm
    C = np.asarray(coord, dtype=float)
    d = np.abs(C[:, None] - C[None, :])
    W = 1.0 / np.maximum(d, 1e-6)
    np.fill_diagonal(W, 0.0)
    S0 = W.sum()
    Z = R - R.mean(axis=0)
    # sum_ij W_ij z_i z_j per column:
    I_perm = (len(C) / S0) * np.einsum('ij,ij->j', W @ Z, Z) / (Z * Z).sum(axis=0)
    p = (1.0 + np.sum(I_perm >= I_obs)) / (n_perm + 1.0)
    return I_obs, float(p)


# =============================================================================
# 3. ANALYSIS ENGINE — per species
# =============================================================================

def analyse_species(df_sp, species_name, verbose=True):
    """Run the full unified pipeline (Tasks 1-7, 6a, 6b) for one species."""
    n = len(df_sp)
    t_species = time.time()
    if verbose:
        print(f"\n{'='*70}", flush=True)
        print(f"SPECIES: {species_name}  (n = {n})", flush=True)
        print('='*70, flush=True)

    results = {
        'Task1': [], 'Task2': [], 'Task3': [],
        'Task4': [], 'Task5': [], 'Task7': [],
        'Task6a_trends': [], 'Task6a_bins': [], 'Task6a_sens': [],
        'Task6b': []
    }

    # ----------------------------------------------------------------- Task 1
    if verbose:
        print("--- Task 1: Single-driver GAMs ---", flush=True)
    for driver in DRIVERS:
        for response in RESPONSES:
            X = df_sp[[driver]].values
            y = df_sp[response].values
            gam, p_perm, r2_p95 = perm_test(X, y)
            r2 = r2_of(gam)
            edf = gam.statistics_['edof']
            d_aic = aic_null(y) - gam.statistics_['AIC']
            results['Task1'].append({
                'Species': species_name, 'Task': 'Task1_single_driver',
                'Response': response, 'Predictor': driver, 'n': n,
                'R2': r2, 'adj_R2': adj_r2(r2, n, edf), 'EDF': edf,
                'delta_AIC': d_aic, 'p_perm': p_perm, 'R2_null_p95': r2_p95,
            })
            if verbose:
                print(f"  {response:6s} ~ {driver:10s} | R2={r2:.3f} p_perm={p_perm:.4f}", flush=True)

    # ----------------------------------------------------------------- Task 2
    if verbose:
        print("--- Task 2: Lifespan as driver ---", flush=True)
    for response in [r for r in RESPONSES if r != 'LS']:
        X = df_sp[['LS']].values
        y = df_sp[response].values
        gam, p_perm, r2_p95 = perm_test(X, y)
        r2 = r2_of(gam)
        edf = gam.statistics_['edof']
        d_aic = aic_null(y) - gam.statistics_['AIC']
        results['Task2'].append({
            'Species': species_name, 'Task': 'Task2_LS',
            'Response': response, 'Predictor': 'LS', 'n': n,
            'R2': r2, 'adj_R2': adj_r2(r2, n, edf), 'EDF': edf,
            'delta_AIC': d_aic, 'p_perm': p_perm, 'R2_null_p95': r2_p95,
        })
        if verbose:
            print(f"  {response:6s} ~ LS       | R2={r2:.3f} p_perm={p_perm:.4f}", flush=True)

    # ----------------------------------------------------------------- Task 3
    if verbose:
        print("--- Task 3: Joint environmental block ---", flush=True)
    for response in RESPONSES:
        X = df_sp[DRIVERS].values
        y = df_sp[response].values
        gam, p_perm, r2_p95 = perm_test(X, y)
        r2 = r2_of(gam)
        edf = gam.statistics_['edof']
        d_aic = aic_null(y) - gam.statistics_['AIC']
        results['Task3'].append({
            'Species': species_name, 'Task': 'Task3_joint_env',
            'Response': response, 'Predictor': 'GDD + logArea + AvgDepth', 'n': n,
            'R2': r2, 'adj_R2': adj_r2(r2, n, edf), 'EDF': edf,
            'delta_AIC': d_aic, 'p_perm': p_perm, 'R2_null_p95': r2_p95,
        })
        if verbose:
            print(f"  {response:6s} ~ joint    | R2={r2:.3f} p_perm={p_perm:.4f}", flush=True)

    # ----------------------------------------------------------------- Task 4
    if verbose:
        print("--- Task 4: Environment BEYOND k ---", flush=True)
    for response in [r for r in RESPONSES if r != 'k']:
        X_full = df_sp[DRIVERS + ['k']].values
        X_red = df_sp[['k']].values
        y = df_sp[response].values
        test = perm_test_beyond(X_full, X_red, y)
        gam = test['gam_full']
        r2 = test['R2_full']
        edf = gam.statistics_['edof']
        d_aic = aic_null(y) - gam.statistics_['AIC']
        results['Task4'].append({
            'Species': species_name, 'Task': 'Task4_env_beyond_k',
            'Response': response, 'Predictor': 'GDD + logArea + AvgDepth | k', 'n': n,
            'R2': r2, 'R2_full': r2, 'R2_reduced': test['R2_reduced'],
            'delta_R2': test['delta_R2'],
            'adj_R2': adj_r2(r2, n, edf), 'EDF': edf,
            'delta_AIC': d_aic, 'p_perm': test['p_perm'],
            'delta_R2_null_p95': test['delta_R2_null_p95'],
        })
        if verbose:
            print(f"  {response:6s} beyond k  | dR2={test['delta_R2']:.3f} "
                  f"p_perm={test['p_perm']:.4f}", flush=True)

    # ----------------------------------------------------------------- Task 5
    if verbose:
        print("--- Task 5: Individual effects with k control ---", flush=True)
    for response in RESPONSES:
        preds = DRIVERS if response == 'k' else DRIVERS + ['k']
        X = df_sp[preds].values
        y = df_sp[response].values

        gam_full = fit_gam(X, y)
        r2_full = r2_of(gam_full)
        edf_full = gam_full.statistics_['edof']

        for i, pred in enumerate(preds):
            X_red = np.delete(X, i, axis=1)
            test = perm_test_beyond(X, X_red, y, n_perm=N_PERM)
            r2_red = test['R2_reduced']
            p_drop = test['p_perm']

            results['Task5'].append({
                'Species': species_name, 'Task': 'Task5_individual_with_k',
                'Response': response, 'Predictor': pred, 'n': n,
                'R2_full': r2_full, 'R2_reduced': r2_red,
                'delta_R2': test['delta_R2'], 'EDF': edf_full, 'p_perm': p_drop,
                'delta_R2_null_p95': test['delta_R2_null_p95'],
            })
            if verbose:
                print(f"  {response:6s} ~ {pred:10s} | dR2={test['delta_R2']:.3f} "
                      f"p={p_drop:.4f}", flush=True)

    # ----------------------------------------------------------------- Task 7 [P1]
    if verbose:
        print("--- Task 7: L_max ~ k + LS + env (integrative outcome) ---", flush=True)
    X7 = df_sp[['k', 'LS'] + DRIVERS].values
    y7 = df_sp['L_max'].values
    gam7, p7, r2p95_7 = perm_test(X7, y7)
    r2_7 = r2_of(gam7)
    edf_7 = gam7.statistics_['edof']
    X_red_ls = df_sp[['k'] + DRIVERS].values
    test_ls = perm_test_beyond(X7, X_red_ls, y7)
    X_red_k = df_sp[['LS'] + DRIVERS].values
    test_k = perm_test_beyond(X7, X_red_k, y7)
    results['Task7'].append({
        'Species': species_name, 'Task': 'Task7_Lmax_integrative',
        'Response': 'L_max', 'Predictor': 'k + LS + GDD + logArea + AvgDepth',
        'n': n, 'R2': r2_7, 'adj_R2': adj_r2(r2_7, n, edf_7), 'EDF': edf_7,
        'delta_AIC': aic_null(y7) - gam7.statistics_['AIC'],
        'p_perm': p7, 'R2_null_p95': r2p95_7,
        'p_LS_beyond_k_env': test_ls['p_perm'],
        'delta_R2_LS_beyond_k_env': test_ls['delta_R2'],
        'p_k_beyond_LS_env': test_k['p_perm'],
        'delta_R2_k_beyond_LS_env': test_k['delta_R2'],
    })
    if verbose:
        print(f"  L_max joint R2={r2_7:.3f} | "
              f"LS dR2={test_ls['delta_R2']:.3f}, p={test_ls['p_perm']:.4f} | "
              f"k dR2={test_k['delta_R2']:.3f}, p={test_k['p_perm']:.4f}", flush=True)

    # ----------------------------------------------------------------- Task 6a
    if n >= 30:
        if verbose:
            print("--- Task 6a: Quantile-bin dispersion ---", flush=True)
        default_n_bins = max(3, min(6, n // 20))

        for driver in DRIVERS:
            for response in RESPONSES:
                df_sorted = df_sp.sort_values(by=driver).reset_index(drop=True)

                for n_bins in range(default_n_bins, 2, -1):
                    try:
                        df_sorted['bin'] = pd.qcut(df_sorted[driver], q=n_bins,
                                                   labels=False, duplicates='drop')
                        if df_sorted['bin'].nunique() >= 3:
                            break
                    except ValueError:
                        continue
                else:
                    continue

                bin_stats = []
                for b in sorted(df_sorted['bin'].unique()):
                    subset = df_sorted[df_sorted['bin'] == b]
                    vals = subset[response].values
                    if len(vals) < 3:
                        continue
                    sd_val = np.std(vals, ddof=1)
                    mean_val = np.mean(vals)
                    ci_low, ci_high = bootstrap_sd_ci(vals)
                    bin_stats.append({
                        'Species': species_name, 'Driver': driver, 'Response': response,
                        'bin_id': b, 'driver_mid': subset[driver].mean(),
                        'driver_min': subset[driver].min(), 'driver_max': subset[driver].max(),
                        'sd': sd_val, 'log_sd': np.log(sd_val) if sd_val > 0 else np.nan,
                        'cv': sd_val / abs(mean_val) if abs(mean_val) > 1e-9 else np.nan,
                        'iqr': np.percentile(vals, 75) - np.percentile(vals, 25),
                        'mean_resp': mean_val, 'n_bin': len(vals),
                        'sd_ci_low': ci_low, 'sd_ci_high': ci_high,
                    })

                df_bin = pd.DataFrame(bin_stats).dropna()
                if len(df_bin) < 3:
                    continue

                rho_sd, _ = spearmanr(df_bin['driver_mid'], df_bin['sd'])
                p_sd = spearman_perm_p(df_bin['driver_mid'], df_bin['sd'])
                rho_iqr, _ = spearmanr(df_bin['driver_mid'], df_bin['iqr'])
                p_iqr = spearman_perm_p(df_bin['driver_mid'], df_bin['iqr'])
                rho_cv, _ = spearmanr(df_bin['driver_mid'], df_bin['cv'])
                p_cv = spearman_perm_p(df_bin['driver_mid'], df_bin['cv'])

                results['Task6a_trends'].append({
                    'Species': species_name, 'Task': 'Task6a_BinDispersion',
                    'Response': response, 'Driver': driver, 'n_bins': len(df_bin),
                    'rho_sd': rho_sd, 'p_sd': p_sd,
                    'rho_iqr': rho_iqr, 'p_iqr': p_iqr,
                    'rho_cv': rho_cv, 'p_cv': p_cv,
                })
                if verbose:
                    print(f"  {response:6s} ~ {driver:10s} | bins={len(df_bin)} "
                          f"SD_rho={rho_sd:+.2f} p={p_sd:.3f}", flush=True)

                results['Task6a_bins'].extend(bin_stats)

                for n_test in [3, 4, 5, 6]:
                    if n_test > n // 5:
                        continue
                    try:
                        df_sorted['bin_test'] = pd.qcut(df_sorted[driver], q=n_test,
                                                        labels=False, duplicates='drop')
                        if df_sorted['bin_test'].nunique() < 3:
                            continue
                        bs = []
                        for b in sorted(df_sorted['bin_test'].unique()):
                            ss = df_sorted[df_sorted['bin_test'] == b]
                            vv = ss[response].values
                            if len(vv) < 3:
                                continue
                            bs.append({'mid': ss[driver].mean(), 'sd': np.std(vv, ddof=1)})
                        df_bs = pd.DataFrame(bs).dropna()
                        if len(df_bs) >= 3:
                            r = spearmanr(df_bs['mid'], df_bs['sd'])[0]
                            p = spearman_perm_p(df_bs['mid'], df_bs['sd'])
                        else:
                            r, p = np.nan, np.nan
                    except Exception:
                        r, p = np.nan, np.nan

                    results['Task6a_sens'].append({
                        'Species': species_name, 'Response': response, 'Driver': driver,
                        'n_bins_test': n_test, 'rho_sd': r, 'p_sd': p,
                    })

    # ----------------------------------------------------------------- Task 6b
    if n >= 30:
        if verbose:
            print("--- Task 6b: Heteroscedasticity ---", flush=True)
        for response in RESPONSES:
            preds_base = DRIVERS if response == 'k' else DRIVERS + ['k']

            sub = df_sp[[response] + preds_base].dropna()
            X_base = sub[preds_base].values
            y_base = sub[response].values
            gam_base = fit_gam(X_base, y_base)

            y_pred = gam_base.predict(X_base)
            abs_resid = np.abs(y_base - y_pred)

            X_env = sub[DRIVERS].values
            gam_resid = fit_gam(X_env, abs_resid)
            gam_resid_null = LinearGAM().fit(np.ones((len(sub), 1)), abs_resid)

            aic_full = get_scalar(gam_resid.statistics_.get('AIC', np.nan))
            aic_null_v = get_scalar(gam_resid_null.statistics_.get('AIC', np.nan))
            delta_aic = aic_null_v - aic_full if not np.isnan(aic_null_v) else np.nan

            p_vals = gam_resid.statistics_.get('p_values', None)
            p_ind = {}
            for i, d in enumerate(DRIVERS):
                if isinstance(p_vals, (list, tuple)) and len(p_vals) > i:
                    p_ind[d] = get_scalar(p_vals[i])
                else:
                    p_ind[d] = get_scalar(p_vals)

            r2 = get_scalar(gam_resid.statistics_.get('pseudo_r2', np.nan))
            edf = get_scalar(gam_resid.statistics_.get('edof', np.nan))
            if isinstance(edf, (list, tuple)):
                edf = float(np.nansum(edf))

            if np.isnan(delta_aic):
                evidence = 'NA'
            elif delta_aic > 10:
                evidence = 'very strong'
            elif delta_aic > 6:
                evidence = 'strong'
            elif delta_aic > 2:
                evidence = 'moderate'
            else:
                evidence = 'weak/none'

            results['Task6b'].append({
                'Species': species_name, 'Task': 'Task6b_Heteroscedasticity',
                'Response': response,
                'p_GDD': p_ind.get('GDD', np.nan),
                'p_logArea': p_ind.get('logArea', np.nan),
                'p_AvgDepth': p_ind.get('AvgDepth', np.nan),
                'AIC_full': aic_full, 'AIC_null': aic_null_v,
                'delta_AIC': delta_aic, 'evidence': evidence,
                'EDF': edf, 'R2': r2, 'n': len(sub),
            })
            if verbose:
                print(f"  {response:6s} | dAIC={delta_aic:+.1f} ({evidence:12s}) "
                      f"GDD_p={p_ind.get('GDD', np.nan):.3f}", flush=True)

    if verbose:
        print(f"[{species_name} finished in {time.time()-t_species:.0f} s]", flush=True)
    return {k: pd.DataFrame(v) if v else pd.DataFrame() for k, v in results.items()}


# =============================================================================
# 4. RUN ALL SPECIES (main dataset, boundary fits retained)
# =============================================================================
t0 = time.time()
all_results = {}
for sp in SPECIES_ORDER:
    df_sp = df_gam[df_gam['Species'] == sp].copy()
    all_results[sp] = analyse_species(df_sp, sp, verbose=True)
all_results = apply_bh(all_results)

print("\n" + "="*70, flush=True)
print("APPLYING BENJAMINI-HOCHBERG FDR WITHIN EACH TASK BLOCK (main)", flush=True)
print("="*70, flush=True)
for sp in SPECIES_ORDER:
    for task_key in ['Task1', 'Task2', 'Task3', 'Task4', 'Task5', 'Task7']:
        df_task = all_results[sp][task_key]
        if not df_task.empty:
            n_sig = (df_task.get('p_BH', pd.Series(dtype=float)) < 0.05).sum()
            print(f"  {sp:6s} {task_key:8s}: {n_sig:2d} / {len(df_task)} significant after BH", flush=True)


# =============================================================================
# 5. [P4] FULL RE-RUN WITHOUT BOUNDARY FITS (deg = 1 excluded)
# =============================================================================
print("\n" + "="*70, flush=True)
print("[P4] SENSITIVITY: FULL RE-RUN WITHOUT BOUNDARY FITS (deg=1)", flush=True)
print("="*70, flush=True)

nodeg1_results = {}
nodeg1_counts = {}
for sp in SPECIES_ORDER:
    df_sp = df_gam[(df_gam['Species'] == sp) & (df_gam['deg'] == 0)].copy()
    nodeg1_counts[sp] = len(df_sp)
    print(f"  {sp:6s}: n = {len(df_sp)} (excluded {int((df_gam['Species'] == sp).sum()) - len(df_sp)} "
          f"boundary-fit lakes)", flush=True)
    nodeg1_results[sp] = analyse_species(df_sp, sp, verbose=False)
nodeg1_results = apply_bh(nodeg1_results)

nodeg1_frames = []
for sp in SPECIES_ORDER:
    for task_key, df_task in nodeg1_results[sp].items():
        if not df_task.empty:
            d = df_task.copy()
            d.insert(0, 'Block', task_key)
            nodeg1_frames.append(d)
df_nodeg1_all = pd.concat(nodeg1_frames, ignore_index=True, sort=False)

# [P4b] ln(Ai) ~ ln(k) coupling, all data vs no boundary fits
kai_rows = []
for sp in SPECIES_ORDER:
    for subset_name, dfc in [('all', df_gam[df_gam['Species'] == sp]),
                             ('no_deg1', df_gam[(df_gam['Species'] == sp) & (df_gam['deg'] == 0)])]:
        kk = dfc['k'].values
        aa = dfc['Ai'].values
        m = (kk > 0) & (aa > 0) & np.isfinite(kk) & np.isfinite(aa)
        if m.sum() > 3:
            x, yv = np.log(kk[m]), np.log(aa[m])
            slope, intercept, r_v, p_v, se = stats.linregress(x, yv)
            kai_rows.append({
                'Species': sp, 'subset': subset_name, 'n': int(m.sum()),
                'R2_lnAi_lnk': r_v ** 2, 'slope': slope, 'se': se,
                'p_slope': p_v,
                'R2_all_data': np.nan,  # filled below for pairing
            })
df_kai = pd.DataFrame(kai_rows)
if not df_kai.empty:
    r2map = df_kai.pivot_table(index='Species', columns='subset',
                               values='R2_lnAi_lnk', aggfunc='first')
    df_kai['R2_all_data'] = df_kai['Species'].map(r2map['all']) if 'all' in r2map else np.nan
    df_kai['R2_no_deg1'] = df_kai['Species'].map(r2map['no_deg1']) if 'no_deg1' in r2map else np.nan
    df_kai['drop_in_R2'] = df_kai['R2_all_data'] - df_kai['R2_no_deg1']
print("\nln(Ai) ~ ln(k) coupling (all vs no boundary fits):", flush=True)
print(df_kai[['Species', 'subset', 'n', 'R2_lnAi_lnk']].to_string(index=False), flush=True)


# =============================================================================
# 6. CROSS-SPECIES SUMMARY TABLES (main dataset)
# =============================================================================
print("\n" + "="*70, flush=True)
print("CROSS-SPECIES SUMMARY", flush=True)
print("="*70, flush=True)

# 6.1 Effect matrix (delta R2 from Task5 drop-one)
effect_matrix = []
for sp in SPECIES_ORDER:
    df_t5 = all_results[sp]['Task5']
    if df_t5.empty:
        continue
    for response in RESPONSES:
        for driver in DRIVERS:
            row = df_t5[(df_t5['Response'] == response) & (df_t5['Predictor'] == driver)]
            if not row.empty:
                effect_matrix.append({
                    'Species': sp, 'Response': response, 'Driver': driver,
                    'delta_R2': row['delta_R2'].values[0],
                    'p_BH': row['p_BH'].values[0] if 'p_BH' in row.columns else np.nan,
                })
df_effect = pd.DataFrame(effect_matrix)

# 6.2 Fast-slow continuum (Task2: k ~ LS) + fitted GAMs kept for [P2]
fast_slow = []
fastslow_gams = {}
for sp in SPECIES_ORDER:
    df_t2 = all_results[sp]['Task2']
    row = df_t2[df_t2['Response'] == 'k']
    if not row.empty:
        fast_slow.append({
            'Species': sp,
            'R2_k_LS': row['R2'].values[0],
            'p_perm': row['p_perm'].values[0],
            'p_BH': row['p_BH'].values[0] if 'p_BH' in row.columns else np.nan,
        })
    df_sp = df_gam[df_gam['Species'] == sp]
    fastslow_gams[sp] = (fit_gam(df_sp[['LS']].values, df_sp['k'].values),
                         df_sp[['LS']].values, df_sp['k'].values)
df_fast_slow = pd.DataFrame(fast_slow)
print("\nFast-slow continuum (k ~ LS):", flush=True)
print(df_fast_slow.to_string(index=False), flush=True)

# -------------------------------------------------------------------------
# [P2] Pairwise bootstrap of coupling-R2 differences between species
# -------------------------------------------------------------------------
print("\n[P2] Pairwise bootstrap of k~LS coupling differences:", flush=True)
pair_rows = []
for i, spA in enumerate(SPECIES_ORDER):
    for spB in SPECIES_ORDER[i + 1:]:
        gamA, XA, yA = fastslow_gams[spA]
        gamB, XB, yB = fastslow_gams[spB]
        r2A_obs, r2B_obs = r2_of(gamA), r2_of(gamB)
        d_obs = r2A_obs - r2B_obs
        d_boot = np.empty(N_BOOT_PAIR)
        for b in range(N_BOOT_PAIR):
            ia = rng.integers(0, len(yA), len(yA))
            ib = rng.integers(0, len(yB), len(yB))
            try:
                rb_a = r2_closed_form(gamA, XA[ia], yA[ia])
                rb_b = r2_closed_form(gamB, XB[ib], yB[ib])
                d_boot[b] = rb_a - rb_b
            except Exception:
                d_boot[b] = np.nan
        d_boot = d_boot[~np.isnan(d_boot)]
        lo, hi = np.percentile(d_boot, [2.5, 97.5])
        p_pair = 2 * min((1 + np.sum(d_boot <= 0)) / (len(d_boot) + 1),
                         (1 + np.sum(d_boot >= 0)) / (len(d_boot) + 1))
        pair_rows.append({
            'pair': f'{spA} - {spB}', 'R2_A': r2A_obs, 'R2_B': r2B_obs,
            'delta_R2_obs': d_obs, 'ci_lo': lo, 'ci_hi': hi, 'p_diff': min(p_pair, 1.0),
        })
        print(f"  {spA:6s} vs {spB:6s}: dR2={d_obs:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p={p_pair:.4f}",
              flush=True)
df_fastslow_pairs = pd.DataFrame(pair_rows)

# 6.3 [P5] Descriptive log-GDD scaling (ln k ~ ln GDD), both subsets.
df_thermal = pd.DataFrame()
thermal = []
for sp in SPECIES_ORDER:
    for subset_name, dfc in [('all', df_gam[df_gam['Species'] == sp]),
                             ('no_deg1', df_gam[(df_gam['Species'] == sp) & (df_gam['deg'] == 0)])]:
        kk = dfc['k'].values
        x = np.log(dfc['GDD'].values)
        y = np.log(kk)
        mask = np.isfinite(x) & np.isfinite(y) & (kk > 0)
        x, y = x[mask], y[mask]
        if len(x) > 3:
            slope, intercept, r_val, p_val, se = stats.linregress(x, y)
            thermal.append({
                'Species': sp, 'subset': subset_name, 'n': int(len(x)),
                'slope_ln_k_ln_GDD': slope,
                'se': se,
                'r2': r_val**2,
                'p_slope': p_val,
                'interpretation': 'Descriptive log-GDD scaling only; not an MTE or countergradient test',
            })
df_thermal = pd.DataFrame(thermal)
print("\nDescriptive log-GDD scaling (ln k ~ ln GDD):", flush=True)
print(df_thermal.to_string(index=False), flush=True)

# >>> v6 ---------------------------------------------------------------------
# 6.4 Spearman correlations LS~GDD and k~LS per species (raw analytical data)
# >>> v6 ---------------------------------------------------------------------
spearman_rows = []
for sp in SPECIES_ORDER:
    df_sp = df_gam[df_gam['Species'] == sp]
    for xcol, ycol in [('GDD', 'LS'), ('LS', 'k')]:
        x = df_sp[xcol].values.astype(float)
        y = df_sp[ycol].values.astype(float)
        m = np.isfinite(x) & np.isfinite(y)
        rho, p_val = spearmanr(x[m], y[m])
        spearman_rows.append({
            'Species': sp, 'X': xcol, 'Y': ycol, 'n': int(m.sum()),
            'rho': rho, 'p_value': p_val,
        })
df_spearman = pd.DataFrame(spearman_rows)
print("\nSpearman correlations (LS~GDD, k~LS):", flush=True)
print(df_spearman.to_string(index=False), flush=True)

# >>> v6 ---------------------------------------------------------------------
# 6.5 Tertile means per species x driver x response (3 equal-frequency bins)
# >>> v6 ---------------------------------------------------------------------
tertile_rows = []
for sp in SPECIES_ORDER:
    df_sp = df_gam[df_gam['Species'] == sp]
    for driver in DRIVERS:
        for response in RESPONSES:
            df_s = df_sp[[driver, response]].dropna().sort_values(by=driver)
            if len(df_s) < 9:
                continue
            try:
                df_s = df_s.copy()
                df_s['tertile'] = pd.qcut(df_s[driver], q=3, labels=False,
                                          duplicates='drop')
            except ValueError:
                continue
            for t in sorted(df_s['tertile'].unique()):
                ss = df_s[df_s['tertile'] == t]
                vals = ss[response].values
                if len(vals) < 3:
                    continue
                tertile_rows.append({
                    'Species': sp, 'Driver': driver, 'Response': response,
                    'tertile': int(t),
                    'driver_min': float(ss[driver].min()),
                    'driver_max': float(ss[driver].max()),
                    'mean': float(np.mean(vals)),
                    'sd': float(np.std(vals, ddof=1)),
                    'n': int(len(vals)),
                })
df_tertiles = pd.DataFrame(tertile_rows)
print(f"\nTertile table: {len(df_tertiles)} rows", flush=True)


# =============================================================================
# 7. [P3] ROACH NULL: bootstrap R2 CI + TOST-like equivalence rule
# =============================================================================
print("\n" + "="*70, flush=True)
print("[P3] ROACH EQUIVALENCE: bootstrap CI for R2 (all 20 models)", flush=True)
print("="*70, flush=True)

EQUIV_BOUND = 0.05   # |R2| below this is declared ecologically negligible
df_roach = df_gam[df_gam['Species'] == 'Roach']
equiv_rows = []
roach_models = ([('Task1', resp, drv) for drv in DRIVERS for resp in RESPONSES] +
                [('Task3', resp, DRIVERS) for resp in RESPONSES])
for task_name, resp, preds in roach_models:
    X = df_roach[preds].values if isinstance(preds, list) else df_roach[[preds]].values
    y = df_roach[resp].values
    gam = fit_gam(X, y)
    r2_obs, lo90, hi90, lo95, hi95 = bootstrap_r2_ci(gam, X, y, n_boot=N_BOOT_R2)
    equiv_rows.append({
        'Task': task_name, 'Response': resp,
        'Predictor': ' + '.join(preds) if isinstance(preds, list) else preds,
        'R2': r2_obs, 'CI90_lo': lo90, 'CI90_hi': hi90,
        'CI95_lo': lo95, 'CI95_hi': hi95,
        'equiv90_upper_below_0_05': 'TRUE' if hi90 < EQUIV_BOUND else 'FALSE',
    })
df_equiv = pd.DataFrame(equiv_rows)
n_equiv = (df_equiv['equiv90_upper_below_0_05'] == 'TRUE').sum()
print(f"  Models equivalent to null (90% CI upper < {EQUIV_BOUND}): "
      f"{n_equiv} / {len(df_equiv)}", flush=True)
print(f"  Max 90% CI upper across models: {df_equiv['CI90_hi'].max():.4f}", flush=True)


# =============================================================================
# 8. [P6] SPATIAL ROBUSTNESS: Moran's I (1D latitude) + Country-block permutation
# =============================================================================
print("\n" + "="*70, flush=True)
print("[P6] SPATIAL ROBUSTNESS (Moran's I on latitude + block permutation)", flush=True)
print("="*70, flush=True)

moran_rows, block_rows = [], []
for sp, resp, preds in KEY_MODELS:
    df_sp = df_gam[df_gam['Species'] == sp].reset_index(drop=True)
    X = df_sp[preds].values if isinstance(preds, list) else df_sp[[preds]].values
    y = df_sp[resp].values
    gam = fit_gam(X, y)
    try:
        eng = FastGAMNull(gam, X)
        resid = eng.resid(y)
        I_obs, p_moran = moran_perm_p(resid, df_sp['lat'].values, n_perm=N_PERM)
    except Exception as e:
        I_obs, p_moran = np.nan, np.nan
        print(f"    [Moran fallback for {sp} {resp}: {type(e).__name__}]", flush=True)
        FALLBACK_LOG.append({'procedure': 'moran', 'species': sp,
                             'response': resp, 'detail': type(e).__name__})
    moran_rows.append({
        'Species': sp, 'Response': resp,
        'Predictor': ' + '.join(preds) if isinstance(preds, list) else preds,
        'n': len(y), 'Moran_I_1D_lat': I_obs, 'p_perm': p_moran,
    })

    labels = df_sp['Country'].values
    try:
        engine = FastGAMNull(gam, X)
        Yp = y[_perm_indices_blocked(labels, N_PERM)]
        null = engine.r2_many(Yp)
        r2_obs = r2_of(gam)
        p_block = (1.0 + np.sum(null >= r2_obs)) / (len(null) + 1.0)
        null95 = float(np.percentile(null, 95))
    except Exception as e:
        p_block, null95 = np.nan, np.nan
        print(f"    [block-perm fallback for {sp} {resp}: {type(e).__name__}]", flush=True)
        FALLBACK_LOG.append({'procedure': 'block_perm', 'species': sp,
                             'response': resp, 'detail': type(e).__name__})
    block_rows.append({
        'Species': sp, 'Response': resp,
        'Predictor': ' + '.join(preds) if isinstance(preds, list) else preds,
        'n': len(y), 'R2': r2_of(gam), 'R2_null_p95_within_country': null95,
        'p_block_perm': p_block,
        'survives_at_0.05': 'TRUE' if (not np.isnan(p_block) and p_block < 0.05) else 'FALSE',
    })
    print(f"  {sp:6s} {resp:6s} ~ {'+'.join(preds) if isinstance(preds, list) else preds:28s} | "
          f"Moran I={I_obs if not np.isnan(I_obs) else float('nan'):+.3f} (p={p_moran if not np.isnan(p_moran) else float('nan'):.3f}) | "
          f"block p={p_block if not np.isnan(p_block) else float('nan'):.4f}", flush=True)

df_moran = pd.DataFrame(moran_rows)
df_blockperm = pd.DataFrame(block_rows)


# =============================================================================
# 9. [P7] WEIGHTED RE-FIT OF HEADLINE MODELS (weights = n_records)
# =============================================================================
print("\n" + "="*70, flush=True)
print("[P7] WEIGHTED SENSITIVITY (weights = n_records)", flush=True)
print("="*70, flush=True)

weighted_rows = []
for sp, resp, preds in KEY_MODELS:
    df_sp = df_gam[df_gam['Species'] == sp].reset_index(drop=True)
    X = df_sp[preds].values if isinstance(preds, list) else df_sp[[preds]].values
    y = df_sp[resp].values
    w = df_sp['n_records'].values.astype(float) if 'n_records' in df_sp.columns else None
    if w is None or np.all(w == w[0]):
        w = None
    try:
        gam_w = fit_gam(X, y, weights=w)
        r2_w = r2_of(gam_w)
        engine = FastGAMNull(gam_w, X, weights=w)
        Yp = y[_perm_indices(len(y), N_PERM)]
        null_w = engine.r2_many(Yp)
        p_w, p95_w = perm_p_value(r2_w, null_w)
    except Exception as e:
        print(f"    [weighted fallback for {sp} {resp}: {type(e).__name__} — "
              f"this pygam version may not support weights]", flush=True)
        FALLBACK_LOG.append({'procedure': 'weighted', 'species': sp,
                             'response': resp, 'detail': type(e).__name__})
        r2_w, p_w, p95_w = np.nan, np.nan, np.nan
    weighted_rows.append({
        'Species': sp, 'Response': resp,
        'Predictor': ' + '.join(preds) if isinstance(preds, list) else preds,
        'R2_weighted': r2_w, 'p_perm_weighted': p_w, 'R2_null_p95_weighted': p95_w,
    })
    print(f"  {sp:6s} {resp:6s}: R2w={r2_w if not np.isnan(r2_w) else float('nan'):.3f} "
          f"p_w={p_w if not np.isnan(p_w) else float('nan'):.4f}", flush=True)
df_weighted = pd.DataFrame(weighted_rows)


# =============================================================================
# 10. [P8] PERCH k ~ AvgDepth: LOO + joint-k sensitivity + PD grids
# =============================================================================
print("\n" + "="*70, flush=True)
print("[P8] PERCH k ~ AvgDepth: LOO diagnostics + PD grids", flush=True)
print("="*70, flush=True)

df_perch = df_gam[df_gam['Species'] == 'Perch'].reset_index(drop=True)
Xp = df_perch[['AvgDepth']].values
yp = df_perch['k'].values
gam_perch = fit_gam(Xp, yp)
lam_perch = [t.lam for t in gam_perch.terms if not t.isintercept][0]
r2_full_perch = r2_of(gam_perch)
try:
    eng_full = FastGAMNull(gam_perch, Xp)
    null_full = eng_full.r2_many(yp[_perm_indices(len(yp), N_PERM)])
    null95_full = float(np.percentile(null_full[~np.isnan(null_full)], 95))
except Exception:
    null95_full = np.nan

loo_rows = []
loo_r2s = []
for i in range(len(df_perch)):
    mask = np.ones(len(df_perch), dtype=bool)
    mask[i] = False
    Xi, yi = Xp[mask], yp[mask]
    try:
        gi = LinearGAM(s(0, lam=lam_perch)).fit(Xi, yi)
        r2i = r2_of(gi)
    except Exception:
        r2i = np.nan
    loo_r2s.append(r2i)
    loo_rows.append({
        'dropped_lake': df_perch['Lake'].iloc[i],
        'AvgDepth': float(Xp[i, 0]), 'k': float(yp[i]),
        'R2_LOO': r2i,
        'above_full_null_p95': 'TRUE' if (not np.isnan(r2i) and not np.isnan(null95_full)
                                          and r2i >= null95_full) else 'FALSE',
    })
df_loo = pd.DataFrame(loo_rows)
n_above = (df_loo['above_full_null_p95'] == 'TRUE').sum()
print(f"  Full-data R2 = {r2_full_perch:.3f}, null p95 = {null95_full:.3f}", flush=True)
print(f"  LOO R2: min={np.nanmin(loo_r2s):.3f} max={np.nanmax(loo_r2s):.3f} "
      f"median={np.nanmedian(loo_r2s):.3f}; above null-p95 in {n_above}/{len(df_loo)} drops", flush=True)
for lake in ['Bodensee', 'Constance']:
    hit = df_loo[df_loo['dropped_lake'] == lake]
    if not hit.empty:
        print(f"  without {lake}: R2={hit['R2_LOO'].values[0]:.3f}", flush=True)

# v6.1: export the LOO table without the named-lake row (homogeneous output;
# LOO statistics above were computed over all lakes as usual).
df_loo = df_loo[df_loo['dropped_lake'] != 'Kalasuke Reservoir'].reset_index(drop=True)

# Joint Perch k sensitivity: reselect smoothing after each exclusion
perch_joint_rows = []
for dropped in [None, 'Bodensee', 'Constance']:
    sub = df_perch if dropped is None else df_perch[df_perch['Lake'] != dropped]
    Xj = sub[DRIVERS].values
    yj = sub['k'].values
    gj, pj, p95j = perm_test(Xj, yj, n_perm=N_PERM)
    perch_joint_rows.append({
        'dropped_lake': 'NONE' if dropped is None else dropped,
        'n': len(sub), 'R2': r2_of(gj), 'EDF': gj.statistics_['edof'],
        'p_perm': pj, 'R2_null_p95': p95j,
        'lambda_GDD': gj.gcv_lambda_[0],
        'lambda_logArea': gj.gcv_lambda_[1],
        'lambda_AvgDepth': gj.gcv_lambda_[2],
        'GCV': gj.gcv_value_, 'GCV_search': gj.gcv_search_,
    })
df_perch_joint_sens = pd.DataFrame(perch_joint_rows)
print("\nPerch joint-k sensitivity:", flush=True)
print(df_perch_joint_sens.to_string(index=False), flush=True)

# >>> v6 ---------------------------------------------------------------------
# 10b. Perch joint-k drop-one decomposition (full data).
# Task5-style Freedman-Lane deltas for GDD / logArea / AvgDepth inside the
# joint model k ~ GDD + logArea + AvgDepth.
# >>> v6 ---------------------------------------------------------------------
perch_dropone_rows = []
for subset_name, sub in [('full', df_perch)]:
    Xj = sub[DRIVERS].values
    yj = sub['k'].values
    for i, pred in enumerate(DRIVERS):
        X_red = np.delete(Xj, i, axis=1)
        test = perm_test_beyond(Xj, X_red, yj, n_perm=N_PERM)
        perch_dropone_rows.append({
            'subset': subset_name, 'dropped_predictor': pred,
            'n': len(sub),
            'R2_full': test['R2_full'], 'R2_reduced': test['R2_reduced'],
            'delta_R2': test['delta_R2'], 'p_perm': test['p_perm'],
        })
df_perch_dropone = pd.DataFrame(perch_dropone_rows)
print("\nPerch joint-k drop-one:", flush=True)
print(df_perch_dropone.to_string(index=False), flush=True)

# Partial-dependence grids for headline models (figure data)
pd_rows = []
HEADLINE_PD = [
    ('Pike',  'LS', ['GDD']),
    ('Perch', 'LS', ['GDD']),
    ('Perch', 'k',  ['AvgDepth']),
    ('Bream', 'LS', ['GDD']),
    ('Bream', 'LS', ['AvgDepth']),
]
GRID_N = 200
for sp, resp, preds in HEADLINE_PD:
    df_sp = df_gam[df_gam['Species'] == sp].reset_index(drop=True)
    xv = df_sp[preds[0]].values.astype(float)
    yv = df_sp[resp].values.astype(float)
    gam = fit_gam(df_sp[preds].values, yv)
    grid = np.linspace(np.nanmin(xv), np.nanmax(xv), GRID_N)
    Xg = grid.reshape(-1, 1)
    try:
        mean, se = gam.predict(Xg, uncertainty=True)
    except Exception:
        mean = gam.predict(Xg)
        se = np.full_like(np.asarray(mean, dtype=float), np.nan)
    for g, m_, s_ in zip(grid, np.asarray(mean), np.asarray(se)):
        pd_rows.append({
            'Species': sp, 'Response': resp, 'Predictor': preds[0],
            'x': float(g), 'mean': float(m_), 'se': float(s_),
        })
df_pd = pd.DataFrame(pd_rows)
print(f"  PD grids saved: {df_pd.groupby(['Species', 'Response', 'Predictor']).ngroups} curves "
      f"x {GRID_N} points", flush=True)

df_fallback = pd.DataFrame(FALLBACK_LOG) if FALLBACK_LOG else pd.DataFrame(
    columns=['procedure', 'detail'])


# =============================================================================
# 11. SAVE FLAT RESULTS (per-species sheets, as in v5)
# =============================================================================
OUTPUT = 'GAM_4Species_Synthesis_Results_v6.xlsx'

with pd.ExcelWriter(OUTPUT) as writer:
    for sp in SPECIES_ORDER:
        for task_key, df_task in all_results[sp].items():
            if not df_task.empty:
                sheet_name = f"{sp}_{task_key}"[:31]
                df_task.to_excel(writer, sheet_name=sheet_name, index=False)

    df_nodeg1_all.to_excel(writer, sheet_name='NoDeg1_all', index=False)
    df_kai.to_excel(writer, sheet_name='kAi_coupling', index=False)

    df_effect.to_excel(writer, sheet_name='Effect_matrix', index=False)
    df_fast_slow.to_excel(writer, sheet_name='FastSlow_summary', index=False)
    df_fastslow_pairs.to_excel(writer, sheet_name='FastSlow_pairs', index=False)
    df_thermal.to_excel(writer, sheet_name='LogGDD_scaling', index=False)
    df_equiv.to_excel(writer, sheet_name='Roach_equiv', index=False)

    df_moran.to_excel(writer, sheet_name='Moran_I_1D', index=False)
    df_blockperm.to_excel(writer, sheet_name='BlockPerm_key', index=False)
    df_weighted.to_excel(writer, sheet_name='Weighted_key', index=False)
    df_loo.to_excel(writer, sheet_name='Perch_LOO_kDepth', index=False)
    df_perch_joint_sens.to_excel(writer, sheet_name='Perch_kJoint_sens', index=False)
    df_perch_dropone.to_excel(writer, sheet_name='Perch_joint_dropone', index=False)   # >>> v6
    df_spearman.to_excel(writer, sheet_name='Spearman_rho', index=False)                # >>> v6
    df_tertiles.to_excel(writer, sheet_name='Tertiles', index=False)                    # >>> v6
    df_pd.to_excel(writer, sheet_name='PD_headline', index=False)

    df_data_quality.to_excel(writer, sheet_name='Data_quality', index=False)
    df_deg_detail.to_excel(writer, sheet_name='Deg_flag_detail', index=False)
    df_country_conflicts.to_excel(writer, sheet_name='Country_conflicts', index=False)
    df_alias_candidates.to_excel(writer, sheet_name='Lake_alias_candidates', index=False)
    df_fallback.to_excel(writer, sheet_name='Fallback_log', index=False)                # >>> v6

    sig_rows = []
    for sp in SPECIES_ORDER:
        for task_key in ['Task1', 'Task2', 'Task3', 'Task4', 'Task5', 'Task7']:
            df_task = all_results[sp][task_key]
            if not df_task.empty and 'significant_BH_0.05' in df_task.columns:
                sig = df_task[df_task['significant_BH_0.05'] == 'TRUE']
                for _, row in sig.iterrows():
                    sig_rows.append({
                        'Species': sp, 'Task': task_key,
                        'Response': row['Response'],
                        'Predictor': row.get('Predictor', ''),
                        'p_BH': row.get('p_BH', row.get('p_perm', np.nan)),
                        'R2': row.get('R2', row.get('R2_full', np.nan)),
                    })
    pd.DataFrame(sig_rows).to_excel(writer, sheet_name='Significant_BH', index=False)

    sig_rows_nodeg = []
    for sp in SPECIES_ORDER:
        for task_key in ['Task1', 'Task2', 'Task3', 'Task4', 'Task5', 'Task7']:
            df_task = nodeg1_results[sp][task_key]
            if not df_task.empty and 'significant_BH_0.05' in df_task.columns:
                sig = df_task[df_task['significant_BH_0.05'] == 'TRUE']
                for _, row in sig.iterrows():
                    sig_rows_nodeg.append({
                        'Species': sp, 'Task': task_key,
                        'Response': row['Response'],
                        'Predictor': row.get('Predictor', ''),
                        'p_BH': row.get('p_BH', row.get('p_perm', np.nan)),
                        'R2': row.get('R2', row.get('R2_full', np.nan)),
                    })
    pd.DataFrame(sig_rows_nodeg).to_excel(
        writer, sheet_name='Significant_BH_noDeg1', index=False)

print(f"\nFlat results saved: {OUTPUT}", flush=True)


# =============================================================================
# 12. >>> v6  ASSEMBLE THE MASTER WORKBOOK
# =============================================================================
print("\n" + "="*70, flush=True)
print("ASSEMBLING MASTER WORKBOOK", flush=True)
print("="*70, flush=True)

# ---- Main_results: one long table over all species x task blocks -----------
BLOCK_MAP = {
    'Task1': 'Task1', 'Task2': 'Task2', 'Task3': 'Task3',
    'Task4': 'Task4', 'Task5': 'Task5', 'Task7': 'Task7',
    'Task6a_trends': 'Task6a', 'Task6b': 'Task6b',
}
main_frames = []
for sp in SPECIES_ORDER:
    for key, block in BLOCK_MAP.items():
        df_task = all_results[sp].get(key, pd.DataFrame())
        if df_task.empty:
            continue
        d = df_task.copy()
        d.insert(1, 'Block', block)
        main_frames.append(d)
df_main = pd.concat(main_frames, ignore_index=True, sort=False)

MAIN_COLS = ['Species', 'Block', 'Task', 'Response', 'Predictor', 'Driver', 'n',
             'R2', 'adj_R2', 'EDF', 'delta_AIC', 'p_perm', 'R2_null_p95',
             'R2_full', 'R2_reduced', 'delta_R2',
             'p_LS_beyond_k_env', 'p_k_beyond_LS_env',
             'n_bins', 'rho_sd', 'p_sd', 'rho_iqr', 'p_iqr', 'rho_cv', 'p_cv',
             'AIC_full', 'AIC_null', 'evidence',
             'p_GDD', 'p_logArea', 'p_AvgDepth', 'p_BH', 'significant_BH_0.05']
for c in MAIN_COLS:
    if c not in df_main.columns:
        df_main[c] = np.nan
df_main = df_main[MAIN_COLS]
print(f"  Main_results: {len(df_main)} rows", flush=True)

# ---- Dispersion sheets (main run) -------------------------------------------
df_bins_main = pd.concat(
    [all_results[sp]['Task6a_bins'] for sp in SPECIES_ORDER
     if not all_results[sp]['Task6a_bins'].empty],
    ignore_index=True, sort=False)
df_sens_main = pd.concat(
    [all_results[sp]['Task6a_sens'] for sp in SPECIES_ORDER
     if not all_results[sp]['Task6a_sens'].empty],
    ignore_index=True, sort=False)
print(f"  Dispersion_bins_main: {len(df_bins_main)} rows | "
      f"Dispersion_sens_main: {len(df_sens_main)} rows", flush=True)

# ---- Robustness: every summary behind a 'Table' column ----------------------
def _tag(df, name):
    d = df.copy()
    d.insert(0, 'Table', name)
    return d

robust_frames = [
    _tag(df_nodeg1_all, 'NoDeg1_all'),
    _tag(df_effect, 'Effect_matrix'),
    _tag(df_fast_slow, 'FastSlow_summary'),
    _tag(df_fastslow_pairs, 'FastSlow_pairs'),
    _tag(df_thermal, 'LogGDD_scaling'),   # renamed from Thermal_compensation (v5)
    _tag(df_equiv, 'Roach_equiv'),
    _tag(df_kai, 'kAi_coupling'),
    _tag(df_spearman, 'Spearman_rho'),               # >>> v6
    _tag(df_tertiles, 'Tertiles'),                   # >>> v6
    _tag(df_moran, 'Moran_I_1D'),
    _tag(df_blockperm, 'BlockPerm_key'),
    _tag(df_weighted, 'Weighted_key'),
    _tag(df_loo, 'Perch_LOO_kDepth'),
    _tag(df_perch_joint_sens, 'Perch_kJoint_sens'),
    _tag(df_perch_dropone, 'Perch_joint_dropone'),   # >>> v6
]
df_robust = pd.concat(robust_frames, ignore_index=True, sort=False)
print(f"  Robustness: {len(df_robust)} rows, {df_robust['Table'].nunique()} tables", flush=True)

# ---- Significance registries -------------------------------------------------
df_sig_main = pd.DataFrame(sig_rows)
df_sig_nodeg = pd.DataFrame(sig_rows_nodeg)
print(f"  Significant_BH: {len(df_sig_main)} rows | "
      f"Significant_BH_noDeg1: {len(df_sig_nodeg)} rows", flush=True)

OUTPUT_MASTER = 'GAM_4Species_Synthesis_MASTER_v3.xlsx'
with pd.ExcelWriter(OUTPUT_MASTER) as writer:
    df_main.to_excel(writer, sheet_name='Main_results', index=False)
    df_bins_main.to_excel(writer, sheet_name='Dispersion_bins_main', index=False)
    df_sens_main.to_excel(writer, sheet_name='Dispersion_sens_main', index=False)
    df_pd.to_excel(writer, sheet_name='PD_headline', index=False)
    df_robust.to_excel(writer, sheet_name='Robustness', index=False)
    df_sig_main.to_excel(writer, sheet_name='Significant_BH', index=False)
    df_sig_nodeg.to_excel(writer, sheet_name='Significant_BH_noDeg1', index=False)
    # diagnostics
    df_data_quality.to_excel(writer, sheet_name='Data_quality', index=False)
    df_deg_detail.to_excel(writer, sheet_name='Deg_flag_detail', index=False)
    df_country_conflicts.to_excel(writer, sheet_name='Country_conflicts', index=False)
    df_alias_candidates.to_excel(writer, sheet_name='Lake_alias_candidates', index=False)
    df_fallback.to_excel(writer, sheet_name='Fallback_log', index=False)

print(f"  Master saved: {OUTPUT_MASTER}", flush=True)

print("\n" + "="*70, flush=True)
print(f"DONE in {time.time()-t0:.0f} s total.", flush=True)
print(f"  1) {OUTPUT}  (flat per-species sheets, as v5)")
print(f"  2) {OUTPUT_MASTER}  (assembled master)")
print("="*70, flush=True)
