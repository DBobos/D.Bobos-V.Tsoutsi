#  6: checking the spread of the two groups on the 34 harmonised features of all participants:
#   - permdisp: euclidean distance to the spatial median of the group, 9,999 permutations, overall and within each site
#   - brown-forsythe test of each feature, with the benjamini-hochberg false discovery rate
#   - welch's t-test of the mean of each feature, within each site in the original units and for both
#     sites with the harmonised features, with the benjamini-hochberg false discovery rate
# the lateral features and the harmonisation fitted
# on all participants (references from all controls, each control leave-one-out)
# input: aggregated_data.csv or aggregated_data_headway15s.csv,
#        lateral_data.csv and the results  settings
# output:  to the results folder: homogeneity_permdisp.csv, homogeneity_brown_forsythe.csv,
#         mean_difference_welch.csv, run_info_dispersion.csv and the excel file
#         excel/06_dispersion....xlsx

# import libraries
import os
import sys
import time
import glob
import platform
import warnings
import pandas as pd
import numpy as np
import scipy
from scipy import stats
import skbio


"""
SETTINGS
"""
# define the input file:
# main analysis: 'aggregated_data.csv' (following within 5 s)
# sensitivity analysis: 'aggregated_data_headway15s.csv' (following within 15 s)
input_file = 'aggregated_data.csv'

# define the random seed and the number of folds, checked against the run_info.csv 
random_seed = 10
n_splits = 5

# define the number of permutations of permdisp
n_permdisp_permutations = 9999

# define the settings of the lateral features: distance bins (m), least number of controls behind
# a reference value, rolling-median window (s) for the detrended sd, and search window along the
# route (m) for the crete urban low traffic path
bin_m = 5.0
min_ref_controls = 3
detrend_window_s = 10
path_window_m = 40.0

# optional switch for the sensitivity analysis
#   %run 06_aggregated_dispersion.py --headway15          following within 15 s
if '--headway15' in sys.argv:
    input_file = 'aggregated_data_headway15s.csv'

# optional switch to make only the excel file 
# run, without running the analysis again:
#   %run 06_aggregated_dispersion.py --report-only results_*file name*
report_only = '--report-only' in sys.argv

# add to the : the newest one with the same settings, or a
# folder given on the command line, e.g. %run 06_aggregated_dispersion.py results_*file name*
label = input_file.replace('.csv', '')
given = [a for a in sys.argv[1:] if not a.startswith('--')]
found = sorted(f for f in glob.glob('results_03_' + label + '_2*') if os.path.isfile(os.path.join(f, 'summary_metrics.csv')))
results_dir = given[0] if given else (found[-1] if found else None)
if results_dir is None or not os.path.isfile(os.path.join(results_dir, 'run_info.csv')):
    raise SystemExit('No results folder of 03_aggregated_cv.py for ' + label + ': run 03 first')
# the settings of that run must be the ones above, so that the data are the same
info03 = pd.read_csv(os.path.join(results_dir, 'run_info.csv'), index_col=0)['value']
if info03['input'] != input_file \
        or int(info03['seed']) != random_seed or not info03['outer'].endswith('x ' + str(n_splits) + '-fold'):
    raise SystemExit('The settings of ' + results_dir + ' differ from the settings of this script')
start_time = time.time()


"""
LOAD DATA
"""
# read the aggregated data
df = pd.read_csv(input_file)
# CG7 has no motorway scenario and is not in the file
df = df.sort_values(['location', 'contestant_class', 'contestant']).reset_index(drop=True)

# map control to 0 and patient to 1
y = (df['contestant_class'] == 'Patient').astype(int).values
# keep the site aside, athens (NTU) and crete (HMU): it is never a model input
site = df['location'].values
ids = df['contestant'].values
n = len(df)

# define the features: 30 from 02 and 4 lateral features computed inside the folds
static_cols = [c for c in df.columns if c not in ['contestant_class', 'contestant', 'location']]
lateral_cols = ['urban_lateral_offset_mean', 'urban_lateral_sd_detrended',
                'motorway_lateral_offset_mean', 'motorway_lateral_sd_detrended']
feature_cols = sorted(static_cols + lateral_cols)
X_static = df[static_cols].astype(float)

print('Input:', input_file, '| participants:', n, '| controls:', int((y == 0).sum()), '| patients:', int((y == 1).sum()))
print(pd.crosstab(df.location, df.contestant_class))
print('Features:', len(feature_cols), '(', len(static_cols), 'from 01 +', len(lateral_cols), 'lateral computed inside the folds )')
print('Missing values per feature:', X_static.isna().sum()[X_static.isna().sum() > 0].to_dict())


"""
LATERAL FEATURES
"""
# the lateral offset features computed inside each  fold and build only from training controls
#   athens (NTU), urban low traffic and motorway: rspur (m from the middle of the road), and the
#       reference is the mean rspur of the training controls in each 5 m of distance along the
#       route, the mean offset is the mean |rspur - reference| and the detrended sd is the sd of
#       rspur after subtracting its 10 s rolling median (it needs no reference)
#   crete (HMU) motorway: signed offset from the lane centre (simulator), and the mean offset is the
#       mean |offset| and the detrended sd as above, so neither needs a reference
#   crete (HMU) urban low traffic: no lateral channel, and the reference path is the mean x, y of the training
#       controls in each 5 m of distance, the offset is the shortest distance to that path (signed:
#       left or right of it), looking only at path segments within 40 m along the route, the mean
#       offset is the mean |offset| and the detrended sd is that of the signed offset
# each training control is measured against a reference built without them (for the leave one out), and
# rows are used only where the reference rests on at least 3 controls

# reads the lateral data csv created
lat = pd.read_csv('lateral_data.csv')
lat = lat.sort_values(['contestant', 'track', 'time_s'], kind='mergesort')
tracks = {'urban': 'Urban Low Traffic', 'motorway': 'Motorway'}


def detrended_sd(t, s):
    """
    takes as input the time and the values of a signal and returns its sd after subtracting its
    rolling median over detrend_window_s seconds (centred), so that slow changes (curves, lane
    changes) do not count as weaving
    """
    s = pd.Series(np.asarray(s, dtype=float), index=pd.to_timedelta(np.asarray(t, dtype=float), unit='s'))
    trend = s.rolling(str(detrend_window_s) + 's', center=True, min_periods=1).median()
    return float(np.nanstd((s - trend).values, ddof=1))


# store the rows of every participant and scenario as arrays, with the distance bin of every row
rows = {}
n_bins = {}
for key, track in tracks.items():
    t_lat = lat[lat.track == track]
    n_bins[key] = int(np.floor(t_lat.cumulative_distance.max() / bin_m)) + 1
    for c, g in t_lat.groupby('contestant'):
        rows[(c, key)] = {'t': g.time_s.values, 'b': np.floor(g.cumulative_distance.values / bin_m).astype(int),
                          's': g.lateral_pos_m.values, 'x': g.pos_x.values, 'y': g.pos_y.values}


def bin_means(values, bins, nb):
    """
    takes as input the values of a scenario, their distance bins and the number of bins and returns
    the mean of the values in every bin (nan where the driver has no row)
    """
    ok = ~np.isnan(values)
    sums = np.bincount(bins[ok], weights=values[ok], minlength=nb)
    counts = np.bincount(bins[ok], minlength=nb)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


# create the matrices participant x bin (mean rspur for athens, mean x and mean y for the crete
# urban low traffic path)
index_of = {c: i for i, c in enumerate(ids)}
M_ath = {key: np.full((n, n_bins[key]), np.nan) for key in tracks}
M_x = np.full((n, n_bins['urban']), np.nan)
M_y = np.full((n, n_bins['urban']), np.nan)
for i, c in enumerate(ids):
    if site[i] == 'NTU':
        for key in tracks:
            r = rows[(c, key)]
            M_ath[key][i] = bin_means(r['s'], r['b'], n_bins[key])
    else:
        r = rows[(c, 'urban')]
        M_x[i] = bin_means(r['x'], r['b'], n_bins['urban'])
        M_y[i] = bin_means(r['y'], r['b'], n_bins['urban'])

# calculate once the lateral features that need no reference
fixed_lateral = pd.DataFrame(np.nan, index=range(n), columns=lateral_cols)
for i, c in enumerate(ids):
    if site[i] == 'NTU':
        for key in tracks:
            r = rows[(c, key)]
            fixed_lateral.loc[i, key + '_lateral_sd_detrended'] = detrended_sd(r['t'], r['s'])
    else:
        r = rows[(c, 'motorway')]
        fixed_lateral.loc[i, 'motorway_lateral_offset_mean'] = np.nanmean(np.abs(r['s']))
        fixed_lateral.loc[i, 'motorway_lateral_sd_detrended'] = detrended_sd(r['t'], r['s'])


def reference(M, members, leave_out=None):
    """
    takes as input a matrix participant x bin, the reference controls and a control to leave out,
    and returns the mean of the reference controls in every bin (nan where fewer than
    min_ref_controls controls have data)
    """
    members = [m for m in members if m != leave_out]
    sub = M[members]
    counts = (~np.isnan(sub)).sum(axis=0)
    with warnings.catch_warnings():
        # bins without any control give 'mean of empty slice', but they are set to nan below anyway
        warnings.simplefilter('ignore', RuntimeWarning)
        ref = np.nanmean(sub, axis=0) if len(members) else np.full(M.shape[1], np.nan)
    ref[counts < min_ref_controls] = np.nan
    return ref


def athens_offset(i, key, ref):
    """
    takes as input a participant, a scenario and a reference line and returns the mean
    |rspur - reference| over the rows where the reference exists
    """
    r = rows[(ids[i], key)]
    d = r['s'] - ref[r['b']]
    return float(np.nanmean(np.abs(d))) if np.isfinite(d).any() else np.nan


def path_offset(i, ref_x, ref_y):
    """
    takes as input a participant of crete and a reference path and returns the mean offset and the
    detrended sd of the signed shortest distance from each row of the urban low traffic scenario to the path,
    searching the path segments within path_window_m along the route of the row
    """
    r = rows[(ids[i], 'urban')]
    # keep the bins of the path that have a reference value
    valid = np.where(~np.isnan(ref_x) & ~np.isnan(ref_y))[0]
    if len(valid) < 2:
        return np.nan, np.nan
    P = np.column_stack([ref_x[valid], ref_y[valid]])
    # keep the rows within the path
    keep = (r['b'] >= valid[0]) & (r['b'] <= valid[-1]) & ~np.isnan(ref_x[np.clip(r['b'], 0, len(ref_x) - 1)])
    if keep.sum() < 2:
        return np.nan, np.nan
    pts = np.column_stack([r['x'][keep], r['y'][keep]])
    # the path segments around each row
    pos = np.searchsorted(valid, r['b'][keep])
    w = int(np.ceil(path_window_m / bin_m))
    K = np.clip(pos[:, None] + np.arange(-w, w)[None, :], 0, len(P) - 2)
    A, B = P[K], P[K + 1]
    AB = B - A
    AP = pts[:, None, :] - A
    # projection of each row on each segment and its distance
    L2 = (AB ** 2).sum(axis=2)
    tt = np.clip(np.where(L2 > 0, (AP * AB).sum(axis=2) / np.where(L2 > 0, L2, 1), 0), 0, 1)
    proj = A + tt[..., None] * AB
    dist = np.sqrt(((pts[:, None, :] - proj) ** 2).sum(axis=2))
    # the nearest segment, and on which side of it the row lies
    j = np.argmin(dist, axis=1)
    rr = np.arange(len(pts))
    side = np.sign(AB[rr, j, 0] * AP[rr, j, 1] - AB[rr, j, 1] * AP[rr, j, 0])
    signed = dist[rr, j] * np.where(side == 0, 1, side)
    return float(np.mean(np.abs(signed))), detrended_sd(r['t'][keep], signed)


def lateral_features(ref_ids, ref_y, targets, loo_ids):
    """
    takes as input the reference participants and their labels, the target participants and the
    controls to measure leave-one-out, and returns the lateral features of the targets with the
    reference lines built from the controls among the reference participants
    """
    out = fixed_lateral.loc[targets].copy()
    # the reference controls of each site
    ref_controls = [i for i, yy in zip(ref_ids, ref_y) if yy == 0]
    ath_c = [i for i in ref_controls if site[i] == 'NTU']
    hmu_c = [i for i in ref_controls if site[i] == 'HMU']
    # the reference lines with all reference controls
    full_ath = {key: reference(M_ath[key], ath_c) for key in tracks}
    full_x, full_y = reference(M_x, hmu_c), reference(M_y, hmu_c)
    loo = set(loo_ids)
    for i in targets:
        if site[i] == 'NTU':
            for key in tracks:
                ref = reference(M_ath[key], ath_c, leave_out=i) if i in loo else full_ath[key]
                out.loc[i, key + '_lateral_offset_mean'] = athens_offset(i, key, ref)
        else:
            if i in loo:
                rx, ry = reference(M_x, hmu_c, leave_out=i), reference(M_y, hmu_c, leave_out=i)
            else:
                rx, ry = full_x, full_y
            m, s = path_offset(i, rx, ry)
            out.loc[i, 'urban_lateral_offset_mean'] = m
            out.loc[i, 'urban_lateral_sd_detrended'] = s
    return out




"""
PREPROCESSING INSIDE A FOLD
"""


def preprocess(train_idx, test_idx, labels, calib_idx=()):
    """
    takes as input the training and test participants and the labels, and returns the features of
    the training and test participants (dataframes, feature_cols, missing values left as nan),
    fitted on the training participants only:
      1. the lateral features (references from the training controls, training controls leave-one-out)
      2. the site harmonisation: z = (x - mean of the training controls of the site) / sd of the same
    calib_idx: extra participants whose controls may serve as the reference of a site, used only
    by the leave-one-site-out check of 05, where the test site has no training controls
    """
    train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)
    # the reference participants and the controls measured leave-one-out
    ref_idx = np.concatenate([train_idx, np.asarray(calib_idx, dtype=int)])
    ref_lab = labels[ref_idx]
    loo = [i for i, yy in zip(ref_idx, ref_lab) if yy == 0]
    # the features of everyone: aggregated features and lateral features
    everyone = np.concatenate([train_idx, test_idx])
    latf = lateral_features(ref_idx, ref_lab, everyone, loo)
    F = pd.concat([X_static.loc[everyone], latf.loc[everyone]], axis=1)[feature_cols]
    # site harmonisation against the reference controls of each site
    Z = F.copy()
    for s in ['NTU', 'HMU']:
        ctrl = [i for i, yy in zip(ref_idx, ref_lab) if yy == 0 and site[i] == s]
        mu = F.loc[ctrl].mean()
        sd = F.loc[ctrl].std(ddof=1)
        # a feature that does not vary among the controls is scaled by all reference participants
        # of the site, or left unscaled
        alt = F.loc[[i for i in ref_idx if site[i] == s]].std(ddof=1)
        sd = sd.where(sd > 0, alt).where(lambda v: v > 0, 1.0).fillna(1.0)
        rows_s = [i for i in everyone if site[i] == s]
        Z.loc[rows_s] = (F.loc[rows_s] - mu) / sd
    return Z.loc[train_idx], Z.loc[test_idx]


def benjamini_hochberg(p):
    """
    takes as input the p values of a set of tests and returns their benjamini-hochberg false
    discovery rate (q)
    """
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(q, 1)
    return out


def mean_differences():
    """
    takes no input and returns the comparison of the mean of every feature between the control and
    the patient participants, within each site in the original units and for both sites together
    with the features harmonised against all controls of each site: the means and sds, the
    difference (patients - controls) with its 95% ci, the p of welch's t-test, and the
    benjamini-hochberg false discovery rate over the features of each site and of both sites
    """
    allidx = np.arange(n)
    # the features in the original units, with the lateral references from all controls (each
    # control leave-one-out), and the same features harmonised as for the spread
    loo = [i for i in allidx if y[i] == 0]
    F = pd.concat([X_static, lateral_features(allidx, y, allidx, loo).loc[allidx]], axis=1)[feature_cols]
    Z, _ = preprocess(allidx, np.array([], dtype=int), y)
    Z = Z.loc[allidx]
    out = []
    for scope, data, sel in [('NTU', F, site == 'NTU'), ('HMU', F, site == 'HMU'), ('both', Z, np.ones(n, dtype=bool))]:
        rows_scope = []
        for f in feature_cols:
            a = data.loc[sel & (y == 0), f].dropna().values
            b = data.loc[sel & (y == 1), f].dropna().values
            if len(a) < 2 or len(b) < 2:
                continue
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            se = np.sqrt(va + vb)
            if se == 0:
                continue
            # welch-satterthwaite degrees of freedom
            df_w = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
            d = b.mean() - a.mean()
            t = d / se
            half = stats.t.ppf(0.975, df_w) * se
            rows_scope.append({'simulator': scope, 'feature': f, 'controls': len(a), 'patients': len(b),
                               'mean_controls': a.mean(), 'sd_controls': a.std(ddof=1),
                               'mean_patients': b.mean(), 'sd_patients': b.std(ddof=1),
                               'difference': d, 'ci_low': d - half, 'ci_high': d + half,
                               't': t, 'df': df_w, 'p': 2 * stats.t.sf(abs(t), df_w)})
        rows_scope = pd.DataFrame(rows_scope)
        rows_scope['q_fdr'] = benjamini_hochberg(rows_scope['p'])
        out.append(rows_scope)
    return pd.concat(out, ignore_index=True)


# run the tests only when the script is run directly, and not with --report-only
if __name__ == '__main__' and not report_only:
    print('Results folder of 03:', results_dir)

    """
    HOMOGENEITY
    """
    # all participants, lateral references from all controls (each control leave-one-out), features
    # harmonised against all controls of the site, missing values set to the median (permdisp only),
    # permdisp: euclidean distance, distance to the spatial median of the group, 9,999 permutations,
    # overall and within each site, brown-forsythe per feature with benjamini-hochberg fdr
    from skbio import DistanceMatrix
    from skbio.stats.distance import permdisp
    from scipy.spatial.distance import pdist, squareform
    allidx = np.arange(n)
    Zall, _ = preprocess(allidx, np.array([], dtype=int), y)
    Zall = Zall.loc[allidx]
    Zfill = Zall.fillna(Zall.median())

    def spatial_median(P, iters=500):
        """
        takes as input the points of a group and returns their spatial median (weiszfeld's algorithm)
        """
        m = P.mean(axis=0)
        for _ in range(iters):
            d = np.sqrt(((P - m) ** 2).sum(axis=1))
            d = np.where(d < 1e-12, 1e-12, d)
            m_new = (P / d[:, None]).sum(axis=0) / (1 / d).sum()
            if np.sqrt(((m_new - m) ** 2).sum()) < 1e-10:
                break
            m = m_new
        return m

    # permdisp for all participants and within each site
    homog = []
    for scope in ['all', 'NTU', 'HMU']:
        sel = allidx if scope == 'all' else np.where(site == scope)[0]
        P = Zfill.loc[sel].values
        groups = np.where(y[sel] == 1, 'Patient', 'Control')
        dm = DistanceMatrix(squareform(pdist(P, 'euclidean')), ids=[str(i) for i in sel])
        res = permdisp(dm, groups, test='median', permutations=n_permdisp_permutations)
        # the mean distance of each group to its spatial median
        dist_c = np.sqrt(((P[groups == 'Control'] - spatial_median(P[groups == 'Control'])) ** 2).sum(axis=1))
        dist_p = np.sqrt(((P[groups == 'Patient'] - spatial_median(P[groups == 'Patient'])) ** 2).sum(axis=1))
        homog.append({'scope': scope, 'controls': int((groups == 'Control').sum()),
                      'patients': int((groups == 'Patient').sum()),
                      'mean_distance_controls': dist_c.mean(), 'mean_distance_patients': dist_p.mean(),
                      'F': res['test statistic'], 'p': res['p-value'], 'permutations': n_permdisp_permutations,
                      'patients_less_dispersed': bool(dist_p.mean() < dist_c.mean())})
    homog = pd.DataFrame(homog)
    print('\nPERMDISP (distance to the group spatial median)')
    print(homog.round(4).to_string(index=False))

    # brown-forsythe test of every feature
    bf = []
    for f in feature_cols:
        a = Zall.loc[y == 0, f].dropna()
        b = Zall.loc[y == 1, f].dropna()
        st, p = stats.levene(a, b, center='median')
        bf.append({'feature': f, 'sd_controls': a.std(), 'sd_patients': b.std(), 'W': st, 'p': p})
    bf = pd.DataFrame(bf)
    # benjamini-hochberg false discovery rate
    order = np.argsort(bf.p.values)
    q = bf.p.values[order] * len(bf) / (np.arange(len(bf)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    bf.loc[bf.index[order], 'q_fdr'] = np.minimum(q, 1)
    bf = bf.sort_values('p')
    print('\nBrown-Forsythe per feature: q < 0.05 for', int((bf.q_fdr < 0.05).sum()), 'of', len(bf), 'features')

    # welch's t-test of the mean of every feature, within each site and for both sites
    means = mean_differences()
    print('\nWelch per feature: q < 0.05 for', means.groupby('simulator')['q_fdr'].apply(lambda q: int((q < 0.05).sum())).to_dict())

    """
    SAVE RESULTS 
    """
    homog.to_csv(os.path.join(results_dir, 'homogeneity_permdisp.csv'), index=False)
    bf.to_csv(os.path.join(results_dir, 'homogeneity_brown_forsythe.csv'), index=False)
    means.to_csv(os.path.join(results_dir, 'mean_difference_welch.csv'), index=False)
    # save the run information: settings, versions, timing
    info = {'results_folder_of_03': results_dir, 'input': input_file,
            'permdisp_permutations': n_permdisp_permutations, 'switches': ' '.join(sys.argv[1:]) or 'none',
            'bin_m': bin_m, 'min_ref_controls': min_ref_controls, 'detrend_window_s': detrend_window_s,
            'python': sys.version.split()[0], 'platform': platform.platform(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'scipy': scipy.__version__, 'scikit-bio': skbio.__version__,
            'minutes': round((time.time() - start_time) / 60, 1)}
    pd.Series(info).to_csv(os.path.join(results_dir, 'run_info_dispersion.csv'), header=['value'], index_label='setting')
    print('\nSaved to', results_dir, '| total time', info['minutes'], 'min')


"""
EXCEL FILE
"""


def number_formats(sheet, table, first_row=2):
    """
    takes as input a sheet of an excel file, a table written in it and the row of its first values,
    and sets how its decimal numbers are shown, with 3 decimals and p values with 4, the stored
    values keep all their decimals (columns of whole numbers are left as they are)
    """
    for j, c in enumerate(table.columns, start=1):
        values = [v for v in table[c] if isinstance(v, float) and not np.isnan(v)]
        if not values or all(float(v).is_integer() for v in values):
            continue
        name = str(c).lower()
        shown = '0.0000' if name == 'p' or name.endswith(' p') or name.startswith(('p ', 'p_', 'q_')) else '0.000'
        for i in range(first_row, first_row + len(table)):
            if isinstance(sheet.cell(row=i, column=j).value, float):
                sheet.cell(row=i, column=j).number_format = shown


def save_excel(tables, path, folder, notes):
    """
    takes as input a dictionary of tables, the path of the excel file, the results folder and the
    notes, and saves every table in its own sheet, with a sheet of notes (folder, run information
    and notes)
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    info = pd.read_csv(os.path.join(folder, 'run_info.csv'), index_col=0)['value']
    # the run information of this step, if it was run by this script
    disp_info_file = os.path.join(folder, 'run_info_dispersion.csv')
    if os.path.isfile(disp_info_file):
        disp_info = pd.read_csv(disp_info_file, index_col=0)['value']
        info = pd.concat([info, disp_info.rename(lambda k: 'dispersion: ' + k)])
    with pd.ExcelWriter(path, engine='openpyxl') as xl:
        for name, t in tables.items():
            if len(t):
                t.to_excel(xl, sheet_name=name, index=False)
                number_formats(xl.sheets[name], t)
        pd.DataFrame([['folder', os.path.basename(os.path.normpath(folder))]] + [[k, v] for k, v in info.items()]
                     + [['', '']] + notes, columns=['item', 'value']).to_excel(xl, sheet_name='notes', index=False)
    print('Saved', path)


if __name__ == '__main__':
    # name the excel file after the analysis: 06_dispersion.xlsx for the main analysis, with
    # _headway15s for the sensitivity analysis
    suffix = str(info03['input']).replace('aggregated_data', '').replace('.csv', '')
    excel_path = os.path.join('excel', '06_dispersion' + suffix + '.xlsx')

    # the tests, as saved (the brown-forsythe tests only if they were saved)
    homog = pd.read_csv(os.path.join(results_dir, 'homogeneity_permdisp.csv'))
    bf_file = os.path.join(results_dir, 'homogeneity_brown_forsythe.csv')
    bf = pd.read_csv(bf_file) if os.path.isfile(bf_file) else pd.DataFrame()
    # the comparison of the means, as saved, or calculated now for an earlier run (it has no random part)
    means_file = os.path.join(results_dir, 'mean_difference_welch.csv')
    means = pd.read_csv(means_file) if os.path.isfile(means_file) else mean_differences()
    notes = [['permdisp', 'Distance of every control participant to the spatial median of the control participants, and '
                          'of every patient participant to that of the patient participants, on the 34 harmonized features '
                          '(Euclidean), compared between the control and the patient participants with 9,999 permutations, '
                          'for all participants and within each simulator. The p value is a Monte Carlo estimate and varies '
                          'slightly between runs.'],
             ['brown_forsythe', 'Brown-Forsythe test of the spread of each feature, with the Benjamini-Hochberg false '
                                'discovery rate (q).'],
             ['mean_difference', 'Mean and SD of every feature for the control and the patient participants, within each '
                                 'simulator in the original units (NTUA and HMU) and for both simulators together with the '
                                 'features standardized against all control participants of each simulator (both), with the '
                                 'lateral features calculated as for the spread. Difference = patients - controls, with its '
                                 '95% CI and the p of Welch\'s t-test (two-sided), and the Benjamini-Hochberg false discovery '
                                 'rate (q) over the features of NTUA, of HMU and of both simulators separately.']]
    # the simulators named as in the manuscript
    homog['scope'] = homog['scope'].replace({'NTU': 'NTUA'})
    means['simulator'] = means['simulator'].replace({'NTU': 'NTUA'})
    save_excel({'permdisp': homog, 'brown_forsythe': bf, 'mean_difference': means}, excel_path, results_dir, notes)
    print(homog.round(4).to_string(index=False))
