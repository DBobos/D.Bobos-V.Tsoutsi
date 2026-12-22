#  5: checks of the simulator (site) effect in the aggregated analysis
#   - site check: in every outer fold (the same folds), can the features still tell the two
#     simulators apart, within each class, with and without the harmonisation
#   - within-site results: the out-of-fold predictions, split by simulator
#   - leave-one-site-out: train and tune on one simulator, test on the other
# the data, preprocessing, models and tuning are the same code as in 03_aggregated_cv.py
# input: aggregated_data.csv or aggregated_data_headway15s.csv 
#        lateral_data.csv, fold_metrics.csv and predictions_out_of_fold.csv 
# output: to the results folder : site_check_folds.csv, site_check_summary.csv,
#         within_site_by_repeat.csv, within_site_summary.csv, leave_one_site_out.csv, 
#         run_info_simulator.csv and the excel file excel/05_simulator....xlsx

# import libraries
import os
import sys
import time
import glob
import itertools
import platform
import warnings
import pandas as pd
import numpy as np
import scipy
from scipy import stats
import sklearn
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, recall_score, f1_score, roc_auc_score, \
    matthews_corrcoef, average_precision_score, accuracy_score
import imblearn
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
import joblib
from joblib import Parallel, delayed


"""
SETTINGS
"""
# define the input file:
# main analysis: 'aggregated_data.csv' (following within 5 s)
# sensitivity analysis: 'aggregated_data_headway15s.csv' (following within 15 s)
input_file = 'aggregated_data.csv'


# define the random seed, the number of folds (outer and inner), the outer repeats 
#  cores to use 
random_seed = 10
n_splits = 5
n_jobs = 8

# leave-one-site-out: the imbalance handling of the models 
loso_strategy = 'class_weight'

# define the settings of the lateral features: distance bins (m), least number of controls behind
# a reference value, rolling-median window (s) for the detrended sd, and search window along the
# route (m) for the crete urban low traffic path
bin_m = 5.0
min_ref_controls = 3
detrend_window_s = 10
path_window_m = 40.0

# optional switch for the sensitivity analysis
#   %run 03_aggregated_cv.py --headway15 for   following within 15 s
if '--headway15' in sys.argv:
    input_file = 'aggregated_data_headway15s.csv'

# optional switch to make only the excel file 
# run, without running the analysis again:
#   %run 05_aggregated_simulator.py --report-only results_*file name*
report_only = '--report-only' in sys.argv

# add to the results folder: the newest one with the same settings, or a
# folder given on the command line, e.g. %run 05_aggregated_simulator.py results_*file name*
label = input_file.replace('.csv', '')
given = [a for a in sys.argv[1:] if not a.startswith('--')]
found = sorted(f for f in glob.glob('results_03_' + label + '_2*') if os.path.isfile(os.path.join(f, 'summary_metrics.csv')))
results_dir = given[0] if given else (found[-1] if found else None)
if results_dir is None or not os.path.isfile(os.path.join(results_dir, 'run_info.csv')):
    raise SystemExit('No results folder of 03_aggregated_cv.py for ' + label + ': run 03 first')
# the settings of that run must be the ones above, so that the folds and the data are the same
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


def impute_median(X_train, X_test):
    """
    takes as input the training and test features and returns them with the missing values
    replaced by the median of the training fold (for the models that cannot use missing values)
    """
    med = X_train.median()
    return X_train.fillna(med).fillna(0.0), X_test.fillna(med).fillna(0.0)


"""
MODELS AND TUNING GRIDS
"""
# the grids run from simple to complex, and a tie in inner balanced accuracy goes to the simpler
# setting: the reason for each range is written to tuning_grids.csv
grids = {
    'DT': {'max_depth': [2, 3, 4, 5], 'min_samples_leaf': [6, 4, 2]},
    'RF': {'max_depth': [2, 4, None], 'min_samples_leaf': [3, 1]},
    'SVC': {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 0.01, 0.1]},
    'LR': {'C': [0.01, 0.1, 1, 10, 100]},
}
smote_grid = {'smote_k_neighbors': [3, 5]}
grid_reasons = [
    ['DT', 'max_depth', '2, 3, 4, 5', 'About 57 training participants per fold: deeper trees memorize them.'],
    ['DT', 'min_samples_leaf', '6, 4, 2', 'At least 2 participants per leaf, larger leaves smooth the tree.'],
    ['DT', 'criterion', 'gini (fixed)', 'Gini impurity.'],
    ['RF', 'n_estimators', '300 (fixed)', 'More trees only stabilize the vote, and 300 is enough for the 34 features.'],
    ['RF', 'max_features', 'sqrt (fixed)', 'Standard for classification forests.'],
    ['RF', 'max_depth', '2, 4, None', 'Shallow to fully grown trees.'],
    ['RF', 'min_samples_leaf', '3, 1', 'Leaf size limits overfitting with few participants.'],
    ['SVC', 'kernel', 'rbf (fixed)', 'Radial Basis Function.'],
    ['SVC', 'C', '0.1, 1, 10, 100', 'Strong to weak regularization on a log scale.'],
    ['SVC', 'gamma', 'scale, 0.01, 0.1', 'scale = 1 / (features x variance), and 0.01 and 0.1 around it for the 34 standardized features.'],
    ['LR', 'penalty', 'l2 (fixed)', 'Ridge logistic regression, the linear baseline.'],
    ['LR', 'C', '0.01, 0.1, 1, 10, 100', 'Strong to weak regularization on a log scale.'],
    ['SMOTE-ENN', 'smote_k_neighbors', '3, 5', 'Patients in a training fold of about 57: 5 is the default, 3 for the smaller numbers of participants of each simulator.'],
    ['SMOTE-ENN', 'enn n_neighbors', '3 (fixed)', 'imbalanced-learn default.'],
    ['all', 'inner scoring', 'balanced accuracy', 'Insensitive to the 39/71 class ratio.'],
    ['all', 'inner CV', 'stratified 5-fold by site x class', 'Same scheme as the outer folds.'],
]

# define the ways of handling the class imbalance and the models
strategies = ['none', 'class_weight', 'smoteenn']
models = ['DT', 'RF', 'SVC', 'LR']


def param_list(model, strategy):
    """
    takes as input a model and a strategy and returns every combination of the grid, in order
    from simple to complex
    """
    g = dict(grids[model])
    if strategy == 'smoteenn':
        g.update(smote_grid)
    keys = list(g.keys())
    return [dict(zip(keys, v)) for v in itertools.product(*[g[k] for k in keys])]


def make_model(model, strategy, params):
    """
    takes as input a model, a strategy and the settings and returns the classifier
    """
    cw = 'balanced' if strategy == 'class_weight' else None
    p = {k: v for k, v in params.items() if not k.startswith('smote')}
    if model == 'DT':
        return DecisionTreeClassifier(criterion='gini', class_weight=cw, random_state=random_seed, **p)
    if model == 'RF':
        return RandomForestClassifier(n_estimators=300, max_features='sqrt', class_weight=cw,
                                      random_state=random_seed, n_jobs=1, **p)
    if model == 'SVC':
        return SVC(kernel='rbf', class_weight=cw, random_state=random_seed, **p)
    if model == 'LR':
        return LogisticRegression(penalty='l2', class_weight=cw, solver='lbfgs', max_iter=5000, **p)


def needs_imputation(model, strategy):
    """
    takes as input a model and a strategy and returns whether the missing values must be imputed
    (the trees use missing values directly with scikit-learn >= 1.4, and svc, lr and smote-enn cannot)
    """
    return model in ['SVC', 'LR'] or strategy == 'smoteenn'


def fit_predict(model, strategy, params, X_train, y_train, X_test):
    """
    takes as input a model, a strategy, the settings and the training and test data, fits the model
    on the training participants and returns the fitted model, the test scores, the test
    predictions, the training predictions, the test features used, and whether smote-enn left only
    one class (then the pipeline can only predict that class, and does: a constant prediction)
    """
    # impute the missing values if needed
    if needs_imputation(model, strategy):
        X_train, X_test = impute_median(X_train, X_test)
    Xt, yt = X_train.values, y_train
    # resample the training participants with smote-enn
    if strategy == 'smoteenn':
        k = min(params['smote_k_neighbors'], int(np.bincount(yt).min()) - 1)
        sampler = SMOTEENN(smote=SMOTE(k_neighbors=max(k, 1), random_state=random_seed), random_state=random_seed)
        Xt, yt = sampler.fit_resample(Xt, yt)
    # fit the model (a constant prediction if only one class is left)
    single_class = len(np.unique(yt)) < 2
    if single_class:
        clf = DummyClassifier(strategy='most_frequent')
        clf.fit(Xt, yt)
        score = np.full(len(X_test), float(yt[0]))
    else:
        clf = make_model(model, strategy, params)
        clf.fit(Xt, yt)
        if model != 'SVC':
            score = clf.predict_proba(X_test.values)[:, 1]
        else:
            score = clf.decision_function(X_test.values)
    return clf, score, clf.predict(X_test.values), clf.predict(X_train.values), X_test, single_class


"""
METRICS
"""


def metrics(y_true, y_pred, score):
    """
    takes as input the true classes, the predictions and the scores of the participants and
    returns the participant-level metrics (patients are the positive class)
    """
    out = {'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
           'sensitivity': recall_score(y_true, y_pred, pos_label=1, zero_division=0),
           'specificity': recall_score(y_true, y_pred, pos_label=0, zero_division=0),
           'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
           'mcc': matthews_corrcoef(y_true, y_pred),
           'accuracy': accuracy_score(y_true, y_pred)}
    if len(np.unique(y_true)) == 2 and score is not None and len(np.unique(score)) > 1:
        out['roc_auc'] = roc_auc_score(y_true, score)
        out['pr_auc'] = average_precision_score(y_true, score)
    else:
        out['roc_auc'] = 0.5 if score is not None else np.nan
        out['pr_auc'] = float(np.mean(y_true)) if score is not None else np.nan
    return out


# define the metrics to summarise
metric_names = ['balanced_accuracy', 'sensitivity', 'specificity', 'macro_f1', 'roc_auc', 'mcc', 'pr_auc', 'accuracy']


"""
NESTED CROSS-VALIDATION 
"""


def outer_splits(labels, repeats, seed=random_seed):
    """
    takes as input the labels, the number of repeats and a seed and returns the outer folds
    (repeat, fold, training and test participants), stratified by site and class, the same for
    every model
    """
    strata = np.array([s + '_' + str(v) for s, v in zip(site, labels)])
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=repeats, random_state=seed)
    return [(k // n_splits, k % n_splits, tr, te) for k, (tr, te) in enumerate(rskf.split(np.zeros(n), strata))]


def tune(train_idx, labels, model_list, strategy_list, seed):
    """
    takes as input the training participants, the labels, the models, the strategies and a seed,
    and returns the best setting of every model and strategy from an inner stratified 5-fold on the
    training participants: every inner fold is preprocessed once, then every model, strategy and
    setting is scored by balanced accuracy
    """
    strata = np.array([site[i] + '_' + str(labels[i]) for i in train_idx])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = {}
    for in_tr, in_va in skf.split(np.zeros(len(train_idx)), strata):
        tr, va = train_idx[in_tr], train_idx[in_va]
        X_tr, X_va = preprocess(tr, va, labels)
        for model in model_list:
            for strategy in strategy_list:
                for k, params in enumerate(param_list(model, strategy)):
                    _, _, pred, _, _, _ = fit_predict(model, strategy, params, X_tr, labels[tr], X_va)
                    scores.setdefault((model, strategy, k), []).append(balanced_accuracy_score(labels[va], pred))
    # choose the setting with the best mean score (the first maximum is the simplest setting)
    best = {}
    for model in model_list:
        for strategy in strategy_list:
            means = [np.mean(scores[(model, strategy, k)]) for k in range(len(param_list(model, strategy)))]
            k = int(np.argmax(means))
            best[(model, strategy)] = (param_list(model, strategy)[k], means[k])
    return best


def site_check_fold(rep, fold, train_idx, test_idx, labels):
    """
    takes as input one outer fold and the labels, and returns whether the features can still
    tell the sites apart within each class: a random forest learns the site from the training
    participants of one class and predicts the site of the test participants of that class, with
    and without the harmonisation
    """
    seed = random_seed + 1000 * rep + fold
    # the harmonised features of the fold, and the features before harmonisation
    X_tr, X_te = preprocess(train_idx, test_idx, labels)
    y_tr, y_te = labels[train_idx], labels[test_idx]
    sitecheck = []
    raw_tr = pd.concat([X_static, fixed_lateral], axis=1).loc[train_idx]
    raw_te = pd.concat([X_static, fixed_lateral], axis=1).loc[test_idx]
    for cls, cname in [(0, 'controls'), (1, 'patients')]:
        for version, (A, B) in [('harmonised', (X_tr, X_te)), ('not harmonised', (raw_tr, raw_te))]:
            a = y_tr == cls
            b = y_te == cls
            # predict the site (HMU = 1) of the participants of the class
            rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1, class_weight='balanced')
            rf.fit(A.values[a], (site[train_idx][a] == 'HMU').astype(int))
            p = rf.predict(B.values[b])
            sitecheck.append({'repeat': rep, 'fold': fold, 'group': cname, 'features': version,
                              'site_balanced_accuracy': balanced_accuracy_score((site[test_idx][b] == 'HMU').astype(int), p)})
    return sitecheck


def corrected_ci(values, n_train, n_test):
    """
    takes as input the values of the outer folds of repeated cv and the training and test sizes,
    and returns the mean and the 95% ci with the nadeau-bengio correction for the overlap between
    training sets: var x (1/J + n_test/n_train)
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    J = len(v)
    m = v.mean()
    se = np.sqrt((1.0 / J + n_test / n_train) * v.var(ddof=1))
    t = stats.t.ppf(0.975, J - 1)
    return m, m - t * se, m + t * se


# run the analysis only when the script is run directly, needed for the parallel processing on
# windows, and not with --report-only
if __name__ == '__main__' and not report_only:
    print('Results folder of 03:', results_dir)
    # the outer folds of 03: the same seed, and the number of repeats of that run
    n_repeats = int(pd.read_csv(os.path.join(results_dir, 'fold_metrics.csv'))['repeat'].max()) + 1
    splits = outer_splits(y, n_repeats)
    n_test = n / n_splits
    n_train = n - n_test

    """
    SITE CHECK
    """
    # run the site check of every outer fold in parallel
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(site_check_fold)(rep, fold, tr, te, y) for rep, fold, tr, te in splits)
    sitecheck = pd.DataFrame([r for o in out for r in o])
    print('Site check over', len(splits), 'outer folds took', round((time.time() - t0) / 60, 1), 'min')
    # mean and corrected 95% ci over the folds
    site_summary = []
    for (grp, version), g in sitecheck.groupby(['group', 'features'], sort=False):
        m, lo, hi = corrected_ci(g.site_balanced_accuracy, n_train, n_test)
        site_summary.append({'group': grp, 'features': version, 'site_balanced_accuracy': m, 'ci_low': lo,
                             'ci_high': hi, 'chance': 0.5})
    site_summary = pd.DataFrame(site_summary)
    print('\nSite check: predicting the site from the features, within each class (0.5 = cannot tell)')
    print(site_summary.round(3).to_string(index=False))

    """
    WITHIN-SITE RESULTS
    """
    # the out-of-fold predictions of each repeat , split by site, mean and 2.5-97.5
    # percentiles over the repeats
    predictions = pd.read_csv(os.path.join(results_dir, 'predictions_out_of_fold.csv'))
    within = []
    for (model, strategy, rep, s), g in predictions.groupby(['model', 'strategy', 'repeat', 'site'], sort=False):
        within.append({'model': model, 'strategy': strategy, 'repeat': rep, 'site': s,
                       **metrics(g.true.values, g.pred.values, g.score.values)})
    within = pd.DataFrame(within)
    within_summary = within.groupby(['model', 'strategy', 'site'], sort=False)[metric_names].agg(
        ['mean', lambda v: np.percentile(v, 2.5), lambda v: np.percentile(v, 97.5)])
    within_summary.columns = [a + ('' if b == 'mean' else ('_p2.5' if b == '<lambda_0>' else '_p97.5')) for a, b in within_summary.columns]
    within_summary = within_summary.reset_index()

    """
    LEAVE-ONE-SITE-OUT
    """
    # train and tune on one site, test on the other, the features of the test site are expressed
    # against its own controls (as a new simulator would be calibrated with healthy drivers), each
    # test participant against those controls without themselves (leave-one-out calibration), no
    # test participant is used for training or tuning, 95% ci by bootstrap over the test
    # participants (2,000 resamples)
    loso = []
    for train_site in ['NTU', 'HMU']:
        tr = np.where(site == train_site)[0]
        te = np.where(site != train_site)[0]
        calib = [i for i in te if y[i] == 0]
        best = tune(tr, y, models, [loso_strategy], random_seed)
        X_tr, _ = preprocess(tr, te, y, calib_idx=calib)
        # each test participant against the controls of the test site without themselves
        X_te = pd.concat([preprocess(tr, te, y, calib_idx=[c for c in calib if c != i])[1].loc[[i]] for i in te])
        for model in models:
            params, inner = best[(model, loso_strategy)]
            _, score, pred, _, _, _ = fit_predict(model, loso_strategy, params, X_tr, y[tr], X_te)
            m = metrics(y[te], pred, score)
            # bootstrap the test participants for the 95% ci of the balanced accuracy
            rng = np.random.RandomState(random_seed)
            boots = []
            for _ in range(2000):
                b = rng.randint(0, len(te), len(te))
                if len(np.unique(y[te][b])) == 2:
                    boots.append(balanced_accuracy_score(y[te][b], pred[b]))
            loso.append({'train_site': train_site, 'test_site': 'HMU' if train_site == 'NTU' else 'NTU',
                         'model': model, 'strategy': loso_strategy, 'chosen': str(params), **m,
                         'balanced_accuracy_ci_low': np.percentile(boots, 2.5),
                         'balanced_accuracy_ci_high': np.percentile(boots, 97.5)})
    loso = pd.DataFrame(loso)
    print('\nLeave-one-site-out')
    print(loso[['train_site', 'test_site', 'model', 'balanced_accuracy', 'balanced_accuracy_ci_low',
                'balanced_accuracy_ci_high', 'roc_auc']].round(3).to_string(index=False))

    """
    SAVE RESULTS into the results folder 
    """
    def save(d, name):
        """
        takes as input a dataframe and a file name and saves the dataframe in the results folder
        """
        if isinstance(d, pd.DataFrame) and len(d):
            d.to_csv(os.path.join(results_dir, name), index=False)

    save(sitecheck, 'site_check_folds.csv')
    save(site_summary, 'site_check_summary.csv')
    save(within, 'within_site_by_repeat.csv')
    save(within_summary, 'within_site_summary.csv')
    save(loso, 'leave_one_site_out.csv')
    # save the run information: settings, versions, timing
    info = {'results_folder_of_03': results_dir, 'input': input_file,
            'seed': random_seed, 'outer': str(n_repeats) + ' x ' + str(n_splits) + '-fold', 'loso_strategy': loso_strategy,
            'switches': ' '.join(sys.argv[1:]) or 'none',
            'python': sys.version.split()[0], 'platform': platform.platform(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'scipy': scipy.__version__, 'scikit-learn': sklearn.__version__,
            'imbalanced-learn': imblearn.__version__, 'joblib': joblib.__version__,
            'minutes': round((time.time() - start_time) / 60, 1)}
    pd.Series(info).to_csv(os.path.join(results_dir, 'run_info_simulator.csv'), header=['value'], index_label='setting')
    print('\nSaved to', results_dir, '| total time', info['minutes'], 'min')


"""
EXCEL FILE
"""
# define the names of the models and the strategies in the tables
model_names = {'DT': 'Decision tree', 'RF': 'Random forest', 'SVC': 'SVC (RBF)', 'LR': 'Logistic regression',
               'majority': 'Majority class', 'site_only': 'Site only'}
strategy_names = {'none': 'no imbalance handling', 'class_weight': 'class weights', 'smoteenn': 'SMOTE-ENN'}
nice_metric_names = {'balanced_accuracy': 'Balanced accuracy', 'sensitivity': 'Sensitivity', 'specificity': 'Specificity',
                     'roc_auc': 'ROC-AUC'}


def config_label(row):
    """
    takes as input a row of a results table and returns the readable name of the configuration
    """
    name = model_names.get(row['model'], row['model'])
    if row['strategy'] != '-':
        name += ', ' + strategy_names.get(row['strategy'], row['strategy'])
    return name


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
    sim_info_file = os.path.join(folder, 'run_info_simulator.csv')
    if os.path.isfile(sim_info_file):
        sim_info = pd.read_csv(sim_info_file, index_col=0)['value']
        info = pd.concat([info, sim_info.rename(lambda k: 'simulator checks: ' + k)])
    with pd.ExcelWriter(path, engine='openpyxl') as xl:
        for name, t in tables.items():
            if len(t):
                t.to_excel(xl, sheet_name=name, index=False)
                number_formats(xl.sheets[name], t)
        pd.DataFrame([['folder', os.path.basename(os.path.normpath(folder))]] + [[k, v] for k, v in info.items()]
                     + [['', '']] + notes, columns=['item', 'value']).to_excel(xl, sheet_name='notes', index=False)
    print('Saved', path)


if __name__ == '__main__':
    # name the excel file after the analysis: 05_simulator.xlsx for the main analysis, with
    # _headway15s for the sensitivity analysis
    suffix = str(info03['input']).replace('aggregated_data', '').replace('.csv', '')
    excel_path = os.path.join('excel', '05_simulator' + suffix + '.xlsx')

    # the site check and the leave-one-site-out results, as saved
    site_summary = pd.read_csv(os.path.join(results_dir, 'site_check_summary.csv'))
    loso = pd.read_csv(os.path.join(results_dir, 'leave_one_site_out.csv'))

    # exact test of every leave-one-site-out result against chance: the confusion counts of the
    # test simulator (from the sensitivity and specificity over its patients and controls), a
    # one-sided fisher exact test (patients classified as patients more often than controls are)
    # and its bonferroni correction for the number of results (4 models x 2 directions)
    n_test = {s: {'patients': int(((site == s) & (y == 1)).sum()), 'controls': int(((site == s) & (y == 0)).sum())}
              for s in ['NTU', 'HMU']}
    loso['tp'] = [int(round(se * n_test[s]['patients'])) for se, s in zip(loso.sensitivity, loso.test_site)]
    loso['fn'] = [n_test[s]['patients'] - tp for tp, s in zip(loso.tp, loso.test_site)]
    loso['tn'] = [int(round(sp * n_test[s]['controls'])) for sp, s in zip(loso.specificity, loso.test_site)]
    loso['fp'] = [n_test[s]['controls'] - tn for tn, s in zip(loso.tn, loso.test_site)]
    loso['fisher_p'] = [stats.fisher_exact([[a, b], [c, d]], alternative='greater')[1]
                        for a, b, c, d in zip(loso.tp, loso.fn, loso.fp, loso.tn)]
    loso['fisher_p_bonferroni'] = np.minimum(1.0, loso['fisher_p'] * len(loso))

    # the results within each simulator: the predictions of the pooled models split by simulator,
    # mean and 2.5th and 97.5th percentile of the repeats, with the sites named as in the manuscript
    ws = pd.read_csv(os.path.join(results_dir, 'within_site_summary.csv'))
    ws['Configuration'] = ws.apply(config_label, axis=1)
    within = ws[['Configuration', 'site']].rename(columns={'site': 'Simulator'}).copy()
    within['Simulator'] = within['Simulator'].map({'NTU': 'NTUA', 'HMU': 'HMU'})
    for m in ['balanced_accuracy', 'sensitivity', 'specificity', 'roc_auc']:
        within[nice_metric_names[m]] = ws[m]
        within[nice_metric_names[m] + ' 2.5th percentile'] = ws[m + '_p2.5']
        within[nice_metric_names[m] + ' 97.5th percentile'] = ws[m + '_p97.5']

    notes = [['site_check', 'A random forest predicts the simulator from the features of the training participants, '
                            'separately for the control and the patient participants, in every outer fold of 03, with and '
                            'without the harmonization, and 0.5 = the simulators cannot be told apart. Mean and corrected '
                            '95% CI over the folds.'],
             ['within_site', 'The pooled models\' predictions split by simulator: mean, and 2.5th and 97.5th percentile '
                             'of the repeat values.'],
             ['leave_one_site_out', 'Trained and tuned on one simulator, tested on the other (test simulator harmonized '
                                    'against its own controls, leave-one-out), and 95% CI by bootstrap over the test '
                                    'participants (2,000 resamples). tp, fn, tn, fp = patients classified as '
                                    'patients and as controls, controls classified as controls and as patients, '
                                    'fisher_p = one-sided Fisher exact test of the predictions against chance, and '
                                    'fisher_p_bonferroni = fisher_p times the 8 results (at most 1).']]
    # the simulators, the participants and the features named as in the manuscript
    site_summary = site_summary.rename(columns={'group': 'participants'})
    site_summary['features'] = site_summary['features'].replace({'harmonised': 'harmonized', 'not harmonised': 'not harmonized'})
    loso_table = loso.copy()
    loso_table[['train_site', 'test_site']] = loso_table[['train_site', 'test_site']].replace({'NTU': 'NTUA'})
    save_excel({'site_check': site_summary, 'within_site': within, 'leave_one_site_out': loso_table}, excel_path, results_dir, notes)
    print(within.to_string(index=False))
    print(loso[['train_site', 'test_site', 'model', 'balanced_accuracy', 'tp', 'fn', 'tn', 'fp', 'fisher_p',
                'fisher_p_bonferroni']].round(4).to_string(index=False))
