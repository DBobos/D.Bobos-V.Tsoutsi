# 3: classification of controls and patients from the aggregated driving features of both
# simulators, validated with repeated nested cross-validation
#   - 5 folds repeated 20 times (100 outer folds), stratified by site and class, the same folds for
#     every model
#   - inside every fold, with the training participants only: the lateral features (reference lines
#     from the training controls), the site harmonisation, z = (x - mean of the training controls of
#     the site) / sd of the same, median imputation for the models that cannot use missing values,
#     and the tuning of the hyperparameters with an inner 5-fold, scored by balanced accuracy
#   - models: decision tree, random forest, svc (rbf) and l2 logistic regression, with class
#     imbalance handled three ways (none, class weights, smote-enn), and the majority class and
#     site only baselines
#   - participant-level metrics with corrected 95% ci, corrected t-tests, the exact binomial test
#     and the stability of the feature importance across the folds, with the corrected 95% ci of
#     the permutation importance

# input: aggregated_data.csv,  aggregated_data_headway15s.csv and lateral_data.csv 
#        
# output: in a results folder (results_03_...) with one csv per table, and the excel file
#         excel/03_aggregated....xlsx


# import libraries
import os
import sys
import time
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
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, recall_score, f1_score, roc_auc_score, \
    matthews_corrcoef, average_precision_score, accuracy_score, precision_recall_fscore_support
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
n_repeats = 20
n_jobs = 8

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
report_only = sys.argv[sys.argv.index('--report-only') + 1] if '--report-only' in sys.argv else None

# define and make a new results folder, named after the settings and the start time
label = input_file.replace('.csv', '')
output_dir = os.path.join(os.getcwd(), 'results_03_' + label + '_' + time.strftime('%Y%m%d_%H%M'))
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
# athens (NTU) and crete (HMU): it is never a model input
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
        # bins without any control give 'mean of empty slice', set to nan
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
    by the leave-one-site-out check where the test site has no training controls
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
    replaced by the median of the training fold for the models that cannot use missing values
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
    one class (then the pipeline can only predict that class, and does a constant prediction)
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


def run_fold(rep, fold, train_idx, test_idx, labels, model_list=models, strategy_list=strategies):
    """
    takes as input one outer fold and the labels, tunes the models, refits them on all the training
    participants, evaluates them on the test participants and returns the metrics, the
    predictions, the tuning and the feature importance of the fold
    """
    seed = random_seed + 1000 * rep + fold
    best = tune(train_idx, labels, model_list, strategy_list, seed)
    X_tr, X_te = preprocess(train_idx, test_idx, labels)
    y_tr, y_te = labels[train_idx], labels[test_idx]
    res, preds, tuning, importance = [], [], [], []
    for model in model_list:
        for strategy in strategy_list:
            params, inner = best[(model, strategy)]
            clf, score, pred, pred_tr, X_te_used, single = fit_predict(model, strategy, params, X_tr, y_tr, X_te)
            m = metrics(y_te, pred, score)
            res.append({'repeat': rep, 'fold': fold, 'model': model, 'strategy': strategy, **m,
                        'train_balanced_accuracy': balanced_accuracy_score(y_tr, pred_tr)})
            tuning.append({'repeat': rep, 'fold': fold, 'model': model, 'strategy': strategy,
                           'chosen': str(params), 'inner_cv_balanced_accuracy': inner,
                           'outer_train_balanced_accuracy': balanced_accuracy_score(y_tr, pred_tr),
                           'outer_test_balanced_accuracy': m['balanced_accuracy'],
                           'smoteenn_left_one_class': single})
            for i, s, p in zip(test_idx, score, pred):
                preds.append({'repeat': rep, 'fold': fold, 'model': model, 'strategy': strategy,
                              'contestant': ids[i], 'site': site[i], 'true': labels[i], 'score': s, 'pred': p})
            # feature importance of the random forest with class weights
            if model == 'RF' and strategy == 'class_weight' and not single:
                pi = permutation_importance(clf, X_te_used.values, y_te, scoring='balanced_accuracy',
                                            n_repeats=20, random_state=seed, n_jobs=1)
                for f, imp, pim in zip(feature_cols, clf.feature_importances_, pi.importances_mean):
                    importance.append({'repeat': rep, 'fold': fold, 'feature': f,
                                       'impurity_importance': imp, 'permutation_importance': pim})
    # the majority class and site only baselines
    majority = int(np.bincount(y_tr).argmax())
    site_major = {s: int(np.bincount(y_tr[site[train_idx] == s], minlength=2).argmax()) for s in ['NTU', 'HMU']}
    for name, pred, score in [('majority', np.full(len(test_idx), majority), np.full(len(test_idx), 0.5)),
                              ('site_only', np.array([site_major[site[i]] for i in test_idx]),
                               np.array([np.mean(y_tr[site[train_idx] == site[i]]) for i in test_idx]))]:
        m = metrics(y_te, pred, score)
        res.append({'repeat': rep, 'fold': fold, 'model': name, 'strategy': '-', **m,
                    'train_balanced_accuracy': np.nan})
        for i, s, p in zip(test_idx, score, pred):
            preds.append({'repeat': rep, 'fold': fold, 'model': name, 'strategy': '-',
                          'contestant': ids[i], 'site': site[i], 'true': labels[i], 'score': s, 'pred': p})
    return res, preds, tuning, importance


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


def corrected_ttest(a, b, n_train, n_test):
    """
    takes as input the values of two models over the same outer folds and the training and test
    sizes, and returns the mean difference, t and p of the nadeau-bengio corrected resampled
    t-test (two-sided)
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    J = len(d)
    se = np.sqrt((1.0 / J + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else 0.0
    return d.mean(), t, 2 * stats.t.sf(abs(t), J - 1)


def importance_summary(importance, n_train, n_test):
    """
    takes as input the feature importance of every outer fold and the training and test sizes, and
    returns the summary of every feature (mean, sd, mean rank and share of folds among the ten most
    important, and for the permutation importance the corrected 95% ci of the mean and the p of the
    corrected t-test against zero) and kendall's W of the rankings of each kind of importance
    """
    imp_summary = []
    W = {}
    for kind in ['impurity_importance', 'permutation_importance']:
        R = importance.pivot_table(index=['repeat', 'fold'], columns='feature', values=kind)
        ranks = R.rank(axis=1, ascending=False)
        top10 = (ranks <= 10).mean()
        m_ = len(R)
        k_ = R.shape[1]
        S = ((ranks.sum() - ranks.sum().mean()) ** 2).sum()
        W[kind] = 12 * S / (m_ ** 2 * (k_ ** 3 - k_))
        for f in R.columns:
            row = {'importance': kind, 'feature': f, 'mean': R[f].mean(), 'sd': R[f].std(),
                   'mean_rank': ranks[f].mean(), 'share_of_folds_in_top10': top10[f]}
            # the permutation importance is measured on the test participants, so its mean is tested
            # against zero (the impurity importance is measured on the training participants and is
            # always positive)
            if kind == 'permutation_importance':
                _, row['ci_low'], row['ci_high'] = corrected_ci(R[f], n_train, n_test)
                row['p'] = corrected_ttest(R[f], np.zeros(len(R)), n_train, n_test)[2]
            imp_summary.append(row)
    imp_summary = pd.DataFrame(imp_summary).sort_values(['importance', 'mean_rank'])
    return imp_summary, W


# run the analysis only when the script is run directly, needed for the parallel processing on
# windows, and not with --report-only
if __name__ == '__main__' and report_only is None:

    """
    MAIN ANALYSIS
    """
    # create the results folder and the outer folds
    os.makedirs(output_dir, exist_ok=True)
    splits = outer_splits(y, n_repeats)
    print('\nNested CV:', n_repeats, 'x', n_splits, 'folds =', len(splits), 'outer folds | models:', models,
          '| strategies:', strategies)
    # run the outer folds in parallel
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_fold)(rep, fold, tr, te, y) for rep, fold, tr, te in splits)
    print('Nested CV took', round((time.time() - t0) / 60, 1), 'min')
    # collect the results of the folds
    fold_metrics = pd.DataFrame([r for o in out for r in o[0]])
    predictions = pd.DataFrame([r for o in out for r in o[1]])
    tuning_log = pd.DataFrame([r for o in out for r in o[2]])
    importance = pd.DataFrame([r for o in out for r in o[3]])

    # define the test and training sizes for the corrected ci
    n_test = n / n_splits
    n_train = n - n_test

    # calculate the results with corrected 95% ci
    summary = []
    for (model, strategy), g in fold_metrics.groupby(['model', 'strategy'], sort=False):
        row = {'model': model, 'strategy': strategy}
        for mname in metric_names + ['train_balanced_accuracy']:
            if g[mname].notna().any():
                m, lo, hi = corrected_ci(g[mname], n_train, n_test)
                row[mname] = m
                row[mname + '_ci_low'] = lo
                row[mname + '_ci_high'] = hi
        summary.append(row)
    summary = pd.DataFrame(summary)
    print('\nResults (mean over', len(splits), 'outer folds, corrected 95% CI)')
    print(summary[['model', 'strategy', 'balanced_accuracy', 'balanced_accuracy_ci_low', 'balanced_accuracy_ci_high',
                   'sensitivity', 'specificity', 'roc_auc', 'train_balanced_accuracy']].round(3).to_string(index=False))

    # count the settings chosen in the outer folds
    choice_counts = tuning_log.groupby(['model', 'strategy', 'chosen']).size().rename('outer_folds').reset_index()
    choice_counts['share'] = choice_counts['outer_folds'] / len(splits)

    """
    COMPARISONS (NADEAU-BENGIO CORRECTED t-TEST)
    """
    # compare the ways of handling the imbalance, and every model with the majority class
    comparisons = []
    key = lambda d: d.sort_values(['repeat', 'fold'])['balanced_accuracy'].values
    base = key(fold_metrics[fold_metrics.model == 'majority'])
    for model in models:
        g = fold_metrics[fold_metrics.model == model]
        for a_s, b_s in [('class_weight', 'none'), ('smoteenn', 'none'), ('smoteenn', 'class_weight')]:
            d, t, p = corrected_ttest(key(g[g.strategy == a_s]), key(g[g.strategy == b_s]), n_train, n_test)
            comparisons.append({'comparison': model + ': ' + a_s + ' vs ' + b_s, 'mean_difference': d, 't': t, 'p': p})
        for s in strategies:
            d, t, p = corrected_ttest(key(g[g.strategy == s]), base, n_train, n_test)
            comparisons.append({'comparison': model + ' ' + s + ' vs majority class', 'mean_difference': d, 't': t, 'p': p})
    comparisons = pd.DataFrame(comparisons)
    print('\nComparisons of balanced accuracy (Nadeau-Bengio)')
    print(comparisons.round(4).to_string(index=False))

    """
    BINOMIAL TEST
    """
    # the prediction of each participant is the majority vote over the repeats (a tie counts as
    # wrong), and the correct predictions are compared with the majority-class rate, one-sided exact
    # binomial test
    p0 = max(np.mean(y), 1 - np.mean(y))
    binomial = []
    participant = []
    for (model, strategy), g in predictions.groupby(['model', 'strategy'], sort=False):
        v = g.groupby('contestant').agg(true=('true', 'first'), site=('site', 'first'),
                                        votes_patient=('pred', 'sum'), repeats=('pred', 'size'),
                                        share_correct=('pred', lambda s: 0))
        v['share_correct'] = g.assign(ok=(g.pred == g.true)).groupby('contestant')['ok'].mean()
        v['vote'] = np.where(v.votes_patient * 2 > v.repeats, 1, np.where(v.votes_patient * 2 < v.repeats, 0, -1))
        k = int((v.vote == v.true).sum())
        bt = stats.binomtest(k, len(v), p0, alternative='greater')
        binomial.append({'model': model, 'strategy': strategy, 'correct': k, 'participants': len(v),
                         'majority_rate': p0, 'p_one_sided': bt.pvalue})
        participant.append(v.reset_index().assign(model=model, strategy=strategy))
    binomial = pd.DataFrame(binomial)
    participant = pd.concat(participant, ignore_index=True)
    print('\nBinomial test vs majority rate', round(p0, 3))
    print(binomial.round(4).to_string(index=False))

    """
    FEATURE IMPORTANCE STABILITY (random forest with class weights)
    """
    # rank the features in every fold, and calculate kendall's W of the rankings, how often each
    # feature is among the ten most important and the corrected 95% ci of the permutation importance
    imp_summary, W = importance_summary(importance, n_train, n_test)
    print("\nFeature-importance agreement across folds (Kendall's W, 1 = identical ranking):",
          {k: round(v, 3) for k, v in W.items()})

    """
    SAVE RESULTS
    """
    def save(d, name):
        """
        takes as input a dataframe and a file name and saves the dataframe in the results folder
        """
        if isinstance(d, pd.DataFrame) and len(d):
            d.to_csv(os.path.join(output_dir, name), index=False)

    save(summary, 'summary_metrics.csv')
    save(fold_metrics, 'fold_metrics.csv')
    save(comparisons, 'comparisons_nadeau_bengio.csv')
    save(binomial, 'binomial_tests.csv')
    save(predictions, 'predictions_out_of_fold.csv')
    save(participant, 'participant_predictions.csv')
    save(tuning_log, 'tuning_log.csv')
    save(choice_counts, 'tuning_choice_counts.csv')
    save(pd.DataFrame(grid_reasons, columns=['model', 'parameter', 'values', 'reason']), 'tuning_grids.csv')
    save(importance, 'feature_importance_folds.csv')
    save(imp_summary, 'feature_importance_summary.csv')

    # save the run information: settings, versions, timing
    info = {'input': input_file, 'participants': n,
            'controls': int((y == 0).sum()), 'patients': int((y == 1).sum()), 'features': len(feature_cols),
            'seed': random_seed, 'outer': str(n_repeats) + ' x ' + str(n_splits) + '-fold', 'inner': str(n_splits) + '-fold',
            'switches': ' '.join(sys.argv[1:]) or 'none',
            'kendall_W': str(W),
            'bin_m': bin_m, 'min_ref_controls': min_ref_controls, 'detrend_window_s': detrend_window_s,
            'python': sys.version.split()[0], 'platform': platform.platform(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'scipy': scipy.__version__, 'scikit-learn': sklearn.__version__,
            'imbalanced-learn': imblearn.__version__, 'joblib': joblib.__version__,
            'minutes': round((time.time() - start_time) / 60, 1)}
    pd.Series(info).to_csv(os.path.join(output_dir, 'run_info.csv'), header=['value'], index_label='setting')
    print('\nSaved to', output_dir, '| total time', info['minutes'], 'min')
    print('Next: 04_aggregated_permutation.py, 05_aggregated_simulator.py and 06_aggregated_dispersion.py'
          + (' with the same switch' if len(sys.argv) > 1 else ''))




"""
REPORT TABLES
"""
# the tables of the excel file are built from the csv files of the results folder, so they can
# also be made for an earlier run (--report-only) without running the analysis again

# define the names of the models, the strategies and the metrics in the tables
baselines = ['majority', 'site_only', 'Majority class']
model_names = {'DT': 'Decision tree', 'RF': 'Random forest', 'SVC': 'SVC (RBF)', 'LR': 'Logistic regression',
               'XGB': 'XGBoost', 'majority': 'Majority class', 'site_only': 'Site only',
               'Majority class': 'Majority class'}
strategy_names = {'none': 'no imbalance handling', 'class_weight': 'class weights', 'smoteenn': 'SMOTE-ENN'}
nice_metric_names = {'balanced_accuracy': 'Balanced accuracy', 'sensitivity': 'Sensitivity', 'specificity': 'Specificity',
                     'roc_auc': 'ROC-AUC', 'macro_f1': 'Macro F1', 'mcc': 'MCC', 'pr_auc': 'PR-AUC', 'accuracy': 'Accuracy',
                     'train_balanced_accuracy': 'Training balanced accuracy'}

# define the notes of the tables 
notes = [
    ['table_main', 'Mean over all outer folds with the Nadeau-Bengio corrected 95% CI. Limits outside the possible range are cut at 0 and 1 (MCC: -1 and 1).'],
    ['table_tests', 'vs majority: corrected resampled t-test of balanced accuracy over the same folds (two-sided). Binomial: participants classed correctly by their vote over the repeats (a tie counts as wrong) against the majority rate (one-sided). The permutation test of the aggregated analysis is in the excel file of 04.'],
    ['confusion_by_vote', 'Each participant counted once, by the class most of the repeats gave them, and ties shown apart.'],
    ['confusion_per_repeat', 'Each repeat classifies every participant once, mean count over the repeats.'],
    ['overall_report', 'Accuracy and the macro average (unweighted mean of controls and patients) of precision, recall and F1 in each repeat, and the mean and 2.5th-97.5th percentile over the repeats. Macro recall = balanced accuracy of that repeat. Precision of a class with no participant predicted in it = 0.'],
    ['per_class_report', 'Precision, recall and F1 for each class in each repeat, and the mean and 2.5th-97.5th percentile over the repeats. Recall of patients = sensitivity, recall of controls = specificity.'],
    ['per_driver', 'Score = predicted probability of being a patient (SVC: decision value, threshold 0). Interval = 2.5th-97.5th percentile of the driver\'s scores over the repeats: how stable the score is across repeated cross-validations, not a confidence interval in the strict sense, because the repeats share most of their training data. Call: confidently patient (whole interval above the threshold), confidently control (whole interval below), otherwise uncertain.'],
    ['summary_metrics', 'The numbers behind table_main: mean and corrected 95% CI of every metric.'],
    ['comparisons', 'Nadeau-Bengio corrected resampled t-tests of balanced accuracy over the same outer folds (two-sided).'],
    ['tuning_choice_counts', 'Settings chosen by the inner cross-validation, and in how many outer folds.'],
    ['feature_importance', 'Random forest with class weights: impurity importance (training participants) and permutation importance (test participants, decrease in balanced accuracy) over the outer folds, as the mean, SD, mean rank and share of folds among the ten most important. For the permutation importance, the mean with the Nadeau-Bengio corrected 95% CI and the p of the corrected t-test against zero (two-sided). The impurity importance is always positive, so it is not tested against zero.'],
]


def config_label(row):
    """
    takes as input a row of a results table and returns the readable name of the configuration,
    the same in every table
    """
    if 'config' in row and pd.notna(row.get('config')):
        return row['config']
    name = model_names.get(row['model'], row['model'])
    if 'strategy' in row and pd.notna(row.get('strategy')) and row['strategy'] != '-':
        name += ', ' + strategy_names.get(row['strategy'], row['strategy'])
    return name


def key_cols(d):
    """
    takes as input a results table and returns the columns that name a configuration
    """
    return [c for c in ['config', 'model', 'strategy'] if c in d.columns]


def read_results(folder, name):
    """
    takes as input a results folder and a file name and returns the table (empty if the file is not there)
    """
    path = os.path.join(folder, name)
    return pd.read_csv(path) if os.path.isfile(path) else pd.DataFrame()


def report_tables(folder):
    """
    takes as input a results folder and returns the report tables of the folder: the main table,
    the tests, the confusion matrices, the overall and per-class reports and the per-driver tables
    """
    summary = pd.read_csv(os.path.join(folder, 'summary_metrics.csv'))
    preds = pd.read_csv(os.path.join(folder, 'predictions_out_of_fold.csv'))
    keys = key_cols(summary)
    summary['Configuration'] = summary.apply(config_label, axis=1)
    preds['Configuration'] = preds.apply(config_label, axis=1)

    # main table: every metric as its mean and corrected 95% ci, the limits cut at the possible range
    main = summary[['Configuration']].copy()
    for m, nice in nice_metric_names.items():
        if m in summary:
            b = (-1.0, 1.0) if m == 'mcc' else (0.0, 1.0)
            main[nice] = summary[m]
            if m + '_ci_low' in summary:
                main[nice + ' CI low'] = summary[m + '_ci_low'].clip(lower=b[0])
                main[nice + ' CI high'] = summary[m + '_ci_high'].clip(upper=b[1])

    # tests: corrected t-test against the majority class, and the binomial test
    tests = summary[keys + ['Configuration']].copy()
    comp_file = os.path.join(folder, 'comparisons_nadeau_bengio.csv')
    if os.path.isfile(comp_file):
        comp = pd.read_csv(comp_file).set_index('comparison')
        vs = []
        for _, r in tests.iterrows():
            if 'config' in r:
                name = r['config'] + ' vs Majority class'
            elif 'strategy' in r and r['strategy'] != '-':
                name = r['model'] + ' ' + r['strategy'] + ' vs majority class'
            else:
                name = r['model'] + ' vs Majority class'
            vs.append(comp.loc[name, ['mean_difference', 'p']].values if name in comp.index else [np.nan, np.nan])
        tests['Difference vs majority class'] = [v[0] for v in vs]
        tests['p vs majority class'] = [v[1] for v in vs]
    bin_file = os.path.join(folder, 'binomial_tests.csv')
    if os.path.isfile(bin_file):
        b = pd.read_csv(bin_file)
        tests = tests.merge(b[[c for c in keys if c in b] + ['correct', 'participants', 'majority_rate', 'p_one_sided']],
                            on=[c for c in keys if c in b], how='left')
        tests = tests.rename(columns={'correct': 'Correct by vote', 'participants': 'Participants',
                                      'majority_rate': 'Majority rate', 'p_one_sided': 'Binomial p'})
    # (the permutation test of the aggregated analysis is in the excel file of 04)
    tests = tests.drop(columns=keys)

    # confusion matrices and per-class report, from the out-of-fold predictions
    cls = {0: 'Control', 1: 'Patient'}
    conf_vote, conf_rep, per_class, per_driver, overall = [], [], [], [], []
    for name, g in preds.groupby('Configuration', sort=False):
        is_baseline = g[[c for c in ['model', 'config'] if c in g]].iloc[0].isin(baselines).any()
        # vote over the repeats
        v = g.groupby('contestant').agg(true=('true', 'first'), votes=('pred', 'sum'), n=('pred', 'size'))
        v['vote'] = np.where(v.votes * 2 > v.n, 1, np.where(v.votes * 2 < v.n, 0, -1))
        for t in [0, 1]:
            s = v[v.true == t]
            conf_vote.append({'Configuration': name, 'True class': cls[t], 'Participants': len(s),
                              'Voted control': int((s.vote == 0).sum()), 'Voted patient': int((s.vote == 1).sum()),
                              'Tie': int((s.vote == -1).sum())})
        # per repeat: every participant once
        reps = []
        for rep, h in g.groupby('repeat'):
            yt, pt = h['true'].values, h['pred'].values
            reps.append({'TN': int(((yt == 0) & (pt == 0)).sum()), 'FP': int(((yt == 0) & (pt == 1)).sum()),
                         'FN': int(((yt == 1) & (pt == 0)).sum()), 'TP': int(((yt == 1) & (pt == 1)).sum())})
            pr, rc, f1, sup = precision_recall_fscore_support(yt, pt, labels=[0, 1], zero_division=0)
            # overall: accuracy and the macro average of the two classes
            overall.append({'Configuration': name, 'repeat': rep, 'Participants': len(yt), 'accuracy': np.mean(yt == pt),
                            'precision': pr.mean(), 'recall': rc.mean(), 'f1': f1.mean()})
            for t in [0, 1]:
                per_class.append({'Configuration': name, 'repeat': rep, 'Class': cls[t], 'precision': pr[t],
                                  'recall': rc[t], 'f1': f1[t], 'support': sup[t]})
        r = pd.DataFrame(reps).mean()
        conf_rep.append({'Configuration': name, 'Repeats': len(reps),
                         'Controls called control (TN)': r.TN, 'Controls called patient (FP)': r.FP,
                         'Patients called control (FN)': r.FN, 'Patients called patient (TP)': r.TP})
        # per driver (models only, as the baselines give every driver the same score)
        if is_baseline:
            continue
        thr = 0.0 if ('model' in g and g['model'].iloc[0] == 'SVC' and 'config' not in g) else 0.5
        for (c, t), h in g.groupby(['contestant', 'true']):
            s = h['score'].values
            lo, hi = np.percentile(s, 2.5), np.percentile(s, 97.5)
            call = 'patient' if lo > thr else ('control' if hi < thr else 'uncertain')
            vote = v.loc[c, 'vote']
            per_driver.append({'Configuration': name, 'Driver': c,
                               'Simulator': {'NTU': 'NTUA', 'HMU': 'HMU'}[h['site'].iloc[0] if 'site' in h else 'NTU'],
                               'True class': cls[t], 'Mean score': s.mean(), 'Interval low': lo, 'Interval high': hi,
                               'Threshold': thr, 'Share of repeats called patient': h['pred'].mean(),
                               'Vote': {0: 'control', 1: 'patient', -1: 'tie'}[vote],
                               'Vote correct': bool(vote == t), 'Call': call,
                               'Call correct': '' if call == 'uncertain' else bool((call == 'patient') == (t == 1))})
    conf_vote, conf_rep = pd.DataFrame(conf_vote), pd.DataFrame(conf_rep)

    # per class: mean and 2.5th-97.5th percentile over the repeats
    pc = pd.DataFrame(per_class)
    per_class_report = []
    for (name, c), h in pc.groupby(['Configuration', 'Class'], sort=False):
        row = {'Configuration': name, 'Class': c, 'Participants': int(h['support'].iloc[0])}
        for m in ['precision', 'recall', 'f1']:
            nice = m.capitalize() if m != 'f1' else 'F1'
            row[nice] = h[m].mean()
            row[nice + ' 2.5th percentile'] = np.percentile(h[m], 2.5)
            row[nice + ' 97.5th percentile'] = np.percentile(h[m], 97.5)
        per_class_report.append(row)
    per_class_report = pd.DataFrame(per_class_report)

    # overall: mean and 2.5th-97.5th percentile over the repeats
    overall_report = []
    for name, h in pd.DataFrame(overall).groupby('Configuration', sort=False):
        row = {'Configuration': name, 'Participants': int(h['Participants'].iloc[0])}
        for m in ['accuracy', 'precision', 'recall', 'f1']:
            nice = m.capitalize() if m != 'f1' else 'F1'
            row[nice] = h[m].mean()
            row[nice + ' 2.5th percentile'] = np.percentile(h[m], 2.5)
            row[nice + ' 97.5th percentile'] = np.percentile(h[m], 97.5)
        overall_report.append(row)
    overall_report = pd.DataFrame(overall_report)

    # per driver, in the same order of configurations as the main table, and how many were called
    # confidently control, confidently patient or uncertain
    per_driver = pd.DataFrame(per_driver)
    order = list(summary['Configuration'])
    if len(per_driver):
        per_driver['Configuration'] = pd.Categorical(per_driver['Configuration'], categories=order, ordered=True)
        per_driver = per_driver.sort_values(['Configuration', 'True class', 'Mean score'], kind='mergesort')
        driver_summary = per_driver.groupby(['Configuration', 'True class'], sort=False)['Call'] \
            .value_counts().unstack(fill_value=0).reindex(columns=['control', 'patient', 'uncertain'], fill_value=0) \
            .rename(columns={'control': 'Confidently control', 'patient': 'Confidently patient',
                             'uncertain': 'Uncertain'}).reset_index()
        driver_summary.columns.name = None
        per_driver['Configuration'] = per_driver['Configuration'].astype(str)
        driver_summary['Configuration'] = driver_summary['Configuration'].astype(str)
    else:
        driver_summary = pd.DataFrame()
    return {'table_main': main, 'table_tests': tests, 'confusion_by_vote': conf_vote,
            'confusion_per_repeat': conf_rep, 'overall_report': overall_report, 'per_class_report': per_class_report,
            'per_driver': per_driver, 'per_driver_summary': driver_summary}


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


def save_excel(tables, path, folder):
    """
    takes as input a dictionary of tables, the path of the excel file and the results folder, and
    saves every table in its own sheet, with a sheet of notes (folder, run information and notes)
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    info = pd.read_csv(os.path.join(folder, 'run_info.csv'), index_col=0)['value']
    with pd.ExcelWriter(path, engine='openpyxl') as xl:
        for name, t in tables.items():
            if len(t):
                t.to_excel(xl, sheet_name=name, index=False)
                number_formats(xl.sheets[name], t)
        pd.DataFrame([['folder', os.path.basename(os.path.normpath(folder))]] + [[k, v] for k, v in info.items()]
                     + [['', '']] + [nt for nt in notes if nt[0] in tables],
                     columns=['item', 'value']).to_excel(xl, sheet_name='notes', index=False)
    print('Saved', path)


# make the excel file when the script is run directly: after the analysis, or with --report-only
if __name__ == '__main__':

    """
    EXCEL FILE
    """
    # the results folder of this run, or of the earlier run given with --report-only
    results_dir = report_only if report_only is not None else output_dir
    run_info = pd.read_csv(os.path.join(results_dir, 'run_info.csv'), index_col=0)['value']

    # name the excel file after the analysis: 03_aggregated.xlsx for the main analysis, with
    # _headway15s for the sensitivity analysis
    suffix = str(run_info['input']).replace('aggregated_data', '').replace('.csv', '')
    excel_path = os.path.join('excel', '03_aggregated' + suffix + '.xlsx')

    # the report tables, and the results tables of the folder
    tables = report_tables(results_dir)
    tables['summary_metrics'] = read_results(results_dir, 'summary_metrics.csv')
    tables['comparisons'] = read_results(results_dir, 'comparisons_nadeau_bengio.csv')
    tables['tuning_choice_counts'] = read_results(results_dir, 'tuning_choice_counts.csv')
    # the tuning grids of the settings above, with the reason for each range
    tables['tuning_grids'] = pd.DataFrame(grid_reasons, columns=['model', 'parameter', 'values', 'reason'])
    # the feature importance summary, calculated from the importance of every outer fold, so that it
    # also has the corrected 95% ci for an earlier run
    n_test_run = int(run_info['participants']) / n_splits
    n_train_run = int(run_info['participants']) - n_test_run
    # (read with the exact values, so that equal importances stay equal in the rankings)
    folds_file = os.path.join(results_dir, 'feature_importance_folds.csv')
    importance_folds = pd.read_csv(folds_file, float_precision='round_trip') if os.path.isfile(folds_file) else pd.DataFrame()
    tables['feature_importance'] = importance_summary(importance_folds, n_train_run, n_test_run)[0] \
        if len(importance_folds) else pd.DataFrame()
    save_excel(tables, excel_path, results_dir)
    print(tables['table_main'][['Configuration', 'Balanced accuracy', 'Sensitivity', 'Specificity', 'ROC-AUC']].to_string(index=False))
