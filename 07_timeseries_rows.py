#  7: classification of controls and patients from the rows of the time series of the athens
# simulator, validated with participant-grouped repeated nested cross-validation 
#   - athens (NTU) only, in two versions: the urban low traffic scenario only, and the urban low traffic
#     and motorway scenarios together
#   - rows thinned to 10 per second (every 6th row of a scenario) to make the nested tuning feasible
#   - stratified group 5-fold repeated 20 times: all the rows of a participant are in training or
#     all in test, the same folds for every model
#   - inside every fold, from the training participants only: the lateral offset of every row from
#     a reference line built from the training controls, each training control measured leave-one-out
#   - random forest: test A (no smote-enn, all rows) and test B (smote-enn on the
#     training rows, without the rows without a lead vehicle or a lateral reference value, as smote
#     cannot use missing values), with the leaf size and the smote neighbours tuned
#   - xgboost: depth 6 and 15, all features or features selected inside the inner
#     folds, with the learning rate tuned
#   - each participant is classified by the mean predicted probability of their rows (>= 0.5) and
#     all metrics are participant-level, with corrected 95% ci and a binomial test
# input: timeseries_data.csv from 01_data_processing.py
# output: to the result folder with one csv per table,  one excel file
#         per version and model, excel/07_rows_<version>_<model>.xlsx 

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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, recall_score, f1_score, roc_auc_score, \
    matthews_corrcoef, average_precision_score, accuracy_score, precision_recall_fscore_support
import imblearn
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import xgboost
from xgboost import XGBClassifier
import joblib
from joblib import Parallel, delayed


"""
SETTINGS
"""
# define the input file:
# define the processor cores and the thinning of the rows (keep every 6th row:
# about 10 rows per second instead of 60)
input_file = 'timeseries_data.csv'
random_seed = 10
n_splits = 5
n_repeats = 20
n_jobs = 8
thin = 6

# define the versions and the models to run
versions = ['urban', 'both']
models = ['RF', 'XGB']
# optional switches, so the settings above never need editing:
#   %run 07_timeseries_rows.py --urban-only     only the urban low traffic scenario
#   %run 07_timeseries_rows.py --both-only      the urban low traffic and motorway scenarios together
#   %run 07_timeseries_rows.py --rf-only        only the random forest (tests A and B)
#   %run 07_timeseries_rows.py --xgb-only       only XGBoost
if '--urban-only' in sys.argv:
    versions = ['urban']
if '--both-only' in sys.argv:
    versions = ['both']
if '--rf-only' in sys.argv:
    models = ['RF']
if '--xgb-only' in sys.argv:
    models = ['XGB']

# optional switch for only the report
# running the analysis again (with --rf-only or --xgb-only to keep one model of that run):
#   %run 07_timeseries_rows.py --report-only results_*file name*
report_only = sys.argv[sys.argv.index('--report-only') + 1] if '--report-only' in sys.argv else None

# define the settings of the lateral offset: distance bins (m) and least number of controls behind
# a reference value
bin_m = 5.0
min_ref_controls = 3

# define the tuning grids, each setting grids is written to tuning_grids.csv
# run from simple to complex, and on a tie the first (simpler) setting is kept
rf_n_estimators = 100
rf_grid = {'min_samples_leaf': [50, 1]}
smote_grid = {'smote_k_neighbors': [3, 5]}
xgb_depths = [6, 15]
# learning rate, tuned, on a tie the smaller step is kept
xgb_lr = [0.1, 1]
# numbers of features tried by the inner feature selection (all = no selection)
xgb_k = [2, 4, 6, 8, 10]
grid_reasons = [
    ['RF', 'n_estimators', '100 (fixed)', 'With about 250,000 training rows, 100 trees give a stable vote and keep nested tuning feasible.'],
    ['RF', 'min_samples_leaf', '50, 1', '1 for fully grown trees, 50 rows (5 s of driving) to limit fitting to single moments. On a tie the simpler setting (50) is kept.'],
    ['SMOTE-ENN (Test B)', 'smote_k_neighbors', '3, 5', '5 is the default, and 3 is closer to the original rows.'],
    ['XGB', 'max_depth', '6, 15 (fixed per configuration)', '6, and 15 for the feature-selection refit, both reported.'],
    ['XGB', 'learning_rate', '0.1, 1', '0.1 is a common smaller step for 250 trees. On a tie 0.1 is kept.'],
    ['XGB', 'number of features', '2, 4, 6, 8, 10 or all 11', 'Chosen inside the inner folds, with the learning rate, ranked by split count (weight) of the model with all features. On a tie the fewest features are kept.'],
    ['XGB', 'other settings', 'n_estimators 250, gamma 0, subsample 1, colsample_bytree 0.8, colsample_bynode 0.8, reg_alpha 10 (fixed)', 'tree_method hist for speed.'],
    ['all', 'inner scoring', 'participant-level balanced accuracy, on a tie the first setting listed is kept', 'The unit of analysis is the participant.'],
    ['all', 'inner CV', 'stratified group 5-fold', 'Same scheme as the outer folds.'],
]

# define the inputs of each model, with the lateral offset in place of the route-based
# lane offset.
#the time into the scenario (time_s) is not an input
#  the distance along the route it tells the model the pace of each person, which lets it

events = ['event_Before events', 'event_During events', 'event_Inbetween events']
rf_features = ['distance', 'cumulative_distance', 'speed_mps', 'acceleration', 'accelerator', 'gear', 'brake',
               'steering', 'headway_s', 'lateral_offset_m'] + events
xgb_features = ['cumulative_distance', 'speed_mps', 'acceleration', 'gear', 'brake', 'steering',
                'headway_s', 'lateral_offset_m'] + events

start_time = time.time()
stamp = time.strftime('%Y%m%d_%H%M')


"""
LOAD DATA
"""
# read the time series
cols = ['contestant_class', 'contestant', 'location', 'track', 'event_class', 'time_s', 'distance',
        'cumulative_distance', 'speed_mps', 'acceleration', 'accelerator', 'gear', 'brake', 'steering',
        'headway_s', 'lateral_pos_m']
raw = pd.read_csv(input_file, usecols=cols)
# keep the athens simulator only
raw = raw[raw.location == 'NTU']
raw = raw.sort_values(['contestant', 'track', 'time_s'], kind='mergesort')
#  leave out the rows where the car stands still or has not moved yet
raw = raw.loc[(raw['speed_mps'] != 0) & (raw['cumulative_distance'] != 0)]
# keep every 6th row of each scenario, urban low traffic and motorway about 10 per second
raw = raw.groupby(['contestant', 'track'], group_keys=False).apply(lambda g: g.iloc[::thin])
raw = raw.reset_index(drop=True)
# one-hot encoding of the events ( so every fold has the same inputs
for e in events:
    raw[e] = (raw['event_class'] == e.replace('event_', '')).astype(int)
# the distance bin of every row
raw['bin'] = np.floor(raw['cumulative_distance'] / bin_m).astype(int)

# the participants and their labels (control 0, patient 1)
participants = np.array(sorted(raw.contestant.unique()))
labels = np.array([int(raw.loc[raw.contestant == p, 'contestant_class'].iloc[0] == 'Patient') for p in participants])
n_p = len(participants)
print('Input:', input_file, '| Athens participants:', n_p, '| controls:', int((labels == 0).sum()),
      '| patients:', int((labels == 1).sum()), '| rows kept (moving, every ' + str(thin) + 'th row):', len(raw))
print(raw.groupby('track').size().rename('rows').to_string())


"""
LATERAL OFFSET PER ROW
"""
# |rspur - reference| (m), the reference being the mean rspur of the reference controls in each 5 m
# distance along the route (only where at least 3 controls drove), separately for the urban low
# traffic and the motorway scenario
# each reference control is measured against a reference built without them leave one out, and
# rows without a reference value are missing

# create the matrices participant x bin with the mean rspur of each participant in each bin
pidx = {p: i for i, p in enumerate(participants)}
row_p = raw['contestant'].map(pidx).values
tracks = sorted(raw.track.unique())
nb = {tr: int(raw.loc[raw.track == tr, 'bin'].max()) + 1 for tr in tracks}
M = {}
for tr in tracks:
    sub = raw[raw.track == tr]
    M[tr] = np.full((n_p, nb[tr]), np.nan)
    g = sub.groupby(['contestant', 'bin'])['lateral_pos_m'].mean()
    for (p, b), v in g.items():
        M[tr][pidx[p], b] = v


def reference(Mt, members):
    """
    takes as input a matrix participant x bin and the reference controls, and returns the mean of
    the reference controls in every bin set nan where fewer than min_ref_controls controls have data
    """
    sub = Mt[members]
    counts = (~np.isnan(sub)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ref = np.nanmean(sub, axis=0) if len(members) else np.full(Mt.shape[1], np.nan)
    ref[counts < min_ref_controls] = np.nan
    return ref


def lateral_offset(ref_participants, y):
    """
    takes as input the reference participants and the labels, and returns the lateral offset of
    every row, with references from the controls among the reference participants those controls
    are measured leave-one-out
    """
    controls = [i for i in ref_participants if y[i] == 0]
    out = np.full(len(raw), np.nan)
    for tr in tracks:
        mask_tr = (raw.track == tr).values
        full = reference(M[tr], controls)
        for i in range(n_p):
            m = mask_tr & (row_p == i)
            if not m.any():
                continue
            ref = reference(M[tr], [c for c in controls if c != i]) if i in controls else full
            out[m] = np.abs(raw['lateral_pos_m'].values[m] - ref[raw['bin'].values[m]])
    return out


"""
METRICS
"""
# define the metrics to summarise
metric_names = ['balanced_accuracy', 'sensitivity', 'specificity', 'macro_f1', 'roc_auc', 'mcc', 'pr_auc', 'accuracy']


def metrics(y_true, y_pred, score):
    """
    takes as input the true classes, the predictions and the scores of the participants and
    returns the participant-level metrics ,patients are the positive class 1
    """
    out = {'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
           'sensitivity': recall_score(y_true, y_pred, pos_label=1, zero_division=0),
           'specificity': recall_score(y_true, y_pred, pos_label=0, zero_division=0),
           'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
           'mcc': matthews_corrcoef(y_true, y_pred),
           'accuracy': accuracy_score(y_true, y_pred)}
    if len(np.unique(y_true)) == 2 and len(np.unique(score)) > 1:
        out['roc_auc'] = roc_auc_score(y_true, score)
        out['pr_auc'] = average_precision_score(y_true, score)
    else:
        out['roc_auc'] = 0.5
        out['pr_auc'] = float(np.mean(y_true))
    return out


def per_participant(row_mask, prob):
    """
    takes as input the rows of some participants and their predicted probabilities, and returns
    the participants, the mean predicted probability of their rows and their class (mean >= 0.5)
    """
    s = pd.Series(prob).groupby(row_p[row_mask]).mean()
    return s.index.values, s.values, (s.values >= 0.5).astype(int)


"""
MODELS
"""


def fit_rf(X, y_rows, params, smote_k=None, seed=random_seed):
    """
    takes as input the training rows, their labels, the settings and the smote neighbours ,
    and returns the fitted random forest. or the class, if smote-enn left only one
    """
    # resample the training rows with smote-enn (test B)
    if smote_k is not None:
        k = min(smote_k, int(np.bincount(y_rows).min()) - 1)
        X, y_rows = SMOTEENN(smote=SMOTE(k_neighbors=max(k, 1), random_state=seed), random_state=seed) \
            .fit_resample(X, y_rows)
    if len(np.unique(y_rows)) < 2:
        return None, int(y_rows[0])
    clf = RandomForestClassifier(n_estimators=rf_n_estimators, max_depth=None, bootstrap=False,
                                 class_weight='balanced_subsample', criterion='gini', n_jobs=1,
                                 random_state=seed, **params)
    return clf.fit(X, y_rows), None


def predict_rf(model, X):
    """
    takes as input a fitted random forest or a constant class and rows, and returns the predicted
    probabilities of the rows
    """
    clf, constant = model
    return np.full(len(X), float(constant)) if clf is None else clf.predict_proba(X)[:, 1]


def fit_xgb(X, y_rows, depth, lr, seed=random_seed):
    """
    takes as input the training rows, their labels, the depth and the learning rate, and returns
    xgboost fitted on the rows balanced by random undersampling of the larger class
    """
    Xs, ys = RandomUnderSampler(sampling_strategy='majority', random_state=seed).fit_resample(X, y_rows)
    clf = XGBClassifier(learning_rate=lr, n_estimators=250, max_depth=depth, gamma=0, subsample=1,
                        colsample_bytree=0.8, colsample_bynode=0.8, objective='binary:logistic',
                        eval_metric='auc', scale_pos_weight=1, reg_alpha=10, tree_method='hist',
                        n_jobs=1, random_state=seed)
    return clf.fit(Xs, ys)


def ranking(clf, features):
    """
    takes as input a fitted xgboost and its features and returns the features ordered by the
    number of splits that use them  get_fscore
    """
    sc = clf.get_booster().get_score(importance_type='weight')
    return sorted(features, key=lambda f: -sc.get('f' + str(features.index(f)), 0))


"""
ONE OUTER FOLD
"""


def rows_of(version, part_idx):
    """
    takes as input a version and some participants and returns the mask of their rows
    """
    m = np.isin(row_p, part_idx)
    if version == 'urban':
        m &= (raw.track == 'Urban Low Traffic').values
    return m


def evaluate_inner(version, train_part, y, seed):
    """
    takes as input a version, the training participants, the labels and a seed, and returns the
    mean score of every setting in an inner stratified group 5-fold on the training participants:
    the lateral offsets are rebuilt from the inner-training controls, then every setting is scored
    by participant-level balanced accuracy
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = {}
    for in_tr, in_va in sgkf.split(np.zeros(len(train_part)), y[train_part], groups=train_part):
        tr, va = train_part[in_tr], train_part[in_va]
        # the lateral offset with the references of the inner-training controls
        lat = lateral_offset(tr, y)
        X_all = raw.assign(lateral_offset_m=lat)
        m_tr, m_va = rows_of(version, tr), rows_of(version, va)
        y_tr_rows = y[row_p[m_tr]]
        y_va = y[np.unique(row_p[m_va])]
        if 'RF' in models:
            # test A: all rows
            Xa_tr, Xa_va = X_all.loc[m_tr, rf_features].values, X_all.loc[m_va, rf_features].values
            for k, params in enumerate(param_grid(rf_grid)):
                mdl = fit_rf(Xa_tr, y_tr_rows, params, seed=seed)
                _, _, pred = per_participant(m_va, predict_rf(mdl, Xa_va))
                scores.setdefault(('RF_A', k), []).append(balanced_accuracy_score(y_va, pred))
            # test B: rows with a lead vehicle and a lateral reference, smote-enn on the training rows
            ok = complete_rows() & ~np.isnan(lat)
            mb_tr = m_tr & ok
            mb_va = m_va & ok
            Xb_tr, Xb_va = X_all.loc[mb_tr, rf_features].values, X_all.loc[mb_va, rf_features].values
            y_vb = y[np.unique(row_p[mb_va])]
            for k, params in enumerate(param_grid({**rf_grid, **smote_grid})):
                p = {kk: vv for kk, vv in params.items() if not kk.startswith('smote')}
                mdl = fit_rf(Xb_tr, y[row_p[mb_tr]], p, smote_k=params['smote_k_neighbors'], seed=seed)
                _, _, pred = per_participant(mb_va, predict_rf(mdl, Xb_va))
                scores.setdefault(('RF_B', k), []).append(balanced_accuracy_score(y_vb, pred))
        if 'XGB' in models:
            # every depth and learning rate, with all features and with the k most used features
            Xx_tr, Xx_va = X_all.loc[m_tr, xgb_features], X_all.loc[m_va, xgb_features]
            for depth, lr in itertools.product(xgb_depths, xgb_lr):
                full = fit_xgb(Xx_tr.values, y_tr_rows, depth, lr, seed)
                order = ranking(full, xgb_features)
                for kf in xgb_k + [len(xgb_features)]:
                    if kf == len(xgb_features):
                        prob = full.predict_proba(Xx_va.values)[:, 1]
                    else:
                        sel = order[:kf]
                        prob = fit_xgb(Xx_tr[sel].values, y_tr_rows, depth, lr, seed).predict_proba(Xx_va[sel].values)[:, 1]
                    _, _, pred = per_participant(m_va, prob)
                    scores.setdefault(('XGB', depth, lr, kf), []).append(balanced_accuracy_score(y_va, pred))
    return {k: float(np.mean(v)) for k, v in scores.items()}


def param_grid(g):
    """
    takes as input a grid and returns every combination of its settings
    """
    keys = list(g.keys())
    return [dict(zip(keys, v)) for v in itertools.product(*[g[k] for k in keys])]


_complete = None


def complete_rows():
    """
    returns the mask of the rows with a lead vehicle (the lateral offset is checked separately for
    each fold)
    """
    global _complete
    if _complete is None:
        _complete = raw['headway_s'].notna().values
    return _complete


def run_fold(version, rep, fold, train_part, test_part, y):
    """
    takes as input a version, one outer fold and the labels, tunes the models, refits them on all
    the training participants, evaluates them on the test participants and returns the metrics,
    the predictions and the tuning of the fold
    """
    seed = random_seed + 1000 * rep + fold
    inner = evaluate_inner(version, train_part, y, seed)
    # the lateral offset with the references of the training controls
    lat = lateral_offset(train_part, y)
    X_all = raw.assign(lateral_offset_m=lat)
    m_tr, m_te = rows_of(version, train_part), rows_of(version, test_part)
    y_tr_rows = y[row_p[m_tr]]
    res, preds, tuning = [], [], []

    def record(config, chosen, inner_score, mask_te, prob, prob_tr=None, mask_tr=None):
        """
        takes as input a configuration, its settings and inner score, and the predicted
        probabilities of the test (and training) rows, and records the participant-level results
        """
        pid, score, pred = per_participant(mask_te, prob)
        m = metrics(y[pid], pred, score)
        tr_ba = np.nan
        if prob_tr is not None:
            pid_t, _, pred_t = per_participant(mask_tr, prob_tr)
            tr_ba = balanced_accuracy_score(y[pid_t], pred_t)
        res.append({'version': version, 'repeat': rep, 'fold': fold, 'config': config, **m,
                    'train_balanced_accuracy': tr_ba, 'test_participants': len(pid)})
        tuning.append({'version': version, 'repeat': rep, 'fold': fold, 'config': config, 'chosen': chosen,
                       'inner_cv_balanced_accuracy': inner_score, 'outer_train_balanced_accuracy': tr_ba,
                       'outer_test_balanced_accuracy': m['balanced_accuracy']})
        for i, s, p in zip(pid, score, pred):
            preds.append({'version': version, 'repeat': rep, 'fold': fold, 'config': config,
                          'contestant': participants[i], 'true': y[i], 'score': s, 'pred': p})

    if 'RF' in models:
        # test A
        grid = param_grid(rf_grid)
        k = int(np.argmax([inner[('RF_A', j)] for j in range(len(grid))]))
        Xa_tr, Xa_te = X_all.loc[m_tr, rf_features].values, X_all.loc[m_te, rf_features].values
        mdl = fit_rf(Xa_tr, y_tr_rows, grid[k], seed=seed)
        record('RF Test A (all rows, no SMOTE-ENN)', str(grid[k]), inner[('RF_A', k)], m_te,
               predict_rf(mdl, Xa_te), predict_rf(mdl, Xa_tr), m_tr)
        # test B (rows with a lead vehicle and a lateral reference value)
        ok = complete_rows() & ~np.isnan(lat)
        mb_tr, mb_te = m_tr & ok, m_te & ok
        grid = param_grid({**rf_grid, **smote_grid})
        k = int(np.argmax([inner[('RF_B', j)] for j in range(len(grid))]))
        p = {kk: vv for kk, vv in grid[k].items() if not kk.startswith('smote')}
        Xb_tr, Xb_te = X_all.loc[mb_tr, rf_features].values, X_all.loc[mb_te, rf_features].values
        mdl = fit_rf(Xb_tr, y[row_p[mb_tr]], p, smote_k=grid[k]['smote_k_neighbors'], seed=seed)
        record('RF Test B (SMOTE-ENN, complete rows)', str(grid[k]), inner[('RF_B', k)], mb_te,
               predict_rf(mdl, Xb_te), predict_rf(mdl, Xb_tr), mb_tr)
    if 'XGB' in models:
        Xx_tr, Xx_te = X_all.loc[m_tr, xgb_features], X_all.loc[m_te, xgb_features]
        n_all = len(xgb_features)
        for depth in xgb_depths:
            # all features: learning rate tuned (first maximum = smaller step)
            lr = xgb_lr[int(np.argmax([inner[('XGB', depth, l, n_all)] for l in xgb_lr]))]
            full = fit_xgb(Xx_tr.values, y_tr_rows, depth, lr, seed)
            record('XGB depth ' + str(depth) + ', all features', 'learning_rate ' + str(lr), inner[('XGB', depth, lr, n_all)],
                   m_te, full.predict_proba(Xx_te.values)[:, 1], full.predict_proba(Xx_tr.values)[:, 1], m_tr)
            # selected features: learning rate and number of features tuned together
            # (first maximum = smaller step, then fewest features)
            options = [(l, kk) for l in xgb_lr for kk in xgb_k + [n_all]]
            lr_s, kf = options[int(np.argmax([inner[('XGB', depth, l, kk)] for l, kk in options]))]
            if lr_s != lr:
                full = fit_xgb(Xx_tr.values, y_tr_rows, depth, lr_s, seed)
            if kf == n_all:
                # no selection chosen: the model with all features, in its own column order
                sel, mdl, chosen = xgb_features, full, 'learning_rate ' + str(lr_s) + ' and all ' + str(kf)
            else:
                sel = ranking(full, xgb_features)[:kf]
                mdl = fit_xgb(Xx_tr[sel].values, y_tr_rows, depth, lr_s, seed)
                chosen = 'learning_rate ' + str(lr_s) + ' and ' + str(kf) + ': ' + ', '.join(sel)
            record('XGB depth ' + str(depth) + ', selected features', chosen,
                   inner[('XGB', depth, lr_s, kf)], m_te, mdl.predict_proba(Xx_te[sel].values)[:, 1],
                   mdl.predict_proba(Xx_tr[sel].values)[:, 1], m_tr)
    # the majority class baseline (the larger class of the training participants)
    majority = int(np.bincount(y[train_part]).argmax())
    pid = np.unique(row_p[m_te])
    m = metrics(y[pid], np.full(len(pid), majority), np.full(len(pid), 0.5))
    res.append({'version': version, 'repeat': rep, 'fold': fold, 'config': 'Majority class', **m,
                'train_balanced_accuracy': np.nan, 'test_participants': len(pid)})
    for i in pid:
        preds.append({'version': version, 'repeat': rep, 'fold': fold, 'config': 'Majority class',
                      'contestant': participants[i], 'true': y[i], 'score': 0.5, 'pred': majority})
    return res, preds, tuning


def corrected_ci(values, n_train, n_test):
    """
    takes as input the values of the outer folds and the training and test sizes, and returns the
    mean and the 95% ci with the nadeau-bengio correction: var x (1/J + n_test/n_train)
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    J = len(v)
    se = np.sqrt((1.0 / J + n_test / n_train) * v.var(ddof=1))
    t = stats.t.ppf(0.975, J - 1)
    return v.mean(), v.mean() - t * se, v.mean() + t * se


def corrected_ttest(a, b, n_train, n_test):
    """
    takes as input the values of two configurations over the same outer folds and the training and
    test sizes, and returns the mean difference, t and p of the nadeau-bengio corrected resampled
    t-test (two-sided)
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    J = len(d)
    se = np.sqrt((1.0 / J + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else 0.0
    return d.mean(), t, 2 * stats.t.sf(abs(t), J - 1)



# run the analysis only when the script is run directly needed for the parallel processing on
# windows, and not with --report-only
if __name__ == '__main__' and report_only is None:

    for version in versions:
        """
        NESTED CROSS-VALIDATION, ONE VERSION
        """
        # create the results folder of the version
        output_dir = os.path.join(os.getcwd(), 'results_07_' + version + '_' + stamp)
        os.makedirs(output_dir, exist_ok=True)
        t0 = time.time()
        # the outer folds, grouped by participant, the same for every model
        sgkf_splits = []
        for rep in range(n_repeats):
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed + rep)
            for fold, (tr, te) in enumerate(sgkf.split(np.zeros(n_p), labels, groups=np.arange(n_p))):
                sgkf_splits.append((rep, fold, tr, te))
        print('\n' + '=' * 70 + '\nVersion:', version, '| rows:', int(rows_of(version, np.arange(n_p)).sum()),
              '|', n_repeats, 'x', n_splits, 'participant-grouped folds | models:', models)
        # run the outer folds in parallel
        out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_fold)(version, rep, fold, tr, te, labels)
                                                 for rep, fold, tr, te in sgkf_splits)
        print('Nested CV took', round((time.time() - t0) / 60, 1), 'min')
        # collect the results of the folds
        fold_metrics = pd.DataFrame([r for o in out for r in o[0]])
        predictions = pd.DataFrame([r for o in out for r in o[1]])
        tuning_log = pd.DataFrame([r for o in out for r in o[2]])

        # calculate the results with corrected 95% ci
        n_test = n_p / n_splits
        n_train = n_p - n_test
        summary = []
        for config, g in fold_metrics.groupby('config', sort=False):
            row = {'version': version, 'config': config}
            for mname in metric_names + ['train_balanced_accuracy']:
                if g[mname].notna().any():
                    m, lo, hi = corrected_ci(g[mname], n_train, n_test)
                    row[mname], row[mname + '_ci_low'], row[mname + '_ci_high'] = m, lo, hi
            summary.append(row)
        summary = pd.DataFrame(summary)
        print('\nResults per participant (mean over', len(sgkf_splits), 'outer folds, corrected 95% CI)')
        print(summary[['config', 'balanced_accuracy', 'balanced_accuracy_ci_low', 'balanced_accuracy_ci_high',
                       'sensitivity', 'specificity', 'roc_auc', 'train_balanced_accuracy']].round(3).to_string(index=False))

        # comparisons (nadeau-bengio): every configuration vs the majority class, test A vs B, and
        # the depth and the feature selection of xgboost
        key = lambda c: fold_metrics[fold_metrics.config == c].sort_values(['repeat', 'fold'])['balanced_accuracy'].values
        configs = [c for c in fold_metrics.config.unique() if c != 'Majority class']
        pairs = [(c, 'Majority class') for c in configs]
        if 'RF' in models:
            pairs.append(('RF Test B (SMOTE-ENN, complete rows)', 'RF Test A (all rows, no SMOTE-ENN)'))
        if 'XGB' in models:
            pairs += [('XGB depth 15, all features', 'XGB depth 6, all features'),
                      ('XGB depth 6, selected features', 'XGB depth 6, all features'),
                      ('XGB depth 15, selected features', 'XGB depth 15, all features')]
        comparisons = pd.DataFrame([dict(zip(['comparison', 'mean_difference', 't', 'p'],
                                             [a + ' vs ' + b, *corrected_ttest(key(a), key(b), n_train, n_test)]))
                                    for a, b in pairs])
        print('\nComparisons of balanced accuracy (Nadeau-Bengio)')
        print(comparisons.round(4).to_string(index=False))

        # binomial test: the majority vote of each participant over the repeats (a tie counts as wrong)
        p0 = max(labels.mean(), 1 - labels.mean())
        binomial, participant = [], []
        for config, g in predictions.groupby('config', sort=False):
            v = g.groupby('contestant').agg(true=('true', 'first'), votes_patient=('pred', 'sum'),
                                            repeats=('pred', 'size'), mean_score=('score', 'mean'))
            v['share_correct'] = g.assign(ok=(g.pred == g.true)).groupby('contestant')['ok'].mean()
            v['vote'] = np.where(v.votes_patient * 2 > v.repeats, 1, np.where(v.votes_patient * 2 < v.repeats, 0, -1))
            k = int((v.vote == v.true).sum())
            binomial.append({'version': version, 'config': config, 'correct': k, 'participants': len(v),
                             'majority_rate': p0, 'p_one_sided': stats.binomtest(k, len(v), p0, alternative='greater').pvalue})
            participant.append(v.reset_index().assign(version=version, config=config))
        binomial = pd.DataFrame(binomial)
        participant = pd.concat(participant, ignore_index=True)
        print('\nBinomial test vs majority rate', round(p0, 3))
        print(binomial.round(4).to_string(index=False))

        # count the settings chosen in the outer folds
        choice_counts = tuning_log.groupby(['config', 'chosen']).size().rename('outer_folds').reset_index()
        choice_counts['share'] = choice_counts['outer_folds'] / len(sgkf_splits)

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
        # save the run information: settings, versions, timing
        info = {'input': input_file, 'version': version, 'participants': n_p, 'controls': int((labels == 0).sum()),
                'patients': int((labels == 1).sum()), 'rows': int(rows_of(version, np.arange(n_p)).sum()),
                'thin': 'every ' + str(thin) + 'th row', 'seed': random_seed,
                'outer': str(n_repeats) + ' x ' + str(n_splits) + '-fold, grouped by participant',
                'inner': str(n_splits) + '-fold, grouped by participant', 'models': str(models),
                'rf_features': str(rf_features), 'xgb_features': str(xgb_features),
                'switches': ' '.join(sys.argv[1:]) or 'none', 'python': sys.version.split()[0],
                'platform': platform.platform(), 'numpy': np.__version__, 'pandas': pd.__version__,
                'scipy': scipy.__version__, 'scikit-learn': sklearn.__version__,
                'imbalanced-learn': imblearn.__version__, 'xgboost': xgboost.__version__,
                'joblib': joblib.__version__, 'minutes': round((time.time() - t0) / 60, 1)}
        pd.Series(info).to_csv(os.path.join(output_dir, 'run_info.csv'), header=['value'], index_label='setting')
        print('\nSaved to', output_dir)

    print('\nTotal time', round((time.time() - start_time) / 60, 1), 'min')



"""
REPORT TABLES
"""
# the tables of the excel file are built from the csv files of the results folder
# can be made for an earlier run (--report-only) without running the analysis again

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
    ['table_tests', 'vs majority: corrected resampled t-test of balanced accuracy over the same folds (two-sided). Binomial: participants classed correctly by their vote over the repeats (a tie counts as wrong) against the majority rate (one-sided).'],
    ['confusion_by_vote', 'Each participant counted once, by the class most of the repeats gave them, and ties shown apart.'],
    ['confusion_per_repeat', 'Each repeat classifies every participant once, mean count over the repeats.'],
    ['overall_report', 'Accuracy and the macro average (unweighted mean of controls and patients) of precision, recall and F1 in each repeat, and the mean and 2.5th-97.5th percentile over the repeats. Macro recall = balanced accuracy of that repeat. Precision of a class with no participant predicted in it = 0.'],
    ['per_class_report', 'Precision, recall and F1 for each class in each repeat, and the mean and 2.5th-97.5th percentile over the repeats. Recall of patients = sensitivity, recall of controls = specificity.'],
    ['per_driver', 'Score = mean predicted probability of the driver\'s rows of being a patient (threshold 0.5). Interval = 2.5th-97.5th percentile of the driver\'s scores over the repeats: how stable the score is across repeated cross-validations, not a confidence interval in the strict sense, because the repeats share most of their training data. Call: confidently patient (whole interval above the threshold), confidently control (whole interval below), otherwise uncertain.'],
    ['summary_metrics', 'The numbers behind table_main: mean and corrected 95% CI of every metric. Version: urban = the urban low traffic scenario only, both = the urban low traffic and motorway scenarios together.'],
    ['comparisons', 'Nadeau-Bengio corrected resampled t-tests of balanced accuracy over the same outer folds (two-sided).'],
    ['tuning_choice_counts', 'Settings chosen by the inner cross-validation, and in how many outer folds.'],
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
    takes as input a results folder and a file name and returns the table 
    """
    path = os.path.join(folder, name)
    return pd.read_csv(path) if os.path.isfile(path) else pd.DataFrame()


def report_tables(folder, keep):
    """
    takes as input a results folder and a filter of the configurations, and returns the report
    tables of the configurations : the main table, the tests, the confusion matrices, the
    overall and per-class reports and the per-driver tables
    """
    summary = pd.read_csv(os.path.join(folder, 'summary_metrics.csv'))
    preds = pd.read_csv(os.path.join(folder, 'predictions_out_of_fold.csv'))
    # keep the configurations of one model (and the majority class)
    summary = summary[summary['config'].map(keep)].reset_index(drop=True)
    preds = preds[preds['config'].map(keep)].reset_index(drop=True)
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


def save_excel(tables, path, folder, model):
    """
    takes as input a dictionary of tables, the path of the excel file, the results folder and the
    model of the file, and saves every table in its own sheet, with a sheet of notes (folder, run
    information with the inputs of that model only, and notes)
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    info = pd.read_csv(os.path.join(folder, 'run_info.csv'), index_col=0)['value']
    # the inputs of the other model are left out
    info = info.drop([k for k in ['rf_features', 'xgb_features'] if k != model.lower() + '_features'], errors='ignore')
    with pd.ExcelWriter(path, engine='openpyxl') as xl:
        for name, t in tables.items():
            if len(t):
                t.to_excel(xl, sheet_name=name, index=False)
                number_formats(xl.sheets[name], t)
        pd.DataFrame([['folder', os.path.basename(os.path.normpath(folder))]] + [[k, v] for k, v in info.items()]
                     + [['', '']] + [nt for nt in notes if nt[0] in tables],
                     columns=['item', 'value']).to_excel(xl, sheet_name='notes', index=False)
    print('Saved', path)



# make the excel files when the script is run directly: after the analysis, or with --report-only
if __name__ == '__main__':

    """
    EXCEL FILES
    """
    # the results folders of this run one per version, or with --report-only
    if report_only is not None:
        results_dirs = [report_only]
    else:
        results_dirs = [os.path.join(os.getcwd(), 'results_07_' + v + '_' + stamp) for v in versions]
    for results_dir in results_dirs:
        run_info = pd.read_csv(os.path.join(results_dir, 'run_info.csv'), index_col=0)['value']
        version = run_info['version']
        # one excel file per model of the run (only the models of the settings above), so that a
        # rerun of one model replaces only its own file
        for model in [m for m in models if m in str(run_info['models'])]:
            def keep(c):
                """
                takes as input a configuration and returns whether it belongs to the model (or is
                the majority class)
                """
                return c.startswith(model) or c == 'Majority class'
            tables = report_tables(results_dir, keep)
            # the results tables of the folder, for the configurations of the model
            summary = read_results(results_dir, 'summary_metrics.csv')
            tables['summary_metrics'] = summary[summary['config'].map(keep)]
            comp = read_results(results_dir, 'comparisons_nadeau_bengio.csv')
            tables['comparisons'] = comp[[all(keep(c) for c in x.split(' vs ')) for x in comp['comparison']]]
            counts = read_results(results_dir, 'tuning_choice_counts.csv')
            # the learning rate and the number of features of each choice joined by 'and', as in the tuning above
            counts['chosen'] = counts['chosen'].str.replace('; ', ' and ', regex=False)
            tables['tuning_choice_counts'] = counts[counts['config'].map(keep)]
            # the tuning grids of the settings above, with the reason for each range
            grids = pd.DataFrame(grid_reasons, columns=['model', 'parameter', 'values', 'reason'])
            families = {'RF': ['RF', 'SMOTE-ENN (Test B)', 'all'], 'XGB': ['XGB', 'all']}
            tables['tuning_grids'] = grids[grids['model'].isin(families[model])]
            save_excel(tables, os.path.join('excel', '07_rows_' + version + '_' + model + '.xlsx'), results_dir, model)
            print(tables['table_main'][['Configuration', 'Balanced accuracy', 'Sensitivity', 'Specificity', 'ROC-AUC']].to_string(index=False))
