
#  8: exploratory analysis for sliding window
# classification of controls and patients from the time series of the athens simulator cut into
# consecutive time windows, each window summarised by driving measures, following published work:
#   -  Katrakazas 2020(NTUA, the same athens simulator): scenarios cut into consecutive
#     30-s, 1-min and 5-min windows, mean and sd of speed and acceleration per window, random forest,
#      standstill windows were removed
#   - saeb et al. 2017 (gigascience 6:gix019): the windows of one person must never be split between
#     training and test (subject-wise cv), otherwise accuracy is overestimated
# what it does:
#   - athens (NTU) only, rows thinned to 10 per second as in 07, in two versions: the urban low
#     traffic setting only, and the urban low traffic and motorway settings together
#   - consecutive 30-s windows (no overlap), starting when the car first moves
#   - per window: mean and sd of speed, acceleration, accelerator and brake, mean gear, sd of
#     steering, sd of lateral position (sdlp), share of time following a
#     car within 5 s and headway mean and sd while following, share of the window during and before
#     scripted events, with the urban low traffic and motorway settings together, which setting the window
#     is from (urban low traffic or motorway),  the lateral offset from the reference line
#     of the training controls, computed inside every fold
#   - stratified 5-fold over participants repeated 20 times , so all the
#     windows of a person are in training or all in test, inside every outer fold an inner stratified
#     5-fold over the training participants chooses the model settings by participant-level
#     balanced accuracy
#   - random forest, logistic regression and xgboost, all with class weights
#   - each participant is classified by the mean predicted probability of their windows (>= 0.5)
#     participant-level metrics with corrected 95% ci, binomial test and label-permutation test
#     (1,000 permutations, each rerunning the whole nested procedure)
# input: timeseries_data.csv 
# output: to the results  folder with one csv per table,  one excel file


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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import balanced_accuracy_score, recall_score, f1_score, roc_auc_score, \
    matthews_corrcoef, average_precision_score, accuracy_score, precision_recall_fscore_support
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

# define whether to run the permutation test and the number of permutations
# permutation reruns the whole nested procedure
run_permutation_test = True
n_permutations = 1000

# define the versions 
versions = ['urban', 'both']
# optional switches, so the settings above never need editing:
#   %run 08_timeseries_windows.py --urban-only        only the urban low traffic 
#   %run 08_timeseries_windows.py --both-only         the urban low traffic and motorway together
#   %run 08_timeseries_windows.py --no-permutations   skip the permutation test
if '--urban-only' in sys.argv:
    versions = ['urban']
if '--both-only' in sys.argv:
    versions = ['both']
if '--no-permutations' in sys.argv:
    run_permutation_test = False

# optional switch for only the report
# without running the analysis again:
#   %run 08_timeseries_windows.py --report-only results_*file name*
report_only = sys.argv[sys.argv.index('--report-only') + 1] if '--report-only' in sys.argv else None

# define the windows as in Katrakazas 2020 : 30 s, consecutive (no
# overlap), drop the windows where the car stands still in more than half of the rows
window_s = 30
max_standstill = 0.5

# define following (time headway up to 5 s), the distance bins (m) of the lateral reference and the
# least number of controls behind a reference value
follow_s = 5.0
bin_m = 5.0
min_ref_controls = 3

# define the model settings tried in the inner folds, simple to complex (on a tie the first is kept)
grids = {'RF': [{'max_depth': d, 'min_samples_leaf': l} for d in [3, None] for l in [10, 1]],
         'LR': [{'C': c} for c in [0.01, 0.1, 1, 10]],
         'XGB': [{'max_depth': d} for d in [2, 4, 6]]}
models = ['RF', 'LR', 'XGB']
grid_reasons = [
    ['all', 'window length', '30 s, consecutive (fixed)', 'Katrakazas, Antoniou & Yannis (same simulator) used consecutive 30-s, 1-min and 5-min windows, and their best predictors came from 30-s windows. 5 min would leave 0-2 windows per scenario here.'],
    ['RF', 'max_depth x min_samples_leaf', '3, None x 10, 1', 'Shallow and fully grown trees, 200 trees, sqrt features, balanced_subsample (fixed).'],
    ['LR', 'C', '0.01, 0.1, 1, 10', 'L2 penalty, median imputation and standardization fitted on the training windows.'],
    ['XGB', 'max_depth', '2, 4, 6', '200 trees, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8 (fixed), balanced sample weights.'],
    ['all', 'class balance', 'class weights', 'Imbalance handling made no difference in 03, and one strategy keeps the number of analyses down.'],
    ['all', 'inner scoring', 'participant-level balanced accuracy, inner stratified 5-fold over participants', 'The unit of analysis is the participant.'],
    ['all', 'participant score', 'mean window probability, patient if >= 0.5', 'As in 07.'],
]

start_time = time.time()
stamp = time.strftime('%Y%m%d_%H%M')
events = ['During events', 'Before events']


"""
LOAD DATA
"""
# read the time series (01)
cols = ['contestant_class', 'contestant', 'location', 'track', 'event_class', 'time_s', 'cumulative_distance',
        'speed_mps', 'acceleration', 'accelerator', 'gear', 'brake', 'steering', 'headway_s', 'lateral_pos_m']
raw = pd.read_csv(input_file, usecols=cols)
# keep the athens simulator only, in time order
raw = raw[raw.location == 'NTU']
raw = raw.sort_values(['contestant', 'track', 'time_s'], kind='mergesort')
# the windows start when the car first moves, and stops later in the scenario are kept (the windows are in time)
raw = raw.loc[raw['cumulative_distance'] > 0]
# keep every 6th row of each scenario, urban low traffic and motorway (about 10 per second)
raw = raw.groupby(['contestant', 'track'], group_keys=False).apply(lambda g: g.iloc[::thin])
raw = raw.reset_index(drop=True)
# the distance bin of every row
raw['bin'] = np.floor(raw['cumulative_distance'] / bin_m).astype(int)

# the participants and their labels (control 0, patient 1)
participants = np.array(sorted(raw.contestant.unique()))
labels = np.array([int(raw.loc[raw.contestant == p, 'contestant_class'].iloc[0] == 'Patient') for p in participants])
n_p = len(participants)
pidx = {p: i for i, p in enumerate(participants)}
row_p = raw['contestant'].map(pidx).values
print('Input:', input_file, '| Athens participants:', n_p, '| controls:', int((labels == 0).sum()),
      '| patients:', int((labels == 1).sum()), '| rows kept (from first movement, every ' + str(thin) + 'th row):', len(raw))


"""
WINDOWS
"""
# the rows of each window (start and end index in raw) and the measures that do not depend on the
# fold, and the windows are cut separately in each scenario (urban low traffic and motorway)
static_names = ['speed_mean', 'speed_sd', 'acceleration_mean', 'acceleration_sd', 'accelerator_mean',
                'accelerator_sd', 'brake_mean', 'brake_sd', 'gear_mean', 'steering_sd', 'lateral_sd',
                'following_share', 'headway_following_mean', 'headway_following_sd', 'share_during_events',
                'share_before_events', 'urban']


def sd(x):
    """
    takes as input an array and returns its sd without the missing values
    """
    x = x[~np.isnan(x)]
    return np.std(x, ddof=1) if len(x) > 1 else np.nan


def mean(x):
    """
    takes as input an array and returns its mean without the missing values
    """
    x = x[~np.isnan(x)]
    return np.mean(x) if len(x) else np.nan


# the rows of every scenario urban low traffic and motorway), the columns as arrays and the events
scenarios = raw.groupby(['contestant', 'track'], sort=False).indices
arr = {c: raw[c].values.astype(float) for c in ['time_s', 'speed_mps', 'acceleration', 'accelerator', 'brake', 'gear',
                                                 'steering', 'headway_s', 'lateral_pos_m']}
ev = raw['event_class'].values
# cut the windows of every scenario (urban low traffic and motorway) and summarise them
rows = []
for (p, tr), idx in scenarios.items():
    t = arr['time_s'][idx]
    starts = np.arange(t[0], t[-1] - window_s + 1e-9, window_s)
    for s in starts:
        a = idx[0] + np.searchsorted(t, s, side='left')
        b = idx[0] + np.searchsorted(t, s + window_s, side='left')
        if b - a < 2:
            continue
        # drop the windows where the car mostly stands still
        v = arr['speed_mps'][a:b]
        if (v == 0).mean() > max_standstill:
            continue
        hw = arr['headway_s'][a:b]
        fol = ~np.isnan(hw) & (hw <= follow_s)
        rows.append([pidx[p], tr, a, b, s,
                     mean(v), sd(v),
                     mean(arr['acceleration'][a:b]), sd(arr['acceleration'][a:b]),
                     mean(arr['accelerator'][a:b]), sd(arr['accelerator'][a:b]),
                     mean(arr['brake'][a:b]), sd(arr['brake'][a:b]),
                     mean(arr['gear'][a:b]), sd(arr['steering'][a:b]), sd(arr['lateral_pos_m'][a:b]),
                     fol.mean(), mean(hw[fol]), sd(hw[fol]),
                     (ev[a:b] == events[0]).mean(), (ev[a:b] == events[1]).mean(),
                     int(tr == 'Urban Low Traffic')])
W = pd.DataFrame(rows, columns=['p', 'track', 'a', 'b', 'start_s'] + static_names)
print('Windows of', window_s, 's:', len(W), '| per participant (urban low traffic, motorway):',
      W[W.urban == 1].groupby('p').size().median(), ',', W[W.urban == 0].groupby('p').size().median())


"""
LATERAL OFFSET (inside the folds)
"""
# |rspur - reference| per row, the reference being the mean rspur of the reference controls in each
# 5 m of distance along the route where at least 3 controls drove, separately for the urban low
# traffic and the motorway scenario, and each
# reference control is measured leave-one-out, and the value of a window is the mean of its rows

# create the matrices participant x bin with the mean rspur of each participant in each bin
tracks = sorted(raw.track.unique())
nb = {tr: int(raw.loc[raw.track == tr, 'bin'].max()) + 1 for tr in tracks}
M = {}
for tr in tracks:
    sub = raw[raw.track == tr]
    M[tr] = np.full((n_p, nb[tr]), np.nan)
    for (p, b), v in sub.groupby(['contestant', 'bin'])['lateral_pos_m'].mean().items():
        M[tr][pidx[p], b] = v
track_rows = {tr: (raw.track == tr).values for tr in tracks}
part_rows = [row_p == i for i in range(n_p)]


def reference(Mt, members):
    """
    takes as input a matrix participant x bin and the reference controls, and returns the mean of
    the reference controls in every bin (nan where fewer than min_ref_controls controls have data)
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
    every row, with references from the controls among the reference participants (those controls
    are measured leave-one-out)
    """
    controls = [i for i in ref_participants if y[i] == 0]
    out = np.full(len(raw), np.nan)
    for tr in tracks:
        full = reference(M[tr], controls)
        for i in range(n_p):
            m = track_rows[tr] & part_rows[i]
            if not m.any():
                continue
            ref = reference(M[tr], [c for c in controls if c != i]) if i in controls else full
            out[m] = np.abs(raw['lateral_pos_m'].values[m] - ref[raw['bin'].values[m]])
    return out


def window_offset(off):
    """
    takes as input the offsets of the rows, and returns the mean offset of the rows of every window
    rows without a reference are left out
    """
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(off))])
    cn = np.concatenate([[0], np.cumsum(~np.isnan(off))])
    a, b = W['a'].values, W['b'].values
    n = cn[b] - cn[a]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(n > 0, (cs[b] - cs[a]) / n, np.nan)


def features(version):
    """
    takes as input a version and returns the features of its windows
    """
    return [f for f in static_names if not (version == 'urban' and f == 'urban')] + ['lateral_offset_mean']


# the measures of the windows that do not depend on the fold, for every version
static = {}
for ver in ['urban', 'both']:
    keep = (W.urban == 1).values if ver == 'urban' else np.ones(len(W), dtype=bool)
    static[ver] = (W[features(ver)[:-1]].values.astype(float), W['p'].values, keep)


def design(version, off):
    """
    takes as input a version and the offsets of the rows, and returns the window table of the
    version: X (windows x features) and the participant of every window
    """
    Xs, wp, keep = static[version]
    X = np.column_stack([Xs, window_offset(off)])
    return X[keep], wp[keep]


"""
MODELS AND METRICS
"""


def fit(model, params, X, y_win, seed):
    """
    takes as input a model, its settings, the training windows, their labels and a seed, and
    returns the fitted model (with class weights)
    """
    if model == 'RF':
        clf = RandomForestClassifier(n_estimators=200, max_features='sqrt', class_weight='balanced_subsample',
                                     n_jobs=1, random_state=seed, **params)
        return clf.fit(X, y_win)
    if model == 'LR':
        # median imputation and standardisation fitted on the training windows
        med = np.nanmedian(X, axis=0)
        Xi = np.where(np.isnan(X), med, X)
        sc = StandardScaler().fit(Xi)
        clf = LogisticRegression(C=params['C'], class_weight='balanced', max_iter=5000).fit(sc.transform(Xi), y_win)
        return (clf, med, sc)
    clf = XGBClassifier(n_estimators=200, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                        objective='binary:logistic', eval_metric='logloss', tree_method='hist', n_jobs=1,
                        random_state=seed, **params)
    return clf.fit(X, y_win, sample_weight=compute_sample_weight('balanced', y_win))


def predict(model, clf, X):
    """
    takes as input a model, the fitted model and windows, and returns the predicted probabilities
    """
    if model == 'LR':
        clf, med, sc = clf
        return clf.predict_proba(sc.transform(np.where(np.isnan(X), med, X)))[:, 1]
    return clf.predict_proba(X)[:, 1]


def per_participant(win_p, prob):
    """
    takes as input the participant of every window and the predicted probabilities, and returns the
    participants, the mean predicted probability of their windows and their class (mean >= 0.5)
    """
    s = pd.Series(prob).groupby(win_p).mean()
    return s.index.values, s.values, (s.values >= 0.5).astype(int)


# define the metrics to summarise
metric_names = ['balanced_accuracy', 'sensitivity', 'specificity', 'macro_f1', 'roc_auc', 'mcc', 'pr_auc', 'accuracy']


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
    if len(np.unique(y_true)) == 2 and len(np.unique(score)) > 1:
        out['roc_auc'] = roc_auc_score(y_true, score)
        out['pr_auc'] = average_precision_score(y_true, score)
    else:
        out['roc_auc'] = 0.5
        out['pr_auc'] = float(np.mean(y_true))
    return out


"""
ONE OUTER FOLD
"""


def tune(version, train_part, y, seed):
    """
    takes as input a version, the training participants, the labels and a seed, and returns the
    best setting of every model by participant-level balanced accuracy in an inner stratified
    5-fold over the training participants (the windows of a participant always stay together)
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = {}
    for in_tr, in_va in skf.split(np.zeros(len(train_part)), y[train_part]):
        tr, va = train_part[in_tr], train_part[in_va]
        off = lateral_offset(tr, y)
        X, wp = design(version, off)
        m_tr, m_va = np.isin(wp, tr), np.isin(wp, va)
        for model in models:
            for k, params in enumerate(grids[model]):
                clf = fit(model, params, X[m_tr], y[wp[m_tr]], seed)
                pid, _, pred = per_participant(wp[m_va], predict(model, clf, X[m_va]))
                scores.setdefault((model, k), []).append(balanced_accuracy_score(y[pid], pred))
    # choose the setting with the best mean score (the first maximum: the simpler setting)
    best = {}
    for model in models:
        means = [np.mean(scores[(model, k)]) for k in range(len(grids[model]))]
        j = int(np.argmax(means))
        best[model] = (j, means[j])
    return best


def run_fold(version, rep, fold, train_part, test_part, y, record=True):
    """
    takes as input a version, one outer fold and the labels, tunes the models, refits them on all
    the training participants, evaluates them on the test participants and returns the metrics,
    the predictions and the tuning of the fold (record=False: only the metrics, for the permutations)
    """
    seed = random_seed + 1000 * rep + fold
    best = tune(version, train_part, y, seed)
    off = lateral_offset(train_part, y)
    res, preds, tuning = [], [], []
    for model in models:
        k, inner_score = best[model]
        X, wp = design(version, off)
        m_tr, m_te = np.isin(wp, train_part), np.isin(wp, test_part)
        clf = fit(model, grids[model][k], X[m_tr], y[wp[m_tr]], seed)
        pid, score, pred = per_participant(wp[m_te], predict(model, clf, X[m_te]))
        m = metrics(y[pid], pred, score)
        res.append({'version': version, 'repeat': rep, 'fold': fold, 'model': model, **m,
                    'test_participants': len(pid)})
        if not record:
            continue
        pid_t, _, pred_t = per_participant(wp[m_tr], predict(model, clf, X[m_tr]))
        tr_ba = balanced_accuracy_score(y[pid_t], pred_t)
        res[-1]['train_balanced_accuracy'] = tr_ba
        tuning.append({'version': version, 'repeat': rep, 'fold': fold, 'model': model,
                       'chosen': str(grids[model][k]), 'inner_cv_balanced_accuracy': inner_score,
                       'outer_train_balanced_accuracy': tr_ba, 'outer_test_balanced_accuracy': m['balanced_accuracy'],
                       'train_windows': int(m_tr.sum()), 'test_windows': int(m_te.sum())})
        for i, s, p in zip(pid, score, pred):
            preds.append({'version': version, 'repeat': rep, 'fold': fold, 'model': model,
                          'contestant': participants[i], 'true': y[i], 'score': s, 'pred': p})
    # the majority class baseline (the larger class of the training participants)
    majority = int(np.bincount(y[train_part]).argmax())
    pid = np.sort(test_part)
    m = metrics(y[pid], np.full(len(pid), majority), np.full(len(pid), 0.5))
    res.append({'version': version, 'repeat': rep, 'fold': fold, 'model': 'Majority class', **m,
                'test_participants': len(pid)})
    if record:
        for i in pid:
            preds.append({'version': version, 'repeat': rep, 'fold': fold, 'model': 'Majority class',
                          'contestant': participants[i], 'true': y[i], 'score': 0.5, 'pred': majority})
    return res, preds, tuning


def outer_splits(y, repeats, seed=random_seed, same_as_07=True):
    """
    takes as input the labels, the number of repeats and a seed, and returns the folds over the
    participants, stratified by class (the windows of a participant always stay together), the
    real run uses exactly the folds or 3 controls in every test fold, and the permutation
    test uses plain stratified folds, because with shuffled labels StratifiedGroupKFold can leave a
    fold with almost no controls
    """
    out = []
    for rep in range(repeats):
        if same_as_07:
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
            split = cv.split(np.zeros(n_p), y, groups=np.arange(n_p))
        else:
            split = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep).split(np.zeros(n_p), y)
        for fold, (tr, te) in enumerate(split):
            out.append((rep, fold, tr, te))
    return out


def permutation_run(version, perm):
    """
    takes as input a version and the number of a permutation, shuffles the labels across the
    participants, reruns the whole procedure on new stratified folds and returns the
    mean balanced accuracy of every model
    """
    rng = np.random.RandomState(random_seed + 100000 + perm)
    y = rng.permutation(labels)
    res = [r for rep, fold, tr, te in outer_splits(y, 1, seed=random_seed + 100000 + perm, same_as_07=False)
           for r in run_fold(version, rep, fold, tr, te, y, record=False)[0]]
    d = pd.DataFrame(res)
    return d[d.model != 'Majority class'].groupby('model')['balanced_accuracy'].mean().to_dict()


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
    takes as input the values of two models over the same outer folds and the training and test
    sizes, and returns the mean difference, t and p of the nadeau-bengio corrected resampled
    t-test (two-sided)
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    J = len(d)
    se = np.sqrt((1.0 / J + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else 0.0
    return d.mean(), t, 2 * stats.t.sf(abs(t), J - 1)




# run the analysis only when the script is run directly (needed for the parallel processing on
# windows), and not with --report-only
if __name__ == '__main__' and report_only is None:

    for version in versions:
        """
        NESTED CROSS-VALIDATION, ONE VERSION
        """
        # create the results folder of the version and the outer folds (those of 07)
        output_dir = os.path.join(os.getcwd(), 'results_08_' + version + '_' + stamp)
        os.makedirs(output_dir, exist_ok=True)
        t0 = time.time()
        splits = outer_splits(labels, n_repeats)
        print('\n' + '=' * 70 + '\nVersion:', version, '|', n_repeats, 'x', n_splits,
              'participant-grouped folds | windows', window_s, 's | models:', models)
        # run the outer folds in parallel
        out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_fold)(version, rep, fold, tr, te, labels)
                                                 for rep, fold, tr, te in splits)
        print('Nested CV took', round((time.time() - t0) / 60, 1), 'min')
        # collect the results of the folds
        fold_metrics = pd.DataFrame([r for o in out for r in o[0]])
        predictions = pd.DataFrame([r for o in out for r in o[1]])
        tuning_log = pd.DataFrame([r for o in out for r in o[2]])

        # calculate the results with corrected 95% ci
        n_test = n_p / n_splits
        n_train = n_p - n_test
        summary = []
        for model, g in fold_metrics.groupby('model', sort=False):
            row = {'version': version, 'model': model}
            for mname in metric_names + ['train_balanced_accuracy']:
                if mname in g and g[mname].notna().any():
                    m, lo, hi = corrected_ci(g[mname], n_train, n_test)
                    row[mname], row[mname + '_ci_low'], row[mname + '_ci_high'] = m, lo, hi
            summary.append(row)
        summary = pd.DataFrame(summary)
        print('\nResults per participant (mean over', len(splits), 'outer folds, corrected 95% CI)')
        print(summary[['model', 'balanced_accuracy', 'balanced_accuracy_ci_low', 'balanced_accuracy_ci_high',
                       'sensitivity', 'specificity', 'roc_auc', 'train_balanced_accuracy']].round(3).to_string(index=False))

        # comparisons (nadeau-bengio): every model vs the majority class, and between models
        key = lambda c: fold_metrics[fold_metrics.model == c].sort_values(['repeat', 'fold'])['balanced_accuracy'].values
        pairs = [(m, 'Majority class') for m in models] + list(itertools.combinations(models, 2))
        comparisons = pd.DataFrame([dict(zip(['comparison', 'mean_difference', 't', 'p'],
                                             [a + ' vs ' + b, *corrected_ttest(key(a), key(b), n_train, n_test)]))
                                    for a, b in pairs])
        print('\nComparisons of balanced accuracy (Nadeau-Bengio)')
        print(comparisons.round(4).to_string(index=False))

        # binomial test: the majority vote of each participant over the repeats (a tie counts as wrong)
        p0 = max(labels.mean(), 1 - labels.mean())
        binomial, participant = [], []
        for model, g in predictions.groupby('model', sort=False):
            v = g.groupby('contestant').agg(true=('true', 'first'), votes_patient=('pred', 'sum'),
                                            repeats=('pred', 'size'), mean_score=('score', 'mean'))
            v['share_correct'] = g.assign(ok=(g.pred == g.true)).groupby('contestant')['ok'].mean()
            v['vote'] = np.where(v.votes_patient * 2 > v.repeats, 1, np.where(v.votes_patient * 2 < v.repeats, 0, -1))
            k = int((v.vote == v.true).sum())
            binomial.append({'version': version, 'model': model, 'correct': k, 'participants': len(v),
                             'majority_rate': p0, 'p_one_sided': stats.binomtest(k, len(v), p0, alternative='greater').pvalue})
            participant.append(v.reset_index().assign(version=version, model=model))
        binomial = pd.DataFrame(binomial)
        participant = pd.concat(participant, ignore_index=True)
        print('\nBinomial test vs majority rate', round(p0, 3))
        print(binomial.round(4).to_string(index=False))

        # count the settings chosen in the outer folds
        choice_counts = tuning_log.groupby(['model', 'chosen']).size().rename('outer_folds').reset_index()
        choice_counts['share'] = choice_counts['outer_folds'] / len(splits)

        """
        PERMUTATION TEST
        """
        # the labels are shuffled across the participants, with new stratified group folds for the
        # shuffled labels and the whole procedure (lateral reference, windows, tuning) rerun for one
        # repeat of 5 folds, the statistic is the mean balanced accuracy over those 5 folds,
        # compared with the first repeat of the real run
        perm_tests, perm_null = pd.DataFrame(), pd.DataFrame()
        if run_permutation_test:
            t1 = time.time()
            print('\nPermutation test:', n_permutations, 'permutations')
            # run the permutations in parallel and calculate p for every model
            null = Parallel(n_jobs=n_jobs, verbose=5)(delayed(permutation_run)(version, i)
                                                      for i in range(n_permutations))
            perm_null = pd.DataFrame(null)
            perm_null.insert(0, 'permutation', range(n_permutations))
            rows = []
            for model in models:
                obs = fold_metrics[(fold_metrics.model == model) & (fold_metrics.repeat == 0)]['balanced_accuracy'].mean()
                nv = perm_null[model].values
                rows.append({'version': version, 'model': model, 'observed_balanced_accuracy': obs,
                             'null_mean': nv.mean(), 'null_p95': np.percentile(nv, 95), 'permutations': len(nv),
                             'p': (np.sum(nv >= obs - 1e-12) + 1) / (len(nv) + 1)})
            perm_tests = pd.DataFrame(rows)
            print(perm_tests.round(4).to_string(index=False))
            print('Permutation test took', round((time.time() - t1) / 60, 1), 'min')

        """
        SAVE RESULTS
        """
        def save(d, name):
            """
            takes as input a dataframe and a file name and saves the dataframe in the results folder
            """
            if isinstance(d, pd.DataFrame) and len(d):
                d.to_csv(os.path.join(output_dir, name), index=False)

        # the number of windows of every participant
        win_counts = W[W.urban == 1] if version == 'urban' else W
        win_counts = win_counts.groupby(['track', 'p']).size().rename('windows').reset_index()
        win_counts['contestant'] = participants[win_counts['p'].values]
        save(summary, 'summary_metrics.csv')
        save(fold_metrics, 'fold_metrics.csv')
        save(comparisons, 'comparisons_nadeau_bengio.csv')
        save(binomial, 'binomial_tests.csv')
        save(perm_tests, 'permutation_tests.csv')
        save(perm_null, 'permutation_null.csv')
        save(predictions, 'predictions_out_of_fold.csv')
        save(participant, 'participant_predictions.csv')
        save(tuning_log, 'tuning_log.csv')
        save(choice_counts, 'tuning_choice_counts.csv')
        save(pd.DataFrame(grid_reasons, columns=['model', 'parameter', 'values', 'reason']), 'tuning_grids.csv')
        save(win_counts.drop(columns='p'), 'window_counts.csv')
        # save the run information: settings, versions, timing
        info = {'input': input_file, 'version': version, 'participants': n_p, 'controls': int((labels == 0).sum()),
                'patients': int((labels == 1).sum()), 'rows': len(raw), 'thin': 'every ' + str(thin) + 'th row',
                'window_s': window_s, 'max_standstill': max_standstill, 'follow_s': follow_s,
                'features': str(features(version)), 'seed': random_seed,
                'outer': str(n_repeats) + ' x ' + str(n_splits) + '-fold, grouped by participant',
                'inner': str(n_splits) + '-fold, grouped by participant',
                'permutations': n_permutations if run_permutation_test else 0,
                'switches': ' '.join(sys.argv[1:]) or 'none', 'python': sys.version.split()[0],
                'platform': platform.platform(), 'numpy': np.__version__, 'pandas': pd.__version__,
                'scipy': scipy.__version__, 'scikit-learn': sklearn.__version__, 'xgboost': xgboost.__version__,
                'joblib': joblib.__version__, 'minutes': round((time.time() - t0) / 60, 1)}
        pd.Series(info).to_csv(os.path.join(output_dir, 'run_info.csv'), header=['value'], index_label='setting')
        print('\nSaved to', output_dir)

    print('\nTotal time', round((time.time() - start_time) / 60, 1), 'min')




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

# define the notes of the tables (written in the sheet 'notes')
notes = [
    ['table_main', 'Mean over all outer folds with the Nadeau-Bengio corrected 95% CI. Limits outside the possible range are cut at 0 and 1 (MCC: -1 and 1).'],
    ['table_tests', 'vs majority: corrected resampled t-test of balanced accuracy over the same folds (two-sided). Binomial: participants classed correctly by their vote over the repeats (a tie counts as wrong) against the majority rate (one-sided). Permutation: labels shuffled, whole procedure rerun for one repeat of 5 folds, and p = (permutations at or above the observed value + 1) / (permutations + 1).'],
    ['confusion_by_vote', 'Each participant counted once, by the class most of the repeats gave them, and ties shown apart.'],
    ['confusion_per_repeat', 'Each repeat classifies every participant once, mean count over the repeats.'],
    ['overall_report', 'Accuracy and the macro average (unweighted mean of controls and patients) of precision, recall and F1 in each repeat, and the mean and 2.5th-97.5th percentile over the repeats. Macro recall = balanced accuracy of that repeat. Precision of a class with no participant predicted in it = 0.'],
    ['per_class_report', 'Precision, recall and F1 for each class in each repeat, and the mean and 2.5th-97.5th percentile over the repeats. Recall of patients = sensitivity, recall of controls = specificity.'],
    ['per_driver', 'Score = mean predicted probability of the driver\'s windows of being a patient (threshold 0.5). Interval = 2.5th-97.5th percentile of the driver\'s scores over the repeats: how stable the score is across repeated cross-validations, not a confidence interval in the strict sense, because the repeats share most of their training data. Call: confidently patient (whole interval above the threshold), confidently control (whole interval below), otherwise uncertain.'],
    ['summary_metrics', 'The numbers behind table_main: mean and corrected 95% CI of every metric. Version: urban = the urban low traffic scenario only, both = the urban low traffic and motorway scenarios together.'],
    ['comparisons', 'Nadeau-Bengio corrected resampled t-tests of balanced accuracy over the same outer folds (two-sided).'],
    ['tuning_choice_counts', 'Settings chosen by the inner cross-validation, and in how many outer folds.'],
    ['permutation_null', 'Mean balanced accuracy of every model in every permutation.'],
    ['window_counts', 'Number of 30-s windows of every participant and scenario (urban low traffic, motorway).'],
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
    # the permutation test
    perm_file = os.path.join(folder, 'permutation_tests.csv')
    if os.path.isfile(perm_file):
        p = pd.read_csv(perm_file)
        on = [c for c in keys if c in p]
        tests = tests.merge(p[on + ['observed_balanced_accuracy', 'null_mean', 'permutations', 'p']]
                            .rename(columns={'observed_balanced_accuracy': 'Permutation: observed',
                                             'null_mean': 'Permutation: null mean', 'permutations': 'Permutations',
                                             'p': 'Permutation p'}), on=on, how='left')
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



# make the excel files when the script is run directly: after the analysis, or with --report-only
if __name__ == '__main__':

    """
    EXCEL FILES
    """
    # the results folders of this run (one per version), or of the earlier run given with --report-only
    if report_only is None:
        results_dirs = [os.path.join(os.getcwd(), 'results_08_' + v + '_' + stamp) for v in versions]
    else:
        results_dirs = [report_only]
    for results_dir in results_dirs:
        run_info = pd.read_csv(os.path.join(results_dir, 'run_info.csv'), index_col=0)['value']
        version = run_info['version']
        # the report tables, and the results tables of the folder
        tables = report_tables(results_dir)
        tables['summary_metrics'] = read_results(results_dir, 'summary_metrics.csv')
        tables['comparisons'] = read_results(results_dir, 'comparisons_nadeau_bengio.csv')
        tables['permutation_null'] = read_results(results_dir, 'permutation_null.csv')
        tables['tuning_choice_counts'] = read_results(results_dir, 'tuning_choice_counts.csv')
        # the tuning grids of the settings above, with the reason for each range
        tables['tuning_grids'] = pd.DataFrame(grid_reasons, columns=['model', 'parameter', 'values', 'reason'])
        tables['window_counts'] = read_results(results_dir, 'window_counts.csv').rename(columns={'contestant': 'participant'})
        save_excel(tables, os.path.join('excel', '08_windows_' + version + '.xlsx'), results_dir)
        print(tables['table_main'][['Configuration', 'Balanced accuracy', 'Sensitivity', 'Specificity', 'ROC-AUC']].to_string(index=False))
