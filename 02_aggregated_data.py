# 2: the aggregated driving features of every participant, and the descriptive tables
# input: timeseries_data.csv 
#        participants/PhD research data-Depression-Driving.xlsx (participant info)
# output: aggregated_data.csv 
#         aggregated_data_headway15s.csv
#         02_aggregated_data.xlsx 


# import libraries
import os
from functools import reduce
import pandas as pd
import numpy as np
from scipy import stats


"""
READ THE TIME SERIES
"""
# define the columns needed from the time series
columns = ['contestant_class',
           'contestant',
           'location',
           'track',
           'time_s',
           'cumulative_distance',
           'speed_mps',
           'acceleration',
           'accelerator',
           'gear',
           'brake',
           'steering',
           'headway_s',
           'lane_offset_m'
           ]

# read the time series of both simulators 
df =pd.read_csv('timeseries_data.csv', usecols=columns, float_precision='round_trip')

# create the dataframe for the 'Urban Low Traffic' scenario
df_u = df[df['track'] == 'Urban Low Traffic']

# create the dataframe for the 'Motorway' scenario
df_m = df[df['track'] == 'Motorway']


"""
AGGREGATED DATA
"""
# calculate mean values for the 'Urban Low Traffic' scenario
df_u_mean = df_u.groupby(['contestant_class',
                          'contestant',
                          'location'
                          ], as_index=True
                         )[['speed_mps',
                            'acceleration',
                            'accelerator',
                            'gear',
                            'brake',
                            'steering',
                            'headway_s',
                            'lane_offset_m']].mean()

# calculate standard deviation for the 'Urban Low Traffic' scenario
df_u_std = df_u.groupby(['contestant_class',
                          'contestant',
                          'location'
                          ], as_index=True
                         )[['speed_mps',
                            'acceleration',
                            'accelerator',
                            'gear',
                            'brake',
                            'steering',
                            'headway_s',
                            'lane_offset_m']].std()

# calculate mean values for the 'Motorway' scenario
df_m_mean = df_m.groupby(['contestant_class',
                          'contestant',
                          'location'
                          ], as_index=True
                         )[['speed_mps',
                            'acceleration',
                            'accelerator',
                            'gear',
                            'brake',
                            'steering',
                            'headway_s',
                            'lane_offset_m']].mean()

# calculate standard deviation for the 'Motorway' scenario
df_m_std = df_m.groupby(['contestant_class',
                          'contestant',
                          'location'
                          ], as_index=True
                         )[['speed_mps',
                            'acceleration',
                            'accelerator',
                            'gear',
                            'brake',
                            'steering',
                            'headway_s',
                            'lane_offset_m']].std()


def rename_columns(df, prefix, suffix):
    """
    takes as inputs a dataframe, a prefix and a suffix and renames the columns
    of the dataframe adding these values before and after the column name
    """
    new_col_names = [(i, prefix + '_' + i + '_' + suffix) for i in df.columns.values]
    df.rename(columns = dict(new_col_names), inplace=True)

    return df


# rename the columns to join the datasets
df_u_mean = rename_columns(df_u_mean, 'urban', 'mean')
df_u_std = rename_columns(df_u_std, 'urban', 'std')
df_m_mean = rename_columns(df_m_mean, 'motorway', 'mean')
df_m_std = rename_columns(df_m_std, 'motorway', 'std')

# create a list of above dataframes in order to merge them
dataframes = [df_u_mean, df_u_std, df_m_mean, df_m_std]

# merge dataframes into one
df_agg = reduce(lambda  left, right: pd.merge(left, right,
                                              on=['contestant_class', 'contestant', 'location' ],
                                              how='outer'), dataframes)

# lane_offset_m mean/std: measures how far
# ahead or behind a driver is based on the data, and the lateral offset features are computed
# inside the cross-validation folds of lateral_data.csv 
# headway_s mean/std over all lead-vehicle rows: Athens count (100+s),
# Crete count never above 15s
# orientation is not used in time series
df_agg = df_agg.drop(columns=[c for c in df_agg.columns if 'lane_offset_m' in c or 'headway_s' in c
                              or 'orientation' in c])


def headway_features(df, prefix, cap_s):
    """
    takes as input a dataframe, a prefix and a headway cap and returns per participant the share
    of the simulation following a lead vehicle within seconds (time headway <= cap_s,
    missing headway = no lead vehicle = not following), and the mean and sd of time headway(s)
    while following
    """
    # define the rows in which the driver follows a car
    follow = df['headway_s'] <= cap_s
    # group the rows by participant
    g = df.assign(following=follow, headway_follow=df['headway_s'].where(follow)) \
          .groupby(['contestant_class', 'contestant', 'location'])
    return pd.DataFrame({
        prefix + '_following_share_' + str(cap_s) + 's': g['following'].mean(),
        prefix + '_headway_follow' + str(cap_s) + 's_mean': g['headway_follow'].mean(),
        prefix + '_headway_follow' + str(cap_s) + 's_std': g['headway_follow'].std(),
    })


# following within 5 s, and within 15 s in the sensitivity analysis
# 5 s crete motorway and 4 crete urban low traffic scenarios never follow a car, so their headway mean/sd
# are missing and their following share is 0
for cap_s, filename in [(5, 'aggregated_data.csv'), (15, 'aggregated_data_headway15s.csv')]:
    headway = pd.merge(headway_features(df_u, 'urban', cap_s), headway_features(df_m, 'motorway', cap_s),
                       on=['contestant_class', 'contestant', 'location'], how='outer')
    out = pd.merge(df_agg, headway, on=['contestant_class', 'contestant', 'location'], how='outer')
    # sort columns by name
    out = out.reindex(sorted(out.columns), axis=1)
    # export to csv
    out.to_csv(filename, index=True)


"""
PARTICIPANTS INFO (TABLE 1)
"""
# columns used: ID, Φύλο (sex: 1 = man, 2 = woman, checked against the letters Α/Θ in
# PhD-Database.xlsx), Ηλικία (age, years), Έτη_εκπαίδευσης (years of education, recorded at NTUA
# only), DrvQ2 (years of driving, from the driving questionnaire, which agrees with the year of the
# licence, DrvQ1, r = 0.98)
# tests, patients vs controls: welch's t-test for numbers, fisher's exact test for sex

# define the path to the participant workbook
workbook = os.path.join('participants', 'PhD research data-Depression-Driving.xlsx')

# read the workbook and write the greek capital letters typed in some ids as latin ones (as in 01)
w = pd.read_excel(workbook)
w['contestant'] = w['ID'].astype(str).str.strip().str.translate(str.maketrans('ΑΒΕΖΗΙΚΜΝΟΡΤΥΧ', 'ABEZHIKMNOPTYX'))

# join the participants analysed with the workbook
p = pd.read_csv('aggregated_data.csv')[['contestant', 'contestant_class', 'location']]
d = p.merge(w, on='contestant', how='left')
print('Participants analysed:', len(d), '| without workbook data:', d.loc[d['Φύλο'].isna(), 'contestant'].tolist())

# define the characteristics
d['age'] = d['Ηλικία']
d['woman'] = (d['Φύλο'] == 2).astype(float).where(d['Φύλο'].notna())
d['education'] = d['Έτη_εκπαίδευσης']
d['driving'] = d['DrvQ2']


rows = []
# define the groups, with the testing sites named as : NTUA (athens, foerst) and HMU (crete, virage)
groups = [('NTUA', d[d.location == 'NTU']), ('HMU', d[d.location == 'HMU']), ('Both', d)]
# calculate every characteristic for controls and patients, with the test between them: the number
# of participants, the number and percentage of women, and the mean and sd of the other
# characteristics, with all their decimals (rounded in Table 1 of the paper)
for label, var in [('Participants, n', None), ('Age, years, mean (SD)', 'age'), ('Women, n (%)', 'woman'),
                   ('Education, years, mean (SD)', 'education'), ('Driving experience, years, mean (SD)', 'driving')]:
    row = {'Characteristic': label}
    for site, g in groups:
        c, pt = g[g.contestant_class == 'Control'], g[g.contestant_class == 'Patient']
        if var is None:
            row[site + ' controls'], row[site + ' patients'] = len(c), len(pt)
            continue
        x, y = c[var].dropna(), pt[var].dropna()
        if var == 'woman':
            row[site + ' controls'], row[site + ' controls SD or %'] = (int(x.sum()), 100 * x.mean()) if len(x) else (np.nan, np.nan)
            row[site + ' patients'], row[site + ' patients SD or %'] = (int(y.sum()), 100 * y.mean()) if len(y) else (np.nan, np.nan)
            pv = stats.fisher_exact([[x.sum(), len(x) - x.sum()], [y.sum(), len(y) - y.sum()]])[1] if len(x) and len(y) else np.nan
        else:
            row[site + ' controls'], row[site + ' controls SD or %'] = (x.mean(), x.std(ddof=1)) if len(x) else (np.nan, np.nan)
            row[site + ' patients'], row[site + ' patients SD or %'] = (y.mean(), y.std(ddof=1)) if len(y) else (np.nan, np.nan)
            pv = stats.ttest_ind(x, y, equal_var=False).pvalue if len(x) > 1 and len(y) > 1 else np.nan
        row[site + ' p'] = pv
        row[site + ' n with data'] = '%d / %d' % (len(x), len(y))
    rows.append(row)

# create the table, the columns of each simulator together (whole numbers kept as whole numbers)
columns = ['Characteristic'] + [site + k for site, _ in groups for k in [' controls', ' controls SD or %', ' patients',
                                                                         ' patients SD or %', ' p', ' n with data']]
participants = pd.DataFrame(rows, columns=columns, dtype=object)
print(participants.to_string(index=False))


"""
RECORDED SEGMENTS (TABLE S1 OF ONLINE RESOURCE 2)
"""
# per simulator and scenario: rows per second, length (min), rows and road covered (km) of each recording
t = df[['contestant', 'location', 'track', 'time_s', 'cumulative_distance']]
r = t.groupby(['location', 'track', 'contestant']).agg(rows=('time_s', 'size'), t0=('time_s', 'min'),
                                                      t1=('time_s', 'max'), km=('cumulative_distance', 'max')).reset_index()
r['minutes'] = (r['t1'] - r['t0']) / 60
r['rate'] = (r['rows'] - 1) / (r['t1'] - r['t0'])
r['km'] = r['km'] / 1000
rec = []
for (site, track), g in r.groupby(['location', 'track'], sort=False):
    rec.append({'Simulator': {'NTU': 'NTUA (Foerst FPF F10P)', 'HMU': 'HMU (Virage VS500M)'}[site],
                'Scenario': {'Urban Low Traffic': 'Urban low traffic', 'Motorway': 'Motorway'}[track],
                'Recordings': len(g), 'Rows per second': g['rate'].median(), 'Length (min), median': g['minutes'].median(),
                'Length (min), min': g['minutes'].min(), 'Length (min), max': g['minutes'].max(),
                'Rows, min': int(g['rows'].min()), 'Rows, max': int(g['rows'].max()),
                'Road covered (km), min': g['km'].min(), 'Road covered (km), max': g['km'].max()})

# create  table (NTUA first, urban low traffic first)
recordings = pd.DataFrame(rec).sort_values(['Simulator', 'Scenario'], ascending=[False, False])
print('\n' + recordings.to_string(index=False))


"""
FEATURES OF SCENARIOS (TABLE 3)
"""
# define the features of each scenario (urban low traffic and motorway): group headings and
# features (name, definition, unit)
features = [
    ('group', 'Driving controls and speed (mean and SD over the recording)'),
    ('Speed', 'Speed of the car', 'm/s'),
    ('Acceleration', 'Change in speed across a centered 1-s window (Eq. 1), negative values are deceleration', 'm/s²'),
    ('Accelerator pedal', 'Pedal position', 'Simulator scale'),
    ('Brake pedal', 'Pedal position', 'Simulator scale'),
    ('Gear', 'Engaged gear', 'Gear number'),
    ('Steering', 'Steering-wheel angle (HMU motorway: normalized steering output)', 'Simulator scale'),
    ('group', 'Car following'),
    ('Share of time following', 'Proportion of the recorded rows with a vehicle ahead at a time headway of 5 s or '
     'less', 'Proportion'),
    ('Headway while following, mean and SD', 'Time headway over the rows in which the driver was following', 's'),
    ('group', 'Lateral control (computed inside each cross-validation fold)'),
    ('Lateral offset, mean', 'Mean absolute distance from a reference line: the mean lateral position of the '
     'training controls in each 5 m along the route (HMU motorway: the lane center)', 'm'),
    ('Lateral position, SD (detrended)', 'SD of lateral position after subtracting its 10-s rolling median '
     '(weaving)', 'm'),
]

# create the table, one row per feature with its group
feature_rows = []
for f in features:
    if f[0] == 'group':
        group = f[1]
    else:
        feature_rows.append([group] + list(f))
features = pd.DataFrame(feature_rows, columns=['Group', 'Feature', 'Definition', 'Unit'])


"""
EXCEL FILE AGGREGATED DATA OUTPUT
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


# the data of Table 1, Table S1 of Online Resource 2 and Table 3 of the paper, one sheet each
excel_file = os.path.join('excel', '02_aggregated_data.xlsx')
os.makedirs('excel', exist_ok=True)
with pd.ExcelWriter(excel_file, engine='openpyxl') as xl:
    for name, t in [('participants', participants), ('recordings', recordings), ('features', features)]:
        t.to_excel(xl, sheet_name=name, index=False)
        number_formats(xl.sheets[name], t)
print('Saved', excel_file)
