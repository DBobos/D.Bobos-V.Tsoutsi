
#  9: online resource 1 of the manuscript: the excel files of 03 - 08 
# copied into one excel file, one sheet per file, with the tables of each file one below the other
# input: the excel files of the folder excel, and the tuning logs (tuning_log.csv) of the results
# folders of steps 3, 7 and 8
# output: tables/Online_Resource_1.xlsx

# import libraries
import os
from glob import glob
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


"""
SETTINGS
"""
# define the title page of the online resource (the journal asks for the title of the article, the
# journal, the names of the authors, and the affiliation and e-mail of the corresponding author)
title = 'Detecting depression from driving data using machine learning algorithms'
journal = 'Network Modeling Analysis in Health Informatics and Bioinformatics'
authors = 'Dimitris Bobos, Vagioula Tsoutsi, Giannis Manesis, Panagiotis Kazanis, Evangelos Grinakis, Vasilios G. Masdrakis, George Yannis, Dimitris Dikeos, Dimitrios Vogiatzis'
affiliation = 'Corresponding author: Dimitris Bobos, Laboratory of Biology, Medical School of Athens, National and Kapodistrian University of Athens, Greece'
email = 'dbobos@med.uoa.gr'

# define a short description of every excel file
descriptions = {'03_aggregated': 'Aggregated features of both simulators: results of every model (step 3)',
                '04_permutation': 'Aggregated features: label-permutation test (step 4)',
                '05_simulator': 'Aggregated features: checks of the simulator effect (step 5)',
                '06_dispersion': 'Aggregated features: means and spread of patients and controls (step 6)',
                '07_rows': 'Time series of the NTUA simulator, rows at 10 per second (step 7)',
                '08_windows': 'Time series of the NTUA simulator, consecutive 30-s windows (step 8)'}

# define the names of the configurations as in the manuscript (the excel files keep the names used in
# the scripts)
names = {'RF Test A (all rows, no SMOTE-ENN)': 'Random forest, all rows',
         'RF Test B (SMOTE-ENN, complete rows)': 'Random forest, SMOTE-ENN',
         'SMOTE-ENN (Test B)': 'SMOTE-ENN',
         'Site only': 'Simulator only',
         # the words of the manuscript (participant, simulator and scenario) in the tables and the notes
         "driver's": "participant's",
         'per_driver': 'per_participant',
         'by site x class': 'by simulator x class',
         'site_check': 'simulator_check',
         'within_site': 'within_simulator',
         'leave_one_site_out': 'leave_one_simulator_out',
         'Urban Low Traffic': 'Urban low traffic',
         # the notes of the columns that are not given (see below)
         ' (MCC: -1 and 1)': '',
         ' Call: confidently patient (whole interval above the threshold), confidently control (whole '
         'interval below), otherwise uncertain.': ''}

# define the names of the tables and of the columns as in the manuscript
table_names = {'per_driver': 'per_participant', 'site_check': 'simulator_check', 'within_site': 'within_simulator',
               'leave_one_site_out': 'leave_one_simulator_out'}
column_names = {'Driver': 'Participant', 'train_site': 'train_simulator', 'test_site': 'test_simulator',
                'site_balanced_accuracy': 'simulator_balanced_accuracy', 'track': 'scenario'}

# define the tables and the columns of the excel files that are not given in the online resource, as
# they are not used in the manuscript (summary_metrics repeats table_main, the call of each participant
# and its summary, and the MCC and the PR-AUC)
drop_tables = ['summary_metrics', 'per_driver_summary']
drop_columns = ['MCC', 'MCC CI low', 'MCC CI high', 'PR-AUC', 'PR-AUC CI low', 'PR-AUC CI high', 'mcc', 'pr_auc',
                'Call', 'Call correct']

# define the steps whose settings were tuned in the inner folds, for which the settings chosen in each
# outer fold are added from the tuning log of the results folder of the run
tuned_steps = ('03_', '07_', '08_')

# define the output file
output_file = os.path.join('tables', 'Online_Resource_1.xlsx')
os.makedirs('tables', exist_ok=True)


"""
ONLINE RESOURCE 1
"""


def rename(table):
    """
    takes as input a table and returns it with the names of the configurations as in the manuscript
    """
    def new_name(v):
        if isinstance(v, str):
            for old, new in names.items():
                v = v.replace(old, new)
        return v
    table = table.copy()
    for c in table.columns:
        if table[c].dtype == object:
            table[c] = table[c].map(new_name)
    return table


def tuning_log(sheets):
    """
    takes as input the tables of an excel file and returns the settings chosen by the inner
    cross-validation in each outer fold, read from the tuning log of the results folder named in its
    notes, for the models of the file (a results folder of step 7 may hold the logs of both models)
    """
    notes = sheets['notes']
    folder = notes.loc[notes['item'] == 'folder', 'value'].iloc[0]
    log = pd.read_csv(os.path.join(folder, 'tuning_log.csv'))
    # the learning rate and the number of features of each choice joined by 'and', as in the excel files
    log['chosen'] = log['chosen'].astype(str).str.replace('; ', ' and ', regex=False)
    # keep the models (and the handling of the imbalance) of the file
    counts = sheets['tuning_choice_counts']
    keys = ['model', 'strategy'] if 'strategy' in counts.columns else ['config'] if 'config' in counts.columns else ['model']
    kept = set(map(tuple, counts[keys].drop_duplicates().values.tolist()))
    log = log[[tuple(r) in kept for r in log[keys].values.tolist()]].reset_index(drop=True)
    # the scenarios of the run are in the name of the sheet
    return log.drop(columns=['version'], errors='ignore')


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


# find the excel files of steps 3 to 8
files = sorted(glob(os.path.join('excel', '0[3-8]_*.xlsx')))
print('Excel files:', len(files))

with pd.ExcelWriter(output_file, engine='openpyxl') as xl:
    # the title page, with the list of the sheets
    readme = [['Online Resource 1'], [title], [journal], [authors], [affiliation], [email], [''],
              ['One sheet per analysis, in each sheet the tables one below the other, each under its name, '
               'and at the end the notes (settings of the run and what each table shows).'],
              ['In the sheets of steps 3, 7 and 8, the table tuning_log gives the settings chosen by the inner '
               'cross-validation in each outer fold (repeat 0-19 and fold 0-4), with the balanced accuracy in the '
               'inner folds and on the training and test participants of the outer fold, in step 8 the number of '
               'training and test windows, and in step 3 whether SMOTE-ENN left only one class in the training '
               'participants, in which case the model predicted that class for every test participant.'],
              ['The table tuning_grids gives the values tried for every setting and the reason for their range.'],
              [''], ['Sheets:']]
    for f in files:
        name = os.path.basename(f).replace('.xlsx', '')
        description = [d for k, d in descriptions.items() if name.startswith(k)]
        # the scenarios of the time-series sheets (urban = urban low traffic only, both = urban low
        # traffic and motorway)
        scenarios = (' (urban low traffic and motorway)' if '_both' in name
                  else ' (urban low traffic)' if '_urban' in name else '')
        readme.append([name + ': ' + (description[0] if description else '') + scenarios
                      + (' (sensitivity analysis: headway 15 s)' if 'headway15s' in name else '')])
    pd.DataFrame(readme).to_excel(xl, sheet_name='Read me', index=False, header=False)

    # one sheet per excel file, with its tables one below the other
    for f in files:
        name = os.path.basename(f).replace('.xlsx', '')
        sheets = pd.read_excel(f, sheet_name=None)
        # the settings chosen in each outer fold, before the notes
        if name.startswith(tuned_steps):
            log = tuning_log(sheets)
            sheets = {**{k: v for k, v in sheets.items() if k != 'notes'}, 'tuning_log': log, 'notes': sheets['notes']}
        # the tables and the columns that are not given, and their notes
        sheets = {k: v.drop(columns=drop_columns, errors='ignore') for k, v in sheets.items() if k not in drop_tables}
        sheets['notes'] = sheets['notes'][~sheets['notes']['item'].isin(drop_tables)]
        row = 0
        titles = []
        for table_name, table in sheets.items():
            table = rename(table).rename(columns=column_names)
            table_name = table_names.get(table_name, table_name)
            # the name of the table, then the table, then an empty row
            pd.DataFrame([[table_name]]).to_excel(xl, sheet_name=name, startrow=row, index=False, header=False)
            titles.append((row + 1, len(table.columns)))
            table.to_excel(xl, sheet_name=name, startrow=row + 1, index=False)
            number_formats(xl.sheets[name], table, first_row=row + 3)
            row += len(table) + 3
        # the names of the tables in bold, in a shaded band merged over the width of their table
        for r, width in titles:
            cell = xl.sheets[name].cell(row=r, column=1)
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal='left')
            cell.fill = PatternFill(fill_type='solid', start_color='D9E1F2', end_color='D9E1F2')
            if width > 1:
                xl.sheets[name].merge_cells(start_row=r, start_column=1, end_row=r, end_column=width)
        # the width of every column from its longest value, without the names of the tables (8 to 45
        # characters)
        title_rows = [r for r, width in titles]
        for j, column in enumerate(xl.sheets[name].iter_cols(), start=1):
            longest = max([len(str(c.value)) for c in column if c.value is not None and c.row not in title_rows] + [6])
            xl.sheets[name].column_dimensions[get_column_letter(j)].width = min(longest + 2, 45)
        print('  %-30s %d tables' % (name, len(sheets)))
    xl.sheets['Read me'].cell(row=1, column=1).font = Font(bold=True)

print('Saved', output_file)
