# Detecting Depression from Driving Data using Machine Learning

**Paper:** *Detecting depression from driving data using machine learning algorithms*  
**Authors:** D. Bobos, V. Tsoutsi, G. Manesis, P. Kazanis, E. Grinakis, V. G. Masdrakis, G. Yannis, D. Dikeos, D. Vogiatzis

---

## Overview

This repository contains the Python scripts that reproduce the analyses of the paper and the data of its tables and figures. Participants (patients with depression and healthy controls) drove two driving simulators: the Foerst FPF F10P at the National Technical University of Athens (NTUA) and the Virage VS500M at the Hellenic Mediterranean University (HMU), each in an urban low traffic and a motorway scenario. Driving features were classified as control or patient with participant-level nested cross-validation.

The scripts are numbered steps, run in order, and each step uses the files of the steps before it. Functions needed by several steps are copied into each of them, so every step can be read on its own. The steps write their results to csv and excel files, and the tables and figures of the paper were made from these files (see the figure and table index).

---

## Data

The raw simulator logs and the participant workbook are not public (see the Data Availability Statement of the paper) and are never committed to this repository (`.gitignore`). The scripts expect, in the same folder:

```
Data/
  Simulator NTU/
    Controls/   raw logs of the control participants of the NTUA simulator
    Patients/   raw logs of the patient participants of the NTUA simulator
  Simulator HMU/
    Controls/   raw logs of the control participants of the HMU simulator
    Patients/   raw logs of the patient participants of the HMU simulator
participants/
  PhD research data-Depression-Driving.xlsx   participant characteristics (step 2 only)
```

---

## Environment

Python 3.11 with the versions in `requirements.txt` (tested set, do not upgrade pandas past 1.5.x). `check_and_update_packages.py` checks or installs them. The analyses were run on Windows, and step 1 expects Windows paths (it finds the `Controls` and `Patients` folders by the `\` separator).

---

## Scripts: run in this order

Run every step from this folder, for example in Spyder with `%run 01_data_processing.py`.

| Step | Script | Uses | What it does | Writes |
|---|---|---|---|---|
| 1 | `01_data_processing.py` | `Data/` | Reads the raw logs of both simulators and converts them to common units and definitions, and the data of Table 2 | `timeseries_data.csv`, `lateral_data.csv`, `route_data.csv`, `excel/01_data_processing.xlsx` |
| 2 | `02_aggregated_data.py` | `timeseries_data.csv`, `participants/` | The aggregated features of every participant (mean and SD per scenario, car following), and participant characteristics, recorded segments and features (the data of Tables 1 and 3, and of Table S1 of Online Resource 2) | `aggregated_data.csv`, `aggregated_data_headway15s.csv`, `excel/02_aggregated_data.xlsx` |
| 3 | `03_aggregated_cv.py` | `aggregated_data.csv`, `lateral_data.csv` | Aggregated features of both simulators: nested repeated cross-validation (20 × 5 folds), all models, baselines, corrected 95% CIs, binomial test, feature importance with the corrected 95% CI of the permutation importance | a folder `results_03_aggregated_data_<date>_<time>`, `excel/03_aggregated.xlsx` |
| 4 | `04_aggregated_permutation.py` | the results folder of step 3 | Label-permutation test of step 3 (1,000 permutations, the whole procedure rerun each time) | adds to the results folder of step 3, `excel/04_permutation.xlsx` |
| 5 | `05_aggregated_simulator.py` | the results folder of step 3 | Simulator checks: can the features tell the simulators apart, results within each simulator and leave-one-simulator-out | adds to the results folder of step 3, `excel/05_simulator.xlsx` |
| 6 | `06_aggregated_dispersion.py` | the results folder of step 3 | Means and spread of patients and controls: Welch's t-test of the mean of each feature within each simulator and for both simulators, PERMDISP and Brown-Forsythe tests | adds to the results folder of step 3, `excel/06_dispersion.xlsx` |
| 7 | `07_timeseries_rows.py` | `timeseries_data.csv` | NTUA time series of the urban low traffic scenario, and of the urban low traffic and motorway scenarios together, rows at 10 per second: random forest and XGBoost, cross-validation grouped by participant | folders `results_07_urban_...` and `results_07_both_...`, `excel/07_rows_<version>_<model>.xlsx` |
| 8 | `08_timeseries_windows.py` | `timeseries_data.csv` | NTUA time series of the urban low traffic scenario, and of the urban low traffic and motorway scenarios together, in consecutive 30-s windows: random forest, logistic regression and XGBoost, with a permutation test | folders `results_08_urban_...` and `results_08_both_...`, `excel/08_windows_<version>.xlsx` |
| 9 | `09_online_resource.py` | the excel files of steps 3-8, and `tuning_log.csv` in the results folders of steps 3, 7 and 8 | Online Resource 1: the excel files of steps 3-8, one sheet each, with the settings chosen in each outer fold for steps 3, 7 and 8 | `tables/Online_Resource_1.xlsx` |

The excel files of steps 3-8 hold the results of each step: the metrics with their CIs, the tests, the confusion matrices, every participant's predictions, the tuning, and a sheet of notes with the settings of the run. The excel files of steps 1 and 2 hold the data of Tables 1-3 and of Table S1 of Online Resource 2.

### Sensitivity analysis and options

```
%run 03_aggregated_cv.py --headway15            following defined within 15 s instead of 5 s
```
Run steps 4-6 afterwards with the same switch, and their excel files end in `_headway15s`. Steps 7 and 8 take `--urban-only` (the urban low traffic scenario only) and `--both-only` (the urban low traffic and motorway scenarios together), and step 7 also takes `--rf-only` and `--xgb-only`, and step 8 `--no-permutations`. Steps 4-6 also accept the name of a results folder of step 3 to add to.

`--report-only <results folder>` makes the excel file of steps 3-8 again from a results folder that is already there, without running the analysis.

Approximate run times on 8 cores: steps 1 and 2 a few minutes, step 3 about 12 min, step 4 about 2.5 h, step 7 about 4 h (urban low traffic) and 7 h (urban low traffic and motorway), and step 8 about 1.5-2 h per version.

---

## Figure and table index

The data of each table and figure of the paper, and the step that writes them.

| Item of the paper | Data | Step |
|---|---|---|
| Table 1 Participant characteristics | `excel/02_aggregated_data.xlsx` (participants) | 2 |
| Table 2 Raw channels and their conversion | `excel/01_data_processing.xlsx` | 1 |
| Table 3 Features | `excel/02_aggregated_data.xlsx` (features) | 2 |
| Table 4 Models | the excel files of steps 3, 7 and 8 (tuning_grids and notes) | 3, 7 and 8 |
| Table 5 Aggregated analysis | `excel/03_aggregated.xlsx`, `excel/04_permutation.xlsx` | 3 and 4 |
| Table 6 Time series analyses | `excel/07_rows_<version>_<model>.xlsx`, `excel/08_windows_<version>.xlsx` | 7 and 8 |
| Fig. 1 Route maps | `route_data.csv` | 1 |
| Fig. 2 Speed along the route | `timeseries_data.csv` | 1 |
| Fig. 3 Balanced accuracy of every model | the excel files of steps 3, 7 and 8 (table_main) | 3, 7 and 8 |
| Fig. 4 Feature importance | `excel/03_aggregated.xlsx` (feature_importance) | 3 |
| Online Resource 1 | `tables/Online_Resource_1.xlsx` | 9 |
| Online Resource 2, Table S1 | `excel/02_aggregated_data.xlsx` (recordings) | 2 |
| Online Resource 2, Table S2 | `excel/02_aggregated_data.xlsx` (features), and the notes of the excel files of steps 7 and 8 | 2, 7 and 8 |
| Online Resource 2, Table S3 | `excel/06_dispersion.xlsx` (mean_difference) | 6 |
| Online Resource 2, Tables S4-S6 | the excel files of steps 3, 7 and 8 (overall_report, per_class_report, confusion_by_vote) | 3, 7 and 8 |
| Online Resource 2, Table S7 and Fig. S1 | `tuning_log.csv` in the results folders of step 7 | 7 |

---

## License

MIT License, see `LICENSE`.

---

## Citation and contact

If you use this code, please cite the paper above and the Zenodo archive of this code. https://doi.org/10.5281/zenodo.25418184 Contact: Dimitris Bobos, dbobos@med.uoa.gr
