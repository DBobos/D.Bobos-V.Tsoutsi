# 1: reads simulator raw data convert them to the same quantities
# input: Simulator HMU and Simulator NTU, controls and patients
# output: timeseries_data.csv
#         lateral_data.csv 
#         route_data.csv 
#         01_data_processing.xlsx 
# import libraries
import os
import re
from glob import glob
import pandas as pd
import numpy as np


cwd = os.getcwd()


def file_info(file):
    """
    simulator, control, patient dict
    """
    file_classified = dict()
    file_classified['file'] = file
    
    #  classify files between control group and patients
    if re.match(r'.*Simulator\s((?:NTU)|(?:HMU))\\Controls\\.*', file):
        file_classified['contestant_class'] = 'Control'
    elif re.match(r'.*Simulator\s((?:NTU)|(?:HMU))\\Patients\\.*', file):
        file_classified['contestant_class'] = 'Patient'
    
    # get the location (HMU/NTU)
    if re.match(r'.*Simulator\s(NTU).*', file):
        file_classified['location'] = 'NTU'
    elif re.match(r'.*Simulator\s(HMU).*', file):
        file_classified['location'] = 'HMU'
    
    # split filename to get the contestant id
    filename_split = file_classified['file'].split('\\')

    # get the contestant id
    file_classified['contestant'] = re.split(r'[-,\s,_]', filename_split[-1])[0]

    greek_to_latin = str.maketrans('\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a5\u03a7',
                                   'ABEZHIKMNOPTYX')
    file_classified['contestant'] = file_classified['contestant'].translate(greek_to_latin)
    
    return file_classified


def load_xls(filepath):
    """
    takes a path to an xlsx file, reads it and returns a dataframe with the
    values classified based on the time they occured in relation to the events
    """
    # read xlsx data file
    df = pd.read_excel(filepath)
    
    # locate the first empty row
    first_empty_row = df[df.isnull().all(axis=1) == True].index.tolist()[0]
    
    # remove everything from this line and below
    df = df.loc[0:first_empty_row-1]
    
    # drop the columns where all elements are NaN
    df = df.dropna(axis=1, how='all')
    
    for c in df.columns:
        converted = pd.to_numeric(df[c], errors='coerce')
        if converted.notna().sum() == df[c].notna().sum():
            df[c] = converted
    
    # define event_class as 'Before events' as there are no events in HMU data
    df['event_class'] = 'Before events'
    
    # get info about the processed data file
    file_classified = file_info(filepath)
    df['location'] = file_classified['location']
    df['contestant'] = file_classified['contestant']
    df['contestant_class'] = file_classified['contestant_class']
    
    return df


def load_txt(filepath):
    """
    takes a path to a txt file, reads it and returns a dataframe with the
    values classified based on the time they occured in relation to the events
    """
    # read txt data file
    df = pd.read_csv(filepath,
                       delimiter = '\t',
                       usecols=[*range(0,28)],
                       skiprows=2
                       )
    
    # locate the row where the first event occurs or set this variable to the
    # last line if there are no events
    first_event_row = (df[df['EvDist'] < 99999].index.tolist() or [df.index[-1]])[0]

    # create a list of conditions to define the class of each row based on the
    # timing in relation to events
    conditions = [
        (df['EvDist'] >= 99999) & (df.index <= first_event_row),
        (df['EvDist'] >= 99999) & (df.index > first_event_row),
        (df['EvDist'] < 99999)
        ]

    # create a list of the values to assign on dataframe rows for each condition
    values = ['Before events', 'Inbetween events', 'During events']
    
    # define event_class and assign values to it using the above lists as arguments
    df['event_class'] = np.select(conditions, values)
    
    # get info about the processed data file
    file_classified = file_info(filepath)
    df['location'] = file_classified['location']
    df['contestant'] = file_classified['contestant']
    df['contestant_class'] = file_classified['contestant_class']
    
    return df


def load_files(directory, pattern):
    """
    takes as input a directory and a pattern and returns a dataframe with the
    column values of all the files in the directory and its
    subdirectories whose filename matches the pattern
    """
    # get a list of all subdirectories
    subdirs = os.listdir(directory)
    
    # create a list to store all files in the subdirectories
    files = []
    
    # find all files in the subdirectories
    for subdir in subdirs:
        subdirpath = os.path.join(directory, subdir)
        for dir,_,_ in os.walk(subdirpath):
            files.extend(glob(os.path.join(dir, '*.*')))
    
    # filter files that match the defined pattern
    files = list(filter(pattern.match, files))

    # iterate through files and generate a dataframe with all entries
    temp_df = pd.DataFrame()
    df = pd.DataFrame()
    for file in files:
        if (file.endswith('.xlsx')) or (file.endswith('.xls')):
            temp_df = load_xls(file)
        elif file.endswith('.txt'):
            temp_df = load_txt(file)
        # save the column names from the first dataset, assuming that for a
        # simulator and track, the columns will match 
        if files.index(file) == 0:
            df_headers = temp_df.columns.values.tolist()
        # replace headers on temp_df with the column index in order to avoid
        # conflicts while appending
        temp_df = temp_df.rename(columns=lambda c: temp_df.columns.get_loc(c))
        
        # append each temp_df to the final df
        df = df.append(temp_df, ignore_index=True)

    # set the column names of the final df
    df.columns = df_headers
    
    return df


# define the path to hmu simulation data
hmu_directory = os.path.join(cwd, 'Data', 'Simulator HMU')

# define the path to ntu simulation data
ntu_directory = os.path.join(cwd, 'Data', 'Simulator NTU')

# define the pattern for hmu motorway-simulations data files
hmu_mtway_pattern = re.compile('.*Motorway.*\.xls.')

# define the pattern for hmu urban-low-traffic-simulation data files
hmu_urblt_pattern = re.compile('.*Urban-L.*\.xls.')

# define the pattern for ntu motorway-simulations data files
ntu_mtway_pattern = re.compile('.*Motorway.*\.txt')

# define the pattern for hmu urban-low-traffic-simulation data files
ntu_urblt_pattern = re.compile('.*Urban.*LH.*\.txt')



"""
GENERATE DATAFRAMES
"""

# generate hmu motorway simulator dataframe
df_hmu_mtway = load_files(hmu_directory, hmu_mtway_pattern)
# the motorway file of CrCG12 holds two attempts, trial 1 (67 s, ends at a
# standstill) and trial 2 (the full 180 s scenario, as for every other participant), whose clock
# restarts at 0, so keep the last trial of each participant (every other file has one trial),
# and the trial number is the first column of every crete motorway file
trial_col = df_hmu_mtway.columns[0]
assert str(trial_col).startswith('trial_number'), trial_col
trial = pd.to_numeric(df_hmu_mtway[trial_col], errors='coerce')
df_hmu_mtway = df_hmu_mtway[trial == trial.groupby(df_hmu_mtway['contestant']).transform('max')] \
    .reset_index(drop=True)
# conversions
df_hmu_mtway['foll_dist_in_seconds'] = df_hmu_mtway['foll_dist_in_seconds'].replace(-1, np.nan)  # not to be aggregated
# keep the signed lane offset (m from the lane centre, simulator channel)
# as lateral position for the lateral features, and the absolute value below
df_hmu_mtway['lateral_pos_m'] = df_hmu_mtway['lane_offset (m)']
df_hmu_mtway['lane_offset (m)'] = np.abs(df_hmu_mtway['lane_offset (m)']) # keep absolute value in meters
# add track label
df_hmu_mtway['track'] = 'Motorway'
# select columns
df_hmu_mtway = df_hmu_mtway[['contestant_class',
                             'contestant',
                             'location',
                             'track',
                             'event_class',
                             'speed (m/s)',
                             'accelerator',
                             'gear',
                             'brake',
                             'steering',
                             'foll_dist_in_seconds',
                             'lane_offset (m)',
                             'lateral_pos_m',
                             'time'
                             ]]
# rename columns
df_hmu_mtway = df_hmu_mtway.rename(columns={'speed (m/s)': 'speed_mps',
                                            'foll_dist_in_seconds': 'headway_s',
                                            'lane_offset (m)': 'lane_offset_m',
                                            'time': 'time_s'
                                            }
                                   )



# generate hmu urban-low-traffic simulator dataframe
df_hmu_urblt = load_files(hmu_directory, hmu_urblt_pattern)
# conversions
# -1 means no lead vehicle, so set it to missing
df_hmu_urblt['current_time_headway'] = df_hmu_urblt['current_time_headway'].replace(-1, np.nan)  # not to be aggregated
# a gear below 0 is not a gear, and only the urban low traffic scenario of AM101 (crete) has it (-3 at
# every speed, a stuck channel), so the urban low traffic gear of AM101 is missing
df_hmu_urblt['current_gear'] = df_hmu_urblt['current_gear'].where(df_hmu_urblt['current_gear'] >= 0)
# add track label
df_hmu_urblt['track'] = 'Urban Low Traffic'
# select columns
df_hmu_urblt = df_hmu_urblt[['contestant_class',
                             'contestant',
                             'location',
                             'track',
                             'event_class',
                             'current_speed',
                             'gaz_pedal_posn',
                             'current_gear',
                             'brake_pedal_posn',
                             'steering_posn',
                             'current_time_headway',
                             'orientation',
                             'pos_x',
                             'pos_y',
                             'pos_z',
                             'dt'
                             ]]
# rename columns
df_hmu_urblt = df_hmu_urblt.rename(columns={'current_speed': 'speed_mps',
                                            # the accelerator pedal is gaz_pedal_posn (0-1), and 'accel' is the
                                            # acceleration of the car (m/s2)
                                            'gaz_pedal_posn': 'accelerator',
                                            'current_gear': 'gear',
                                            'brake_pedal_posn': 'brake',
                                            'steering_posn': 'steering',
                                            'current_time_headway': 'headway_s'
                                            }
                                   )



# generate ntu motorway simulator dataframe
df_ntu_mtway = load_files(ntu_directory, ntu_mtway_pattern)
# conversions
df_ntu_mtway['Speed'] = (1000 / 3600) * df_ntu_mtway['Speed'] # km/h -> m/s
df_ntu_mtway['Time'] = df_ntu_mtway['Time'] / 1000  # ms -> s
# use the time headway THead (s) = HWay (m) / own speed, to match crete (s),
# because HWay is a distance in metres. 9999.9 means no lead vehicle, so set it to missing
df_ntu_mtway['THead'] = df_ntu_mtway['THead'].replace(9999.9, np.nan)  # not to be aggregated
# a negative time headway is not a car ahead, so set it to missing (15 rows, 0.002%)
df_ntu_mtway['THead'] = df_ntu_mtway['THead'].where(df_ntu_mtway['THead'] >= 0)
# add track label
df_ntu_mtway['track'] = 'Motorway'
# select columns
df_ntu_mtway = df_ntu_mtway[['contestant_class',
                             'contestant',
                             'location',
                             'track',
                             'event_class',
                             'Speed',
                             'Acc',
                             'Gear',
                             'Brk',
                             'Wheel',
                             'THead',
                             'ralpha',
                             'rspur',
                             'x-pos',
                             'y-pos',
                             'z-pos', 
                             'Time'
                             ]]
# rename columns
df_ntu_mtway = df_ntu_mtway.rename(columns={'Speed': 'speed_mps',
                                            'Acc': 'accelerator',
                                            'Gear': 'gear',
                                            'Brk': 'brake',
                                            'Wheel': 'steering',
                                            'THead': 'headway_s',
                                            'ralpha': 'orientation',
                                            'rspur': 'lateral_pos_m',
                                            'x-pos': 'pos_x',
                                            'y-pos': 'pos_z',
                                            'z-pos': 'pos_y',
                                            'Time': 'time_s'
                                            }
                                   )



# generate ntu urban-low-traffic simulator dataframe
df_ntu_urblt = load_files(ntu_directory, ntu_urblt_pattern)
# conversions
df_ntu_urblt['Speed'] = (1000 / 3600) * df_ntu_urblt['Speed']  # km/h -> m/s
df_ntu_urblt['Time'] = df_ntu_urblt['Time'] / 1000  # ms -> s
# use the time headway THead (s), as for the motorway above
df_ntu_urblt['THead'] = df_ntu_urblt['THead'].replace(9999.9, np.nan)  # not to be aggregated
# a negative time headway is not a car ahead, so set it to missing (493 rows, 0.04%)
df_ntu_urblt['THead'] = df_ntu_urblt['THead'].where(df_ntu_urblt['THead'] >= 0)
# add track label
df_ntu_urblt['track'] = 'Urban Low Traffic'
# select columns
df_ntu_urblt = df_ntu_urblt[['contestant_class',
                             'contestant',
                             'location',
                             'track',
                             'event_class',
                             'Speed',
                             'Acc',
                             'Gear',
                             'Brk',
                             'Wheel',
                             'THead',
                             'ralpha',
                             'rspur',
                             'x-pos',
                             'y-pos',
                             'z-pos',
                             'Time'
                             ]]
# rename columns
df_ntu_urblt = df_ntu_urblt.rename(columns={'Speed': 'speed_mps',
                                            'Acc': 'accelerator',
                                            'Gear': 'gear',
                                            'Brk': 'brake',
                                            'Wheel': 'steering',
                                            'THead': 'headway_s',
                                            'ralpha': 'orientation',
                                            'rspur': 'lateral_pos_m',
                                            'x-pos': 'pos_x',
                                            'y-pos': 'pos_z',
                                            'z-pos': 'pos_y',
                                            'Time': 'time_s'
                                            }
                                   )



# calculate instant acceleration for df_hmu_mtway
df_hmu_mtway['acceleration'] = df_hmu_mtway.groupby(['contestant'])['speed_mps'].diff() \
                               / df_hmu_mtway.groupby(['contestant'])['time_s'].diff()

# calculate distance travelled by each contestant for df_hmu_mtway
df_hmu_mtway['distance'] = (df_hmu_mtway['speed_mps'].shift() * df_hmu_mtway.groupby(['contestant'])['time_s'].diff()) \
       + (df_hmu_mtway['acceleration'] * (df_hmu_mtway.groupby(['contestant'])['time_s'].diff() ** 2) / 2)
       
df_hmu_mtway['cumulative_distance'] = df_hmu_mtway.groupby(['contestant'])['distance'].cumsum(axis=0)

# calculate time passed from dt for df_hmu_mtway
df_hmu_urblt['time_s'] = df_hmu_urblt.assign(dt=pd.to_numeric(df_hmu_urblt['dt'], errors='coerce')) \
    .groupby(['contestant'])['dt'].cumsum(axis=0)

# calculate instant acceleration for df_hmu_urblt
df_hmu_urblt['acceleration'] = df_hmu_urblt.groupby(['contestant'])['speed_mps'].diff() \
                               / df_hmu_urblt.groupby(['contestant'])['time_s'].diff()

# calculate distance travelled by each contestant for df_hmu_urblt
df_hmu_urblt['distance'] = (df_hmu_urblt['speed_mps'].shift() * df_hmu_urblt.groupby(['contestant'])['time_s'].diff()) \
       + (df_hmu_urblt['acceleration'] * (df_hmu_urblt.groupby(['contestant'])['time_s'].diff() ** 2) / 2)

# calculate instant acceleration for df_hmu_mtway
df_ntu_urblt['acceleration'] = df_ntu_urblt.groupby(['contestant'])['speed_mps'].diff() \
                               / df_ntu_urblt.groupby(['contestant'])['time_s'].diff()

# calculate distance travelled by each contestant for df_ntu_urblt
df_ntu_urblt['distance'] = (df_ntu_urblt['speed_mps'].shift() * df_ntu_urblt.groupby(['contestant'])['time_s'].diff()) \
       + (df_ntu_urblt['acceleration'] * (df_ntu_urblt.groupby(['contestant'])['time_s'].diff() ** 2) / 2)

# calculate instant acceleration for df_ntu_mtway
df_ntu_mtway['acceleration'] = df_ntu_mtway.groupby(['contestant'])['speed_mps'].diff() \
                               / df_ntu_mtway.groupby(['contestant'])['time_s'].diff()

# calculate distance travelled by each contestant for df_ntu_mtway
df_ntu_mtway['distance'] = (df_ntu_mtway['speed_mps'].shift() * df_ntu_mtway.groupby(['contestant'])['time_s'].diff()) \
       + (df_ntu_mtway['acceleration'] * (df_ntu_mtway.groupby(['contestant'])['time_s'].diff() ** 2) / 2)



# is this needed?
df_hmu_mtway['acceleration'] = df_hmu_mtway['acceleration'].replace(np.nan, 0)
df_hmu_mtway['distance'] = df_hmu_mtway['distance'].replace(np.nan, 0)
df_hmu_urblt['acceleration'] = df_hmu_urblt['acceleration'].replace(np.nan, 0)
df_hmu_urblt['distance'] = df_hmu_urblt['distance'].replace(np.nan, 0)
df_ntu_mtway['acceleration'] = df_ntu_mtway['acceleration'].replace(np.nan, 0)
df_ntu_mtway['distance'] = df_ntu_mtway['distance'].replace(np.nan, 0)
df_ntu_urblt['acceleration'] = df_ntu_urblt['acceleration'].replace(np.nan, 0)
df_ntu_urblt['distance'] = df_ntu_urblt['distance'].replace(np.nan, 0)


def acceleration_1s(df, window_s=1.0):
    """
    accelaration calculate in m/s2 as changed per window time 0.5 sec before and 0.5 sec after
        takes as input a dataframe and returns the acceleration (m/s2) of every row as the change in speed 
    """
    out = pd.Series(np.nan, index=df.index)
    for c, g in df.groupby('contestant'):
        g = g.sort_values('time_s', kind='mergesort')
        g = g[g['time_s'].notna() & g['speed_mps'].notna()]
        if len(g) < 2:
            continue
        t = g['time_s'].values.astype(float)
        v = g['speed_mps'].values.astype(float)
        lo = np.clip(t - window_s / 2, t[0], t[-1])
        hi = np.clip(t + window_s / 2, t[0], t[-1])
        span = hi - lo
        a = (np.interp(hi, t, v) - np.interp(lo, t, v)) / np.where(span > 0, span, np.nan)
        out.loc[g.index] = a
    return out


# the distance above keeps the step-by-step change (trapezoid rule), and acceleration is replaced here
df_hmu_mtway['acceleration'] = acceleration_1s(df_hmu_mtway)
df_hmu_urblt['acceleration'] = acceleration_1s(df_hmu_urblt)
df_ntu_mtway['acceleration'] = acceleration_1s(df_ntu_mtway)
df_ntu_urblt['acceleration'] = acceleration_1s(df_ntu_urblt)



"""
LATERAL OFFSET SIGNAL FOR THE CROSS-VALIDATION 
"""
# the lateral offset features computed inside each cross-validation fold and build only from training controls
#   athens (NTU), urban low traffic and motorway: rspur = lateral position on the road (m)
#   crete (HMU) motorway:      signed lane offset from the lane centre (m)
#   crete (HMU) urban low traffic: pos_x, pos_y (m), no lateral channel, so the offset is computed against a path
# athens rows (17 ms) are thinned to every 6th row (about 10 Hz) to keep the file small
# (this file is made here and not in 02, because it needs rows and positions that are not in
# timeseries_data.csv)

def lateral_table(df, value_cols, every=1):
    """
    takes as input a dataframe, a list of columns and a step, and returns every step-th row of
    each contestant in time order with the cumulative distance and the columns
    """
    # sort the rows of each contestant in time order
    out = df.sort_values(['contestant', 'time_s'], kind='mergesort')
    # distance travelled along the route (m), from every row before thinning, and the reference
    # lines are built along this distance
    out['cumulative_distance'] = out.groupby('contestant')['distance'].cumsum()
    # keep every step-th row of each contestant
    out = out.groupby('contestant', group_keys=False).apply(lambda g: g.iloc[::every])
    # define the columns to keep
    keep = ['contestant_class', 'contestant', 'location', 'track', 'time_s', 'speed_mps',
            'cumulative_distance'] + value_cols
    return out[keep]


# create the lateral data of both simulators and export it to csv
lateral_data = pd.concat([lateral_table(df_ntu_mtway, ['lateral_pos_m'], every=6),
                          lateral_table(df_ntu_urblt, ['lateral_pos_m'], every=6),
                          lateral_table(df_hmu_mtway, ['lateral_pos_m']),
                          lateral_table(df_hmu_urblt, ['pos_x', 'pos_y'])],
                         ignore_index=True)
lateral_data.to_csv('lateral_data.csv', index=False)


"""
ROUTE POSITIONS FOR FIG. 1 
"""

route_data = pd.concat([lateral_table(df_ntu_mtway, ['pos_x', 'pos_y', 'pos_z'], every=60),
                        lateral_table(df_ntu_urblt, ['pos_x', 'pos_y', 'pos_z'], every=60),
                        lateral_table(df_hmu_urblt, ['pos_x', 'pos_y', 'pos_z'], every=8)],
                       ignore_index=True)
route_data.to_csv('route_data.csv', index=False)


"""
ROUTE ESTIMATION AND DISPLACEMENT
"""

def distance_bins(df):
    """
    takes as input a dataframe and calculates the maximum cumulative distance
    travalled by any contestant and returns the dataframe with distance bins
    per 1 distance unit
    """
    # sort dataframe by contestant/distance and reset index 
    df = df.sort_values(['contestant', 'time_s'], kind='mergesort').reset_index(drop=True)
    
    # calculate cumulative distance travelled per contestant
    df['cumulative_distance'] = df.groupby(['contestant'])['distance'].cumsum(axis=0)
    #dist = df.groupby((df.contestant != df.contestant.shift(1)).cumsum())['distance'].cumsum()
    #df['cumulative_distance'] = dist
    
    # create distance bins by 1 distance unit (m)
    bins = np.arange(0, df['cumulative_distance'].max(), 1)
    #df['bins'] = pd.cut(df['cumulative_distance'], bins, include_lowest=True)
    #df['bins'] = np.digitize(df['cumulative_distance'], bins)
    df['bins'] = np.searchsorted(bins, df['cumulative_distance'].values)

    return df


def route_estimation(df):
    """
    takes as input a dataframe with the entries of all contestants on a specific
    track and simulator and returns an approximation of the route of the track
    which is calculated by the mean coordinates of the control group within
    each distance bin
    """
    # filter control group entries
    df = df[df['contestant_class'] == 'Control']
    
    # calculate cumulative distance and distance bins
    df = distance_bins(df)
    
    # calculate mean X and Y values per distance bin
    df['route_x'] = df.groupby(['bins'])['pos_x'].transform('mean')
    df['route_y'] = df.groupby(['bins'])['pos_y'].transform('mean')
    df = df [['bins', 'route_x', 'route_y']]
    
    # drop duplicate rows
    df = df.drop_duplicates(inplace=False)
    
    return df


def positioning(df):
    """
    takes as input a dataframe with the entries of all contestants on a specific
    track and simulator and returns the mean values of coordinates for each
    contestant in each distance bin
    """
    
    # calculate cumulative distance and distance bins
    df = distance_bins(df)

    # calculate mean X and Y values per contestant and distance bin
    df['mean_x'] = df.groupby(['bins', 'contestant'])['pos_x'].transform('mean')
    df['mean_y'] = df.groupby(['bins', 'contestant'])['pos_y'].transform('mean')
    
    return df


def lane_off(df):
    """
    takes as input a dataframe and returns it with the lane offset, the
    straight-line (euclidean) distance between the mean position of the driver and the route
    position in the same 1 m distance bin
      ->  lane_offset_m = sqrt((mean_x - route_x)^2 + (mean_y - route_y)^2)
    """
    # calculate the distance from the route
    df['lane_offset_m'] = np.sqrt((df['mean_x'] - df['route_x'])**2 + (df['mean_y'] - df['route_y'])**2)
    # fill only lane_offset_m, within each driver (rows whose bin has no route value)
    df['lane_offset_m'] = df.groupby('contestant')['lane_offset_m'].ffill()
    return df
    

# calculate route coordinates for df_hmu_urblt
route_hmu_urblt = route_estimation(df_hmu_urblt)

# calculate each contestant's positioning for df_hmu_urblt
df_hmu_urblt = positioning(df_hmu_urblt)

# get route coordinates per distance bin on df_hmu_urblt
df_hmu_urblt = pd.merge(df_hmu_urblt, route_hmu_urblt, on='bins', how='inner')

# calculate the lane offset in meters as the distance of each contestant's
# position from the route coordinates, for df_hmu_urblt 
df_hmu_urblt = lane_off(df_hmu_urblt)

# calculate route coordinates for df_ntu_mtway
route_ntu_mtway = route_estimation(df_ntu_mtway)

# calculate each contestant's positioning for df_ntu_mtway
df_ntu_mtway = positioning(df_ntu_mtway)

# get route coordinates per distance bin on df_ntu_mtway
df_ntu_mtway = pd.merge(df_ntu_mtway, route_ntu_mtway, on='bins', how='inner')

# calculate the lane offset in meters as the distance of each contestant's
# position from the route coordinates, for df_ntu_mtway
df_ntu_mtway = lane_off(df_ntu_mtway)

# calculate route coordinates for df_ntu_urblt
route_ntu_urblt = route_estimation(df_ntu_urblt)

# calculate each contestant's positioning for df_ntu_urblt
df_ntu_urblt = positioning(df_ntu_urblt)

# get route coordinates per distance bin on df_ntu_urblt
df_ntu_urblt = pd.merge(df_ntu_urblt, route_ntu_urblt, on='bins', how='inner')

# calculate the lane offset in meters as the distance of each contestant's
# position from the route coordinates, for df_ntu_mtway
df_ntu_urblt = lane_off(df_ntu_urblt)


# define the list of the desired columns for the urban low traffic dataframe
urblt_columns = ['contestant_class',
                 'contestant',
                 'location',
                 'track',
                 'event_class',
                 'time_s',
                 'distance',
                 'cumulative_distance',
                 'speed_mps',
                 'acceleration',
                 'accelerator',
                 'gear',
                 'brake',
                 'steering',
                 'headway_s',
                 'lane_offset_m',
                 'lateral_pos_m',
                 'orientation'
                 ]

# column empty in urban low traffic HMU
df_hmu_urblt['lateral_pos_m'] = np.nan

# define the list of datasets that will be used to generate the final dataframe
# for the 'Urban Low Traffic' scenario
urblt_dataframes = [df_hmu_urblt[[c for c in urblt_columns]],
                    df_ntu_urblt[[c for c in urblt_columns]]
                    ]

# create the final dataframe (df_u) for the 'Urban Low Traffic' scenario
df_u = pd.concat(urblt_dataframes, ignore_index=True)



# define the list of the desired columns for the motorway dataframe
mtway_columns = ['contestant_class',
                 'contestant',
                 'location',
                 'track',
                 'event_class',
                 'time_s',
                 'distance',
                 'cumulative_distance',
                 'speed_mps',
                 'acceleration',
                 'accelerator',
                 'gear',
                 'brake',
                 'steering',
                 'headway_s',
                 'lane_offset_m',
                 'lateral_pos_m'
                 ]

# define the list of datasets that will be used to generate the final dataframe
# for the 'Motorway' scenario
mtway_dataframes = [df_hmu_mtway[[c for c in mtway_columns]],
                    df_ntu_mtway[[c for c in mtway_columns]]
                    ]

# create the final dataframe (df_m) for the 'Motorway' scenario
df_m = pd.concat(mtway_dataframes, ignore_index=True)

# mtway_columns are missing orientation column which is present in urblt_columns
# so, we use mtway_columns list for the creation of the final dataframe
final_dataframes = [df_m[[c for c in mtway_columns]],
                    df_u[[c for c in mtway_columns]]
                    ]

# create the final dataframe (df_m) for the urban low traffic and motorway scenarios
df = pd.concat(final_dataframes, ignore_index=True)

# export df to csv (02 builds the aggregated data from it)
df.to_csv('timeseries_data.csv', index=True)


"""
TABLE 2: FEATURE CONVERSION BETWEEN SIMULATORS
"""


# TABLE ROWS
features = [
    ('Recording rate', '60 rows/s (every 17 ms)', 'Urban low traffic: 8.5 rows/s, time step logged (dt, 49-537 ms), and '
     'motorway: 4.4 rows/s', '-', 'Every quantity defined in seconds, not rows, and one mean and SD per scenario'),
    ('Time', 'Time, ms', 'Motorway: time, s, and urban low traffic: no clock', 'NTUA: ÷ 1000, and HMU urban low traffic: '
     'cumulative sum of dt', 's'),
    ('Speed', 'Speed, km/h (steps of 0.1 km/h)', 'speed (motorway), current_speed (urban low traffic), m/s',
     'NTUA: × 1000/3600', 'm/s'),
    ('Acceleration', 'Derived from speed', 'Derived from speed', 'Change in speed across a centered 1-s window (Eq. 1)',
     'm/s²'),
    ('Accelerator pedal', 'Acc, 0-100%', 'accelerator (motorway), gaz_pedal_posn (urban low traffic), 0-1', 'None',
     'Harmonized (Eq. 2)'),
    ('Brake pedal', 'Brk, 0-100%', 'brake (motorway), brake_pedal_posn (urban low traffic), 0-1', 'None',
     'Harmonized (Eq. 2)'),
    ('Gear', 'Gear, gear number (0 to 5)', 'gear (motorway), current_gear (urban low traffic), gear number',
     'Values below 0 (one urban low traffic recording, stuck channel) set to missing', 'Harmonized (Eq. 2)'),
    ('Steering', 'Wheel, steering-wheel angle, degrees', 'steering_posn (urban low traffic), steering-wheel angle, degrees, and '
     'steering (motorway), normalized output, −1 to 1', 'None', 'Harmonized (Eq. 2)'),
    ('Time headway', 'THead, s (distance headway / own speed), 9999.9 = no vehicle ahead',
     'foll_dist_in_seconds (motorway), current_time_headway (urban low traffic), s, −1 = no vehicle ahead '
     '(urban low traffic)', 'No-vehicle codes and negative values (NTUA, <0.1% of rows) set to missing',
     'Following = headway ≤ 5 s, share of the recording and headway while following, harmonized (Eq. 2)'),
    ('Lateral position', 'rspur, m from the middle of the road', 'Motorway: lane_offset, m from the lane center, and '
     'urban low traffic: no lateral channel', 'HMU urban low traffic: offset from a reference path built from the '
     'x, y positions of training controls', 'Mean offset from a reference line and SD after removing slow changes, '
     'computed in each fold (Section 2.4), harmonized (Eq. 2)'),
    ('Position', 'x-pos, z-pos (horizontal), y-pos (height), m', 'Urban low traffic: pos_x, pos_y (horizontal), pos_z '
     '(height), m, and motorway: not recorded', 'NTUA: the horizontal axes are x and z', 'Route maps (Fig. 1) and HMU urban '
     'low traffic lateral position'),
    ('Orientation', 'ralpha, angle between car and road, rad', 'orientation (urban low traffic), compass heading, rad',
     '-', 'Not used: the two channels measure different quantities'),
]

# create the table (Table 2 of the paper) and export it to excel
table_3 = pd.DataFrame(features, columns=['Quantity', 'NTUA (Foerst FPF F10P): channel, unit',
                                          'HMU (Virage VS500M): channel, unit', 'Conversion (Step 1-2)',
                                          'Used as (Step 3-4)'])
os.makedirs('excel', exist_ok=True)
table_3.to_excel(os.path.join('excel', '01_data_processing.xlsx'), sheet_name='table_3', index=False)
print('Saved', os.path.join('excel', '01_data_processing.xlsx'))
