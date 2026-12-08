import os
import sys
# the modules are one folder up (src/), the data two folders up (the project folder): must be set before the project
# imports
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/: the modules
PROJECT = os.path.dirname(SRC)  # the project folder: func_files/, processed_files/ (every relative path)
sys.path.insert(0, SRC)
os.chdir(PROJECT)

from data_prepare import get_all_cycles
from load_files import body_statistics
from stats import data_type_short, get_bland_altman_plot, get_fisher_for_features, get_icc_fisher_plot, get_icc_for_features
import pingouin as pg
import matplotlib.pyplot as plt
from data_prepare import kinect_folder

# the pose model whose kinect points are analysed (one of data_prepare.POSE_MODELS)
POSE_MODEL = "sapiens2"

get_all_cycles("processed_files/users_files_mocap", "processed_files/cycles_mocap")
get_all_cycles(kinect_folder(POSE_MODEL), kinect_folder(POSE_MODEL, "cycles"))

# as pipeline_body_medians, without the standardization: the median or the mean of every segment and height (in torso
# lengths) over a recording (all its frames) or over a gait cycle
datasets = {}
for level, folder, per_cycle in (("recording", "users_files", False), ("cycle", "cycles", True)):
    mocap, y_mocap = body_statistics(f"processed_files/{folder}_mocap", per_cycle)
    kinect, y_kinect = body_statistics(kinect_folder(POSE_MODEL, folder), per_cycle)
    for statistic in ("medians", "means"):
        datasets[f"{level}, {statistic}, segments + heights"] = (mocap[statistic], y_mocap, kinect[statistic], y_kinect)

for name, (mocap, y_mocap, kinect, y_kinect) in datasets.items():
    print(f"Type of features: {name}")
    print("Mocap")
    fisher_mocap = get_fisher_for_features(mocap, y_mocap)
    print(fisher_mocap)

    print("Kinect")
    fisher_kinect = get_fisher_for_features(kinect, y_kinect)
    print(fisher_kinect)

    # one value per recording: for the cycles the median of the cycles of the recording
    print("ICC")
    icc = get_icc_for_features(mocap, kinect)
    print(icc)

    m = mocap.groupby(level=0).median()
    k = kinect.groupby(level=0).median()
    m, k = m.align(k, join="inner", axis=0)  # the same recordings in the same order

    # Bland-Altman: the 2 features with the highest ICC and the one with the lowest
    for feature in [icc.index[0], icc.index[1], icc.index[-1]]:
        get_bland_altman_plot(m[feature], k[feature], feature, name,
                              f"ba_{feature}_{data_type_short(name).split(', segmenty')[0].replace(', ', '_')}_{POSE_MODEL}.png", pose_model=POSE_MODEL)

    get_icc_fisher_plot(icc, fisher_mocap, fisher_kinect, name, POSE_MODEL)
