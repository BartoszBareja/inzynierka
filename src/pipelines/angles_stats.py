import os
import sys
# the modules are one folder up (src/), the data two folders up (the project folder): must be set before the project
# imports
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/: the modules
PROJECT = os.path.dirname(SRC)  # the project folder: func_files/, processed_files/ (every relative path)
sys.path.insert(0, SRC)
os.chdir(PROJECT)

from data_prepare import get_all_cycles
from load_files import load_angles
from stats import get_bland_altman_plot, get_fisher_for_features, get_icc_fisher_plot, get_icc_for_features
import pingouin as pg
import matplotlib.pyplot as plt
from data_prepare import kinect_folder

# the pose model whose kinect points are analysed (one of data_prepare.POSE_MODELS)
POSE_MODEL = "sapiens2"

mocap_angles, y_mocap_angles = load_angles("processed_files/users_files_mocap")
kinect_angles, y_kinect_angles = load_angles(kinect_folder(POSE_MODEL))

# 2. gait cycles 0..100 % from the points (files), then the angles of every percent of every cycle
get_all_cycles("processed_files/users_files_mocap", "processed_files/cycles_mocap")
get_all_cycles(kinect_folder(POSE_MODEL), kinect_folder(POSE_MODEL, "cycles"))
mocap_angles_from_cycles, y_mocap_angles_from_cycles = load_angles("processed_files/cycles_mocap")
kinect_angles_from_cycles, y_kinect_angles_from_cycles = load_angles(kinect_folder(POSE_MODEL, "cycles"))

datasets = {
    "angles": (mocap_angles, y_mocap_angles, kinect_angles, y_kinect_angles),
    "angles from cycles": (mocap_angles_from_cycles, y_mocap_angles_from_cycles,
                           kinect_angles_from_cycles, y_kinect_angles_from_cycles),
}

for name, (mocap, y_mocap, kinect, y_kinect) in datasets.items():
    print(f"Type of features: {name}")
    print("Mocap")
    fisher_mocap = get_fisher_for_features(mocap, y_mocap)
    print(fisher_mocap)

    print("Kinect")
    fisher_kinect = get_fisher_for_features(kinect, y_kinect)
    print(fisher_kinect)

    print("ICC")
    icc = get_icc_for_features(mocap, kinect)
    print(icc)      
    chosen_features = [icc.index[0], icc.index[1], icc.index[len(icc) - 1]]

    for feature in chosen_features:
        m = mocap.groupby(level=0).median()
        k = kinect.groupby(level=0).median()
        m, k = m.align(k, join="inner", axis=0)  # the same recordings in the same order

        typ = "kątów" if name == "angles" else "cykli"
        get_bland_altman_plot(m[feature], k[feature], feature, name, f"ba_{feature}_z_{typ}_{POSE_MODEL}.png", pose_model=POSE_MODEL)

    get_icc_fisher_plot(icc, fisher_mocap, fisher_kinect, name, POSE_MODEL)
