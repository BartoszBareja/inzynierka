import os
import sys
# the modules are one folder up (src/), the data two folders up (the project folder): must be set before the project
# imports
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/: the modules
PROJECT = os.path.dirname(SRC)  # the project folder: func_files/, processed_files/ (every relative path)
sys.path.insert(0, SRC)
os.chdir(PROJECT)

from data_prepare import get_all_cycles
from load_files import load_angles, load_fft
from stats import get_bland_altman_plot, get_fisher_for_features, get_icc_fisher_plot, get_icc_for_features
import pandas as pd
import pingouin as pg
import matplotlib.pyplot as plt
from data_prepare import kinect_folder

# the pose model whose kinect points are analysed (one of data_prepare.POSE_MODELS)
POSE_MODEL = "sapiens2"

mocap_angles, y_mocap_angles = load_angles("processed_files/users_files_mocap")
kinect_angles, y_kinect_angles = load_angles(kinect_folder(POSE_MODEL))

# 2. gait cycles 0..100 % from the points (files), then the angles of every percent of every cycle

mocap_fft, mocap_fft_y = load_fft("processed_files/harmonics_mocap.csv")
kinect_fft, kinect_fft_y = load_fft(f"processed_files/harmonics_kinect_{POSE_MODEL}.csv")

datasets = {
    "fft": (mocap_fft, mocap_fft_y, kinect_fft, kinect_fft_y),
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

        get_bland_altman_plot(m[feature], k[feature], feature, name, f"ba_{feature}_z_harmonicznych_{POSE_MODEL}.png", pose_model=POSE_MODEL)

    # 270 harmonics are too many for one plot: only the 5 with the highest and the 5 with the lowest ICC
    ranked = icc.dropna()
    extremes = pd.concat([ranked.head(5), ranked.tail(5)])
    get_icc_fisher_plot(extremes, fisher_mocap, fisher_kinect, name, POSE_MODEL)
