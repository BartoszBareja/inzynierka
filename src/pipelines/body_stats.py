import os
import sys
# the modules are one folder up (src/), the data two folders up (the project folder): must be set before the project
# imports
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/: the modules
PROJECT = os.path.dirname(SRC)  # the project folder: func_files/, processed_files/ (every relative path)
sys.path.insert(0, SRC)
os.chdir(PROJECT)

from data_prepare import get_segments
from stats import get_bland_altman_plot, get_fisher_for_features, get_icc_fisher_plot, get_icc_for_features
import pingouin as pg
import matplotlib.pyplot as plt
from data_prepare import kinect_folder

# the pose model whose kinect points are analysed (one of data_prepare.POSE_MODELS)
POSE_MODEL = "sapiens2"


def body_features(folder, out_path):
    # as pipeline_body: median of the segments and heights of every cycle saved to out_path -> (DataFrame
    # (cycles, features) indexed by the recording, labels = person - 1)
    table = get_segments(folder, out_path, "cycle", with_heights=True, heights_quantile=0.5).set_index("recording")
    table = table.drop(columns="Cycle").astype(float)
    return table, table.index.str.extract(r"person_?(\d+)", expand=False).astype(int).to_numpy() - 1


mocap_body, y_mocap_body = body_features("processed_files/cycles_mocap", "processed_files/segments_cycle_mocap.csv")
kinect_body, y_kinect_body = body_features(kinect_folder(POSE_MODEL, "cycles"), f"processed_files/segments_cycle_kinect_{POSE_MODEL}.csv")

datasets = {
    "cycle, segments + heights": (mocap_body, y_mocap_body, kinect_body, y_kinect_body),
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

        get_bland_altman_plot(m[feature], k[feature], feature, name, f"ba_{feature}_z_cykli_{POSE_MODEL}.png", pose_model=POSE_MODEL)

    get_icc_fisher_plot(icc, fisher_mocap, fisher_kinect, name, POSE_MODEL)
