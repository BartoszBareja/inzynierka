import os

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif

from load_files import load_takes_files, load_files


def get_feature_names(folder):
    # column names in the same order as the X columns from load_files (Frame and Time are dropped there)
    file = next(f for f in sorted(os.listdir(folder)) if f.endswith(".csv") and not f.endswith("_depth.csv"))
    return pd.read_csv(os.path.join(folder, file), nrows=0).drop(columns=["Frame", "Time"]).columns.tolist()

def get_k_best_features(kinect_path, mocap_path, k):
    # returns X_train, y_train, X_test, y_test with only the k features with the highest Fisher score,
    # the score is computed on the train set only, so the test set does not leak into the selection
    X_train, y_train, X_test, y_test = load_files(kinect_path, mocap_path)
    header = get_feature_names(kinect_path)

    F, p = f_classif(X_train, y_train)
    C, N = len(np.unique(y_train)), len(y_train)
    fisher = np.nan_to_num(F * (C - 1) / (N - C))  # constant columns give nan -> score 0

    best = np.argsort(fisher)[::-1][:k]  # indices of the k highest scores, best first

    for i in best:
        print(f"{header[i]}: {fisher[i]:.4f}")

    return X_train[:, best], y_train, X_test[:, best], y_test

def get_k_best_features_from_take(kinect_path, mocap_path, k):
    # returns X_train, y_train, X_test, y_test with only the k features with the highest Fisher score,
    # the score is computed on the train set only, so the test set does not leak into the selection
    X_train, y_train, X_test, y_test = load_takes_files(kinect_path, mocap_path)
    header = get_feature_names(kinect_path)

    F, p = f_classif(X_train, y_train)
    C, N = len(np.unique(y_train)), len(y_train)
    fisher = np.nan_to_num(F * (C - 1) / (N - C))  # constant columns give nan -> score 0

    best = np.argsort(fisher)[::-1][:k]  # indices of the k highest scores, best first

    for i in best:
        print(f"{header[i]}: {fisher[i]:.4f}")

    return X_train[:, best], y_train, X_test[:, best], y_test

