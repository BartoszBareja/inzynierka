import os
# must be set before the first keras import, otherwise keras loads TensorFlow, whose LLVM clashes
# with the LLVM of torch/transformers ("Option ... registered more than once")
os.environ.setdefault("KERAS_BACKEND", "torch")
from sklearn.feature_selection import f_classif
from get_stats import get_k_best_features, get_k_best_features_from_take
from keras.models import Sequential
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from load_files import load_files, load_takes_files, load_cycles
from keras import layers
from data_prepare import get_points, get_all_cycles, get_all_angles_and_proportions, get_all_windows
from draw import draw_points_on_videos
import numpy as np
from models import load_mmpose, get_mmpose_keypoints, load_yolo, load_vitpose, load_sapiens2, get_vitpose_keypoints, get_sapiens2_keypoints, get_yolo_keypoints, load_vitpose_plus, get_vitpose_plus_keypoints

# 1. points: kinect (pose model) + mocap (trim_file), the only step that computes points
get_points(load_mmpose(), get_mmpose_keypoints, min_score=0.4)
#
# 2. gait cycles 0..100 % from the points
# get_all_cycles("processed_files/users_files_kinect", "processed_files/cycles_kinect")
# get_all_cycles("processed_files/users_files_mocap", "processed_files/cycles_mocap")
#
# # 3. angles and proportions of the cycles
# get_all_angles_and_proportions("processed_files/users_files_kinect", "processed_files/angles_kinect")
# get_all_angles_and_proportions("processed_files/users_files_mocap", "processed_files/angles_mocap")
#
# (instead of cycles: angles of the points + sliding windows)
# get_all_angles_and_proportions("processed_files/users_files_kinect", "processed_files/angles_kinect")
# get_all_windows("processed_files/angles_kinect", "processed_files/windows_kinect")

# one sample = one gait cycle of a person: 101 % x (8 angles + 10 proportions), flattened
# X_train, y_train, X_test, y_test = load_cycles(
#     "processed_files/cycle_angles_mocap", "processed_files/cycle_angles_kinect"
# )
# print(f"train {X_train.shape} cycles per person {np.bincount(y_train, minlength=6)}, "
#       f"test {X_test.shape} cycles per person {np.bincount(y_test, minlength=6)}")

# X_train, y_train, X_test, y_test = load_files(
#     "processed_files/angles_mocap", "processed_files/angles_kinect"
# )
# norm = layers.Normalization()
# norm.adapt(X_train)
#
# model = Sequential([
#     layers.Input(shape=(X_train.shape[1],)),
#     layers.Dense(128, activation="relu"),
#     layers.Dense(64, activation="relu"),
#     layers.Dense(32, activation="relu"),
#     layers.Dropout(0.3),
#     layers.Dense(6, activation="softmax"),
# ])
#
#
# model.compile(
#     optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
# )
#
# mocap_mean, mocap_std = X_train.mean(axis=0), X_train.std(axis=0)
# kinect_mean, kinect_std = X_test.mean(axis=0), X_test.std(axis=0)
#
# X_train = (X_train - mocap_mean) / mocap_std
# X_test = (X_test - kinect_mean) / kinect_std
#
# model.fit(X_train, y_train, epochs=20)
#
# print(model.evaluate(X_test, y_test))
#
# preds = model.predict(X_test).argmax(axis=1)
#
# print(f"MLP: {balanced_accuracy_score(y_test, preds):.3f}")
#
# # classic models, better suited to a few samples; the same standardized data as the MLP
# classifiers = {
#     "KNN": KNeighborsClassifier(n_neighbors=1),  # 1-4 cycles per person in train, more neighbours = other people
#     "RF": RandomForestClassifier(n_estimators=500, random_state=42),
#     "SVM": SVC(kernel="linear"),  # linear: 1818 features and 15 samples, rbf has nothing to gain
# }
# for name, classifier in classifiers.items():
#     classifier.fit(X_train, y_train)
#     preds = classifier.predict(X_test)
#     print(f"{name}: {balanced_accuracy_score(y_test, preds):.3f}  predicted {preds.tolist()}  true {y_test.tolist()}")