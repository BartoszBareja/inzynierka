import os
# must be set before the first keras import, otherwise keras loads TensorFlow, whose LLVM clashes
# with the LLVM of torch/transformers ("Option ... registered more than once")
os.environ.setdefault("KERAS_BACKEND", "torch")
import re

import keras
import numpy as np
import pandas as pd
from keras import layers
from sklearn.metrics import balanced_accuracy_score

from coco_class import points_names, mocap_names
from data_prepare import FILES_MOCAP_OUT, kinect_folder
from gcn_layers import GraphConv, normalize_skeleton
from load_files import standardize
from plane_test import get_2d_point_from_angle

## Graph network on single frames: one sample = one frame = 12 joints x (horizontal, vertical).
## Trained on mocap, tested on kinect. Normalization and graph layers from FastPoseGait (gcn_layers.py).
## Input files: data_prepare.get_points (users_files_mocap: 3D markers, users_files_kinect: 2D joints, y up).

ANGLE_DEG = 0         # view of the mocap (plane_test): 0 = side view, like the camera
NOISE = 2.0           # std of the noise added to mocap during training, in the units of normalize_skeleton
                      # (skeleton 225 high, so ~1 % of the height), imitates the jitter of the detector
EPOCHS = 30
IGNORE_PERSON = None  # person number to leave out, None = all
POSE_MODEL = "sapiens2"  # kinect points of this pose model (data_prepare.kinect_folder)


## ----- data -----

def get_person(file):
    return int(re.search(r"person_?(\d+)", file).group(1))


def load_kinect_frames(path):
    # (frames, 12, 2): image x and y (already pointing up, see get_points)
    table = pd.read_csv(path)
    return np.stack([table[[f"{n}_x", f"{n}_y"]].to_numpy() for n in points_names], axis=1)


def load_mocap_frames(path):
    # (frames, 12, 2): mocap 3D seen from the side (plane_test), (horizontal, Y up)
    table = pd.read_csv(path)
    xyz = np.stack([table[[f"{mocap_names.get(n, n)}_{c}" for c in "XYZ"]].to_numpy() for n in points_names], axis=1)
    return get_2d_point_from_angle(ANGLE_DEG, xyz)


def load_graph_points(folder, load_frames, ignore_person=None):
    # every frame of every file = one sample, (frames, 12, 2) normalized with RescaleCenter; label = person - 1,
    # recording = index of the file (for the equal weights of the recordings in standardize)
    data, labels, recordings = [], [], []
    for file in sorted(os.listdir(folder)):
        if not file.endswith(".csv") or get_person(file) == ignore_person:
            continue
        try:
            xy = load_frames(f"{folder}/{file}")
        except KeyError:  # a marker missing from the whole recording (mocap person02_take01: no left_foot)
            continue
        if len(xy) == 0:
            continue
        xy = normalize_skeleton(xy)
        xy = xy[np.isfinite(xy).all(axis=(1, 2))]
        data.append(xy)
        labels.append(np.full(len(xy), get_person(file) - 1))
        recordings.append(np.full(len(xy), len(recordings)))
    return np.concatenate(data).astype("float32"), np.concatenate(labels), np.concatenate(recordings)


def augment(x):
    # mocap -> more like kinect: noise of the pose detector (new in every epoch, so it stays here and not in the
    # files); the walking direction is already the same in both sources (get_points, trim_file)
    return x + np.random.normal(0, NOISE, x.shape).astype("float32")


## ----- training on mocap, testing on kinect -----

X_train, y_train, rec_train = load_graph_points(FILES_MOCAP_OUT, load_mocap_frames, IGNORE_PERSON)
X_test, y_test, rec_test = load_graph_points(kinect_folder(POSE_MODEL), load_kinect_frames, IGNORE_PERSON)
# every joint coordinate standardized with the statistics of its own source (load_files.standardize),
# every recording with the same weight
CLASSES = int(max(y_train.max(), y_test.max())) + 1  # 18 people
print(f"train {X_train.shape} per person {np.bincount(y_train, minlength=CLASSES)}")
print(f"test  {X_test.shape} per person {np.bincount(y_test, minlength=CLASSES)}")

scores = []
model = keras.Sequential([
    layers.Input((len(points_names), 2)),  # (joints, horizontal/vertical)
    GraphConv(32), layers.BatchNormalization(), layers.ReLU(),
    GraphConv(64), layers.BatchNormalization(), layers.ReLU(),
    layers.Flatten(),  # every joint keeps its own place
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(CLASSES, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

for epoch in range(EPOCHS):  # new augmentation in every epoch, standardized after it
    model.fit(standardize(augment(X_train), rec_train), y_train, epochs=1, batch_size=32, verbose=0)
preds = model.predict(standardize(X_test, rec_test), verbose=0).argmax(axis=1)
scores.append(balanced_accuracy_score(y_test, preds))

print(f"GNN: {np.mean(scores):.3f} +- {np.std(scores):.3f} (chance {1 / len(np.unique(y_test)):.3f})")
