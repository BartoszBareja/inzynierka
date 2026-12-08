## Translator mocap -> kinect: learns how a pose measured by the mocap markers looks like when the pose model
## (RTMPose) finds it in the Kinect image, and makes "kinect-like" points from the mocap.
##
## 1. Pairs of frames. The timestamps of the two computers do not agree (checked: the error is 0-4.5 s and not
##    constant), so every recording is synchronized by its own movement: the lag that best correlates
##    (foot - pelvis) along the walk in both sources. It can be off by one whole stride, but the pose in the same
##    phase of the neighbouring stride is almost the same, so the pairs are still good pose pairs.
## 2. Poses normalized in both sources: middle of the hips -> 0, torso length -> 1; mocap 3D (12 x 3), kinect 2D (12 x 2).
## 3. A small MLP: normalized mocap 3D pose -> normalized kinect 2D pose.
## 4. Leave-one-person-out: the mocap of a person is translated by a translator trained WITHOUT that person,
##    so it cannot learn how that person looks in the Kinect (that would leak the answer into the classifier).
## 5. The translated pose is put back to the place and size of the mocap seen from the side
##    (plane_test.get_2d_point_from_angle(0): Z, Y in meters), so cycles and the walk still work.
## Output: the format of the kinect points (Frame, Time, <joint>_x, <joint>_y, y up), units: meters.

import os

import numpy as np
import pandas as pd

from coco_class import points_names, mocap_names
from plane_test import get_2d_point_from_angle

MIN_CORRELATION = 0.8   # recordings synchronized worse than this are not used for training
LAGS = np.arange(-8, 8.001, 1 / 30)  # searched lags in seconds (mocap time = kinect time + lag)
SEED = 42
EPOCHS = 200

_HIPS = [points_names.index("left_hip"), points_names.index("right_hip")]
_SHOULDERS = [points_names.index("left_shoulder"), points_names.index("right_shoulder")]


def _person(name):
    return int(name[6:8])


def _mocap_xyz(table):
    # (frames, 12, 3) in the order of points_names (mocap marker names: hand = wrist, foot = ankle)
    return np.stack([table[[f"{mocap_names.get(n, n)}_{c}" for c in "XYZ"]].to_numpy() for n in points_names], axis=1)


def _kinect_xy(table):
    return np.stack([table[[f"{n}_x", f"{n}_y"]].to_numpy() for n in points_names], axis=1)


def _normalize(points):
    # middle of the hips -> 0, torso (middle of the shoulders - middle of the hips) -> 1; returns pose, hips, torso
    hips = points[:, _HIPS].mean(axis=1)
    torso = np.linalg.norm(points[:, _SHOULDERS].mean(axis=1) - hips, axis=-1)
    return (points - hips[:, None]) / torso[:, None, None], hips, torso


def get_lag(kinect, mocap):
    # lag (s) with the best correlation of (ankle - pelvis) along the walk, kinect x vs mocap Z; (lag, correlation)
    kt, mt = kinect["Time"].to_numpy(), mocap["Time"].to_numpy()
    k_pelvis = (kinect["left_hip_x"] + kinect["right_hip_x"]) / 2
    m_pelvis = (mocap["left_hip_Z"] + mocap["right_hip_Z"]) / 2
    k_feet = np.c_[kinect["left_ankle_x"] - k_pelvis, kinect["right_ankle_x"] - k_pelvis]
    m_feet = np.c_[mocap["left_foot_Z"] - m_pelvis, mocap["right_foot_Z"] - m_pelvis]
    best = (None, -1.0)
    for lag in LAGS:
        t = kt + lag
        inside = (t >= mt[0]) & (t <= mt[-1])
        if inside.sum() < 25:
            continue
        c = np.mean([np.corrcoef(np.interp(t[inside], mt, m_feet[:, i]), k_feet[inside, i])[0, 1] for i in range(2)])
        if c > best[1]:
            best = (lag, c)
    return best


def get_pairs(names, mocap_folder, kinect_folder):
    # synchronized frames of every recording: {name: (mocap 3D normalized (n, 12, 3), kinect 2D normalized (n, 12, 2))}
    pairs = {}
    for name in names:
        kinect, mocap = pd.read_csv(f"{kinect_folder}/{name}.csv"), pd.read_csv(f"{mocap_folder}/{name}.csv")
        if len(kinect) < 25 or len(mocap) < 25:
            continue
        lag, correlation = get_lag(kinect, mocap)
        if lag is None or correlation < MIN_CORRELATION:
            print(f"   {name}: not synchronized (correlation {correlation:.2f}), not used")
            continue
        t, mt = kinect["Time"].to_numpy() + lag, mocap["Time"].to_numpy()
        inside = (t >= mt[0]) & (t <= mt[-1])
        xyz = _mocap_xyz(mocap)
        m = np.stack([[np.interp(t[inside], mt, xyz[:, j, c]) for c in range(3)] for j in range(len(points_names))])
        m = m.transpose(2, 0, 1)  # (frames, 12, 3)
        pairs[name] = (_normalize(m)[0], _normalize(_kinect_xy(kinect)[inside])[0])
    return pairs


def train_translator(pairs):
    # MLP: normalized mocap 3D pose (36) -> normalized kinect 2D pose (24)
    import keras
    from keras import layers

    X = np.concatenate([m for m, _ in pairs.values()]).reshape(-1, len(points_names) * 3)
    Y = np.concatenate([k for _, k in pairs.values()]).reshape(-1, len(points_names) * 2)
    keras.utils.set_random_seed(SEED)
    model = keras.Sequential([layers.Input((X.shape[1],)), layers.Dense(128, activation="relu"),
                              layers.Dense(128, activation="relu"), layers.Dense(Y.shape[1])])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X.astype("float32"), Y.astype("float32"), epochs=EPOCHS, batch_size=64, verbose=0)
    return model


def translate_file(model, in_path, out_path):
    # one mocap points file (trim_file) -> kinect-like points file
    mocap = pd.read_csv(in_path)
    xyz = _mocap_xyz(mocap)
    pose = _normalize(xyz)[0].reshape(len(xyz), -1).astype("float32")
    kinect_like = model.predict(pose, verbose=0).reshape(len(xyz), len(points_names), 2)
    # back to the place and the size of the mocap seen from the side (Z, Y in meters)
    _, hips, torso = _normalize(get_2d_point_from_angle(0, xyz))
    xy = kinect_like * torso[:, None, None] + hips[:, None]
    out = pd.DataFrame(xy.reshape(len(xy), -1), columns=[f"{n}_{v}" for n in points_names for v in ("x", "y")])
    out.insert(0, "Time", mocap["Time"])
    out.insert(0, "Frame", mocap["Frame"])
    out.to_csv(out_path, index=False)


def translate_all(mocap_folder, kinect_folder, out_folder, train_names=None):
    # every mocap file of mocap_folder -> out_folder; a person with synchronized pairs is translated by the
    # translator trained on all the OTHER people, the others by the one trained on everybody;
    # train_names: the recordings the translator may learn from (e.g. only the new ones), None = all with both sources
    os.makedirs(out_folder, exist_ok=True)
    mocap_names_all = sorted(f[:-4] for f in os.listdir(mocap_folder) if f.endswith(".csv"))
    kinect_names = {f[:-4] for f in os.listdir(kinect_folder) if f.endswith(".csv")}
    usable = [n for n in mocap_names_all if n in kinect_names and (train_names is None or n in train_names)]
    print(f"Translator: synchronizing {len(usable)} recordings")
    pairs = {}
    for name in usable:
        try:
            pairs.update(get_pairs([name], mocap_folder, kinect_folder))
        except KeyError as e:  # a marker missing in the mocap export
            print(f"   {name}: missing column {e}, not used")
    people = sorted({_person(n) for n in pairs})
    print(f"Translator: {len(pairs)} recordings, {sum(len(m) for m, _ in pairs.values())} frame pairs, people {people}")

    models = {}
    for person in people + [None]:  # None: trained on everybody, for the people without pairs
        models[person] = train_translator({n: p for n, p in pairs.items() if _person(n) != person})
    for name in mocap_names_all:
        try:
            translate_file(models.get(_person(name), models[None]), f"{mocap_folder}/{name}.csv", f"{out_folder}/{name}.csv")
        except KeyError as e:
            print(f"   {name}: missing column {e}, not translated")
