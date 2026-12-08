import os
from data_prepare import get_points

# must be set before the first keras import, otherwise keras loads TensorFlow, whose LLVM clashes
# with the LLVM of torch/transformers ("Option ... registered more than once")
os.environ.setdefault("KERAS_BACKEND", "torch")

from models import load_mmpose, get_mmpose_keypoints
import keras
import numpy as np
from keras import layers
from sklearn.metrics import balanced_accuracy_score

from load_files import load_sequences

## LSTM on sequences of per-frame angles and proportions, trained on mocap, tested on kinect.
## Input files: data_prepare.get_all_angles_and_proportions of the points (angles_mocap, angles_kinect).

ANGLES_MOCAP = "processed_files/angles_mocap"
ANGLES_KINECT = "processed_files/angles_kinect"
WINDOW = 10  # frames in one sequence, both sources have 30 fps (trim_file keeps every 4th mocap frame)
IGNORE_PERSON = None  # person number to leave out (e.g. 2: too few kinect frames), None = all

# X: (sequences, WINDOW, features)
X_train, y_train, X_test, y_test = load_sequences(
    ANGLES_MOCAP, ANGLES_KINECT,
    windows_size=WINDOW, step=2,
    ignore_person=IGNORE_PERSON,
)
print(f"train {X_train.shape} per person {np.bincount(y_train, minlength=6)}")
print(f"test  {X_test.shape} per person {np.bincount(y_test, minlength=6)}")

get_points(load_mmpose(), get_mmpose_keypoints, min_score=0.4)


# standardization: done by load_sequences (standardize=True), every source with its own statistics,
# every recording with the same weight (equal_recordings=True)

scores = []
model = keras.Sequential([
        layers.Input(shape=(WINDOW, X_train.shape[2])),  # (time steps, features)
        layers.LSTM(64, return_sequences=True),          # passes the whole sequence to the next LSTM
        layers.LSTM(32),                                  # last one: one vector for the whole sequence
        layers.Dropout(0.3),
        layers.Dense(6, activation="softmax"),
    ])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=20)
preds = model.predict(X_test, verbose=0).argmax(axis=1)
scores.append(balanced_accuracy_score(y_test, preds))

print(f"LSTM: {np.mean(scores):.3f} +- {np.std(scores):.3f} (chance 0.167)")
