import re
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


def walk_forward_3d(data):
    # every recording walking the same way: the horizontal axis (X or Z) along which the pelvis moves the most,
    # if the pelvis goes towards smaller values the whole recording is rotated by 180 deg about the vertical Y
    # (X -> -X, Z -> -Z): a rotation, not a mirror, so left stays left
    pelvis = {a: (data[f"left_hip_{a}"] + data[f"right_hip_{a}"]) / 2 for a in "XZ"}
    axis = max("XZ", key=lambda a: pelvis[a].max() - pelvis[a].min())
    if len(data) > 1 and pelvis[axis].iloc[-1] < pelvis[axis].iloc[0]:
        columns = [c for c in data.columns if c.endswith("_X") or c.endswith("_Z")]
        data[columns] = -data[columns]
    return data


def trim_file(filename, out_name):
    file = open(filename, mode="r")
    lines = file.readlines()[3:]
    lines.pop(2)

    joints = {}

    labels = lines[0].strip().split(",")

    for i in range(len(labels)):
        if "MarkerSet" in labels[i] and ":" in labels[i]:
            joint = re.split(":", labels[i])[1].replace(" ", "_")
            if joint not in joints:
                joints[joint] = i

    lines = lines[2:]

    tmp_lines = []

    for line in lines:
        tmp_lines.append(line.strip().split(","))

    lines = np.array(tmp_lines)

    headers = ["Frame", "Time"]

    data = lines[1:]

    data_copy = lines[1:]

    data = data[:, :2]

    for joint, idx in joints.items():
        headers.append(f"{joint}_X")
        column = data_copy[:, idx]
        data = np.concatenate((data, column[:, None]), axis=1)
        headers.append(f"{joint}_Y")
        column = data_copy[:, idx + 1]
        data = np.concatenate((data, column[:, None]), axis=1)
        headers.append(f"{joint}_Z")
        column = data_copy[:, idx + 2]
        data = np.concatenate((data, column[:, None]), axis=1)

    data = pd.DataFrame(data,)
    data.replace("", np.nan, inplace=True)
    data = pd.DataFrame(data).astype(float)
    data.columns = headers
    data.set_index(pd.to_timedelta(data["Time"], unit="s"), inplace=True)
    data.dropna(thresh=33, inplace=True)
    data.interpolate(method='time', inplace=True, limit_area="inside")

    # zero-lag low-pass Butterworth (6 Hz, order 2) before ::4, so it is also the anti-aliasing filter of the
    # 120 -> 30 fps downsampling; only continuous pieces without nan (the filter needs equal steps, nan spreads)
    sos = butter(2, 6, btype="low", fs=120, output="sos")
    valid = ~data.isna().any(axis=1).to_numpy()
    breaks = (np.diff(data["Frame"].to_numpy()) != 1) | (np.diff(valid) != 0)
    for piece in np.split(np.arange(len(data)), np.flatnonzero(breaks) + 1):
        if len(piece) > 9 and valid[piece[0]]:  # sosfiltfilt needs more samples than its padlen (9 for order 2)
            data.iloc[piece, 2:] = sosfiltfilt(sos, data.iloc[piece, 2:].to_numpy(), axis=0)

    data = data.iloc[::4, :]
    data.dropna(how="any", inplace=True)
    data = walk_forward_3d(data)
    data = np.array(data)


    np.savetxt(
        out_name, data, delimiter=",", fmt="%s", header=",".join(headers), comments=""
    )
