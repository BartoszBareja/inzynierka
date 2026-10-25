import re
import numpy as np
import pandas as pd
from coco_class import CocoPose3D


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

    data = pd.DataFrame(data)
    data.replace("", np.nan, inplace=True)
    data.dropna(how="any", inplace=True)
    data = np.array(data)

    np.savetxt(
        out_name, data, delimiter=",", fmt="%s", header=",".join(headers), comments=""
    )

def get_angles_and_distances_from_file(filename, angle_deg):
    file = open(filename, mode="r")
    lines = file.readlines()

    headers = lines[0]
    rows = []
    for line in lines[1:]:
        tmp = CocoPose3D(line, headers)
        for a in angle_deg:
            rows.append([float(x) for x in line.strip().split(",")[:2]]
                        + tmp.get_all_angles_from_frame_2d(a)
                        + tmp.get_all_distances_from_frame_2d(a))

    return rows

def get_angles_from_file(filename, out_name, angle_deg = None):
    file = open(filename, mode="r")
    lines = file.readlines()

    headers = lines[0]
    angles = []
    for line in lines[1:]:
        tmp = CocoPose3D(line, headers)
        if angle_deg is not None:
            for a in angle_deg:
                angles.append(line.strip().split(",")[:2] + tmp.get_all_angles_from_frame_2d(a))
        else:
            angles.append(line.strip().split(",")[:2] + tmp.get_all_angles_from_frame())

    labels = ["Frame", "Time"] + list(CocoPose3D.get_angle_labels())
    np.savetxt(
        out_name,
        np.array(angles),
        delimiter=",",
        fmt="%s",
        header=",".join(labels),
        comments="",
    )