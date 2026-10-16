import re

import numpy
import numpy as np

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

    data = data[:,:2]

    for joint, idx in joints.items():
        # print(joint)
        # print(idx)
        headers.append(f"{joint}_X")
        column = data_copy[:,idx]
        data = np.concatenate((data, column[:, None]), axis=1)
        headers.append(f"{joint}_Y")
        column = data_copy[:, idx+1]
        data = np.concatenate((data, column[:, None]), axis=1)
        headers.append(f"{joint}_Z")
        column = data_copy[:, idx+2]
        data = np.concatenate((data, column[:, None]), axis=1)

    numpy.savetxt(out_name, data, delimiter=",", fmt="%s", header=",".join(headers), comments="")

trim_file("./test_data/mocap_data/Take 2026-10-12 09.32.53 AM (1).csv", "test.csv")