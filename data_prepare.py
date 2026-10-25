from mocap_data import trim_file, get_angles_from_file, get_angles_and_distances_from_file
import os
import numpy as np

from video_data import get_all_angles_from_video, get_angles_and_distances_from_video
from coco_class import get_windows_from_angles, angles, proportions

FILES_MOCAP_IN = "func_files/users_files_mocap"
FILES_KINECT_IN = "func_files/users_files_kinect"

FILES_MOCAP_OUT = "processed_files/users_files_mocap"
FILES_KINECT_OUT = "processed_files/users_files_kinect"

WINDOWS_MOCAP_OUT = "processed_files/windows_files_mocap"
WINDOWS_KINECT_OUT = "processed_files/windows_files_kinect"

## Basic file preparation, cleaning and saving to files
def prepare_files(model, get_keypoints):
    os.makedirs(FILES_MOCAP_OUT, exist_ok=True)
    os.makedirs(FILES_KINECT_OUT, exist_ok=True)

    ## MoCap
    users = os.listdir(FILES_MOCAP_IN)

    for user in users:
        trim_file(f"{FILES_MOCAP_IN}/{user}", f"{FILES_MOCAP_OUT}/{user}")
        get_angles_from_file(f"{FILES_MOCAP_OUT}/{user}", f"{FILES_MOCAP_OUT}/{user}",
                             [90])

    ## Kinect
    users = os.listdir(FILES_KINECT_IN)
    for user in users:
        if not user.endswith(".avi"):
            continue
        print(f"Processing user {user}")
        get_all_angles_from_video(f"{FILES_KINECT_IN}/{user}", f"{FILES_KINECT_OUT}/{user[:-4]}.csv", model, get_keypoints)


## Angles and the 4 most frequently visible proportions, for each frame
def prepare_files_with_proportions(model, get_keypoints, angle_deg=[90]):
    os.makedirs(FILES_MOCAP_OUT, exist_ok=True)
    os.makedirs(FILES_KINECT_OUT, exist_ok=True)

    ## MoCap: trimmed coordinates are written to mocap_out first, then replaced by the result
    mocap_rows = {}
    for user in os.listdir(FILES_MOCAP_IN):
        trim_file(f"{FILES_MOCAP_IN}/{user}", f"{FILES_MOCAP_OUT}/{user}")
        mocap_rows[user] = np.array(get_angles_and_distances_from_file(f"{FILES_MOCAP_OUT}/{user}", angle_deg), dtype=float)

    ## Kinect
    kinect_rows = {}
    for user in os.listdir(FILES_KINECT_IN):
        if not user.endswith(".avi"):
            continue
        print(f"Processing user {user}")
        kinect_rows[f"{user[:-4]}.csv"] = np.array(get_angles_and_distances_from_video(f"{FILES_KINECT_IN}/{user}", model, get_keypoints), dtype=float)

    ## Top 4 segments with the fewest missing values over all Kinect frames (mocap has none missing)
    segment_names = list(proportions.keys())
    first_segment = 2 + len(angles)
    all_kinect = np.concatenate(list(kinect_rows.values()))
    valid = (~np.isnan(all_kinect[:, first_segment:])).sum(axis=0)
    top = sorted(np.argsort(-valid, kind="stable")[:4])
    print("Proportions:", [segment_names[i] for i in top])

    labels = ["Frame", "Time"] + list(angles.keys()) + [segment_names[i] for i in top]

    for rows, out in ((mocap_rows, FILES_MOCAP_OUT), (kinect_rows, FILES_KINECT_OUT)):
        for name, data in rows.items():
            segments = data[:, first_segment:][:, top]
            # each length divided by the sum of the 4 in the same frame, so mocap and Kinect are unitless
            shares = segments / segments.sum(axis=1, keepdims=True)
            np.savetxt(
                f"{out}/{name}",
                np.concatenate([data[:, :first_segment], shares], axis=1),
                delimiter=",",
                fmt="%s",
                header=",".join(labels),
                comments="",
            )


## Extracting the windows from files
def prepare_windows(mocap_in, kinect_in, mocap_out, kinect_out):
    os.makedirs(mocap_out, exist_ok=True)
    os.makedirs(kinect_out, exist_ok=True)

    for user in os.listdir(mocap_in):
        get_windows_from_angles(f"{mocap_in}/{user}", f"{mocap_out}/{user}", 20, 4)

    for user in os.listdir(kinect_in):
        get_windows_from_angles(f"{kinect_in}/{user}", f"{kinect_out}/{user}", 5, 3)
