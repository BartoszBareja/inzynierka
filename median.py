import os
import re

import numpy as np
import pandas as pd

from segments import points_from_file, heights, box_height

## Medians: one recording -> one row, the median of every feature over all its frames.
##   recording_median      feature table of one recording (angles file) -> Series, one median per feature
##   medians_from_folder   folder of angles files -> DataFrame (recordings, features) + person labels
##   recording_heights     points file -> shoulder_height, hip_height (segments.heights)
##   descriptors           the table of processed_files/results/medians_heights.csv: for every recording the kinect_
##                         and mocap_ medians of the 18 features + shoulder, hip and body height
##   fill_missing          nan -> median of the column (a missing box height of one recording)
## The angles files come from data_prepare.get_all_angles_and_proportions (8 angles + 10 proportions per frame).

ID_COLUMNS = ["Frame", "Time", "Cycle", "Percent"]


def person_label(name):
    # "person07_take05.csv" -> 6 (person number - 1, as in load_files)
    return int(re.search(r"person_?(\d+)", name).group(1)) - 1


def recording_median(table, complete_rows=False):
    # DataFrame (frames, features) -> Series (features), the id columns (Frame, Time, Cycle, Percent) are left out;
    # complete_rows=False: nan skipped in every column on its own (test_medians_cv);
    # complete_rows=True: only frames with every feature (load_files.load_median_from_folder)
    table = table.drop(columns=ID_COLUMNS, errors="ignore")
    if complete_rows:
        table = table.dropna()
    return table.median()


def medians_from_folder(folder, complete_rows=False, ignore_person=None):
    # folder of feature files -> (DataFrame (recordings, features) indexed by the file name without .csv,
    # labels array); ignore_person: person number (as in the file names) whose files are skipped
    rows, labels = {}, []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".csv") or re.search(r"person_?\d+", name) is None:
            continue
        label = person_label(name)
        if ignore_person is not None and label == ignore_person - 1:
            continue
        rows[name[:-4]] = recording_median(pd.read_csv(os.path.join(folder, name)), complete_rows)
        labels.append(label)
    return pd.DataFrame(rows).T, np.array(labels)


def recording_heights(points_path, angle_deg=0):
    # points file -> (shoulder_height, hip_height); mocap seen from angle_deg (0 = side view, like the camera)
    return heights(points_from_file(points_path, angle_deg))


def descriptors(names, angles, points, videos=None, detector=None, clahe=None):
    # names: recordings (file names without .csv) present in every folder;
    # angles, points: {source: folder} with source "kinect" / "mocap" (angles and points files);
    # videos: folder of the kinect .avi files, None -> no kinect_body_height
    # -> DataFrame [name, <source>_<feature> medians, <source>_shoulder_height, <source>_hip_height, <source>_body_height]
    # mocap has no head marker, so mocap_body_height = mocap_shoulder_height (as in test_medians_cv)
    if videos is not None and detector is None:
        import cv2
        from models import load_detector
        detector, clahe = load_detector(), cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    rows = []
    for n in names:
        row = {"name": n}
        for source in angles:
            row.update({f"{source}_{c}": v
                        for c, v in recording_median(pd.read_csv(f"{angles[source]}/{n}.csv")).items()})
            row[f"{source}_shoulder_height"], row[f"{source}_hip_height"] = recording_heights(f"{points[source]}/{n}.csv")
        if videos is not None:
            row["kinect_body_height"] = box_height(f"{videos}/{n}.avi", detector, clahe)
        if "mocap" in angles:
            row["mocap_body_height"] = row["mocap_shoulder_height"]
        rows.append(row)
    return pd.DataFrame(rows)


def fill_missing(X):
    # (samples, features) -> nan replaced by the median of its column
    X = np.asarray(X, dtype=float)
    return np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
