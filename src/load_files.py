import os
import re
import numpy as np
import pandas as pd

from data_prepare import (recording_median, points_from_file, segments_from_file, angles_from_file, heights,
                          box_height, segment_table,
                          harmonics_from_file, fft_feature_names)

## Every loading function takes ignore_person: a person number as in the file names (person01 -> 1),
## whose files are skipped, None = all people. The labels stay person number - 1, so they mean the same
## person with and without the ignored one (the ignored label is just never used).


## Every pair function (load_files, load_takes_files, load_sequences, load_cycles) also takes
##   standardize=True        every feature -> (value - mean) / std, train and test folder each with its OWN statistics
##                           (per source: mocap with the mocap ones, kinect with the kinect ones, see standardize)
##   equal_recordings=True   in those statistics every recording (file) counts the same, however many frames it has
## One modality: test_folder=None (load_files, load_cycles, load_sequences, load_medians) -> only (data, y) of the first
## folder, for a CV inside one source. The CV has to split by recordings, not by rows: load_files gives a DataFrame
## indexed by the recording, load_cycles and load_sequences with return_recordings=True -> (data, y, recordings).
## With standardize=True the statistics come from the whole folder, also from the later test folds.


def standardize(data, recordings=None, equal_recordings=True):
    # data (samples, ..., features) -> the same shape, every feature (last axis) with mean 0 and std 1;
    # recordings (samples,): index of the file of every sample, with equal_recordings every file gets the same
    # weight, so a recording with 160 frames does not move the mean more than one with 40
    data = np.asarray(data, dtype=float)
    flat = data.reshape(len(data), -1, data.shape[-1])  # (samples, steps, features), steps = 1 for single rows
    if recordings is None or not equal_recordings:
        weights = np.ones(len(data))
    else:
        recordings = np.asarray(recordings)
        weights = 1 / np.bincount(recordings)[recordings]
    weights = np.broadcast_to(weights[:, None, None], flat.shape[:2] + (1,))
    mean = (flat * weights).sum(axis=(0, 1)) / weights.sum()
    std = np.sqrt((((flat - mean) ** 2) * weights).sum(axis=(0, 1)) / weights.sum())
    std[std == 0] = 1  # a constant feature stays 0 instead of nan
    return (data - mean) / std

def _ignored(file, ignore_person):
    match = re.search(r"person_?(\d+)", file)
    return ignore_person is not None and match is not None and int(match.group(1)) == ignore_person

def load_folder(folder, ignore_person=None, standardize_data=False, equal_recordings=True, as_table=False):
    # as_table=True: data = DataFrame indexed by the recording name instead of numpy
    data = []
    labels = []
    recordings = []
    names, columns = [], None

    for file in sorted(os.listdir(folder)):
        match = re.search(r"person_?(\d+)", file)
        if match is None or not file.endswith(".csv") or file.endswith("_depth.csv") or _ignored(file, ignore_person):
            continue

        label = int(match.group(1)) - 1

        table = pd.read_csv(os.path.join(folder, file))
        try:
            table = table.drop(columns=["Frame", "Time"])
        except:
            continue
        table = table.dropna()

        data.append(table.to_numpy(dtype=float))  # float: an empty file would make the whole X an object array
        labels.append(np.full(len(table), label))
        recordings.append(np.full(len(table), len(recordings)))
        names.append(file[:-4])
        columns = table.columns

    data, labels, recordings = np.concatenate(data), np.concatenate(labels), np.concatenate(recordings)
    if standardize_data:
        data = standardize(data, recordings, equal_recordings)
    if as_table:
        data = pd.DataFrame(data, index=np.array(names)[recordings], columns=columns)
    return data, labels

def load_takes_folder(folder, take, ignore_person=None, standardize_data=False, equal_recordings=True):
    data = []
    labels = []
    recordings = []
    for file in sorted(os.listdir(folder)):  # sorted: the same order in every folder
        person = re.search(r"person_?(\d+)", file)
        take_match = re.search(r"take_?(\d+)", file)
        if (person is None or take_match is None or not file.endswith(".csv") or file.endswith("_depth.csv")
                or _ignored(file, ignore_person)):
            continue
        if int(take_match.group(1)) != take:
            continue


        table = pd.read_csv(os.path.join(folder, file))
        table = table.drop(columns=["Frame", "Time"])
        table = table.dropna()

        data.append(table.to_numpy(dtype=float))  # float: an empty file would make the whole X an object array
        labels.append(np.full(len(table), int(person.group(1)) - 1))
        recordings.append(np.full(len(table), len(recordings)))

    data, labels, recordings = np.concatenate(data), np.concatenate(labels), np.concatenate(recordings)
    if standardize_data:
        data = standardize(data, recordings, equal_recordings)
    return data, labels

def load_takes_files(train_folder, test_folder, ignore_person=None, standardize=True, equal_recordings=True):
    train_data, train_labels = load_takes_folder(train_folder, 2, ignore_person, standardize, equal_recordings)
    test_data, test_labels = load_takes_folder(test_folder, 1, ignore_person, standardize, equal_recordings)

    return train_data, train_labels, test_data, test_labels

def load_files(train_folder, test_folder=None, ignore_person=None, standardize=True, equal_recordings=True, loader=None,
               **loader_kwargs):
    # -> X_train, y_train, X_test, y_test (numpy), train and test standardized each with its own statistics
    # test_folder=None: one modality -> data (DataFrame indexed by the recording), y
    # loader=None: every frame of the files (load_folder), train_folder / test_folder = one folder each
    # loader = a function of the feature toolkit below, train_folder / test_folder = what it takes first:
    #   one folder (load_angles, load_segments: points; medians_from_angles: angles; load_fft: angles of cycles) or a tuple
    #   (angles folder, points folder) for medians_and_segments, medians_segments_heights; loader_kwargs go to the loader
    # e.g. load_files("processed_files/users_files_mocap", "processed_files/users_files_kinect", loader=load_angles)
    #      load_files(("processed_files/angles_mocap", "processed_files/users_files_mocap"),
    #                 ("processed_files/angles_kinect", "processed_files/users_files_kinect"), loader=medians_and_segments)
    if loader is None:
        if test_folder is None:
            return load_folder(train_folder, ignore_person, standardize, equal_recordings, as_table=True)
        train_data, train_labels = load_folder(train_folder, ignore_person, standardize, equal_recordings)
        test_data, test_labels = load_folder(test_folder, ignore_person, standardize, equal_recordings)
        return train_data, train_labels, test_data, test_labels

    if loader in (load_angles, load_segments):  # one row per frame: every recording with the same weight
        loader_kwargs.setdefault("equal_recordings", equal_recordings)
    out = []
    for folders in (train_folder, test_folder):
        if folders is None:
            return table, labels
        folders = folders if isinstance(folders, (tuple, list)) else (folders,)
        table, labels = loader(*folders, ignore_person=ignore_person, standardize_data=standardize, **loader_kwargs)
        out += [table.to_numpy(dtype=float), labels]
    return tuple(out)

def load_sequences_folder(folder, windows_size, step, ignore_person=None, standardize_data=False,
                          equal_recordings=True, return_recordings=False):
    # every file -> windows of windows_size consecutive rows, moved by step rows; one label per window
    data = []
    labels = []
    recordings = []

    for file in sorted(os.listdir(folder)):
        match = re.search(r"person_?(\d+)", file)
        if match is None or not file.endswith(".csv") or _ignored(file, ignore_person):
            continue

        values = pd.read_csv(os.path.join(folder, file)).drop(columns=["Frame", "Time"]).to_numpy(dtype=float)
        for start in range(0, len(values) - windows_size + 1, step):
            data.append(values[start:start + windows_size])
            labels.append(int(match.group(1)) - 1)
            recordings.append(file)

    data, labels = np.array(data, dtype=float), np.array(labels)
    if standardize_data and len(data):
        # mean and std over all windows and all time steps of a feature
        data = standardize(data, np.unique(recordings, return_inverse=True)[1], equal_recordings)
    if return_recordings:
        return data, labels, np.array([file[:-4] for file in recordings])
    return data, labels

def load_sequences(train_folder, test_folder, windows_size, step, ignore_person=None, standardize=True,
                   equal_recordings=True, return_recordings=False):
    # test_folder=None: one modality -> data, y (return_recordings=True: also the recording of every window)
    if test_folder is None:
        return load_sequences_folder(train_folder, windows_size, step, ignore_person, standardize, equal_recordings,
                                     return_recordings)
    train_data, train_labels = load_sequences_folder(train_folder, windows_size, step, ignore_person, standardize,
                                                     equal_recordings)
    test_data, test_labels = load_sequences_folder(test_folder, windows_size, step, ignore_person, standardize,
                                                   equal_recordings)

    return train_data, train_labels, test_data, test_labels

def load_cycles_folder(folder, flatten=True, ignore_person=None, standardize_data=False, equal_recordings=True,
                       return_recordings=False):
    data = []
    labels = []
    recordings = []

    for file in sorted(os.listdir(folder)):
        match = re.search(r"person_?(\d+)", file)
        if match is None or not file.endswith(".csv") or _ignored(file, ignore_person):
            continue

        table = pd.read_csv(os.path.join(folder, file))
        for _, cycle in table.groupby("Cycle"):
            values = cycle.drop(columns=["Cycle", "Percent"]).to_numpy(dtype=float)
            # only whole cycles (0, 1, ..., 100 %) without missing values
            if len(values) != 101 or np.isnan(values).any():
                continue
            data.append(values.reshape(-1) if flatten else values)
            labels.append(int(match.group(1)) - 1)
            recordings.append(file)

    data, labels = np.array(data, dtype=float), np.array(labels)
    if standardize_data and len(data):
        # flatten=True: every (percent, feature) column separately; flatten=False: every feature over all percents
        data = standardize(data, np.unique(recordings, return_inverse=True)[1], equal_recordings)
    if return_recordings:
        return data, labels, np.array([file[:-4] for file in recordings])
    return data, labels

def load_cycles(train_folder, test_folder=None, flatten=True, ignore_person=None, standardize=True, equal_recordings=True,
                return_recordings=False):
    # test_folder=None: one modality -> data, y (return_recordings=True: also the recording of every cycle)
    if test_folder is None:
        return load_cycles_folder(train_folder, flatten, ignore_person, standardize, equal_recordings, return_recordings)
    train_data, train_labels = load_cycles_folder(train_folder, flatten, ignore_person, standardize, equal_recordings)
    test_data, test_labels = load_cycles_folder(test_folder, flatten, ignore_person, standardize, equal_recordings)

    return train_data, train_labels, test_data, test_labels

def load_median_from_folder(folder):
    out_medians = []
    out_labels = []

    for name in sorted(os.listdir(folder)):
        match = re.search(r"person_?(\d+)", name)
        if match is None or not name.endswith(".csv"):
            continue

        label = int(match.group(1)) - 1

        table = pd.read_csv(os.path.join(folder, name))
        table = table.drop(columns=["Frame", "Time"], errors="ignore")
        table = table.dropna()

        out_medians.append(np.median(table, axis=0))
        out_labels.append(label)

    return out_medians, out_labels

def load_medians(mocap_path, kinect_path=None):
    # kinect_path=None: one modality (the folder given first, mocap or kinect) -> data, y
    train_data, train_labels = load_median_from_folder(mocap_path)
    if kinect_path is None:
        return standardize(train_data), np.array(train_labels)
    test_data, test_labels = load_median_from_folder(kinect_path)
    return standardize(train_data), train_labels, standardize(test_data), test_labels

def scenarios(datasets):
    # {name: (mocap, y_mocap, kinect, y_kinect, ...)} (DataFrames indexed by the recording) -> three data sets of each:
    #   "<name>, mocap -> kinect", "<name>, mocap -> mocap", "<name>, kinect -> kinect"
    # as (train source, its labels, test source, its labels, ...); only the recordings with both sources, so the
    # three scenarios (with the same folds) are scored on the same recordings
    out = {}
    for name, (mocap, y_mocap, kinect, y_kinect, *rest) in datasets.items():
        in_mocap, in_kinect = mocap.index.isin(kinect.index), kinect.index.isin(mocap.index)
        m, k = (mocap[in_mocap], y_mocap[in_mocap]), (kinect[in_kinect], y_kinect[in_kinect])
        for scenario, train, test in (("mocap -> kinect", m, k), ("mocap -> mocap", m, m), ("kinect -> kinect", k, k)):
            out[f"{name}, {scenario}"] = (*train, *test, *rest)
    return out

## ----- feature toolkit: one row per recording (medians, harmonics) or per frame (segments) -----
## Every function takes folders of ONE source (kinect or mocap) and returns (DataFrame, labels), so it is already the
## one-modality version:
## DataFrame indexed by the recording name (file name without .csv), columns = feature names, labels = person - 1.
##   angles folder: data_prepare.get_all_angles_and_proportions (8 angles + 10 proportions per frame)
##   points folder: data_prepare.get_points (kinect <joint>_x, _y; mocap <marker>_X, _Y, _Z)
## Only recordings present in every folder given are used. standardize_data=True: every feature -> mean 0, std 1
## within this folder (one row per recording, so every recording has the same weight).
## The computation (medians, segments, heights, FFT) is in data_prepare.py, section 5.


def _recordings(*folders, ignore_person=None):
    # {name: label} of the person files (.csv) present in every folder
    names = None
    for folder in folders:
        found = {f[:-4] for f in os.listdir(folder)
                 if f.endswith(".csv") and re.search(r"person_?\d+", f) and not _ignored(f, ignore_person)}
        names = found if names is None else names & found
    return {n: int(re.search(r"person_?(\d+)", n).group(1)) - 1 for n in sorted(names)}


def _table(rows, labels, standardize_data):
    table = pd.DataFrame(rows).T.astype(float)
    if standardize_data and len(table):
        table[:] = standardize(table.to_numpy())
    return table, np.array(labels)


def medians_from_angles(angles_folder, with_proportions=False, complete_rows=False, ignore_person=None,
                        standardize_data=False):
    # medians of the 8 angles of every recording; with_proportions=True: also the 10 proportions of the angles file
    # (= the 18 "medians" features of test_medians_cv); complete_rows: see median.recording_median
    from coco_class import angles
    rows, labels = {}, []
    for name, label in _recordings(angles_folder, ignore_person=ignore_person).items():
        table = pd.read_csv(f"{angles_folder}/{name}.csv")
        if not with_proportions:
            table = table[[c for c in table.columns if c in angles or c in ("Frame", "Time")]]
        rows[name] = recording_median(table, complete_rows)
        labels.append(label)
    return _table(rows, labels, standardize_data)


def medians_and_segments(angles_folder, points_folder, normalize=True, angle_deg=0, ignore_person=None,
                         standardize_data=False):
    # medians of the 8 angles (angles file) + medians of the 10 segments computed from the points (segments.py),
    # normalize=True: segments divided by the torso (the same numbers as the proportions of the angles file);
    # angle_deg: view of the mocap points (0 = side view, like the camera)
    angle_medians, labels = medians_from_angles(angles_folder, ignore_person=ignore_person)
    names = [n for n in _recordings(points_folder, ignore_person=ignore_person) if n in angle_medians.index]
    rows = {n: pd.concat([angle_medians.loc[n],
                          recording_median(segments_from_file(f"{points_folder}/{n}.csv", angle_deg, normalize))])
            for n in names}
    return _table(rows, [labels[list(angle_medians.index).index(n)] for n in names], standardize_data)


def medians_segments_heights(angles_folder, points_folder, body_height=False, videos=None, normalize=True,
                             angle_deg=0, ignore_person=None, standardize_data=False):
    # medians_and_segments + shoulder_height, hip_height (segments.heights, absolute: pixels / metres);
    # body_height=True adds body_height: kinect = height of the YOLO box (needs videos, the folder of the .avi files,
    # slow: YOLO on every frame), mocap (no head marker) = shoulder_height, as in test_medians_cv
    table, labels = medians_and_segments(angles_folder, points_folder, normalize, angle_deg, ignore_person)
    hs = {n: heights(points_from_file(f"{points_folder}/{n}.csv", angle_deg)) for n in table.index}
    table["shoulder_height"] = [hs[n][0] for n in table.index]
    table["hip_height"] = [hs[n][1] for n in table.index]
    if body_height:
        mocap = not any(c.endswith("_x") for c in pd.read_csv(f"{points_folder}/{table.index[0]}.csv", nrows=0).columns)
        if mocap:
            table["body_height"] = table["shoulder_height"]
        elif videos is None:
            raise ValueError("body_height of kinect needs videos (folder of the .avi files)")
        else:
            import cv2
            from models import load_detector
            detector, clahe = load_detector(), cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            table["body_height"] = [box_height(f"{videos}/{n}.avi", detector, clahe) for n in table.index]
    if standardize_data and len(table):
        table[:] = standardize(table.to_numpy())
    return table, labels


def load_fft(cycles_folder, k=(1, 2, 3, 4, 5), amplitudes=True, phases=True, dc=False,
             ignore_person=None, standardize_data=False):
    # folder of cycles (e.g. processed_files/angles_cycles_kinect) -> harmonics of the mean gait cycle of every recording
    # (data_prepare.harmonics): amp<k>_<feature> (amplitudes), cos<k>_ / sin<k>_<feature> (phase from the start of the
    # cycle), dc_<feature> (mean); instead of the folder also the csv of data_prepare.get_harmonics_from_files
    if cycles_folder.endswith(".csv"):
        table = pd.read_csv(cycles_folder, index_col="recording")
        table = table[[not _ignored(name, ignore_person) for name in table.index]]
        labels = np.array([int(re.search(r"person_?(\d+)", name).group(1)) - 1 for name in table.index])
    else:
        rows, labels = {}, []
        for name, label in _recordings(cycles_folder, ignore_person=ignore_person).items():
            rows[name] = harmonics_from_file(f"{cycles_folder}/{name}.csv", k_max=max(k))
            labels.append(label)
        table, labels = _table(rows, labels, False)
    features = [c[len("dc_"):] for c in table.columns if c.startswith("dc_")]
    table = table[fft_feature_names(features, k, amplitudes, phases, dc)]
    if standardize_data and len(table):
        table[:] = standardize(table.to_numpy())
    return table, labels


def _per_frame(points_folder, compute, ignore_person, standardize_data, equal_recordings):
    # compute(path) -> DataFrame [Frame, Time, features] for every points file -> (DataFrame (frames, features)
    # indexed by the recording name, labels per frame); frames with a missing value are dropped
    tables, labels = [], []
    for name, label in _recordings(points_folder, ignore_person=ignore_person).items():
        try:
            table = compute(f"{points_folder}/{name}.csv")
        except KeyError:  # a marker missing from the whole recording (person04_take03: no left_foot)
            continue
        table = table.iloc[:, 2:].dropna()  # without Frame, Time (or Cycle, Percent)
        tables.append(table.set_axis([name] * len(table)))
        labels.append(np.full(len(table), label))
    if not tables:  # no file (or none with every marker): nothing, instead of an error of pd.concat
        return pd.DataFrame(dtype=float), np.array([], dtype=int)
    table, labels = pd.concat(tables), np.concatenate(labels)
    if standardize_data and len(table):
        table[:] = standardize(table.to_numpy(), pd.factorize(table.index)[0], equal_recordings)
    return table, labels


def load_segments(points_folder, normalize=True, angle_deg=0, ignore_person=None, standardize_data=False,
                  equal_recordings=True):
    # the 10 segments of every frame (data_prepare.segments_from_file), normalize=True: divided by the torso;
    # standardize_data: as load_folder (every recording with the same weight when equal_recordings)
    return _per_frame(points_folder, lambda path: segments_from_file(path, angle_deg, normalize), ignore_person,
                      standardize_data, equal_recordings)


def load_angles(points_folder, angle_deg=0, ignore_person=None, standardize_data=False, equal_recordings=True):
    # the 8 angles of every frame (data_prepare.angles_from_file), computed from the points; mocap seen from angle_deg;
    # points_folder may also be a folder of cycles (data_prepare.get_all_cycles): one row per percent of a cycle
    return _per_frame(points_folder, lambda path: angles_from_file(path, angle_deg), ignore_person,
                      standardize_data, equal_recordings)


def _statistics(folder, compute, per_cycle):
    # compute(path) -> DataFrame [Frame, Time or Cycle, Percent, features] for every file of the folder
    # folder of points (per_cycle=False: one row per recording) or of gait cycles (per_cycle=True: one row per cycle)
    # -> {"medians": table, "means": table}, labels = person - 1; table = DataFrame (recordings or cycles, features)
    # indexed by the recording, both tables with the same rows in the same order
    tables = []
    for file in sorted(os.listdir(folder)):
        if not file.endswith(".csv"):
            continue
        try:
            table = compute(os.path.join(folder, file))
        except KeyError:  # a marker missing from the whole recording (person04_take03: no left_foot)
            continue
        table = table.dropna()  # as load_angles: only the rows with every feature
        tables.append(table.drop(columns=["Frame", "Time", "Percent"], errors="ignore").assign(recording=file[:-4]))
    groups = pd.concat(tables).groupby(["recording", "Cycle"] if per_cycle else ["recording"])
    out = {"medians": groups.median(), "means": groups.mean()}
    if per_cycle:
        out = {name: table.droplevel("Cycle") for name, table in out.items()}
    labels = out["medians"].index.str.extract(r"person_?(\d+)", expand=False).astype(int).to_numpy() - 1
    return out, labels


def angles_statistics(folder, per_cycle=False, angle_deg=0, perspective=None):
    # median and mean of the 8 angles of every recording / cycle, see _statistics; mocap seen from angle_deg
    # (plane_test, 0 = side view), perspective = (camera distance, height) in metres or None (orthographic projection);
    # the kinect files are 2D already (angle_deg, perspective not used)
    return _statistics(folder, lambda path: angles_from_file(path, angle_deg, perspective), per_cycle)


def body_statistics(folder, per_cycle=False, angle_deg=0, perspective=None, absolute_heights=False,
                    normalization="normalized"):
    # median and mean of the 10 segments and 2 heights (in torso lengths) of every recording / cycle, see _statistics;
    # 100 % of a cycle left out (= 0 % of the next one), as get_segments(per="cycle"); normalization: "normalized" (by the
    # torso), "raw" (metres / pixels), "standardized" (raw, every feature with the mean and std of its recording)
    def compute(path):
        table = segment_table(path, with_heights=True, angle_deg=angle_deg, perspective=perspective,  # mocap view
                              normalize=normalization == "normalized",
                              absolute_heights=absolute_heights)  # True: heights not divided by the torso
        table = table[table["Percent"] < 100] if "Percent" in table.columns else table
        if normalization == "standardized":  # every feature: (value - mean) / std of this recording
            features = table.columns[2:]
            mean, std = table[features].mean(), table[features].std(ddof=0)
            table = table.copy()
            table[features] = (table[features] - mean) / std.where(std > 0, 1)
        return table
    return _statistics(folder, compute, per_cycle)


def person_variability(folder):
    # folder of points -> Series (person label -> variance), the highest first: for every person all the frames of all
    # the recordings, the distances between the points (the 10 segments, divided by the torso of the frame, so the
    # distance to the camera does not count) -> variance of every segment over the frames -> mean over the segments;
    # a person well tracked by the pose model has segments of a (nearly) constant length
    from data_prepare import segment_table
    lengths = {}
    for file in sorted(os.listdir(folder)):
        if not file.endswith(".csv"):
            continue
        try:
            table = segment_table(os.path.join(folder, file)).iloc[:, 2:]  # without Frame, Time
        except KeyError:  # a point missing from the whole recording
            continue
        table = table.drop(columns=[c for c in table.columns if c.endswith("_torso")])  # = 1 after the division
        person = int(re.search(r"person_?(\d+)", file).group(1)) - 1
        lengths.setdefault(person, []).append(table)
    variance = {person: pd.concat(tables).var().mean() for person, tables in lengths.items()}
    return pd.Series(variance, name="variance").sort_values(ascending=False)
