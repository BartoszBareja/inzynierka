## Data preparation, step by step. Every step is ONE function that takes a folder and writes a folder,
## so the steps can be chained in any order the data allows and every step has exactly one way of doing it:
##
##   get_points                      videos + mocap exports  -> points (the ONLY place that computes points)
##   get_all_cycles                  points                  -> gait cycles 0..100 %
##   get_all_angles_and_proportions  points or cycles        -> 8 angles + 10 proportions
##   get_all_windows                 any of the above        -> mean + std in sliding windows
##   (5.) recording features         one recording           -> medians, segments, heights, harmonics
##                                                              (used by the feature loaders of load_files)
##
## Drawing the points onto the videos (to look at a model) is in draw.py: draw_points_on_videos.
##
## Every get_all_* has a one-file version next to it (get_cycle_percent_from_file, get_windows_from_file,
## coco_class.get_angles_and_proportions_from_points), the folder version only loops over the files.
## out_folder=None in a get_all_* function overwrites the files in place.
##
## Example:
##   get_points()  # every pose model of POSE_MODELS, one after the other
##   get_all_cycles(kinect_folder("rtmpose"), kinect_folder("rtmpose", "cycles"))
##   get_all_angles_and_proportions("processed_files/cycles_kinect", "processed_files/cycle_angles_kinect")

import os
import warnings
from time import time

import numpy as np
import pandas as pd
from scipy import fft
from scipy.signal import butter, sosfiltfilt
from tqdm import tqdm

import coco_class
from coco_class import points_names, mocap_names, proportions, angles, get_angles_and_proportions_from_points
from mocap_data import trim_file
from plane_test import get_2d_point_from_angle, get_2d_point_perspective_from_angle
from video_data import get_poses_from_video, preprocess_frame, save_rows

FILES_MOCAP_IN = "func_files/users_files_mocap"
FILES_KINECT_IN = "func_files/users_files_kinect"

FILES_MOCAP_OUT = "processed_files/users_files_mocap"
FILES_KINECT_OUT = "processed_files/users_files_kinect"  # + _<pose model>, see kinect_folder

# the pose models of get_points, in this order; their load / keypoint functions are in models.POSE_MODEL_FUNCTIONS
# all the available pose models (models.POSE_MODEL_FUNCTIONS); which ones are used: PIPELINE_POSE_MODELS of every
# pipeline, GET_POINTS_MODELS of pipelines/get_points.py
POSE_MODELS = ["rtmpose", "vitpose", "vitpose_plus", "sapiens2"]


def kinect_folder(pose_model, kind="users_files"):
    # folder of the kinect data of one pose model: kinect_folder("rtmpose") -> processed_files/users_files_kinect_rtmpose,
    # kinect_folder("rtmpose", "cycles") -> processed_files/cycles_kinect_rtmpose
    return f"processed_files/{kind}_kinect_{pose_model}"
FILES_MOCAP_TRANSLATED_OUT = "processed_files/users_files_mocap_translated"  # translator.py, kinect-like mocap

POINT_LABELS = [f"{name}_{v}" for name in points_names for v in ("x", "y")]


def _csv_files(folder):
    # the .csv files of a folder, sorted, so every get_all_* goes through the files in the same order
    return sorted(f for f in os.listdir(folder) if f.endswith(".csv"))


## ----- 1. Points -----

def get_points_from_video(video, model, get_keypoints, min_score=0.4, progress=True):
    # one Kinect video -> DataFrame [Frame, Time, <joint>_x, <joint>_y] (12 joints), cleaned and filtered;
    # y = -(image row): pointing up like the Y of mocap (in the image the rows grow downwards);
    # rows.attrs["processed_frames"]: number of frames the pose model went through (before any frame was removed)
    rows = []
    for i, time, pose in get_poses_from_video(video, model, get_keypoints, progress):
        row = [i, time]
        for name, score in zip(points_names, pose.scores):
            if score > min_score:
                x, y = pose.joints[name]
                row += [x, -y]
            else:
                row += [np.nan, np.nan]
        rows.append(row)

    # float64 for every column: the models give float32 points, a column without any nan would stay float32 and
    # pandas refuses to put the float64 result of the Butterworth filter into it (LossySetitemError)
    processed = len(rows)
    rows = pd.DataFrame(rows, columns=["Frame", "Time"] + POINT_LABELS, dtype=float)
    rows.set_index(pd.to_timedelta(rows["Time"], unit="s"), inplace=True)
    rows.dropna(thresh=20, inplace=True)  # thresh counts Frame and Time too: >= 9 of 12 joints
    rows.interpolate(method='time', inplace=True, limit_area="inside")

    rows.dropna(how="any", inplace=True)

    # zero-lag low-pass Butterworth (6 Hz, order 2) against the jitter of the detector, every continuous
    # piece of frames separately (the filter needs equal steps), too short pieces stay unfiltered
    sos = butter(2, 6, btype="low", fs=30, output="sos")
    frames = rows["Frame"].to_numpy()
    for piece in np.split(np.arange(len(rows)), np.flatnonzero(np.diff(frames) != 1) + 1):
        if len(piece) > 9:  # sosfiltfilt needs more samples than its padlen (9 for order 2)
            rows.iloc[piece, 2:] = sosfiltfilt(sos, rows.iloc[piece, 2:].to_numpy(), axis=0)

    # every recording walking the same way as the mocap (mocap_data.walk_forward_3d): towards bigger x;
    # walking the other way -> x = -x (the joint labels stay: in a side view this is the same as rotating the person
    # by 180 deg about the vertical), the negative x also tells draw.py that the file was mirrored
    hips_x = (rows["left_hip_x"] + rows["right_hip_x"]) / 2
    if len(rows) > 1 and hips_x.iloc[-1] < hips_x.iloc[0]:
        x_columns = [c for c in rows.columns if c.endswith("_x")]
        rows[x_columns] = -rows[x_columns]

    rows = rows.reset_index(drop=True)
    rows.attrs["processed_frames"] = processed
    return rows


## The only function that computes points:
##   mocap  mocap_in/<name>.csv  -> mocap_out/<name>.csv   [Frame, Time, <marker>_X, _Y, _Z]   (trim_file)
##   kinect kinect_in/<name>.avi -> kinect_out/<name>.csv  [Frame, Time, <joint>_x, _y]        (pose model, y up)
def get_points(pose_models=None, mocap_out=FILES_MOCAP_OUT, min_score=0.4, kinect_in=FILES_KINECT_IN,
               mocap_in=FILES_MOCAP_IN, use_translator=False, translated_out=FILES_MOCAP_TRANSLATED_OUT,
               translator_train_names=None):
    # mocap once (trim_file -> mocap_out), then every pose model of pose_models (None = POSE_MODELS) one after the
    # other on every kinect video -> kinect_folder(<pose model>); a model is loaded only for its turn and freed after it
    # use_translator=True: after the points, the mocap is also translated into kinect-like 2D points
    # (translator.translate_all, from the points of the first pose model) and saved to translated_out, the 3D mocap in
    # mocap_out stays as it is; translator_train_names: recordings the translator learns from, None = all with both sources
    # warnings of the libraries are hidden; a file that fails is skipped
    # (the others go on) and listed at the end with its error
    import gc
    import torch
    from models import POSE_MODEL_FUNCTIONS  # torch, transformers...: only when the points are computed
    pose_models = POSE_MODELS if pose_models is None else pose_models
    failed = []
    summary = []  # (pose model, time, frames processed, frames kept)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        os.makedirs(mocap_out, exist_ok=True)
        for file in (bar := tqdm(_csv_files(mocap_in), desc="mocap", unit="file")):
            bar.set_postfix_str(file)
            try:
                trim_file(f"{mocap_in}/{file}", f"{mocap_out}/{file}")
            except Exception as e:
                failed.append((f"{mocap_in}/{file}", e))

        videos = sorted(f for f in os.listdir(kinect_in) if f.endswith(".avi"))
        for pose_model in pose_models:
            start = time()
            frames, kept = 0, 0  # frames that went through the pose model, frames saved (after the cleaning)
            load, get_keypoints = POSE_MODEL_FUNCTIONS[pose_model]
            try:
                model = load()
            except Exception as e:  # e.g. weights that cannot be downloaded: the other models still go on
                failed.append((f"{pose_model}: loading the model", e))
                continue
            kinect_out = kinect_folder(pose_model)
            os.makedirs(kinect_out, exist_ok=True)
            for video in (bar := tqdm(videos, desc=f"kinect {pose_model}", unit="file")):
                bar.set_postfix_str(video)
                try:
                    rows = get_points_from_video(f"{kinect_in}/{video}", model, get_keypoints, min_score,
                                                 progress=False)
                    # save_rows adds the Frame, Time headers itself
                    save_rows(f"{kinect_out}/{video[:-4]}.csv", rows.to_numpy(), POINT_LABELS)
                    frames += rows.attrs["processed_frames"]
                    kept += len(rows)
                    if len(rows) == 0:  # saved anyway (only the header), but worth knowing
                        failed.append((f"{pose_model}: {kinect_in}/{video}",
                                       "no frame with every point (or the video cannot be read)"))
                except Exception as e:
                    failed.append((f"{pose_model}: {kinect_in}/{video}", e))
            del model  # the next model gets the whole GPU
            gc.collect()
            torch.cuda.empty_cache()
            summary.append((pose_model, time() - start, frames, kept))

    if use_translator:
        from translator import translate_all  # keras, only when it is needed
        translate_all(mocap_out, kinect_folder(pose_models[0]), translated_out, translator_train_names)

    for pose_model, seconds, frames, kept in summary:
        print(f"{pose_model}: {seconds:.0f} s, {frames} frames processed by the pose model, "
              f"{kept} kept after the cleaning")
    for path, error in failed:
        print(f"FAILED {path}: {error if isinstance(error, str) else f'{type(error).__name__}: {error}'}")
    return failed


## ----- 2. Gait cycles -----

## One file of points (2D: <joint>_x, _y, y = vertical; 3D mocap: <marker>_X, _Y, _Z, Y = vertical)
## -> DataFrame [Cycle, Percent, <columns of the points>], 101 rows (0, 1, ..., 100 %) per cycle.
## One cycle = from one frame in which the foot passes from the front to behind the pelvis to the next one.
## out_path=None: nothing is saved, only returned.
def get_cycle_percent_from_file(in_path, out_path=None, joint="right_ankle"):
    data = pd.read_csv(in_path)
    columns = ["Cycle", "Percent"] + [c for c in data.columns if c not in ("Frame", "Time")]

    if f"{joint}_x" in data.columns:  # 2D
        name, axes = joint, ["x"]  # y is vertical, the walk can only be along x
    else:  # 3D mocap: the foot marker instead of the ankle, Y is vertical
        name, axes = coco_class.mocap_names.get(joint, joint), ["X", "Z"]

    # no cycle (an empty table) when there is nothing to find it in: fewer than 2 frames (get_points / trim_file keep only
    # the frames with every point, so a point never found leaves none) or a marker missing from the whole file
    needed = [f"{n}_{a}" for n in (name, "left_hip", "right_hip") for a in axes]
    if len(data) < 2 or not set(needed) <= set(data.columns):
        result = pd.DataFrame(columns=columns)
        if out_path is not None:
            result.to_csv(out_path, index=False)
        return result

    pelvis = {a: (data[f"left_hip_{a}"] + data[f"right_hip_{a}"]) / 2 for a in axes}

    # axis of the motion: the horizontal axis along which the pelvis moves the most,
    # direction: + if the pelvis moves towards bigger values of that axis
    axis = max(axes, key=lambda a: pelvis[a].max() - pelvis[a].min())
    direction = np.sign(pelvis[axis].iloc[-1] - pelvis[axis].iloc[0])

    # in front = further than the pelvis in the walking direction
    in_front = (data[f"{name}_{axis}"] - pelvis[axis]) * direction > 0
    tmp_frames = data[in_front]  # all rows (frames) with the foot in front of the pelvis

    step = np.diff(data["Frame"]).min()  # 1 for kinect, 4 for mocap
    frames = tmp_frames["Frame"].to_numpy()

    correct_frames = []

    for i in range(1, len(tmp_frames)):
        if frames[i] != frames[i - 1] + step and frames[i] - frames[i - 1] >10:
            correct_frames.append(tmp_frames.iloc[i - 1])
    # end of the last run, only if the run really ended (not cut off by the end of the recording)
    if len(tmp_frames) and tmp_frames.index[-1] != data.index[-1]:
        correct_frames.append(tmp_frames.iloc[-1])

    # one gait cycle = from one detected frame to the next one; time of every cycle -> 0..100 %,
    # then every column is interpolated onto the same grid of 101 points (0, 1, ..., 100 %)
    events = [row.name for row in correct_frames]  # row labels in data
    grid = np.linspace(0, 100, 101)
    cycles = []
    for n, (i0, i1) in enumerate(zip(events[:-1], events[1:])):
        cyc = data.loc[i0:i1]  # loc includes the end
        phase = (cyc["Time"] - cyc["Time"].iloc[0]) / (cyc["Time"].iloc[-1] - cyc["Time"].iloc[0]) * 100
        cyc = cyc.set_index(phase).drop(columns=["Frame", "Time"])

        out = (cyc.reindex(cyc.index.union(grid))
                  .interpolate(method="index")
                  .loc[grid])  # (101, number of columns)
        out.insert(0, "Cycle", n)
        out.insert(1, "Percent", grid)
        cycles.append(out)

    result = pd.concat(cycles, ignore_index=True) if cycles else pd.DataFrame(columns=columns)

    if out_path is not None:
        result.to_csv(out_path, index=False)
    return result


## Gait cycles of every file of a folder: folder/<name>.csv -> out_folder/<name>.csv
## (2D kinect points and 3D mocap), files without a whole cycle are skipped
def get_all_cycles(folder, out_folder, joint="right_ankle"):
    os.makedirs(out_folder, exist_ok=True)

    for file in _csv_files(folder):
        cycles = get_cycle_percent_from_file(f"{folder}/{file}", joint=joint)
        if len(cycles) == 0:
            continue

        cycles.to_csv(f"{out_folder}/{file}", index=False)


## ----- 3. Angles and proportions -----

## 8 angles + 10 proportions (divided by the torso length) of every file of a folder, for files of points or of
## gait cycles: folder/<name>.csv -> out_folder/<name>.csv. The 2 first columns (Frame, Time or Cycle, Percent)
## stay as they are; mocap 3D is projected onto the plane of angle_deg (0 = side view, like the camera, see plane_test).
def get_all_angles_and_proportions(folder, out_folder=None, angle_deg=[0]):
    if out_folder is not None:
        os.makedirs(out_folder, exist_ok=True)

    for file in _csv_files(folder):
        print(f"Angles and proportions: {folder}/{file}")
        # min_keypoints=0, min_score=0: the weak frames were already removed by get_points
        try:
            get_angles_and_proportions_from_points(f"{folder}/{file}",
                                                   None if out_folder is None else f"{out_folder}/{file}",
                                                   angle_deg, min_keypoints=0, min_score=0)
        except KeyError as e:  # a marker missing from the whole recording (mocap person02_take01: no left_foot)
            print(f"Angles and proportions: {folder}/{file} skipped, no {e}")
            if out_folder is not None and os.path.exists(f"{out_folder}/{file}"):
                os.remove(f"{out_folder}/{file}")  # no stale result of an earlier run



## ----- 4. Sliding windows -----

## Mean and std of every column over sample_count rows, then a move by step_size rows.
## The 2 first columns of the window = those of its first row. out_path=None overwrites in_path
def get_windows_from_file(in_path, out_path=None, sample_count=10, step_size=5):
    data = pd.read_csv(in_path)
    id_columns, features = list(data.columns[:2]), data.columns[2:]  # Frame, Time (or Cycle, Percent)
    values = data[features].to_numpy()

    rows = []
    for start in range(0, len(values) - sample_count + 1, step_size):
        window = values[start:start + sample_count]
        mean = np.sum(window, axis=0) / sample_count
        std = np.sqrt(np.sum((window - mean) ** 2, axis=0) / sample_count)
        rows.append([data[id_columns[0]].iloc[start], data[id_columns[1]].iloc[start]] + list(mean) + list(std))

    labels = id_columns + [f"{name}_mean" for name in features] + [f"{name}_std" for name in features]
    pd.DataFrame(rows, columns=labels).to_csv(out_path or in_path, index=False)


## Windows of every file of a folder: folder/<name>.csv -> out_folder/<name>.csv
def get_all_windows(folder, out_folder=None, sample_count=10, step_size=5):
    if out_folder is not None:
        os.makedirs(out_folder, exist_ok=True)

    for file in _csv_files(folder):
        get_windows_from_file(f"{folder}/{file}", None if out_folder is None else f"{out_folder}/{file}",
                              sample_count, step_size)


## ----- 5. Features of whole recordings: medians, segments, heights, harmonics -----

## Used by the loaders of load_files (medians_from_angles, medians_and_segments, medians_segments_heights,
## load_fft, load_segments); every function works on one recording (a table, a points file or a video).
##   recording_median     feature table -> median of every feature
##   points_from_file     points file (get_points) -> (frames, 12, 2 or 3) array in points_names order
##   segment_lengths      (frames, 12, C) -> distances between the joints of coco_class.proportions
##   normalize_by_torso   segment lengths / torso length of the same frame (= coco_class.normalize_proportions)
##   segments_from_file   points file -> segments of every frame
##   joint_angles         (frames, 12, C) -> the 8 angles of coco_class.angles in degrees
##   angles_from_file     points file -> angles of every frame
##   segment_table        points or cycles file -> segments (and heights) of every row
##   get_segments         folder of points / cycles -> one csv: a row per frame, per cycle or per mean cycle
##   heights              shoulder and hip height above the lower ankle (90th percentile, absolute)
##   box_height           kinect video -> height of the YOLO box of the person (90th percentile)
##   mean_cycle, harmonics, harmonics_from_file, harmonics_from_folder   FFT of the gait cycle (only files of cycles)
##   get_harmonics_from_files   folder of cycles -> one csv with the harmonics of every recording

FEATURE_ID_COLUMNS = ["Frame", "Time", "Cycle", "Percent"]
CYCLE_ROWS = 101  # rows of one cycle in the files of get_all_cycles: 0, 1, ..., 100 %

def recording_median(table, complete_rows=False):
    # DataFrame (frames, features) of one recording -> Series (features), id columns (Frame, Time, Cycle, Percent) left
    # out; complete_rows=False: nan skipped in every column on its own (test_medians_cv);
    # complete_rows=True: only frames with every feature (load_files.load_median_from_folder)
    table = table.drop(columns=FEATURE_ID_COLUMNS, errors="ignore")
    if complete_rows:
        table = table.dropna()
    return table.median()


def points_from_file(path, angle_deg=0, perspective=None):
    # kinect points file (<joint>_x, <joint>_y, y up) -> (frames, 12, 2) in coco_class.points_names order;
    # mocap file (<marker>_X, _Y, _Z, Y up) -> (frames, 12, 2) seen from angle_deg (plane_test, 0 = side view like the
    # camera), angle_deg=None -> (frames, 12, 3) in 3D; mocap marker names mapped with coco_class.mocap_names;
    # KeyError when a marker is missing from the whole file
    points = pd.read_csv(path)
    if f"{points_names[0]}_x" in points.columns:
        return np.stack([points[[f"{j}_x", f"{j}_y"]].to_numpy(float) for j in points_names], axis=1)
    xyz = np.stack([points[[f"{mocap_names.get(j, j)}_{c}" for c in "XYZ"]].to_numpy(float)
                    for j in points_names], axis=1)
    if angle_deg is None:
        return xyz
    if perspective is not None:
        # perspective = (camera distance, camera height) in metres: a pinhole camera looking at the middle of this walk
        # (median X of the hips, middle of their Z range), see plane_test.get_2d_point_perspective_from_angle
        hips = xyz[:, [points_names.index("left_hip"), points_names.index("right_hip")]].reshape(-1, 3)
        target = (np.nanmedian(hips[:, 0]), (np.nanmin(hips[:, 2]) + np.nanmax(hips[:, 2])) / 2)
        return get_2d_point_perspective_from_angle(angle_deg, xyz, target, *perspective)
    return get_2d_point_from_angle(angle_deg, xyz)


def segment_lengths(points):
    # (frames, 12, C) -> DataFrame (frames, 10): Euclidean distance between the two joints of every segment of
    # coco_class.proportions, nan where one of the joints is nan
    index = {name: k for k, name in enumerate(points_names)}
    points = np.asarray(points, dtype=float)
    return pd.DataFrame({name: np.linalg.norm(points[:, index[a]] - points[:, index[b]], axis=-1)
                         for name, (a, b) in proportions.items()})


def normalize_by_torso(lengths):
    # every segment divided by the torso length of its frame (mean of the left and right torso, or the one that
    # exists), the same as coco_class.normalize_proportions: kinect pixels and mocap metres become comparable
    lengths = pd.DataFrame(lengths)
    torso = lengths[["left_torso", "right_torso"]].where(lambda t: t > 0).to_numpy()
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "Mean of empty slice" when both torsos are nan
        scale = np.nanmean(torso, axis=1)
    return lengths.div(scale, axis=0)


def segments_from_file(path, angle_deg=0, normalize=True):
    # points file -> DataFrame [Frame, Time, 10 segments], one row per frame; normalize=True: divided by the torso;
    # the 2 first columns are copied as they are (Frame, Time; Cycle, Percent for the cycle files of get_all_cycles)
    frames = pd.read_csv(path).iloc[:, :2]
    lengths = segment_lengths(points_from_file(path, angle_deg))
    if normalize:
        lengths = normalize_by_torso(lengths)
    return pd.concat([frames, lengths], axis=1)


def joint_angles(points):
    # (frames, 12, C) -> DataFrame (frames, 8): angle at the middle joint of every triple of coco_class.angles, in
    # degrees (0..180), the same as CocoPoseFrame.get_angle / CocoPose3D.get_angle; nan where a joint is nan or one of
    # the two arms has length 0
    index = {name: k for k, name in enumerate(points_names)}
    points = np.asarray(points, dtype=float)
    out = {}
    for name, (a, vertex, b) in angles.items():
        arm1 = points[:, index[a]] - points[:, index[vertex]]
        arm2 = points[:, index[b]] - points[:, index[vertex]]
        norms = np.linalg.norm(arm1, axis=-1) * np.linalg.norm(arm2, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            cos = np.where(norms > 0, (arm1 * arm2).sum(-1) / norms, np.nan)
        out[name] = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return pd.DataFrame(out)


def angles_from_file(path, angle_deg=0, perspective=None):
    # points file -> DataFrame [Frame, Time, 8 angles], one row per frame; mocap seen from angle_deg (0 = side view);
    # the 2 first columns are copied as they are (Frame, Time; Cycle, Percent for the cycle files of get_all_cycles)
    frames = pd.read_csv(path).iloc[:, :2]
    return pd.concat([frames, joint_angles(points_from_file(path, angle_deg, perspective))], axis=1)


def heights(points):
    # (frames, 12, 2), y up -> (shoulder height, hip height): 90th percentile over the frames of the height of the
    # middle of the shoulders / hips above the lower ankle (the foot on the ground); absolute: pixels / metres
    i = {name: k for k, name in enumerate(points_names)}
    points = np.asarray(points, dtype=float)
    shoulders = points[:, [i["left_shoulder"], i["right_shoulder"]], 1].mean(1)
    hips = points[:, [i["left_hip"], i["right_hip"]], 1].mean(1)
    foot = np.minimum(points[:, i["left_ankle"], 1], points[:, i["right_ankle"], 1])
    return np.percentile(shoulders - foot, 90), np.percentile(hips - foot, 90)


def segment_table(path, segments=None, with_heights=False, normalize=True, angle_deg=0, perspective=None,
                  absolute_heights=False):
    # one file (points or cycles) -> DataFrame, one row per row of the file: its 2 first columns (Frame, Time or Cycle,
    # Percent), the segments, with_heights=True: shoulder_height, hip_height (above the lower ankle);
    # normalize=True: segments / torso of the same row, heights / median torso of the recording
    segments = list(proportions) if segments is None else list(segments)
    ids = pd.read_csv(path).iloc[:, :2]
    points = points_from_file(path, angle_deg, perspective)
    lengths = segment_lengths(points)
    out = (normalize_by_torso(lengths) if normalize else lengths)[segments].copy()
    if with_heights:
        i = {name: k for k, name in enumerate(points_names)}
        # absolute_heights=True: the heights as they are (mocap metres, kinect pixels), not divided by the torso, so the
        # stature of the person stays in them
        scale = lengths[["left_torso", "right_torso"]].mean(axis=1).median() if normalize and not absolute_heights else 1
        foot = np.minimum(points[:, i["left_ankle"], 1], points[:, i["right_ankle"], 1])
        for name, a, b in (("shoulder_height", "left_shoulder", "right_shoulder"),
                           ("hip_height", "left_hip", "right_hip")):
            out[name] = (points[:, [i[a], i[b]], 1].mean(1) - foot) / scale
    return pd.concat([ids, out], axis=1)


def _summary(rows, heights_quantile=0.9):
    # rows of one cycle / recording -> one Series: median of the segments, 90th percentile of the heights (as heights);
    # heights_quantile=0.5: median of every feature
    return pd.Series({c: rows[c].quantile(heights_quantile) if c.endswith("_height") else rows[c].median() for c in rows.columns})


def get_segments(folder, out_path, per="frame", segments=None, with_heights=False, normalize=True, angle_deg=0,
                 heights_quantile=0.9):
    # bone lengths of every file of a folder -> one csv out_path (overwritten), also returned
    #   per="frame"       folder of points: one row per frame [recording, Frame, Time, ...]
    #   per="cycle"       folder of cycles: one row per gait cycle [recording, Cycle, ...], summary of its rows
    #   per="mean_cycle"  folder of cycles: one row per recording [recording, ...], summary of its mean cycle (mean of the
    #                     cycles for every percent, see mean_cycle)
    #   summary = median of the segments, heights_quantile of the heights (0.9, 0.5 = median); 100 % of a cycle left out (= 0 % of the next)
    #   segments       names of coco_class.proportions, None = all 10
    #   with_heights   adds shoulder_height, hip_height
    #   normalize      True: in torso lengths (kinect and mocap comparable), False: pixels / metres
    #   angle_deg      view of the mocap points (0 = side view, None = 3D, without the heights)
    # a file without one of the markers is skipped
    if per not in ("frame", "cycle", "mean_cycle"):
        raise ValueError(f"per={per!r}, available: frame, cycle, mean_cycle")
    unknown = set(segments or []) - set(proportions)
    if unknown:
        raise ValueError(f"unknown segments {sorted(unknown)}, available: {list(proportions)}")
    if with_heights and angle_deg is None:
        raise ValueError("heights need the points in 2D (angle_deg)")
    tables = []
    for file in _csv_files(folder):
        try:
            table = segment_table(f"{folder}/{file}", segments, with_heights, normalize, angle_deg)
        except KeyError:
            continue
        if (per == "frame") != ("Frame" in table.columns):
            raise ValueError(f"per={per!r} needs a folder of {'points' if per == 'frame' else 'cycles'}: {folder}/{file}")
        if per == "cycle":
            whole = table[table["Percent"] < CYCLE_ROWS - 1]
            table = pd.DataFrame({cycle: _summary(rows.drop(columns=["Cycle", "Percent"]), heights_quantile)
                                  for cycle, rows in whole.groupby("Cycle")}).T.rename_axis("Cycle").reset_index()
        elif per == "mean_cycle":
            table = _summary(mean_cycle(table), heights_quantile).to_frame().T
        table.insert(0, "recording", file[:-4])
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    table.to_csv(out_path, index=False)
    return table


def box_height(video, detector, clahe, min_frames=10):
    # kinect video -> 90th percentile of the height of the most confident person box (top of the head - feet), only
    # frames with the whole body inside the image; nan with fewer than min_frames such frames;
    # detector: models.load_detector(), clahe: cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    import cv2  # only here: the rest of the module does not need opencv
    cap, found = cv2.VideoCapture(video), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        boxes = detector(preprocess_frame(frame, clahe), classes=[0], verbose=False)[0].boxes
        if len(boxes):
            x1, y1, x2, y2 = boxes.xyxy[boxes.conf.argmax()].cpu().numpy()
            if y1 > 2 and y2 < frame.shape[0] - 3:  # the whole body inside the image
                found.append(y2 - y1)
    return np.percentile(found, 90) if len(found) >= min_frames else np.nan


def mean_cycle(table):
    # DataFrame [Cycle, Percent, features] with whole cycles (0..100 %) -> DataFrame (100, features): mean of the
    # cycles for every percent 0..99; 100 % left out, it is the same moment of the gait as 0 % of the next cycle;
    # ValueError when the table is not made of whole cycles
    if not {"Cycle", "Percent"} <= set(table.columns):
        raise ValueError("FFT needs gait cycles (columns Cycle, Percent, see get_all_cycles)")
    for cycle, rows in table.groupby("Cycle"):
        if not np.array_equal(rows["Percent"].to_numpy(), np.arange(CYCLE_ROWS)):
            raise ValueError(f"cycle {cycle} is not whole: needs the percents 0, 1, ..., {CYCLE_ROWS - 1}")
    cycles = table[table["Percent"] < CYCLE_ROWS - 1]
    return cycles.groupby("Percent").mean().drop(columns=FEATURE_ID_COLUMNS, errors="ignore")


def harmonics(table, k_max=5):
    # DataFrame [Cycle, Percent, features] of one recording -> dict: dc_<feature> (mean), amp<k>_<feature> (amplitude),
    # cos<k>_<feature>, sin<k>_<feature> (cosine and sine of the phase) for k = 1..k_max;
    # one period = one cycle, so S[k] is exactly the k-th harmonic, and the phase is measured from the start of the cycle:
    #   feature(percent) ~ dc + sum_k amp<k> * cos(2 pi k percent / 100 + phase<k>)
    cycle = mean_cycle(table)
    x = cycle.to_numpy(float)
    S = fft.rfft(x - x.mean(0), axis=0) / len(x) * 2
    out = {f"dc_{c}": x[:, j].mean() for j, c in enumerate(cycle.columns)}
    for k in range(1, k_max + 1):
        for j, c in enumerate(cycle.columns):
            phase = np.angle(S[k, j])
            out[f"amp{k}_{c}"] = np.abs(S[k, j])
            out[f"cos{k}_{c}"], out[f"sin{k}_{c}"] = np.cos(phase), np.sin(phase)
    return out


def harmonics_from_file(path, k_max=5):
    # file of cycles (angles and proportions, e.g. processed_files/angles_cycles_kinect) -> harmonics (dict)
    return harmonics(pd.read_csv(path), k_max)


def harmonics_from_folder(folder, k_max=5):
    # folder of files of cycles -> DataFrame (recordings, harmonics), indexed by the file name without .csv
    # a file without a whole cycle (e.g. no frame with every point) is left out
    rows = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".csv"):
            table = pd.read_csv(os.path.join(folder, name))
            if (table.get("Percent", pd.Series(dtype=float)) == 0).any():
                rows[name[:-4]] = harmonics(table, k_max)
    return pd.DataFrame(rows).T


def get_harmonics_from_files(folder, out_path, k_max=5):
    # folder of files of cycles -> one csv out_path: one row per recording (column recording = file name without .csv),
    # columns = harmonics (dc, amp, cos, sin of every feature); an existing out_path is overwritten; also returned
    table = harmonics_from_folder(folder, k_max)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    table.to_csv(out_path, index_label="recording")
    return table


def fft_feature_names(features, k=(1, 2, 3, 4, 5), amplitudes=True, phases=True, dc=False):
    # column names of a feature set, e.g. fft_feature_names(FEATURES, k=(1, 2)) -> amp1_<f>..., amp2_<f>...
    names = [f"dc_{f}" for f in features] if dc else []
    if amplitudes:
        names += [f"amp{i}_{f}" for i in k for f in features]
    if phases:
        names += [f"{t}{i}_{f}" for i in k for f in features for t in ("cos", "sin")]
    return names
