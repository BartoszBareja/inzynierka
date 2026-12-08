# start and stop of the run (printed and saved next to RESULTS as _time.txt), to see how long the pipeline took;
# only when run itself, not when imported
if __name__ == "__main__":
    import atexit
    import time as _clock
    _START = _clock.time()
    _START_TEXT = _clock.strftime('%Y-%m-%d %H:%M:%S')
    print(f"start: {_START_TEXT}", flush=True)

    def _save_run_time():
        import os as _os
        import sys as _sys
        took = _clock.time() - _START
        stop_text = _clock.strftime('%Y-%m-%d %H:%M:%S')
        duration = f"{int(took // 3600):02d}:{_clock.strftime('%M:%S', _clock.gmtime(took))}"  # hours can pass 24
        print(f"stop: {stop_text}, pipeline time: {duration}", flush=True)
        results = globals().get("RESULTS")
        if results is None:  # stopped before RESULTS was set
            return
        path = results.replace("_folds.csv", "_time.txt")
        _os.makedirs(_os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as file:
            file.write(f"start: {_START_TEXT}\nstop: {stop_text}\npipeline time: {duration} ({took:.0f} s)\n")
            if hasattr(_sys, "last_type"):  # set by an uncaught exception or Ctrl+C
                file.write(f"not finished: {_sys.last_type.__name__}\n")
        print(f"run time: {path}", flush=True)

    atexit.register(_save_run_time)

import os
import sys
import warnings

warnings.filterwarnings("ignore")  # before the other imports, so also their warnings are hidden
# must be set before the first keras import, otherwise keras loads TensorFlow, whose LLVM clashes
# with the LLVM of torch/transformers ("Option ... registered more than once")
os.environ.setdefault("KERAS_BACKEND", "torch")
# True: everything on the CPU (the networks of keras / torch: MLP, GCN, ST-GCN), the GPU hidden; False: the GPU if there is
# one; must be set before torch is imported (here, before the imports below); scikit-learn always runs on the CPU
USE_CPU = False
if USE_CPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
# the modules are one folder up (src/), the data two folders up (the project folder), whatever folder the script is
# run from
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/: the modules
PROJECT = os.path.dirname(SRC)  # the project folder: func_files/, processed_files/ (every relative path)
sys.path.insert(0, SRC)
os.chdir(PROJECT)

import keras
import numpy as np
import pandas as pd
from keras import layers
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from tqdm import tqdm

from coco_class import points_names
from data_prepare import POSE_MODELS, get_all_cycles, kinect_folder, points_from_file
from gcn_layers import GraphConv, STGraphConv, normalize_skeleton
from load_files import person_variability, standardize
from stats import Verification, fold_record, get_output_barplot, get_verification_plots, save_folds, \
    verification_scores

## Graph networks on the 2D skeleton (the 12 joints x (horizontal, vertical) of coco_class.points_names), as the other
## pipelines: folds over the recordings (RepeatedStratifiedKFold 5 x 2, the same in every scenario), the scenarios
## mocap -> kinect, mocap -> mocap, kinect -> kinect, identification (balanced accuracy) + verification (EER):
##   GCN     one sample = one frame, graph convolutions over the joints (GraphConv, FastPoseGait / ST-GCN graph)
##   ST-GCN  one sample = a window of WINDOW frames, graph convolutions over the joints + convolutions over time
##           (STGraphConv blocks, Yan et al. 2018)
## Two levels of the data (LEVELS), each a separate data type with its own results:
##   points  the frames of the whole recording (GCN: every frame, ST-GCN: windows of WINDOW frames)
##   cycles  the gait cycles (get_all_cycles, 0..99 % of every cycle, time-normalized; GCN: every frame of the cycles,
##           ST-GCN: one whole cycle = one sample of 100 time steps)
## Every recording is classified as a whole: the mean of the softmax of its frames / windows -> the person with the
## highest one (rank-1), and the same mean as the verification scores; so the results are per recording, as in the
## other pipelines. Skeletons normalized with RescaleCenter (gcn_layers.normalize_skeleton: 225 high, neck at (0, 0)),
## then every coordinate standardized with the statistics of its own source (every recording with the same weight).

# 0. pose models whose kinect points are used, from data_prepare.POSE_MODELS; every model = a separate run
PIPELINE_POSE_MODELS = ["sapiens2"]

# random seed: the folds (RepeatedStratifiedKFold), the random forest, the networks (keras: initial weights, dropout,
# order of the batches) and the noise; another number = other folds and other networks
RANDOM_SEED = 42

# 1. failure to enroll: every number = a separate run of the whole pipeline without that many people, those whose
#    kinect points are the least stable (load_files.person_variability, as in pipeline_fusion_extended); 0 = everybody
REMOVE_PEOPLE_VARIANTS = [0]

# 1a. normalization of every coordinate (joint x horizontal / vertical) after RescaleCenter, every one = a separate run:
#     "source"     (value - mean) / std over all the frames of its source (mocap / kinect), every recording with the
#                  same weight
#     "recording"  (value - mean) / std over the frames of its own recording: the constant shape of the skeleton and the
#                  offsets between the sources go, the motion stays
NORMALIZATIONS = ["source", "recording"]

# 2. the networks to train, from "GCN", "ST-GCN"
NETWORKS = ["GCN", "ST-GCN"]

# 2a. levels of the data, from "points" (frames of the whole recording), "cycles" (gait cycles), see above
LEVELS = ["points", "cycles"]

# 3. view of the mocap (3D -> 2D): angle of the plane (0 = side view, like the camera), perspective = (camera distance,
#    height) in metres or None (orthographic), see data_prepare.points_from_file
ANGLE_DEG = 0
PERSPECTIVE = None  # e.g. (2.6, 1.0)

# 4. training
FPS = 30              # both sources resampled to this time step (linear interpolation over the small gaps)
WINDOW = 30           # ST-GCN: frames in one window (1 s, about one gait cycle)
STEP = 5              # ST-GCN: frames between the starts of two windows
NOISE = 2.0           # std of the noise added to the mocap training samples (units of normalize_skeleton: the skeleton
                      # is 225 high, so ~1 % of it), imitates the jitter of the pose detector; new in every epoch
EPOCHS = {"GCN": 30, "ST-GCN": 40}
BATCH = {"GCN": 64, "ST-GCN": 32}

PIPELINE = "gcn"
# every fold of every pose model and variant: one row per network (stats.fold_record + removed_people), for the later
# analysis
RESULTS = f"processed_files/results/pipeline_{PIPELINE}_folds.csv"
# level -> data type (stats: "punktach z klatek" / "punktach z cykli", file names "szkielet" / "szkielet z cykli")
DATA_TYPES = {"points": "skeleton", "cycles": "skeleton from cycles"}
CYCLE_LENGTH = 100  # 0..99 % (100 % = 0 % of the next cycle)
fold_rows = []


## ----- data -----

def person_of(recording):
    import re
    return int(re.search(r"person_?(\d+)", recording).group(1)) - 1


def load_skeletons(folder):
    # folder of points -> {recording: (frames, 12, 2)} resampled to FPS (time from the Time column), normalized with
    # RescaleCenter; frames that are not finite left out; a recording without a joint or without frames: skipped
    out = {}
    for file in sorted(os.listdir(folder)):
        if not file.endswith(".csv"):
            continue
        path = os.path.join(folder, file)
        try:
            xy = points_from_file(path, ANGLE_DEG, PERSPECTIVE)
        except KeyError:  # a joint missing from the whole recording
            continue
        time = pd.read_csv(path, usecols=["Time"])["Time"].to_numpy(float)
        finite = np.isfinite(xy).all(axis=(1, 2))
        xy, time = xy[finite], time[finite]
        if len(xy) < 2:
            continue
        grid = np.arange(time[0], time[-1] + 1e-9, 1 / FPS)
        flat = xy.reshape(len(xy), -1)
        xy = np.stack([np.interp(grid, time, flat[:, c]) for c in range(flat.shape[1])], axis=1).reshape(-1, 12, 2)
        xy = normalize_skeleton(xy)
        xy = xy[np.isfinite(xy).all(axis=(1, 2))]
        if len(xy):
            out[file[:-4]] = xy.astype("float32")
    return out


def load_cycles(folder, angle_deg=None, perspective="default"):
    # folder of gait cycles (get_all_cycles) -> {recording: (cycles, CYCLE_LENGTH, 12, 2)}, every frame normalized
    # with RescaleCenter; only the whole cycles (0..99 %) with every value finite; a recording without a joint or
    # without a whole cycle: skipped; angle_deg / perspective of the mocap: None / "default" = ANGLE_DEG / PERSPECTIVE
    angle_deg = ANGLE_DEG if angle_deg is None else angle_deg
    perspective = PERSPECTIVE if perspective == "default" else perspective
    out = {}
    for file in sorted(os.listdir(folder)):
        if not file.endswith(".csv"):
            continue
        path = os.path.join(folder, file)
        try:
            xy = points_from_file(path, angle_deg, perspective)
        except KeyError:  # a joint missing from the whole recording
            continue
        table = pd.read_csv(path, usecols=["Cycle", "Percent"])
        keep = (table["Percent"] < CYCLE_LENGTH).to_numpy()
        xy, cycle = xy[keep], table["Cycle"].to_numpy()[keep]
        cycles = []
        for c in np.unique(cycle):
            one = xy[cycle == c]
            if len(one) != CYCLE_LENGTH or not np.isfinite(one).all():
                continue
            one = normalize_skeleton(one)
            if np.isfinite(one).all():
                cycles.append(one)
        if cycles:
            out[file[:-4]] = np.stack(cycles).astype("float32")
    return out


def samples(skeletons, recordings, network):
    # the recordings -> (X, recording index of every sample)
    #   points (frames, 12, 2): GCN every frame, ST-GCN windows of WINDOW frames every STEP frames (a recording shorter
    #                           than WINDOW: one window, its last frame repeated)
    #   cycles (cycles, CYCLE_LENGTH, 12, 2): GCN every frame of every cycle, ST-GCN every cycle
    X, owner = [], []
    for i, recording in enumerate(recordings):
        xy = skeletons[recording]
        if xy.ndim == 4:  # cycles
            parts = list(xy.reshape(-1, *xy.shape[2:])) if network == "GCN" else list(xy)
        elif network == "GCN":
            parts = list(xy)
        else:
            if len(xy) < WINDOW:
                xy = np.concatenate([xy, np.repeat(xy[-1:], WINDOW - len(xy), axis=0)])
            parts = [xy[s:s + WINDOW] for s in range(0, len(xy) - WINDOW + 1, STEP)]
        X += parts
        owner += [i] * len(parts)
    return np.asarray(X, dtype="float32"), np.asarray(owner)


def standardized_source(skeletons, normalization="source"):
    # every coordinate (joint x horizontal / vertical) -> mean 0, std 1 over all the frames of this source, every
    # recording with the same weight (load_files.standardize); the statistics of the whole source, as the
    # standardize_source of the other pipelines; also -> the std of every coordinate (12, 2) before it, to scale NOISE;
    # skeletons of a recording: (frames, 12, 2) or (cycles, CYCLE_LENGTH, 12, 2), the shapes kept
    # normalization="recording": every recording with its own mean and std; the std returned = the mean of theirs
    names = list(skeletons)
    per_recording_frames = [skeletons[r].reshape(-1, 12, 2) for r in names]
    if normalization == "recording":
        out, stds = {}, []
        for r, f in zip(names, per_recording_frames):
            mean, std = f.mean(axis=0), f.std(axis=0)
            stds.append(std)
            out[r] = ((f - mean) / np.where(std > 0, std, 1)).reshape(skeletons[r].shape).astype("float32")
        return out, np.mean(stds, axis=0)
    frames = np.concatenate(per_recording_frames)
    owner = np.concatenate([np.full(len(f), i) for i, f in enumerate(per_recording_frames)])
    flat = standardize(frames.reshape(len(frames), -1), owner).reshape(frames.shape).astype("float32")
    bounds = np.cumsum([0] + [len(f) for f in per_recording_frames])
    return ({r: flat[bounds[i]:bounds[i + 1]].reshape(skeletons[r].shape) for i, r in enumerate(names)},
            frames.std(axis=0))


## ----- networks -----

def make_network(network, classes, time_steps=WINDOW):
    joints = len(points_names)
    if network == "GCN":
        model = keras.Sequential([
            layers.Input((joints, 2)),  # (joints, horizontal / vertical)
            GraphConv(32), layers.BatchNormalization(), layers.ReLU(),
            GraphConv(64), layers.BatchNormalization(), layers.ReLU(),
            layers.Flatten(),  # every joint keeps its own place
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(classes, activation="softmax"),
        ])
    else:
        model = keras.Sequential([
            layers.Input((time_steps, joints, 2)),  # (time, joints, horizontal / vertical)
            STGraphConv(32, temporal_window=9),
            STGraphConv(64, temporal_window=9),
            layers.GlobalAveragePooling2D(),  # mean over time and joints -> (64,)
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(classes, activation="softmax"),
        ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    return model


def per_recording(probabilities, owner, n):
    # softmax of every sample -> the mean of every recording (n recordings, owner: recording of every sample)
    out = np.zeros((n, probabilities.shape[1]))
    np.add.at(out, owner, probabilities)
    return out / np.bincount(owner, minlength=n)[:, None]


## ----- one run: a pose model without the removed people -----

def run(pose_model, data, removed, normalization):
    # data: {level: (mocap skeletons, kinect skeletons)} of all the people; normalization: see NORMALIZATIONS
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_SEED)
    verification = Verification()
    results, chance = {}, {}
    for level, (mocap_all, kinect_all) in data.items():
        run_level(pose_model, level, mocap_all, kinect_all, removed, normalization, rskf, verification, results,
                  chance)
    titles, files = [], []
    if removed:
        titles.append(f"bez {len(removed)} osób"); files.append(f"bez{len(removed)}")
    if len(NORMALIZATIONS) > 1 or normalization != "source":
        titles.append({"source": "norm. po źródle", "recording": "norm. po nagraniu"}[normalization])
        files.append({"source": "norm_zrodlo", "recording": "norm_nagranie"}[normalization])
    variant = (", ".join(titles), "_".join(files)) if titles else None
    get_output_barplot(results, chance, pose_model, variant)
    get_verification_plots(verification, pose_model, variant)  # FAR/FRR - threshold and ROC


def run_level(pose_model, level, mocap_all, kinect_all, removed, normalization, rskf, verification, results, chance):
    data_type = DATA_TYPES[level]
    mocap = {r: x for r, x in mocap_all.items() if person_of(r) not in removed}
    kinect = {r: x for r, x in kinect_all.items() if person_of(r) not in removed}
    (mocap, mocap_std), (kinect, _) = standardized_source(mocap, normalization), standardized_source(kinect, normalization)
    sources = {"mocap": mocap, "kinect": kinect}
    noise = (NOISE / np.where(mocap_std > 0, mocap_std, 1)).astype("float32")  # NOISE in the standardized units
    recordings = np.array(sorted(set(mocap) & set(kinect)))  # both sources: the same recordings in every scenario
    people = np.array([person_of(r) for r in recordings])
    classes = int(people.max()) + 1
    time_steps = CYCLE_LENGTH if level == "cycles" else WINDOW
    chance[data_type] = 1 / len(set(people))
    print(f"{data_type}: {len(recordings)} recordings with both sources, {len(set(people))} people")

    for train_source, test_source in (("mocap", "kinect"), ("mocap", "mocap"), ("kinect", "kinect")):
        dataset = f"{data_type}, {train_source} -> {test_source}"
        scores = {network: [] for network in NETWORKS}
        for fold_index, (train, test) in enumerate(tqdm(rskf.split(recordings, people), total=rskf.get_n_splits(),
                                                        desc=dataset, unit="fold", leave=False)):
            y_eval = people[test]
            for network in NETWORKS:
                keras.utils.set_random_seed(RANDOM_SEED + fold_index)  # the same start in every scenario
                X_fit, owner_fit = samples(sources[train_source], recordings[train], network)
                y_fit = people[train][owner_fit]
                X_eval, owner_eval = samples(sources[test_source], recordings[test], network)
                model = make_network(network, classes, time_steps)
                for _ in range(EPOCHS[network]):  # new noise in every epoch (only for the mocap)
                    X = (X_fit + np.random.normal(0, 1, X_fit.shape).astype("float32") * noise
                         if train_source == "mocap" and NOISE else X_fit)
                    model.fit(X, y_fit, epochs=1, batch_size=BATCH[network], verbose=0)
                probabilities = per_recording(model.predict(X_eval, verbose=0), owner_eval, len(test))
                preds = probabilities.argmax(axis=1)
                claims = verification_scores(None, None, y_fit, None, probabilities)
                eer = verification.add(dataset, network, *claims, y_eval)
                scores[network].append(balanced_accuracy_score(y_eval, preds))
                row = fold_record(PIPELINE, pose_model, dataset, 100, fold_index, rskf, network, y_eval, preds,
                                  [f"{j}_{c}" for j in points_names for c in "xy"], recordings[train],
                                  recordings[test], people, eer)
                row.update(level=level, normalization=normalization, removed_people=";".join(str(p + 1) for p in sorted(removed)), projection_angle=ANGLE_DEG,
                           projection="orthographic" if PERSPECTIVE is None else f"perspective {PERSPECTIVE}",
                           n_train_samples=len(X_fit), n_test_samples_frames=len(X_eval))
                fold_rows.append(row)
                keras.backend.clear_session()
        print(dataset)
        for network, s in scores.items():
            print(f"  {network:6} balanced accuracy {np.mean(s):.3f} +- {np.std(s):.3f} ({len(s)} folds)")
        results[dataset] = scores
        save_folds(fold_rows, RESULTS)  # after every scenario: nothing lost if stopped


if __name__ == "__main__":  # imported by pipeline_fusion_extended (GCN in the late fusion): only the functions
    missing = [m for m in PIPELINE_POSE_MODELS if not os.path.isdir(kinect_folder(m))]
    assert not missing, f"no kinect points of {missing} (get_points), models: {POSE_MODELS}"
    assert set(NETWORKS) <= {"GCN", "ST-GCN"}, "NETWORKS: GCN, ST-GCN"
    assert LEVELS and set(LEVELS) <= set(DATA_TYPES), f"LEVELS: {list(DATA_TYPES)}"
    assert NORMALIZATIONS and set(NORMALIZATIONS) <= {"source", "recording"}, "NORMALIZATIONS: source, recording"
    mocap_data = {}
    if "points" in LEVELS:
        mocap_data["points"] = load_skeletons("processed_files/users_files_mocap")
    if "cycles" in LEVELS:  # gait cycles 0..100 % from the points (files), as the other pipelines
        get_all_cycles("processed_files/users_files_mocap", "processed_files/cycles_mocap")
        mocap_data["cycles"] = load_cycles("processed_files/cycles_mocap")
    for pose_model in PIPELINE_POSE_MODELS:
        data = {}
        if "points" in LEVELS:
            data["points"] = (mocap_data["points"], load_skeletons(kinect_folder(pose_model)))
        if "cycles" in LEVELS:
            get_all_cycles(kinect_folder(pose_model), kinect_folder(pose_model, "cycles"))
            data["cycles"] = (mocap_data["cycles"], load_cycles(kinect_folder(pose_model, "cycles")))
        variability = person_variability(kinect_folder(pose_model)) if max(REMOVE_PEOPLE_VARIANTS) else None
        for normalization in NORMALIZATIONS:
            for remove in REMOVE_PEOPLE_VARIANTS:
                removed = set(variability.index[:remove]) if remove else set()
                print(f"===== pose model: {pose_model}, normalization per {normalization}, removed (failure to enroll): "
                      f"{sorted(p + 1 for p in removed) or 'nobody'} =====")
                run(pose_model, data, removed, normalization)
