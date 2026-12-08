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

import itertools
import os
import re
import sys
import time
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
sys.path.insert(1, os.path.join(SRC, "pipelines"))  # pipeline_gcn (the GCN of the late fusion)
os.chdir(PROJECT)

import keras
import numpy as np
import pandas as pd
from keras import layers
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from tqdm import tqdm

from data_prepare import POSE_MODELS, kinect_folder, segment_table
from load_files import angles_statistics, body_statistics, person_variability, scenarios, standardize
from stats import LATE, ICCSelection, Verification, feature_count, fold_record, save_folds, verification_scores

## pipeline_fusion (per recording: medians / means of the angles, segments, heights; early fusion = the features side by
## side in one row) with the switches below:

# 0. pose models whose kinect points are used, from data_prepare.POSE_MODELS: "rtmpose", "vitpose", "vitpose_plus",
#    "sapiens2"; every model = a separate run (own results)
PIPELINE_POSE_MODELS = ["rtmpose", "vitpose", "vitpose_plus"]

# random seed: the folds (RepeatedStratifiedKFold), the random forest, the networks (keras: initial weights, dropout,
# order of the batches) and the noise; another number = other folds and other networks
RANDOM_SEED = 42

# 1. angles (degrees) of the vertical plane the 3D mocap points are projected onto before the angles / segments /
#    heights are computed (plane_test.get_2d_point_from_angle, 0 = side view); every angle = a separate run of the
#    whole pipeline (own results), e.g. [-20, -10, 0, 10, 20]; the kinect points are 2D already
# PROJECTION_ANGLES = [-10, 0, 10]
PROJECTION_ANGLES = [0]
# perspective projection (pinhole camera, like the Kinect) instead of the orthographic one: True -> the camera turned by
# the angle of PROJECTION_ANGLES looks horizontally at the middle of every walk from CAMERA_DISTANCE metres away,
# CAMERA_HEIGHT metres above the floor (plane_test.get_2d_point_perspective_from_angle)
PERSPECTIVE = False
CAMERA_DISTANCE = 2.6  # measured: about 2.6 m from the recorded person
CAMERA_HEIGHT = 1.0

# 2. late fusion (only the medians): True -> besides the early fusion also the fusions of LATE_FUSIONS, where every
#    feature group gets its own classifier and they vote by the sum rule: the scores of every group are scaled to 0-1 in
#    every test sample (min-max over the people), then the mean over the groups -> the person with the highest one;
#    every combination of the CLASSIFIERS over the groups is scored (2 groups: 4 x 4 = 16, 3 groups: 64), e.g.
#    "angles=SVM, segments=KNN, heights=RF" in the classifier column of the results; every classifier is trained once
#    per group and fold, the combinations only mix their scores
LATE_FUSION = False
# name (as in the early fusion) -> feature groups, each with its own classifier: "angles", "segments", "heights"
LATE_FUSIONS = {
    "angles + segments": ["angles", "segments"],
    "angles + heights": ["angles", "heights"],
    "angles + segments + heights": ["angles", "segments", "heights"],
    "angles + segments + heights + gcn": ["angles", "segments", "heights", "gcn"],
}
# the group "gcn": the GCN of pipeline_gcn (one frame of a gait cycle = one sample, the 12 joints in 2D after
# RescaleCenter, every coordinate standardized per source) on the gait cycles (get_all_cycles) of the recording, its
# softmax averaged over the frames of all the cycles; always the GCN (not combined with the CLASSIFIERS), trained once
# per scenario and fold and shared by all the late fusions; a recording without a whole cycle in the source: the GCN
# does not vote for it (the other groups do; in training: left out of the GCN only); mocap seen as in the fusion
# (PROJECTION_ANGLES, PERSPECTIVE)

# 3. percent of the features with the highest ICC (computed in every fold from its training recordings only), 100 = all;
#    late fusion: the percent of every feature group
ICC_PERCENT = 100

# 4. failure to enroll: the number of people removed from the whole experiment (both sources), those whose kinect points
#    (of the current pose model) are the least stable: the highest variance of the distances between the points, see
#    person_variability; 0 = nobody removed; the people removed and their variance are printed and saved in the results
REMOVE_PEOPLE = 2

# 5. absolute heights: True -> shoulder_height, hip_height not divided by the torso (mocap metres, kinect pixels; the
#    kinect camera stands at a fixed distance, so pixels ~ metres, and the standardization per source makes them
#    comparable): the stature of the person stays in them; + body_height: kinect = 90th percentile of the height of the
#    YOLO box of the person (top of the head - feet, data_prepare.box_height, computed once and cached in BOX_HEIGHTS),
#    mocap (no head marker) = its absolute shoulder_height
ABSOLUTE_HEIGHTS = False
BOX_HEIGHTS = "processed_files/box_height_kinect.csv"

# 6. correlated features: a threshold of |r| (e.g. 0.9) -> after the ICC choice, the features are taken in the order of
#    their ICC and a feature with |r| >= the threshold with one already taken is left out (r from the training recordings
#    of the fold, train source); None or 0 = nothing left out; late fusion: inside every feature group
DROP_CORRELATED = 0.9

# 7. scaling curve (identification with a growing gallery): None = off; a number = the smallest gallery (people) -> the
#    whole pipeline is run for SCALING_REPEATS random sets of SCALING_START people, then SCALING_START + SCALING_STEP, ...
#    up to all the people left (after REMOVE_PEOPLE; all of them: one run, every draw would be the same); the sets are
#    drawn once per pose model (seed SCALING_SEED), the same for every projection angle; in the results: gallery_size,
#    gallery_repeat, gallery (person numbers); only the mocap -> kinect scenario is run; at the end the curve: in every draw the best classifier (its mean balanced
#    accuracy over the folds), mean +- std over the draws per gallery size (printed, saved as ..._scaling.csv)
SCALING_START = None
SCALING_STEP = 2
SCALING_REPEATS = 3
SCALING_SEED = RANDOM_SEED

# 8. learning curve (identification with a growing number of recordings per person): True -> instead of the folds, for
#    every k of LEARNING_SIZES LEARNING_REPEATS random draws: k recordings of every person from the mocap (training) and,
#    drawn independently, k from the kinect (test; they may be the same walks as the training ones, the number in the
#    results: learning_overlap); a person with fewer recordings: all of them; a k that takes all the recordings of
#    everybody: one draw (every draw would be the same); the draws (seed LEARNING_SEED) the same for every data type;
#    only the mocap -> kinect scenario; in the results: learning_k, learning_draw, learning_overlap; at the end the curve
#    as in 7. (best classifier of every draw, mean over the draws; printed, ..._learning.csv, ..._learning_<model>.png);
#    not together with SCALING_START
LEARNING_CURVE = False
LEARNING_SIZES = [1, 2, 3, 4, 5, 6]
LEARNING_REPEATS = 10
LEARNING_SEED = RANDOM_SEED

# early fusion: name -> feature groups put side by side
EARLY_FUSIONS = {
    "angles + segments": ["angles", "segments"],
    "angles + heights": ["angles", "heights"],
    "angles + segments + heights": ["angles", "segments", "heights"],
}
CLASSIFIERS = ["KNN", "RF", "SVM", "MLP"]

PIPELINE = "fusion_extended"
# every fold of every pose model and projection angle: one row per classifier (stats.fold_record + projection_angle,
# fusion_type, groups), for the later analysis
# a new file for every run (date and time in the name): the runs with other switches are not overwritten
RESULTS = f"processed_files/results/pipeline_{PIPELINE}_{time.strftime('%Y%m%d_%H%M%S')}_folds.csv"
fold_rows = []


def standardize_source(table):
    # every feature -> (value - mean) / std with the statistics of this table only (one source), every recording
    # with the same weight
    return pd.DataFrame(standardize(table.to_numpy(), pd.factorize(table.index)[0]),
                        index=table.index, columns=table.columns)


def fusion_statistics(folder, angle_deg=0, perspective=None, box_heights=None):
    # folder of points -> {"medians": table, "means": table}, labels = person - 1; table = DataFrame (recordings,
    # 8 angles + 10 segments + 2 heights) indexed by the recording, only the recordings with both feature sets;
    # mocap seen from angle_deg, perspective = (camera distance, height) or None (orthographic)
    angles, _ = angles_statistics(folder, angle_deg=angle_deg, perspective=perspective)
    body, _ = body_statistics(folder, angle_deg=angle_deg, perspective=perspective, absolute_heights=ABSOLUTE_HEIGHTS)
    out = {name: angles[name].join(body[name], how="inner") for name in angles}
    if ABSOLUTE_HEIGHTS:  # body_height: kinect = box_heights (Series by recording), mocap = its shoulder height
        for name, table in out.items():
            table["body_height"] = table["shoulder_height"] if box_heights is None else box_heights.reindex(table.index)
            out[name] = table.dropna()
    labels = out["medians"].index.str.extract(r"person_?(\d+)", expand=False).astype(int).to_numpy() - 1
    return out, labels


def make_mlp(n_inputs, classes):
    model = keras.Sequential([
        layers.Input(shape=(n_inputs,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def make_sklearn(name):
    return {"KNN": lambda: KNeighborsClassifier(n_neighbors=1),
            "RF": lambda: RandomForestClassifier(n_estimators=500, random_state=RANDOM_SEED),
            "SVM": lambda: SVC(kernel="linear")}[name]()


def scale_rows(scores):
    # (samples, people) -> every row min-max scaled to 0-1 (a row with one value -> 0), for the sum rule; nan (a person
    # or a whole row the member has no score for) stays nan
    scores = np.asarray(scores, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-nan rows
        low, high = np.nanmin(scores, axis=1, keepdims=True), np.nanmax(scores, axis=1, keepdims=True)
    out = np.divide(scores - low, high - low, out=np.zeros_like(scores), where=high > low)
    out[np.isnan(scores)] = np.nan
    return out


def gcn_scores(cycles, train_source, test_source, train_recordings, test_recordings, classes, people_claimed, seed):
    # the GCN group of the late fusion: cycles {"mocap": {recording: (cycles, 100, 12, 2)}, "kinect": ...} standardized
    # per source -> (test recordings, people_claimed) softmax (mean over the frames of the cycles), nan for the
    # recordings without cycles in the test source and for the people the GCN did not learn
    import pipeline_gcn as gcn
    train_recordings = [r for r in train_recordings if r in cycles[train_source]]
    keras.utils.set_random_seed(seed)
    X_fit, owner_fit = gcn.samples(cycles[train_source], train_recordings, "GCN")
    y_fit = np.array([gcn.person_of(r) for r in train_recordings])[owner_fit]
    model = gcn.make_network("GCN", classes)
    for _ in range(gcn.EPOCHS["GCN"]):  # new noise in every epoch (only for the mocap)
        X = (X_fit + np.random.normal(0, 1, X_fit.shape).astype("float32") * cycles["noise"]
             if train_source == "mocap" and gcn.NOISE else X_fit)
        model.fit(X, y_fit, epochs=1, batch_size=gcn.BATCH["GCN"], verbose=0)
    out = np.full((len(test_recordings), len(people_claimed)), np.nan)
    with_cycles = [i for i, r in enumerate(test_recordings) if r in cycles[test_source]]
    if with_cycles:
        X_eval, owner_eval = gcn.samples(cycles[test_source], [test_recordings[i] for i in with_cycles], "GCN")
        probabilities = gcn.per_recording(model.predict(X_eval, verbose=0), owner_eval, len(with_cycles))
        learned = np.isin(people_claimed, np.unique(y_fit))
        rows = probabilities[:, np.asarray(people_claimed)]
        rows[:, ~learned] = np.nan
        out[with_cycles] = rows
    keras.backend.clear_session()
    return out


def kinect_box_heights():
    # recording -> 90th percentile of the height of the person box in the kinect video (pixels), the same for every pose
    # model: computed once (YOLO, a few minutes) and kept in BOX_HEIGHTS
    if os.path.exists(BOX_HEIGHTS):
        return pd.read_csv(BOX_HEIGHTS, index_col="recording")["body_height"]
    import cv2
    from data_prepare import FILES_KINECT_IN, box_height
    from models import load_detector
    detector, clahe = load_detector(), cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    videos = sorted(f for f in os.listdir(FILES_KINECT_IN) if f.endswith(".avi"))
    heights = pd.Series({v[:-4]: box_height(f"{FILES_KINECT_IN}/{v}", detector, clahe)
                         for v in tqdm(videos, desc="box heights", unit="video")}, name="body_height")
    os.makedirs(os.path.dirname(BOX_HEIGHTS), exist_ok=True)
    heights.rename_axis("recording").to_csv(BOX_HEIGHTS)
    return heights


def drop_correlated(table, ranking, threshold):
    # table: training rows (rows, all the columns of the group); ranking: positions chosen, the highest ICC first
    # -> the positions kept (sorted): a column with |r| >= threshold with a column kept before it is left out
    corr = np.abs(np.nan_to_num(np.corrcoef(table[:, ranking], rowvar=False)))
    kept = []
    for i in range(len(ranking)):
        if all(corr[i, j] < threshold for j in kept):
            kept.append(i)
    return np.sort(np.asarray(ranking)[kept])


def learning_splits(people):
    # people: person of every recording (positions) -> [(k, draw, train positions, test positions)] for the learning
    # curve, see LEARNING_CURVE; the same for the same people (own generator)
    rng = np.random.default_rng(LEARNING_SEED)
    own = {p: np.flatnonzero(people == p) for p in np.unique(people)}
    splits = []
    for k in LEARNING_SIZES:
        repeats = 1 if all(len(r) <= k for r in own.values()) else LEARNING_REPEATS
        for draw in range(repeats):
            train = np.concatenate([rng.choice(r, min(k, len(r)), replace=False) for r in own.values()])
            test = np.concatenate([rng.choice(r, min(k, len(r)), replace=False) for r in own.values()])
            splits.append((k, draw, np.sort(train), np.sort(test)))
    return splits


def without_people(statistics, labels, removed):
    # fusion_statistics without the recordings of the people removed
    keep = ~np.isin(labels, list(removed))
    return {name: table[keep] for name, table in statistics.items()}, labels[keep]


PROJECTION_CAMERA = (CAMERA_DISTANCE, CAMERA_HEIGHT) if PERSPECTIVE else None
_mocap_cache = {}  # angle -> fusion_statistics of the mocap: the same for every pose model
_cycles_cache = {}  # angle -> mocap cycles, pose model -> kinect cycles (the GCN of the late fusion)


def run_experiment(pose_model, angle, kinect, y_kinect, removed=(), gallery=None):
    # the whole pipeline for one pose model (kinect: its fusion_statistics) and one projection angle of the mocap;
    # removed: labels of the people left out (failure to enroll); gallery: None or (repeat, labels of the people used)
    # for the scaling curve, every other person left out too
    keras.utils.set_random_seed(RANDOM_SEED)  # python, numpy and the backend (torch): the same networks every run
    if angle not in _mocap_cache:  # (ABSOLUTE_HEIGHTS: body_height of the mocap = its shoulder height)
        _mocap_cache[angle] = fusion_statistics("processed_files/users_files_mocap", angle, PROJECTION_CAMERA)
    left_out = set(removed)
    if gallery is not None:
        left_out |= set(np.unique(y_kinect)) - set(gallery[1])
    mocap, y_mocap = without_people(*_mocap_cache[angle], left_out)
    kinect, y_kinect = without_people(kinect, y_kinect, left_out)

    angles = [c for c in mocap["medians"].columns if c.endswith("_angle")]
    heights = [c for c in mocap["medians"].columns if c.endswith("_height")]
    groups = {"angles": angles, "segments": [c for c in mocap["medians"].columns if c not in angles + heights],
              "heights": heights}

    # data type -> (mocap, labels, kinect, labels, {group: (positions of its columns in the table, its ICC key)})
    # early fusion: one group = all the columns; late fusion: one group per feature group
    datasets, raw = {}, {}  # raw: for the ICC, the features before the standardization
    for statistic in ("medians", "means"):
        m, k = mocap[statistic], kinect[statistic]
        for group, columns in groups.items():
            raw[f"recording, {statistic}, {group}"] = (m[columns], k[columns])
        fusions = [(name, parts, False) for name, parts in EARLY_FUSIONS.items()]
        if LATE_FUSION and statistic == "medians":  # not on the means: half the time
            fusions += [(name, parts, True) for name, parts in LATE_FUSIONS.items()]
        for name, parts, late in fusions:
            columns = [c for part in parts if part != "gcn" for c in groups[part]]
            data_type = f"recording, {statistic}, {name}{LATE if late else ''}"
            if late:
                position = 0
                parts_of = {}
                for part in parts:
                    if part == "gcn":  # no features of the table: the GCN on the cycles, see gcn_scores
                        parts_of[part] = (None, None)
                        continue
                    parts_of[part] = (np.arange(position, position + len(groups[part])), f"recording, {statistic}, {part}")
                    position += len(groups[part])
            else:
                raw[data_type] = (m[columns], k[columns])
                parts_of = {"all": (np.arange(len(columns)), data_type)}
            datasets[data_type] = (standardize_source(m[columns]), y_mocap, standardize_source(k[columns]), y_kinect,
                                   parts_of)

    icc_selection = ICCSelection(raw)
    cycles = None  # the GCN group of the late fusion: cycles of both sources (only if a late fusion uses it)
    gcn_cache = {}  # (scenario, fold) -> gcn_scores
    if any("gcn" in parts_of for *_, parts_of in datasets.values()):
        import pipeline_gcn as gcn
        from data_prepare import get_all_cycles
        for points, out in (("processed_files/users_files_mocap", "processed_files/cycles_mocap"),
                            (kinect_folder(pose_model), kinect_folder(pose_model, "cycles"))):
            if not os.path.isdir(out):  # the cycles of the other pipelines, made if not there yet
                get_all_cycles(points, out)
        if angle not in _cycles_cache:
            _cycles_cache[angle] = gcn.load_cycles("processed_files/cycles_mocap", angle, PROJECTION_CAMERA)
        if pose_model not in _cycles_cache:
            _cycles_cache[pose_model] = gcn.load_cycles(kinect_folder(pose_model, "cycles"))
        keep = lambda data: {r: x for r, x in data.items() if gcn.person_of(r) not in left_out}
        (mocap_cycles, mocap_std), (kinect_cycles, _) = (gcn.standardized_source(keep(_cycles_cache[angle])),
                                                         gcn.standardized_source(keep(_cycles_cache[pose_model])))
        cycles = {"mocap": mocap_cycles, "kinect": kinect_cycles,
                  "noise": (gcn.NOISE / np.where(mocap_std > 0, mocap_std, 1)).astype("float32")}
    datasets = scenarios(datasets)  # mocap -> kinect, mocap -> mocap, kinect -> kinect (the parts carried along)
    if gallery is not None or LEARNING_CURVE:  # the scaling / learning curve: only the cross-modal scenario
        datasets = {name: data for name, data in datasets.items() if name.endswith(", mocap -> kinect")}
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_SEED)  # the same folds in every scenario
    verification = Verification(keep=False)  # only the EER of every fold (in the results), no plots

    results, chance = {}, {}
    for dataset, (mocap_x, y_mocap_x, kinect_x, y_kinect_x, parts_of) in datasets.items():
        person = dict(zip(mocap_x.index, y_mocap_x))
        recordings = np.array(sorted(set(mocap_x.index) & set(kinect_x.index)))  # recordings with both sources
        people = np.array([person[r] for r in recordings])
        classes = int(max(y_mocap_x.max(), y_kinect_x.max())) + 1

        # one MLP per group and number of inputs (DROP_CORRELATED: it may change between the folds); every fold starts
        # from the weights the MLP was made with
        mlps, initial_weights = {}, {}

        scores = {}  # classifier (late fusion: combination) -> balanced accuracy of every fold
        # (k, draw, train, test): the folds, or the draws of the learning curve (k recordings per person)
        splits = (learning_splits(people) if LEARNING_CURVE
                  else [(None, None, train, test) for train, test in rskf.split(recordings, people)])
        for fold_index, (k_recordings, draw, train_recordings, test_recordings) in enumerate(
                tqdm(splits, desc=dataset, unit="fold", leave=False)):
            train = mocap_x.index.isin(recordings[train_recordings])
            test = kinect_x.index.isin(recordings[test_recordings])
            y_fit, y_eval = y_mocap_x[train], y_kinect_x[test]
            # the columns of every group: ICC from the training recordings of this fold
            chosen = {}
            for part, (positions, icc_key) in parts_of.items():
                if part == "gcn":
                    continue
                if not DROP_CORRELATED:  # None / 0: nothing left out
                    chosen[part] = positions[icc_selection.columns(f"{icc_key}, -", recordings[train_recordings],
                                                                   ICC_PERCENT)]
                else:  # the ICC choice in the order of the ICC, then the correlated ones left out
                    ranking = icc_selection.ranking(f"{icc_key}, -", recordings[train_recordings])
                    ranking = ranking[:feature_count(len(positions), ICC_PERCENT)]
                    group_train = mocap_x[train].to_numpy()[:, positions]
                    chosen[part] = positions[drop_correlated(group_train, ranking, DROP_CORRELATED)]
            # every classifier on every group: (predictions, verification claims, features used)
            trained = {}
            for name in CLASSIFIERS:
                for part, columns in chosen.items():
                    X_fit, X_eval = mocap_x[train].to_numpy()[:, columns], kinect_x[test].to_numpy()[:, columns]
                    if name == "MLP":
                        key = part, len(columns)
                        if key not in mlps:
                            mlps[key] = make_mlp(len(columns), classes)
                            initial_weights[key] = mlps[key].get_weights()
                        mlp = mlps[key]
                        mlp.set_weights(initial_weights[key])  # not the weights learned in the previous fold
                        mlp.fit(X_fit, y_fit, epochs=30, batch_size=32, verbose=0)
                        probabilities = mlp.predict(X_eval, verbose=0)
                        preds = probabilities.argmax(axis=1)
                        claims = verification_scores(mlp, X_fit, y_fit, X_eval, probabilities)
                    else:
                        classifier = make_sklearn(name).fit(X_fit, y_fit)
                        preds = classifier.predict(X_eval)
                        claims = verification_scores(classifier, X_fit, y_fit, X_eval)
                    trained[part, name] = preds, claims, list(mocap_x.columns[columns])
            # early fusion: every classifier on its own; late fusion: every combination of the classifiers over the
            # groups, the sum rule of their scores (the same people in all)
            parts = list(chosen)
            if "gcn" in parts_of:  # the GCN group: trained once per scenario and fold, shared by the late fusions
                scenario = dataset.rsplit(", ", 1)[1]
                train_source, test_source = scenario.split(" -> ")
                if (scenario, fold_index) not in gcn_cache:
                    claimed = trained[parts[0], CLASSIFIERS[0]][1][1]
                    gcn_cache[scenario, fold_index] = gcn_scores(
                        cycles, train_source, test_source, list(recordings[train_recordings]),
                        list(kinect_x.index[test]), classes,
                        claimed, RANDOM_SEED + fold_index)
            combinations = ([(name,) for name in CLASSIFIERS] if len(parts) == 1
                            else list(itertools.product(CLASSIFIERS, repeat=len(parts))))
            for combination in combinations:
                members = [trained[part, name] for part, name in zip(parts, combination)]
                used = [f for _, _, features in members for f in features]
                if "gcn" in parts_of:
                    members.append((None, (gcn_cache[scenario, fold_index], members[0][1][1]), []))
                    used.append("gcn")
                if len(members) == 1:
                    name = combination[0]
                    preds, claims, _ = members[0]
                else:
                    name = ", ".join([f"{part}={clf}" for part, clf in zip(parts, combination)]
                                     + (["gcn=GCN"] if "gcn" in parts_of else []))
                    claimed = members[0][1][1]
                    # the mean of the members that have a score (the GCN may not), every row scaled to 0-1
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        fused = np.nanmean([scale_rows(c[0]) for _, c, _ in members], axis=0)
                    fused = np.nan_to_num(fused, nan=0.0)
                    preds = np.asarray(claimed)[fused.argmax(axis=1)]
                    claims = (fused, claimed)
                eer = verification.add(dataset, name, *claims, y_eval)
                scores.setdefault(name, []).append(balanced_accuracy_score(y_eval, preds))
                row = fold_record(PIPELINE, pose_model, dataset, ICC_PERCENT, fold_index, rskf, name, y_eval, preds,
                                  used, recordings[train_recordings], recordings[test_recordings], people, eer)
                row.update(projection_angle=angle,
                           projection=(f"perspective, camera {CAMERA_DISTANCE} m away, {CAMERA_HEIGHT} m high"
                                       if PERSPECTIVE else "orthographic"), fusion_type="late" if LATE in dataset else "early",
                           groups=";".join(parts_of), absolute_heights=ABSOLUTE_HEIGHTS,
                           drop_correlated=DROP_CORRELATED,
                           removed_people=";".join(str(p + 1) for p in sorted(removed)),  # person numbers
                           gallery_size=len(set(people)), gallery_repeat=None if gallery is None else gallery[0],
                           gallery=";".join(str(p + 1) for p in sorted(set(people))),
                           learning_k=k_recordings, learning_draw=draw,
                           learning_overlap=(None if k_recordings is None
                                             else len(set(train_recordings) & set(test_recordings))))
                if LEARNING_CURVE:  # one split per draw, no folds
                    row.update(repeat=draw, fold=0)
                fold_rows.append(row)

        print(f"{dataset}: train source {mocap_x.shape}, test source {kinect_x.shape}, {len(recordings)} recordings, "
              f"{len(set(people))} people, groups {list(parts_of)}")
        for name, s in sorted(scores.items(), key=lambda item: -np.mean(item[1]))[:10]:  # late fusion: the 10 best
            print(f"  {name:4} balanced accuracy {np.mean(s):.3f} +- {np.std(s):.3f} ({len(s)} folds)")

        results[dataset] = scores
        chance[dataset.rsplit(", ", 1)[0]] = 1 / len(np.unique(people))  # the same people in every scenario
        save_folds(fold_rows, RESULTS)  # after every data set: nothing lost if stopped


missing = [m for m in PIPELINE_POSE_MODELS if not os.path.isdir(kinect_folder(m))]
assert not (LEARNING_CURVE and SCALING_START is not None), "LEARNING_CURVE and SCALING_START: one at a time"
# 0 / None: off; a threshold must be in (0, 1]: |r| >= 0 is always true, it would leave only the first feature
assert not DROP_CORRELATED or 0 < DROP_CORRELATED <= 1, "DROP_CORRELATED: None / 0 (off) or a threshold in (0, 1]"
assert not missing, f"no kinect points of {missing} (get_points), models: {POSE_MODELS}"
for pose_model in PIPELINE_POSE_MODELS:
    kinect, y_kinect = fusion_statistics(kinect_folder(pose_model),
                                         box_heights=kinect_box_heights() if ABSOLUTE_HEIGHTS else None)
    removed = ()
    if REMOVE_PEOPLE:
        variability = person_variability(kinect_folder(pose_model))
        print(f"variance of the distances between the points ({pose_model}), person number: variance")
        print(variability.set_axis(variability.index + 1).round(5).to_string())
        removed = set(variability.index[:REMOVE_PEOPLE])
        print(f"removed (failure to enroll): people {sorted(p + 1 for p in removed)}")
    galleries = [None]  # None: all the people (after REMOVE_PEOPLE)
    if SCALING_START is not None:
        available = np.array(sorted(set(y_kinect) - set(removed)))
        assert 2 <= SCALING_START <= len(available), f"SCALING_START: 2 .. {len(available)} people"
        rng = np.random.default_rng(SCALING_SEED)
        galleries = []
        for size in range(SCALING_START, len(available) + 1, SCALING_STEP):
            repeats = 1 if size == len(available) else SCALING_REPEATS
            galleries += [(r, np.sort(rng.choice(available, size, replace=False))) for r in range(repeats)]
        if len(galleries[-1][1]) != len(available):  # the step does not reach all the people: the whole set at the end
            galleries.append((0, available))
    for angle in PROJECTION_ANGLES:
        for gallery in galleries:
            print(f"===== pose model: {pose_model}, mocap projected at {angle} degrees"
                  + ("" if gallery is None else f", gallery {len(gallery[1])} people (draw {gallery[0] + 1}): "
                                                 f"{[int(p) + 1 for p in gallery[1]]}") + " =====")
            run_experiment(pose_model, angle, kinect, y_kinect, removed, gallery)

# the curves: (x column, draw column, file suffix, plot title, x label, draws)
CURVE = None
if SCALING_START is not None:
    CURVE = ("gallery_size", "gallery_repeat", "scaling", "Krzywa skalowania z rozmiarem galerii",
             "liczba osób w galerii", SCALING_REPEATS)
elif LEARNING_CURVE:
    CURVE = ("learning_k", "learning_draw", "learning", "Krzywa uczenia",
             "liczba nagrań na osobę (trening: mocap, test: Kinect)", LEARNING_REPEATS)

if CURVE is not None:
    # the curve: every draw (run) -> the mean balanced accuracy over its folds of every classifier -> the best
    # classifier of the draw; then the mean and std over the draws of an x; saved next to RESULTS
    # (_<suffix>.csv: one row per draw, the classifier chosen kept) and printed (x = columns)
    X, DRAW, SUFFIX, TITLE, X_LABEL, DRAWS = CURVE
    keys = ["pose_model", "projection_angle", "data_type", "scenario", X, DRAW]
    all_rows = pd.DataFrame(fold_rows).fillna({DRAW: 0})
    chance_of = all_rows.groupby(X)["chance"].mean()  # 1 / number of people, for the plot
    per_classifier = all_rows.groupby(keys + ["classifier"], as_index=False)["balanced_accuracy"].mean()
    best = per_classifier.loc[per_classifier.groupby(keys)["balanced_accuracy"].idxmax()]
    best.to_csv(RESULTS.replace("_folds.csv", f"_{SUFFIX}.csv"), index=False)
    curve = best.groupby(keys[:-1])["balanced_accuracy"].agg(["mean", "std"]).round(3)
    curve = (curve["mean"].astype(str) + " +- " + curve["std"].fillna(0).astype(str)).unstack(X)
    pd.set_option("display.width", 250)
    print(f"===== {SUFFIX} curve: balanced accuracy of the best classifier of every draw, mean +- std over the draws =====")
    print(curve.to_string())

    # the plot: one file per pose model (next to RESULTS, _<suffix>_<model>.png; only with several PROJECTION_ANGLES
    # one per angle too, _<suffix>_<model>_<angle>.png), a panel per scenario; x = gallery size / recordings per
    # person, y = balanced accuracy of the best classifier, mean over the draws
    # (the std only in the table / _scaling.csv); colour = feature fusion, line and marker = statistic (medians: solid,
    # circles; means: dashed, squares); grey dashed = chance (1/N); y zoomed to the data and the chance
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from stats import SCENARIO_TITLES
    SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order
    INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    stats_ = best.groupby(keys[:-1])["balanced_accuracy"].agg(["mean", "std"]).reset_index()
    fusions = list(dict.fromkeys(stats_["data_type"].str.split(", ", n=2).str[2]))  # colour per fusion, never cycled
    assert len(fusions) <= len(SERIES), "more fusions than colours"
    for (pose_model, angle), part in stats_.groupby(["pose_model", "projection_angle"]):
        scenario_list = [sc for sc in SCENARIO_TITLES if sc in set(part["scenario"])]
        fig, axes = plt.subplots(1, len(scenario_list), figsize=(max(5.2 * len(scenario_list), 12), 5.2), sharey=True,
                                 squeeze=False)
        sizes = np.sort(part[X].unique())
        for ax, scenario in zip(axes[0], scenario_list):
            ax.plot(sizes, chance_of.loc[sizes], color=MUTED, linestyle=(0, (4, 3)), linewidth=1.2, label="poziom losowy (1/N)")
            for data_type, line in part[part["scenario"] == scenario].groupby("data_type", sort=False):
                _, statistic, fusion = data_type.split(", ", 2)
                line = line.sort_values(X)
                colour = SERIES[fusions.index(fusion)]
                medians = statistic == "medians"
                ax.plot(line[X], line["mean"], color=colour, linewidth=2,
                        linestyle="-" if medians else (0, (5, 3)), marker="o" if medians else "s",
                        markersize=7 if medians else 6, markeredgecolor="white", markeredgewidth=1.2,
                        label=f"{fusion} ({'mediany' if statistic == 'medians' else 'średnie'})")
            ax.set_title(SCENARIO_TITLES[scenario], color=INK, fontsize=12)
            ax.set_xlabel(X_LABEL, color=INK)
            ax.set_xticks(sizes)
            shown = pd.concat([part[part["scenario"] == scenario]["mean"], chance_of.loc[sizes]])
            pad = max(0.02, 0.08 * (shown.max() - shown.min()))
            ax.set_ylim(max(0, shown.min() - pad), min(1.0, shown.max() + pad) + 0.005)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(MUTED)
            ax.tick_params(colors=MUTED)
        axes[0][0].set_ylabel("balanced accuracy (najlepszy klasyfikator)", color=INK)
        handles, labels = axes[0][0].get_legend_handles_labels()
        # one legend column per fusion (medians above, means below; matplotlib fills the columns first), the chance in
        # the first column with an empty slot under it
        by_label = dict(zip(labels, handles))
        blank = plt.Line2D([], [], linestyle="none")
        handles, labels = [by_label[labels[0]], blank], [labels[0], ""]
        for f in fusions:
            for statistic in ("mediany", "średnie"):
                label = f"{f} ({statistic})"
                handles.append(by_label.get(label, blank))
                labels.append(label if label in by_label else "")
        fig.legend(handles, labels, loc="lower center", ncol=len(fusions) + 1, frameon=False, fontsize=9, handlelength=3.2,
                   labelcolor=INK)
        several_angles = len(PROJECTION_ANGLES) > 1
        fig.suptitle(f"{TITLE}: {pose_model}"
                     f"{f', rzut {angle}°' if several_angles else ''}{' (perspektywa)' if PERSPECTIVE else ''}, "
                     f"średnia z {DRAWS} losowań",
                     color=INK, fontsize=13)
        fig.tight_layout(rect=(0, 0.06 + 0.035, 1, 0.95))
        path = RESULTS.replace("_folds.csv", f"_{SUFFIX}_{pose_model}{f'_{angle}' if several_angles else ''}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"{SUFFIX} curve plot: {path}")
