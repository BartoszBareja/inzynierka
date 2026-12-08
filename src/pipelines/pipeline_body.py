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
USE_CPU = True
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from tqdm import tqdm

from data_prepare import POSE_MODELS, kinect_folder, get_all_cycles, segment_table
from load_files import scenarios, standardize
from stats import ICCSelection, Verification, feature_count, fold_record, get_verification_plots, save_folds, \
    verification_scores, get_output_barplot, run_icc_check

# True: the whole pipeline 10 times, with the 10, 20, ..., 100 % of the features with the highest ICC (computed in every
# fold from its training recordings), prints and returns the best number of features; no bar plots
ICC_check = False

# pose models (estimators of the pose) whose kinect points are used, from data_prepare.POSE_MODELS: "rtmpose",
# "vitpose", "vitpose_plus", "sapiens2"; every model = a separate run of the whole pipeline (own results and plots)
PIPELINE_POSE_MODELS = ["sapiens2"]
# random seed: the folds (RepeatedStratifiedKFold), the random forest, the networks (keras: initial weights, dropout,
# order of the batches) and the noise; another number = other folds and other networks
RANDOM_SEED = 42

PIPELINE = "body"
# every fold of every pose model: one row per classifier (stats.fold_record), for the later analysis
RESULTS = f"processed_files/results/pipeline_{PIPELINE}{'_icc_check' if ICC_check else ''}_folds.csv"
fold_rows = []
best_features = {}  # ICC_check: {pose model: best numbers of features}


def run_pose_model(pose_model):
    # the whole pipeline on the kinect points of one pose model (PIPELINE_POSE_MODELS)
    keras.utils.set_random_seed(RANDOM_SEED)  # python, numpy and the backend (torch): the same networks every run
    def body_rows(folder, normalization):
        # folder of points or of gait cycles -> (DataFrame (rows, 10 segments + 2 heights) indexed by the recording,
        # labels = person - 1): every frame / every percent of a cycle (0..99 %, 100 % = 0 % of the next cycle) is one
        # row, nothing aggregated; normalization:
        #   "raw"           as they are (mocap metres, kinect pixels)
        #   "normalized"    segments / torso of the row, heights / median torso of the recording
        #   "standardized"  every feature (value - mean) / std of its own recording (from the raw lengths)
        # rows with a missing value and files without a joint left out
        tables = []
        for file in sorted(os.listdir(folder)):
            if not file.endswith(".csv"):
                continue
            try:
                table = segment_table(os.path.join(folder, file), with_heights=True,
                                      normalize=normalization == "normalized")
            except KeyError:  # a marker missing from the whole recording (mocap person02_take01: no left_foot)
                continue
            if "Percent" in table.columns:
                table = table[table["Percent"] < 100]
            table = table.iloc[:, 2:].dropna()  # without Frame, Time / Cycle, Percent
            if normalization == "standardized" and len(table):
                std = table.std(ddof=0)
                table = (table - table.mean()) / std.where(std > 0, 1)
            tables.append(table.set_axis([file[:-4]] * len(table)))
        table = pd.concat(tables).astype(float)
        return table, table.index.str.extract(r"person_?(\d+)", expand=False).astype(int).to_numpy() - 1


    def standardize_source(table):
        # every feature -> (value - mean) / std with the statistics of this table only (one source), every recording
        # with the same weight
        return pd.DataFrame(standardize(table.to_numpy(), pd.factorize(table.index)[0]),
                            index=table.index, columns=table.columns)


    # 1. features: the 10 segments + 2 heights of every row, no medians / means:
    #    frame   every frame of the points of the recording
    #    cycle   every percent (0..99 %) of every gait cycle (get_all_cycles)
    #    raw / normalized / standardized: the lengths as they are (metres / pixels) / divided by the torso / standardized
    #    with the mean and std of their recording (see body_rows)
    #    always standardized per source (mocap with the mocap statistics, kinect with the kinect ones)
    get_all_cycles("processed_files/users_files_mocap", "processed_files/cycles_mocap")
    get_all_cycles(kinect_folder(pose_model), kinect_folder(pose_model, "cycles"))
    datasets = {}
    raw = {}  # for the ICC: the features before the standardization, whose statistics include the test recordings
    for level, mocap_folder, kinect_points in (("frame", "processed_files/users_files_mocap", kinect_folder(pose_model)),
                                               ("cycle", "processed_files/cycles_mocap",
                                                kinect_folder(pose_model, "cycles"))):
        for normalization in ("raw", "normalized", "standardized"):
            mocap, y_mocap = body_rows(mocap_folder, normalization)
            kinect, y_kinect = body_rows(kinect_points, normalization)
            name = f"{level}, {normalization}, segments + heights"
            datasets[name] = (standardize_source(mocap), y_mocap, standardize_source(kinect), y_kinect)
            raw[name] = (mocap, kinect)

    icc_selection = ICCSelection(raw)

    # mocap -> kinect, mocap -> mocap, kinect -> kinect; below mocap = the train source, kinect = the test source
    datasets = scenarios(datasets)

    # 2. the same folds for every data set with the same recordings
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_SEED)


    # verification of every data set and classifier (stats.Verification), for the plots; ICC_check: only the EER
    verification = Verification(keep=not ICC_check)

    def run(percent=100):
        # the whole pipeline on the percent of the features with the highest ICC (100 = all of them)
        # -> {"<data type>, <scenario>": {classifier: [balanced accuracy of every fold]}}, {data type: chance level}
        results, chance = {}, {}
        for dataset, (mocap, y_mocap, kinect, y_kinect) in datasets.items():
            person = dict(zip(mocap.index, y_mocap))
            recordings = np.array(sorted(set(mocap.index) & set(kinect.index)))  # recordings with both sources
            people = np.array([person[r] for r in recordings])

            n_features = feature_count(mocap.shape[1], percent)

            # labels = person - 1: as many outputs as the largest label + 1 (a person may be missing, e.g. no kinect cycle)
            classes = int(max(y_mocap.max(), y_kinect.max())) + 1
            model = keras.Sequential([
                layers.Input(shape=(n_features,)),
                layers.Dense(128, activation="relu"),
                layers.Dense(64, activation="relu"),
                layers.Dense(32, activation="relu"),
                layers.Dropout(0.3),
                layers.Dense(classes, activation="softmax"),
            ])
            model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            classifiers = {
                "KNN": KNeighborsClassifier(n_neighbors=1),
                "RF": RandomForestClassifier(n_estimators=500, random_state=RANDOM_SEED),
                "SVM": SVC(kernel="linear"),
                "MLP": model,
            }
            # keras fit continues from the current weights: every fold starts from these
            initial_weights = {name: c.get_weights() for name, c in classifiers.items() if isinstance(c, keras.Model)}

            scores = {name: [] for name in classifiers}
            for fold_index, (train_recordings, test_recordings) in enumerate(tqdm(rskf.split(recordings, people),
                                                                             total=rskf.get_n_splits(),
                                                           desc=dataset, unit="fold", leave=False)):
                train = mocap.index.isin(recordings[train_recordings])
                test = kinect.index.isin(recordings[test_recordings])
                columns = icc_selection.columns(dataset, recordings[train_recordings], percent)
                for name, classifier in classifiers.items():
                    X_fit, y_fit = mocap[train].to_numpy()[:, columns], y_mocap[train]
                    X_eval, y_eval = kinect[test].to_numpy()[:, columns], y_kinect[test]
                    if isinstance(classifier, keras.Model):
                        classifier.set_weights(initial_weights[name])  # not the weights learned in the previous fold
                        classifier.fit(X_fit, y_fit, epochs=30, batch_size=32, verbose=0)
                        probabilities = classifier.predict(X_eval, verbose=0)
                        preds = probabilities.argmax(axis=1)
                        claims = verification_scores(classifier, X_fit, y_fit, X_eval, probabilities)
                    else:
                        preds = classifier.fit(X_fit, y_fit).predict(X_eval)
                        claims = verification_scores(classifier, X_fit, y_fit, X_eval)
                    eer = verification.add(dataset, name, *claims, y_eval)
                    scores[name].append(balanced_accuracy_score(y_eval, preds))
                    fold_rows.append(fold_record(PIPELINE, pose_model, dataset, percent, fold_index, rskf, name, y_eval, preds,
                                                 mocap.columns[columns], recordings[train_recordings],
                                                 recordings[test_recordings], people, eer))

            print(f"{dataset}: train source {mocap.shape}, test source {kinect.shape}, {len(recordings)} recordings, "
                  f"{len(set(people))} people")
            for name, s in scores.items():
                print(f"  {name:4} balanced accuracy {np.mean(s):.3f} +- {np.std(s):.3f} ({len(s)} folds)")

            results[dataset] = scores
            chance[dataset.rsplit(", ", 1)[0]] = 1 / len(np.unique(people))  # the same people in every scenario of a data type

        save_folds(fold_rows, RESULTS)  # after every data type of every model: nothing lost if stopped
        return results, chance


    if ICC_check:
        best_features[pose_model] = run_icc_check(run, icc_selection, seed=RANDOM_SEED)
    else:
        get_output_barplot(*run(), pose_model)
        get_verification_plots(verification, pose_model)  # FAR/FRR - threshold and ROC of every data set


missing = [m for m in PIPELINE_POSE_MODELS if not os.path.isdir(kinect_folder(m))]
assert not missing, f"no kinect points of {missing} (get_points), models: {POSE_MODELS}"
for pose_model in PIPELINE_POSE_MODELS:
    print(f"===== pose model: {pose_model} =====")
    run_pose_model(pose_model)
