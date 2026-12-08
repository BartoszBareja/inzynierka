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
# the modules are one folder up (src/), the data two folders up (the project folder): the modules importable from src/,
# every relative path (processed_files/..., func_files/... also in data_prepare) taken from the project folder,
# whatever folder the script is run from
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
import pingouin as pg
import matplotlib.pyplot as plt

from data_prepare import POSE_MODELS, kinect_folder, get_points, get_all_cycles, get_all_angles_and_proportions
from load_files import load_angles, load_files, scenarios, standardize, load_fft
from stats import ICCSelection, Verification, feature_count, fold_record, get_verification_plots, save_folds, \
    verification_scores, get_output_barplot, run_icc_check

from scipy.stats import friedmanchisquare
from scikit_posthocs import posthoc_nemenyi_friedman

from data_prepare import get_harmonics_from_files

# True: the whole pipeline 10 times, with the 10, 20, ..., 100 % of the features with the highest ICC (computed in every
# fold from its training recordings), prints and returns the best number of features; no bar plots
ICC_check = False

# pose models (estimators of the pose) whose kinect points are used, from data_prepare.POSE_MODELS: "rtmpose",
# "vitpose", "vitpose_plus", "sapiens2"; every model = a separate run of the whole pipeline (own results and plots)
PIPELINE_POSE_MODELS = ["sapiens2"]

# random seed: the folds (RepeatedStratifiedKFold), the random forest, the networks (keras: initial weights, dropout,
# order of the batches) and the noise; another number = other folds and other networks
RANDOM_SEED = 42

PIPELINE = "fft"
# every fold of every pose model: one row per classifier (stats.fold_record), for the later analysis
RESULTS = f"processed_files/results/pipeline_{PIPELINE}{'_icc_check' if ICC_check else ''}_folds.csv"
fold_rows = []
best_features = {}  # ICC_check: {pose model: best numbers of features}


def run_pose_model(pose_model):
    # the whole pipeline on the kinect points of one pose model (PIPELINE_POSE_MODELS)
    keras.utils.set_random_seed(RANDOM_SEED)  # python, numpy and the backend (torch): the same networks every run
    get_all_cycles("processed_files/users_files_mocap", "processed_files/cycles_mocap")
    get_all_cycles(kinect_folder(pose_model), kinect_folder(pose_model, "cycles"))

    # 8 angles + 10 proportions of every percent of every cycle, then their harmonics
    get_all_angles_and_proportions("processed_files/cycles_mocap", "processed_files/angles_cycles_mocap")
    get_all_angles_and_proportions(kinect_folder(pose_model, "cycles"), kinect_folder(pose_model, "angles_cycles"))
    get_harmonics_from_files(kinect_folder(pose_model, "angles_cycles"), f"processed_files/harmonics_kinect_{pose_model}.csv")
    get_harmonics_from_files("processed_files/angles_cycles_mocap", "processed_files/harmonics_mocap.csv")

    mocap_fft, mocap_fft_y = load_fft("processed_files/harmonics_mocap.csv")
    kinect_fft, kinect_fft_y = load_fft(f"processed_files/harmonics_kinect_{pose_model}.csv")


    def standardize_source(table):
        # every feature -> (value - mean) / std with the statistics of this table only (one source), every recording
        # with the same weight
        return pd.DataFrame(standardize(table.to_numpy(), pd.factorize(table.index)[0]),
                            index=table.index, columns=table.columns)


    # for the ICC: the features before the standardization, whose statistics include the test recordings
    icc_selection = ICCSelection({"fft": (mocap_fft, kinect_fft)})

    # normalization: mocap with the mocap statistics, kinect with the kinect ones
    mocap_fft, kinect_fft = standardize_source(mocap_fft), standardize_source(kinect_fft)

    HARMONICS = 5

    def harmonic_sequence(table):
        # (recordings, features) -> (recordings, HARMONICS, features of one harmonic) for the LSTM:
        # step k = amp<k>, cos<k>, sin<k> of every feature
        return np.stack([table[[c for c in table.columns if c.startswith((f"amp{k}_", f"cos{k}_", f"sin{k}_"))]].to_numpy()
                         for k in range(1, HARMONICS + 1)], axis=1)


    # mocap -> kinect, mocap -> mocap, kinect -> kinect; below mocap = the train source, kinect = the test source
    datasets = scenarios({"fft": (mocap_fft, mocap_fft_y, kinect_fft, kinect_fft_y)})

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_SEED)  # the same folds in every scenario


    # verification of every data set and classifier (stats.Verification), for the plots; ICC_check: only the EER
    verification = Verification(keep=not ICC_check)

    def run(percent=100):
        # the whole pipeline on the percent of the features with the highest ICC (100 = all of them)
        # -> {"<data type>, <scenario>": {classifier: [balanced accuracy of every fold]}}, {data type: chance level}
        results, chance = {}, {}
        for dataset, (mocap, y_mocap, kinect, y_kinect) in datasets.items():
            mocap_sequences, kinect_sequences = harmonic_sequence(mocap), harmonic_sequence(kinect)

            # one row = one recording; only the recordings with both sources, split by recording, stratified by person
            person = dict(zip(mocap.index, y_mocap))
            recordings = np.array(sorted(set(mocap.index) & set(kinect.index)))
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
            lstm = keras.Sequential([  # as pipeline_lstm
                layers.Input(shape=mocap_sequences.shape[1:]),  # (harmonics, features of one harmonic)
                layers.LSTM(64, return_sequences=True),         # passes the whole sequence to the next LSTM
                layers.LSTM(32),                                # last one: one vector for the whole sequence
                layers.Dropout(0.3),
                layers.Dense(classes, activation="softmax"),
            ])
            lstm.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            # keras fit continues from the current weights: every fold starts from these
            initial_weights = {"MLP": model.get_weights(), "LSTM": lstm.get_weights()}

            classifiers = {
                "KNN": KNeighborsClassifier(n_neighbors=1),
                "RF": RandomForestClassifier(n_estimators=500, random_state=RANDOM_SEED),
                "SVM": SVC(kernel="linear"),
                "MLP": model,
                "LSTM": lstm,
            }

            scores = {name: [] for name in classifiers}
            for fold_index, (train_recordings, test_recordings) in enumerate(tqdm(rskf.split(recordings, people),
                                                                             total=rskf.get_n_splits(),
                                                           desc=dataset, unit="fold", leave=False)):
                train = mocap.index.isin(recordings[train_recordings])
                test = kinect.index.isin(recordings[test_recordings])
                columns = icc_selection.columns(dataset, recordings[train_recordings], percent)
                y_fold_train, y_fold_test = y_mocap[train], y_kinect[test]
                for name, classifier in classifiers.items():
                    if name == "LSTM":
                        # the steps need the same number of features, so the features left out stay as 0 (the mean)
                        kept = np.isin(np.arange(mocap.shape[1]), columns)
                        X_fit, X_eval = harmonic_sequence(mocap[train] * kept), harmonic_sequence(kinect[test] * kept)
                    else:
                        X_fit, X_eval = mocap[train].to_numpy()[:, columns], kinect[test].to_numpy()[:, columns]
                    if isinstance(classifier, keras.Model):
                        classifier.set_weights(initial_weights[name])  # not the weights learned in the previous fold
                        classifier.fit(X_fit, y_fold_train, epochs=30, batch_size=32, verbose=0)
                        probabilities = classifier.predict(X_eval, verbose=0)
                        preds = probabilities.argmax(axis=1)
                        claims = verification_scores(classifier, X_fit, y_fold_train, X_eval, probabilities)
                    else:
                        preds = classifier.fit(X_fit, y_fold_train).predict(X_eval)
                        claims = verification_scores(classifier, X_fit, y_fold_train, X_eval)
                    eer = verification.add(dataset, name, *claims, y_fold_test)
                    scores[name].append(balanced_accuracy_score(y_fold_test, preds))
                    fold_rows.append(fold_record(PIPELINE, pose_model, dataset, percent, fold_index, rskf, name, y_fold_test, preds,
                                                 mocap.columns[columns], recordings[train_recordings],
                                                 recordings[test_recordings], people, eer))

            print(f"{dataset}: train source {mocap.shape}, test source {kinect.shape}, sequences {mocap_sequences.shape} / "
                  f"{kinect_sequences.shape}, {len(recordings)} recordings, {len(set(people))} people")
            for name, s in scores.items():
                print(f"  {name:4} balanced accuracy {np.mean(s):.3f} +- {np.std(s):.3f} ({len(s)} folds)")

            results[dataset] = scores
            chance[dataset.split(", ")[0]] = 1 / len(np.unique(people))  # the same people in every scenario of a data type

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
