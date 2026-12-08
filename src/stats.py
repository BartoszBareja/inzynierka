import os
import textwrap

import numpy as np
import pandas as pd
import pingouin as pg
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import NullFormatter
from matplotlib.transforms import Bbox

from sklearn.metrics import balanced_accuracy_score, roc_curve, auc
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from load_files import load_angles


## ----- Polish names of the features and of the data types (titles of the plots) -----

# joint / segment: (short name, genitive), side: (short, genitive of the masculine / neuter noun)
JOINTS = {"elbow": ("łokieć", "łokcia"), "shoulder": ("bark", "barku"), "hip": ("biodro", "biodra"),
          "knee": ("kolano", "kolana")}
SEGMENTS = {"tibia": ("podudzie", "podudzia"), "thigh": ("udo", "uda"), "arm": ("ramię", "ramienia"),
            "hand": ("przedramię", "przedramienia"), "torso": ("tułów", "tułowia")}
SIDES = {"left": ("L", "lewego"), "right": ("P", "prawego")}
HEIGHTS = {"shoulder_height": "wysokość barków", "hip_height": "wysokość bioder"}


def _split(feature):
    # "sin1_left_elbow_angle" -> ("sin1", "left", "elbow", True)
    parts = feature.split("_")
    side = next(i for i, part in enumerate(parts) if part in SIDES)
    harmonic = "_".join(parts[:side])
    rest = parts[side + 1:]
    angle = rest[-1] == "angle"
    return harmonic, parts[side], "_".join(rest[:-1] if angle else rest), angle


def feature_label(feature):
    # short label for the plots with many features: left_elbow_angle -> łokieć L, sin1_left_thigh -> sin1 udo L
    if feature in HEIGHTS:
        return HEIGHTS[feature]
    harmonic, side, name, _ = _split(feature)
    short = {**JOINTS, **SEGMENTS}.get(name, (name,))[0]
    return " ".join(p for p in (harmonic, short, SIDES[side][0]) if p)


def feature_name(feature):
    # full name: left_elbow_angle -> kąt lewego łokcia, left_thigh -> długość lewego uda,
    # amp1_left_elbow_angle -> amplituda 1. harmonicznej: kąt lewego łokcia
    if feature in HEIGHTS:
        return HEIGHTS[feature]
    harmonic, side, name, angle = _split(feature)
    if angle:
        base = f"kąt {SIDES[side][1]} {JOINTS.get(name, (name, name))[1]}"
    elif name == "torso":  # the side of the torso, not a left torso
        base = f"długość {'lewej' if side == 'left' else 'prawej'} strony tułowia"
    else:
        base = f"długość {SIDES[side][1]} {SEGMENTS.get(name, (name, name))[1]}"
    if not harmonic:
        return base
    kind, k = harmonic.rstrip("0123456789"), harmonic[len(harmonic.rstrip("0123456789")):]
    what = {"dc": "wartość średnia w cyklu", "amp": f"amplituda {k}. harmonicznej",
            "cos": f"cosinus fazy {k}. harmonicznej", "sin": f"sinus fazy {k}. harmonicznej"}[kind]
    return f"{what}: {base}"


def feature_unit(feature):
    # unit of the feature as it is in the data: angles in degrees, segments and heights in torso lengths, phases none
    if feature.startswith(("cos", "sin")):
        return ""
    return "°" if feature.endswith("_angle") else "długości tułowia"


LATE = ", late fusion"  # end of the name of a data type with late fusion (pipeline_fusion_extended)


NORMALIZATIONS = {"raw": ("surowych", "surowe"), "normalized": ("znormalizowanych", "znormalizowane"),
                  "standardized": ("standaryzowanych", "standaryzowane")}  # body pipelines: name, file name


def _data_type_parts(data_type):
    # "<level>, [<statistic>, ][<normalization>, ]<features>" (any part may be missing) -> (level, statistic, features,
    # normalization); normalization (NORMALIZATIONS) without a statistic: the rows themselves (pipeline_body), without
    # both: medians (the old pipeline_body)
    special = {"angles": ("frame", None, "angles"), "angles from cycles": ("cycle", None, "angles"),
               "fft": ("cycle", "harmonics", "angles"), "skeleton": ("frame", None, "points"),
               "skeleton from cycles": ("cycle", None, "points")}
    if data_type in special:
        return (*special[data_type], None)
    parts = data_type.removesuffix(LATE).split(", ")
    normalization = next((p for p in parts[1:] if p in NORMALIZATIONS), None)
    parts = [p for p in parts if p not in NORMALIZATIONS]
    level = parts[0]
    if len(parts) > 1 and parts[1] in ("medians", "means"):
        statistic = parts[1]
    else:
        statistic = None if normalization else "medians"
    features = parts[-1] if len(parts) > 1 and parts[-1] not in ("medians", "means") else "angles"
    return level, statistic, features, normalization


def data_type_name(data_type, case="locative"):
    # Polish description of a data type of the pipelines, e.g. "recording, medians" ->
    # locative: "medianach kątów z nagrań" (Wyniki identyfikacji na ...), genitive: "median kątów z nagrań" (dla ...);
    # a normalization goes before the features: "medianach znormalizowanych segmentów z nagrań"
    level, statistic, features, normalization = _data_type_parts(data_type)
    features = {"angles": "kątów", "segments": "segmentów", "segments + heights": "segmentów i wysokości",
                "angles + segments": "kątów i segmentów", "angles + heights": "kątów i wysokości",
                "angles + segments + heights": "kątów, segmentów i wysokości", "points": "punktów"}.get(features, features)
    level = {"frame": "klatek", "cycle": "cykli", "recording": "nagrań"}[level]
    prefix = f"{NORMALIZATIONS[normalization][0]} " if normalization else ""
    statistic = {None: (None, None), "medians": ("medianach", "median"), "means": ("średnich", "średnich"),
                 "harmonics": ("harmonicznych", "harmonicznych")}[statistic][case == "genitive"]
    late = ", fuzja późna" if data_type.endswith(LATE) else ""
    if statistic is None:  # the features themselves: "kątach z klatek" / "kątów z klatek"
        if case == "locative":
            features = {"kątów": "kątach", "punktów": "punktach", "segmentów": "segmentach",
                        "segmentów i wysokości": "segmentach i wysokościach"}.get(features, features)
        return f"{prefix}{features} z {level}{late}"
    return f"{statistic} {prefix}{features} z {level}{late}"


def data_type_short(data_type):
    # short Polish name, used in the file names: "recording, medians" -> "nagrania, mediany"
    words = {"angles": "klatki", "angles from cycles": "cykle", "fft": "harmoniczne", "skeleton": "szkielet",
             "skeleton from cycles": "szkielet z cykli", "recording": "nagrania",
             "cycle": "cykle", "frame": "klatki", "medians": "mediany", "means": "średnie", "segments": "segmenty",
             "segments + heights": "segmenty i wysokości", "angles + segments": "kąty i segmenty",
             "angles + heights": "kąty i wysokości", "angles + segments + heights": "kąty, segmenty i wysokości"}
    words |= {name: short for name, (_, short) in NORMALIZATIONS.items()}
    if data_type in words:
        return words[data_type]
    late = ", fuzja późna" if data_type.endswith(LATE) else ""
    return ", ".join(words.get(part, part) for part in data_type.removesuffix(LATE).split(", ")) + late


POSE_MODEL_TITLES = {"rtmpose": "RTMPose", "vitpose": "ViTPose", "vitpose_plus": "ViTPose+", "sapiens2": "Sapiens2"}


def _model_title(pose_model, variant=None):
    # " (RTMPose)" for a title, "" without a model; variant: (title text, file text) of a variant of the experiment,
    # e.g. ("rzut mocapu 30°", "kat30") -> " (RTMPose, rzut mocapu 30°)"
    parts = ([POSE_MODEL_TITLES.get(pose_model, pose_model)] if pose_model else []) + ([variant[0]] if variant else [])
    return f" ({', '.join(parts)})" if parts else ""


def _model_file(pose_model, variant=None):
    # "_rtmpose" (+ "_<variant file text>") for a file name, "" without a model
    return (f"_{pose_model}" if pose_model else "") + (f"_{variant[1]}" if variant else "")


def _file_name(text):
    return text.replace(", ", "_").replace(" ", "_")


def get_bland_altman_plot(mocap, kinect, feature, data_type, path, unit=None, pose_model=None):
    # mocap, kinect: values of one feature for the same recordings in the same order; data_type as in the pipelines;
    # unit=None: the unit of the feature (feature_unit); the plot of pingouin with Polish texts, saved to path;
    # the dots coloured per person when the index holds the recording names (personXX_takeYY)
    unit = feature_unit(feature) if unit is None else unit
    unit = f" [{unit}]" if unit else ""
    fig, ax = plt.subplots()
    pg.plot_blandaltman(mocap, kinect, ax=ax)
    # every person its own colour of the dots (the person from the recording name of the index, e.g. person04_take02),
    # the same person = the same colour in every plot (tab20, person 1 -> colour 1); no legend (described in the text)
    people = pd.Index(mocap.index).astype(str).str.extract(r"person_?(\d+)", expand=False)
    if people.notna().all() and ax.collections:
        people = people.astype(int).to_numpy()
        dots = ax.collections[0]
        dots.remove()  # the dots of pingouin, drawn again per person
        mean = (np.asarray(mocap, float) + np.asarray(kinect, float)) / 2
        diff = np.asarray(mocap, float) - np.asarray(kinect, float)
        colours = plt.get_cmap("tab20")
        for person in np.unique(people):
            chosen = people == person
            ax.scatter(mean[chosen], diff[chosen], s=60, color=colours((person - 1) % 20), edgecolors="white",
                       linewidths=0.6, zorder=3)
    for text in ax.texts:  # Mean, +1.96×SD, −1.96×SD and the values
        text.set_text(text.get_text().replace("Mean", "Średnia").replace("1.96", "1,96"))
        text.set_fontsize(12)
    name = feature_name(feature)
    model = f", {POSE_MODEL_TITLES.get(pose_model, pose_model)}" if pose_model else ""
    ax.set_title(f"{name[0].upper()}{name[1:]}\n({data_type_name(data_type, 'genitive')}{model})", fontsize=15)
    ax.set_xlabel(f"Średnia z mocapu i Kinecta{unit}", fontsize=13)
    ax.set_ylabel(f"Różnica mocap − Kinect{unit}", fontsize=13)
    ax.tick_params(labelsize=12)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def get_fisher_for_features(X, y):
    names = X.columns if isinstance(X, pd.DataFrame) else [f"feature_{i}" for i in range(X.shape[1])]
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    classes = {c: X[y == c] for c in np.unique(y)}

    mean = np.mean(X, axis=0)
    means = np.zeros(X.shape[1])  # between classes: spread of the class means around the overall mean
    vars = np.zeros(X.shape[1])   # within classes: spread of the rows around their class mean
    for c in classes:
        Xc = classes[c]
        means += (np.mean(Xc, axis=0) - mean) ** 2  # (m_k - m)^2
        vars += np.var(Xc, axis=0)                  # v_k

    return pd.Series(means / vars, index=names, name="fisher").sort_values(ascending=False)


def get_icc_for_features(mocap, kinect):
    m = mocap.groupby(level=0).median().assign(source="mocap")
    k = kinect.groupby(level=0).median().assign(source="kinect")
    both = pd.concat([m, k]).rename_axis("recording").reset_index()

    icc = {}
    for feature in mocap.columns:
        result = pg.intraclass_corr(data=both, targets="recording", raters="source",
                                    ratings=feature, nan_policy="omit")
        icc[feature] = result.set_index("Type").loc["ICC(A,1)", "ICC"]
    return pd.Series(icc, name="icc").sort_values(ascending=False)


## ----- results of every fold, for the later analysis -----

def fold_record(pipeline, pose_model, dataset, percent, fold_index, cv, classifier, y_true, y_pred, features,
                train_recordings, test_recordings, people, eer=None):
    # one row of the results file: everything about one classifier in one fold
    # dataset: "<data type>, <scenario>"; fold_index: number of the fold in cv.split (cv: RepeatedStratifiedKFold);
    # features: names of the features used; people: person of every recording of the data set (for the chance level)
    data_type, scenario = dataset.rsplit(", ", 1)
    folds = cv.get_n_splits() // cv.n_repeats
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "pipeline": pipeline, "pose_model": pose_model, "data_type": data_type, "scenario": scenario,
        "classifier": classifier, "icc_percent": percent, "repeat": fold_index // folds, "fold": fold_index % folds,
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred), "accuracy": float(np.mean(y_true == y_pred)),
        "eer": eer,  # verification (Verification.add) of this fold
        "n_people": len(np.unique(people)), "chance": 1 / len(np.unique(people)),
        "n_features": len(features), "n_train_recordings": len(train_recordings),
        "n_test_recordings": len(test_recordings), "n_test_samples": len(y_true),
        "features": ";".join(map(str, features)),
        "train_recordings": ";".join(map(str, train_recordings)), "test_recordings": ";".join(map(str, test_recordings)),
        "y_true": ";".join(map(str, y_true)), "y_pred": ";".join(map(str, y_pred)),  # labels = person - 1
    }


def save_folds(rows, path):
    # rows of fold_record -> csv (overwritten: the whole run so far)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def feature_count(features, percent):
    # number of features in the percent of them, rounded up (at least 1)
    return max(1, -(-features * percent // 100))


class ICCSelection:
    # choice of the features with the highest ICC inside a fold
    # raw: {data type: (mocap, kinect)}, not standardized DataFrames (rows, features) indexed by the recording
    def __init__(self, raw):
        self.raw = raw
        self.rankings = {}  # the same for every percent and scenario: computed once per data type and fold

    def columns(self, dataset, train_recordings, percent):
        # dataset: "<data type>, <scenario>"; -> positions of the chosen columns, in the order of the table
        data_type = dataset.rsplit(", ", 1)[0]
        mocap, kinect = self.raw[data_type]
        count = feature_count(mocap.shape[1], percent)
        if count == mocap.shape[1]:
            return np.arange(count)
        key = data_type, tuple(train_recordings)
        if key not in self.rankings:  # only the training recordings, of both sources, without the labels
            icc = get_icc_for_features(mocap[mocap.index.isin(train_recordings)],
                                       kinect[kinect.index.isin(train_recordings)])
            self.rankings[key] = mocap.columns.get_indexer(icc.index)
        return np.sort(self.rankings[key][:count])

    def features(self, dataset):
        return self.raw[dataset.rsplit(", ", 1)[0]][0].shape[1]

    def ranking(self, dataset, train_recordings):
        # positions of all the columns, the highest ICC first (only the training recordings)
        data_type = dataset.rsplit(", ", 1)[0]
        key = data_type, tuple(train_recordings)
        if key not in self.rankings:
            mocap, kinect = self.raw[data_type]
            icc = get_icc_for_features(mocap[mocap.index.isin(train_recordings)],
                                       kinect[kinect.index.isin(train_recordings)])
            self.rankings[key] = mocap.columns.get_indexer(icc.index)
        return self.rankings[key]


def run_icc_check(run, icc_selection, percents=range(10, 101, 10), seed=42):
    # run(percent) -> results, chance as in the pipelines; icc_selection: ICCSelection
    # -> DataFrame: for every data set ("<data type>, <scenario>") and classifier, and for the mean of the classifiers,
    # the number of features with the highest mean balanced accuracy of the folds (a tie: fewer features)
    import keras  # here: KERAS_BACKEND has to be set by the pipeline before
    rows = []
    for percent in percents:
        print(f"----- {percent} % of the features with the highest ICC -----")
        keras.utils.set_random_seed(seed)  # the percents compared without a different seed of the networks
        results, _ = run(percent)
        for dataset, scores in results.items():
            count = feature_count(icc_selection.features(dataset), percent)
            means = {name: np.mean(s) for name, s in scores.items()}
            means["mean of classifiers"] = np.mean(list(means.values()))
            rows += [(dataset, name, percent, count, value) for name, value in means.items()]
    table = pd.DataFrame(rows, columns=["dataset", "classifier", "percent", "features", "balanced accuracy"])

    best = table.loc[table.groupby(["dataset", "classifier"], sort=False)["balanced accuracy"].idxmax()]
    everything = table[table["percent"] == 100].set_index(["dataset", "classifier"])["balanced accuracy"]
    best = best.set_index(["dataset", "classifier"])
    best["all features"] = everything
    with pd.option_context("display.width", 250, "display.max_rows", None, "display.max_columns", None,
                           "display.max_colwidth", None):
        print("\nbalanced accuracy, mean of the classifiers:")
        mean = table[table["classifier"] == "mean of classifiers"]
        print(mean.pivot(index="dataset", columns="percent", values="balanced accuracy").loc[mean["dataset"].unique()].round(3))
        print("\nbest number of features:")
        print(best.round(3))
    return best


def get_icc_fisher_plot(icc, fisher_mocap, fisher_kinect, data_type, pose_model=None):
    # icc, fisher_mocap, fisher_kinect: Series indexed by the feature (any order); data_type as in the pipelines
    # x = ICC between the sources, y = Fisher (log); every feature = its mocap and Kinect points joined by a line
    label = feature_label
    title = (f"Zgodność (ICC) i rozróżnialność osób (Fisher)\n"
             f"dla {data_type_name(data_type, 'genitive')}{_model_title(pose_model)}")

    features = icc.index
    m, k = fisher_mocap[features], fisher_kinect[features]  # the same order as icc

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.axvline(0.5, linestyle="--", linewidth=1, color="gray", zorder=1)
    ax.vlines(icc, np.minimum(m, k), np.maximum(m, k), color="lightgray", linewidth=1.2, zorder=1)
    ax.scatter(icc, m, color="C0", label="F mocap", zorder=2)
    ax.scatter(icc, k, color="C1", label="F Kinect", zorder=2)
    ax.set(title=title, xlabel="ICC (mocap vs Kinect)", ylabel="współczynnik Fishera", yscale="log")
    ax.margins(x=0.12)  # room for the labels
    ax.set_ylim(top=max(1, ax.get_ylim()[1]))
    ax.yaxis.set_minor_formatter(NullFormatter())  # only the powers of 10
    ax.spines[["top", "right"]].set_visible(False)
    # under the plot, so it never covers the points
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)

    # labels at the mocap points (after the limits are set): the first position that covers no point and no other
    # label, right above the point if it is free, else further away with a thin line to the point
    offsets = [(4, 3, "left"), (-4, 3, "right"), (4, -10, "left"), (-4, -10, "right")]
    offsets += [(side * dx, dy, "left" if side > 0 else "right") for d in range(12, 121, 6)
                for dx, dy in ((12, d), (12, -d), (30, d), (30, -d), (60, d), (60, -d)) for side in (1, -1)]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points = ax.transData.transform([*zip(icc, m), *zip(icc, k)])
    radius = 3 * fig.dpi / 72  # of the scatter marker
    taken = [Bbox.from_bounds(x - radius, y - radius, 2 * radius, 2 * radius) for x, y in points]
    for feature in features:
        for dx, dy, ha in offsets:
            text = ax.annotate(label(feature), (icc[feature], m[feature]), xytext=(dx, dy), ha=ha,
                               textcoords="offset points", fontsize=8, zorder=1.5,
                               bbox=dict(facecolor="white", edgecolor="none", pad=0.5),  # over the lines
                               arrowprops=dict(arrowstyle="-", color="gray", linewidth=0.5, shrinkA=0)
                               if abs(dx) > 4 else None)
            text.update_positions(renderer)
            box = Text.get_window_extent(text, renderer)
            inside = ax.bbox.y0 < box.y0 and box.y1 < ax.bbox.y1 and ax.bbox.x0 < box.x0
            if inside and not any(box.overlaps(other) for other in taken):
                break
            text.remove()
        else:  # no free position
            text = ax.annotate(label(feature), (icc[feature], m[feature]), xytext=(4, 3),
                               textcoords="offset points", fontsize=8, zorder=1.5)
            text.update_positions(renderer)
            box = Text.get_window_extent(text, renderer)
        taken.append(box)

    fig.savefig(f"icc_fisher_{_file_name(data_type_short(data_type))}{_model_file(pose_model)}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


SCENARIO_TITLES = {"kinect -> kinect": "Kinect → Kinect", "mocap -> mocap": "mocap → mocap",
                   "mocap -> kinect": "mocap → Kinect"}


## ----- verification: is the test sample the person it claims to be? -----
## Every test sample claims, one by one, every person the classifier learned: the claim of its own person is genuine,
## the others are impostors. score >= threshold -> accepted. FAR = impostors accepted, FRR = genuine rejected,
## EER = the error where FAR = FRR.

def verification_scores(classifier, X_fit, y_fit, X_eval, probabilities=None):
    # -> (scores: (samples, people) - the higher, the more the sample looks like the person; people: their labels)
    # keras: probabilities = its softmax output (the people not in y_fit are left out); KNN (1-NN): minus the distance
    # to the nearest training sample of the person; SVM: decision function; RF (and the others): predict_proba
    if probabilities is not None:
        people = np.unique(y_fit)
        return probabilities[:, people], people
    if isinstance(classifier, KNeighborsClassifier):
        people = np.unique(y_fit)
        scores = np.column_stack([-NearestNeighbors(n_neighbors=1).fit(X_fit[y_fit == p]).kneighbors(X_eval)[0][:, 0]
                                  for p in people])
        return scores, people
    if hasattr(classifier, "decision_function"):
        scores = classifier.decision_function(X_eval)
        if scores.ndim == 1:  # 2 people: the score of the second one
            scores = np.column_stack([-scores, scores])
        return scores, classifier.classes_
    return classifier.predict_proba(X_eval), classifier.classes_


def equal_error_rate(scores, genuine):
    # scores, genuine (bool) of every claim -> EER (FAR = FRR); nan when there is no genuine or no impostor claim
    if genuine.all() or not genuine.any():
        return np.nan
    far, tpr, _ = roc_curve(genuine, scores)
    frr = 1 - tpr
    i = np.argmin(np.abs(far - frr))
    return float((far[i] + frr[i]) / 2)


class Verification:
    # the claims of every classifier on every data set, from all the folds
    # keep=False (e.g. ICC_check): only the EER of the fold, nothing kept for the plots
    def __init__(self, keep=True):
        self.keep = keep
        self.claims = {}  # {dataset: {classifier: [(scores, genuine) of every fold]}}

    def add(self, dataset, classifier, scores, people, y_true):
        # scores, people: verification_scores; y_true: labels of the test samples -> EER of this fold
        genuine = (np.asarray(people)[None, :] == np.asarray(y_true)[:, None]).ravel()
        scores = np.asarray(scores, dtype=np.float32).ravel()
        if self.keep:
            self.claims.setdefault(dataset, {}).setdefault(classifier, []).append((scores, genuine))
        return equal_error_rate(scores, genuine)

    def pooled(self, dataset):
        # {classifier: (scores scaled to 0-1, genuine)} of all the folds together; the scaling (min-max of each
        # classifier) only puts the classifiers on one threshold axis, the EER and ROC stay the same
        out = {}
        for name, folds in self.claims[dataset].items():
            scores = np.concatenate([s for s, _ in folds])
            genuine = np.concatenate([g for _, g in folds])
            low, high = scores.min(), scores.max()
            out[name] = ((scores - low) / (high - low) if high > low else np.zeros_like(scores), genuine)
        return out


def get_verification_plots(verification, pose_model=None, variant=None):
    # for every data set ("<data type>, <scenario>") of the Verification two files, a line per classifier:
    #   far_frr_<data type>_<scenario>[_<model>].png: FAR (solid) and FRR (dashed) against the threshold, EER marked
    #   roc_<data type>_<scenario>[_<model>].png: ROC (accepted genuine against accepted impostors), EER and AUC
    thresholds = np.linspace(0, 1, 501)
    for dataset in verification.claims:
        data_type, scenario = dataset.rsplit(", ", 1)
        model = _model_title(pose_model, variant)[2:-1]  # "RTMPose, rzut mocapu 30°"
        model = f", {model}" if model else ""
        where = (f"{textwrap.fill(data_type_name(data_type, 'genitive'), 60)}\n"
                 f"({SCENARIO_TITLES.get(scenario, scenario)}{model})")
        file_end = (f"{_file_name(data_type_short(data_type))}_{scenario.replace(' -> ', '_')}"
                    f"{_model_file(pose_model, variant)}.png")
        pooled = verification.pooled(dataset)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for i, (name, (scores, genuine)) in enumerate(pooled.items()):
            impostor, real = np.sort(scores[~genuine]), np.sort(scores[genuine])
            far = 1 - np.searchsorted(impostor, thresholds, side="left") / max(len(impostor), 1)  # impostor >= t
            frr = np.searchsorted(real, thresholds, side="left") / max(len(real), 1)  # genuine < t
            j = np.argmin(np.abs(far - frr))
            eer = (far[j] + frr[j]) / 2
            label = "kNN" if name == "KNN" else name
            ax.plot(thresholds, far, color=f"C{i}", linewidth=1.6, label=f"{label} FAR")
            ax.plot(thresholds, frr, color=f"C{i}", linewidth=1.6, linestyle="--", label=f"{label} FRR")
            ax.axhline(eer, color=f"C{i}", linewidth=0.8, linestyle=":")
            ax.plot(thresholds[j], eer, "o", color=f"C{i}", markersize=5, label=f"{label} EER = {eer:.3f}")
        ax.set(title=f"Weryfikacja: FAR i FRR względem progu dla\n{where}",
               xlabel="próg (wynik klasyfikatora przeskalowany do 0–1)", ylabel="współczynnik błędu",
               xlim=(0, 1), ylim=(0, 1.02))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
        fig.savefig(f"far_frr_{file_end}", bbox_inches="tight", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.5, 5))
        for i, (name, (scores, genuine)) in enumerate(pooled.items()):
            far, tpr, _ = roc_curve(genuine, scores)
            eer = equal_error_rate(scores, genuine)
            label = "kNN" if name == "KNN" else name
            ax.plot(far, tpr, color=f"C{i}", linewidth=1.6, label=f"{label} (EER = {eer:.3f}, AUC = {auc(far, tpr):.3f})")
            ax.plot(eer, 1 - eer, "o", color=f"C{i}", markersize=5)
        ax.plot([0, 1], [0, 1], color="gray", linewidth=0.8, linestyle=":")
        ax.plot([0, 1], [1, 0], color="black", linewidth=0.8, linestyle="--", label="FAR = FRR")
        ax.set(title=f"Weryfikacja: krzywa ROC dla\n{where}",
               xlabel="FAR (zaakceptowani podszywający się)", ylabel="1 − FRR (zaakceptowani prawdziwi)",
               xlim=(0, 1), ylim=(0, 1.01), aspect="equal")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", fontsize=8)
        fig.savefig(f"roc_{file_end}", bbox_inches="tight", dpi=200)
        plt.close(fig)


def get_output_barplot(results, chance, pose_model=None, variant=None):
    # results: {"<data type>, <scenario>": {classifier: [balanced accuracy of every fold]}}, the names as in the
    # datasets of pipelines/pipeline_angles.py; chance: {data type: chance level}
    # a separate plot (file) per data type, one group of bars per scenario, one color per classifier
    # bar = mean of the folds, whiskers = +- standard deviation of the folds, dashed line = chance level
    scenarios = SCENARIO_TITLES

    for data_type, level in chance.items():
        title = textwrap.fill(f"Wyniki identyfikacji na {data_type_name(data_type)}{_model_title(pose_model, variant)}", 55)  # long ones: 2 lines
        groups = [results[f"{data_type}, {scenario}"] for scenario in scenarios]
        classifiers = list(groups[0])
        width = 0.75 / len(classifiers)

        fig, ax = plt.subplots(figsize=(6, 4))
        for i, name in enumerate(classifiers):
            x = np.arange(len(groups)) + (i - (len(classifiers) - 1) / 2) * width
            ax.bar(x, [np.mean(g[name]) for g in groups], yerr=[np.std(g[name]) for g in groups], width=width,
                   capsize=2, color=f"C{i}", label="kNN" if name == "KNN" else name)
        ax.axhline(level, linestyle="--", linewidth=1.2, color="black", label="poziom losowy")

        ax.set(title=title, ylabel="zbalansowana dokładność", yticks=np.arange(0, 1.01, 0.2))
        ax.set_ylim(0, max(1.0, ax.get_ylim()[1]))  # a whisker may go above 1
        ax.set_xticks(range(len(groups)), scenarios.values())
        ax.spines[["top", "right"]].set_visible(False)
        # under the plot, so it never covers the bars
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)

        fig.savefig(f"output_barplot_{_file_name(data_type_short(data_type))}{_model_file(pose_model, variant)}.png", bbox_inches="tight", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    mocap_angles, y_mocap_angles = load_angles("processed_files/users_files_mocap")
    kinect_angles, y_kinect_angles = load_angles("processed_files/users_files_kinect")

    print("Fisher")
    print(get_fisher_for_features(mocap_angles, y_mocap_angles))

    print("ICC")
    print(get_icc_for_features(mocap_angles, kinect_angles))