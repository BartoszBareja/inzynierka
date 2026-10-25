import os
import re
import numpy as np
import pandas as pd


def load_folder(folder):
    data = []
    labels = []

    for file in os.listdir(folder):
        match = re.search(r"person_?(\d+)", file)
        if match is None or not file.endswith(".csv") or file.endswith("_depth.csv"):
            continue

        label = int(match.group(1)) - 1

        table = pd.read_csv(os.path.join(folder, file))
        table = table.drop(columns=["Frame", "Time"])
        table = table.dropna()

        data.append(table.to_numpy())
        labels.append(np.full(len(table), label))

    return np.concatenate(data), np.concatenate(labels)

def load_takes_folder(folder, take):
    data = []
    labels = []
    for file in os.listdir(folder):
        person = re.search(r"person_?(\d+)", file)
        take_match = re.search(r"take_?(\d+)", file)
        if person is None or take_match is None or not file.endswith(".csv") or file.endswith("_depth.csv"):
            continue
        if int(take_match.group(1)) != take:
            continue


        table = pd.read_csv(os.path.join(folder, file))
        table = table.drop(columns=["Frame", "Time"])
        table = table.dropna()

        data.append(table.to_numpy())
        labels.append(np.full(len(table), int(person.group(1)) - 1))

    return np.concatenate(data), np.concatenate(labels)

def load_takes_files(train_folder, test_folder):
    train_data, train_labels = load_takes_folder(train_folder,2)
    test_data, test_labels = load_takes_folder(test_folder,1)

    return train_data, train_labels, test_data, test_labels

def load_files(train_folder, test_folder):
    train_data, train_labels = load_folder(train_folder)
    test_data, test_labels = load_folder(test_folder)

    return train_data, train_labels, test_data, test_labels


def load_sequences_folder(folder, windows_size, step, downsample):
    data = []
    labels = []

    for file in os.listdir(folder):
        match = re.search(r"person_?(\d+)", file)
        if match is None or not file.endswith(".csv") or file.endswith("_depth.csv"):
            continue

        label = int(match.group(1)) - 1

        table = pd.read_csv(os.path.join(folder, file))

        # rows of one frame are repeated once per projection angle
        projections = (table["Frame"] == table["Frame"].iloc[0]).sum()

        for p in range(projections):
            projection = table.iloc[p::projections].iloc[::downsample].dropna()
            frames = projection["Frame"].to_numpy()
            values = projection.drop(columns=["Frame", "Time"]).to_numpy()

            for start in range(0, len(projection) - windows_size + 1, step):
                # use only windows without missing frames
                if np.all(np.diff(frames[start:start + windows_size]) == downsample):
                    data.append(values[start:start + windows_size])
                    labels.append(label)

    return np.array(data), np.array(labels)

def load_sequences(train_folder, test_folder, windows_size, train_step, test_step, train_downsample, test_downsample):
    train_data, train_labels = load_sequences_folder(train_folder, windows_size, train_step, train_downsample)
    test_data, test_labels = load_sequences_folder(test_folder, windows_size, test_step, test_downsample)

    return train_data, train_labels, test_data, test_labels
