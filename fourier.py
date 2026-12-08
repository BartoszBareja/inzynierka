import os

import numpy as np
import pandas as pd
from scipy import fft

## Fourier: the time course of every feature of one recording split into harmonics of the stride frequency.
##   spectrum            (frames, features) -> frequencies, complex spectrum (mean removed, Hann window, zero padding)
##   stride_frequency    f0: peak of the summed power of the hip and knee angles in the band of walking
##   harmonics           one recording -> f0, DC (mean), amplitude of k * f0 (k = 1..K) and its phase relative to the
##                       left hip angle at f0 (as cos, sin, so the classifier does not see the jump -pi -> pi)
##   harmonics_from_file / harmonics_from_folder   the same on angles files (data_prepare.get_all_angles_and_proportions)
## Defaults as in the FFT test (session of 2026-11): 30 fps, padding to 2048 samples, band 0.6-1.5 Hz, K = 4.
## Result of that test: the amplitudes do not carry over between kinect and mocap (mocap -> kinect 0.10-0.25),
## within one source 0.8-0.94, always below the medians.

FS = 30.0
NPAD = 2048
BAND = (0.6, 1.5)  # Hz, the stride (one cycle of one leg) of normal walking
REFERENCE = ["left_hip_angle", "right_hip_angle", "left_knee_angle", "right_knee_angle"]
PHASE_REFERENCE = "left_hip_angle"
ID_COLUMNS = ["Frame", "Time", "Cycle", "Percent"]


def spectrum(signal, fs=FS, npad=NPAD):
    # (frames, features) -> (frequencies (npad // 2 + 1), spectrum (npad // 2 + 1, features)), every column without its
    # mean, Hann window, zero padded to npad (finer frequency grid for the short recordings), scaled so the absolute
    # value at a frequency is the amplitude of a sine of that frequency
    signal = np.asarray(signal, dtype=float)
    signal = signal - signal.mean(0)
    window = np.hanning(len(signal))[:, None]
    S = fft.rfft(signal * window, n=npad, axis=0) / window.sum() * 2
    return fft.rfftfreq(npad, 1 / fs), S


def stride_frequency(frequencies, S, columns, reference=REFERENCE, band=BAND):
    # f0 = frequency with the largest summed power of the reference features within the band
    inside = (frequencies >= band[0]) & (frequencies <= band[1])
    power = (np.abs(S[:, [list(columns).index(c) for c in reference]]) ** 2).sum(1)
    return frequencies[inside][np.argmax(power[inside])]


def harmonics(table, k_max=4, fs=FS, npad=NPAD, reference=REFERENCE, phase_reference=PHASE_REFERENCE, band=BAND):
    # DataFrame (frames, features) of one recording, without gaps -> dict:
    #   f0, dc_<feature>, amp<k>_<feature>, cos<k>_<feature>, sin<k>_<feature> for k = 1..k_max
    # phase of k * f0 relative to k * (phase of phase_reference at f0): the same for every recording of a person
    # whatever moment of the stride the recording starts at
    table = table.drop(columns=ID_COLUMNS, errors="ignore")
    columns = list(table.columns)
    frequencies, S = spectrum(table.to_numpy(float), fs, npad)
    f0 = stride_frequency(frequencies, S, columns, reference, band)
    phase0 = np.angle(S[np.argmin(np.abs(frequencies - f0)), columns.index(phase_reference)])
    out = {"f0": f0}
    out.update({f"dc_{c}": table[c].mean() for c in columns})
    for k in range(1, k_max + 1):
        b = np.argmin(np.abs(frequencies - k * f0))
        for j, c in enumerate(columns):
            out[f"amp{k}_{c}"] = np.abs(S[b, j])
            d = np.angle(S[b, j]) - k * phase0
            out[f"cos{k}_{c}"], out[f"sin{k}_{c}"] = np.cos(d), np.sin(d)
    return out


def harmonics_from_file(path, **kwargs):
    # angles file -> harmonics (dict) + "length" (s); rows with nan are dropped first (the FFT needs every sample)
    table = pd.read_csv(path).dropna()
    out = harmonics(table, **kwargs)
    out["length"] = len(table) / kwargs.get("fs", FS)
    return out


def harmonics_from_folder(folder, **kwargs):
    # folder of angles files -> DataFrame (recordings, harmonics), indexed by the file name without .csv
    return pd.DataFrame({name[:-4]: harmonics_from_file(os.path.join(folder, name), **kwargs)
                         for name in sorted(os.listdir(folder)) if name.endswith(".csv")}).T


def feature_names(features, k=(1, 2, 3, 4), amplitudes=True, phases=False, dc=False):
    # column names of a feature set, e.g. feature_names(FEATURES, k=(1, 2)) -> amp1_<f>..., amp2_<f>...
    names = [f"dc_{f}" for f in features] if dc else []
    if amplitudes:
        names += [f"amp{i}_{f}" for i in k for f in features]
    if phases:
        names += [f"{t}{i}_{f}" for i in k for f in features for t in ("cos", "sin")]
    return names
