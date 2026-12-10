"""Dataset 3 (Stress-Predict) wrist windows and per-subject z-scored features.

Source: Stress-Predict Dataset (Iqbal et al., Sensors 22:8135, 2022; MIT licence),
https://github.com/italha-d/Stress-Predict-Dataset

Usage::

    python -m calm.features_spd --root DIR --out data/processed/spd_wrist_features.csv

``DIR`` is the repository root, with ``Processed_data/`` and ``Raw_data/``; the latter
has one ``SXX/`` folder per participant (``ACC.csv`` 32 Hz, ``BVP.csv`` 64 Hz, ``EDA.csv`` 4 Hz, ``TEMP.csv``
4 Hz and ``tags_SXX.csv``). A signal file has the session start (unix time, UTC)
in row 1, the sampling rate in row 2 and then the samples; the tag file holds one
unix timestamp per button press.

Segments (t0 = session start, in seconds after t0). The task boundaries t1..t6 are
taken from the authors' processed labels (``Improved_All_Combined_hr_rsp_binary.csv``,
label 1 on [t1,t2], [t3,t4], [t5,t6]); for most participants they coincide with the
first six button-press tags, and for four (S06, S17, S18, S30) the tag files are
corrupted or offset. t7, the end of the last rest, is the seventh tag when it is valid
(within 2-10 min after t6), else t6 + 300 s:

* calm     = baseline [t0,t1], rest [t2,t3], rest [t4,t5], rest [t6,t7]
* engaged  = Stroop colour-word test [t1,t2] (cognitive load)
* strained = interview [t3,t4] (social-evaluative stress)
* hyperventilation [t5,t6] is not used (respiratory, not a cognitive-affective state).

The state mapping was fixed before any experiment was run on this dataset.

Subjects: S02-S35 (34). S01 is excluded: its tag file has a different layout and the
authors' processed labels do not include it.

Windows are 60 s long with a 15 s hop and must lie completely inside a segment.
The 17 features are those of :mod:`calm.features` (same code path as WESAD and
dataset 2), z-scored per subject, with NaN values set to the subject median first.
"""

import argparse
import gc
import os
import sys

import numpy as np
import pandas as pd
from scipy import signal

from calm.features import (ACC_HZ, BVP_HZ, EDA_HZ, FEATURE_NAMES, MIN_IBI_S, TEMP_HZ, WIN_S,
                           _bandpass, _lowpass, window_features, zscore_subject)
from calm.features_wdd import drop_incomplete_subjects, segment_windows

STATE_NAMES = {0: "calm", 1: "engaged", 2: "strained"}
# (condition, state, first tag index, last tag index); index 0 is the session start.
SEGMENTS = [
    ("baseline", 0, 0, 1),
    ("stroop", 1, 1, 2),
    ("rest1", 0, 2, 3),
    ("interview", 2, 3, 4),
    ("rest2", 0, 4, 5),
    ("rest3", 0, 6, 7),
]
EXCLUDED_SEGMENTS = {"hyperventilation": (5, 6)}
SUBJECTS = [f"S{i:02d}" for i in range(2, 36)]
EXCLUDED_SUBJECTS = {"S01": "different tag layout; not in the authors' processed labels"}


def read_signal(path):
    """Return (session start unix time, sampling rate, samples array)."""
    with open(path) as fh:
        start = float(fh.readline().split(",")[0])
        fs = float(fh.readline().split(",")[0])
    values = pd.read_csv(path, header=None, skiprows=2, dtype=float).to_numpy()
    if values.shape[1] == 1:
        values = values.ravel()
    return start, fs, values


def read_tags(path):
    with open(path) as fh:
        return np.array([float(line.split(",")[0]) for line in fh if line.strip()])


def label_boundaries(processed, pid, t_start):
    """t1..t6 (s after the session start) from the authors' binary stress labels."""
    q = processed[processed["Participant"] == pid].sort_values("Time(sec)")
    lab = q["Label"].to_numpy()
    t = q["Time(sec)"].to_numpy(dtype=float)
    change = np.flatnonzero(np.diff(lab)) + 1
    if len(change) != 6 or lab[0] != 0:
        raise ValueError(f"participant {pid}: expected 6 label changes, found {len(change)}")
    return t[change] - t_start


def task_marks(bounds, tag_s):
    """t1..t7 from the label boundaries and the tags."""
    t6 = bounds[5]
    later = [x for x in tag_s if 120.0 <= x - t6 <= 600.0]
    t7 = later[0] if later else t6 + 300.0
    return np.concatenate([bounds, [t7]])


def session_segments(sid, tag_s):
    """Labelled segments from t1..t7 (seconds after the session start)."""
    tag_s = np.asarray(tag_s, dtype=float)
    if len(tag_s) < 7:
        raise ValueError(f"{sid}: expected t1..t7, found {len(tag_s)}")
    if not np.all(np.diff(tag_s) > 0) or tag_s[0] <= 0:
        raise ValueError(f"{sid}: marks are not strictly increasing after the start")
    marks = np.concatenate([[0.0], tag_s])
    out = []
    for cond, state, k0, k1 in SEGMENTS:
        start_s, end_s = marks[k0], marks[k1]
        if end_s <= start_s:
            raise ValueError(f"{sid}: empty segment {cond}")
        out.append({"condition": cond, "state": state, "start_s": float(start_s),
                    "end_s": float(end_s)})
    return out


def subject_rows(sid, folder, processed):
    """Raw (un-normalised) feature rows of one participant."""
    starts, data = {}, {}
    for name in ("ACC", "BVP", "EDA", "TEMP"):
        start, fs, values = read_signal(os.path.join(folder, f"{name}.csv"))
        starts[name], data[name] = start, (fs, values)
    expected = {"ACC": ACC_HZ, "BVP": BVP_HZ, "EDA": EDA_HZ, "TEMP": TEMP_HZ}
    for name, (fs, _) in data.items():
        if fs != expected[name]:
            raise ValueError(f"{folder}: {name} sampling rate {fs}, expected {expected[name]}")
    if max(starts.values()) - min(starts.values()) > 1.0:
        raise ValueError(f"{folder}: signal start times differ: {starts}")
    t_start = starts["EDA"]
    tag_s = read_tags(os.path.join(folder, f"tags_{sid}.csv")) - t_start
    bounds = label_boundaries(processed, int(sid[1:]), t_start)
    segments = session_segments(sid, task_marks(bounds, tag_s))

    acc = np.asarray(data["ACC"][1], dtype=float).reshape(-1, 3)
    bvp = np.asarray(data["BVP"][1], dtype=float).ravel()
    eda = np.asarray(data["EDA"][1], dtype=float).ravel()
    temp = np.asarray(data["TEMP"][1], dtype=float).ravel()
    duration = min(len(acc) / ACC_HZ, len(bvp) / BVP_HZ, len(eda) / EDA_HZ, len(temp) / TEMP_HZ)
    if segments[-1]["end_s"] > duration:
        raise ValueError(f"{folder}: last used tag lies after the end of the recording")

    eda_lp = _lowpass(eda, EDA_HZ, 1.0)
    bvp_bp = _bandpass(bvp, BVP_HZ, 0.5, 4.0)
    peak_idx, _ = signal.find_peaks(bvp_bp, distance=int(np.ceil(MIN_IBI_S * BVP_HZ)))
    peak_t = peak_idx / BVP_HZ
    acc_mag_all = np.sqrt((acc ** 2).sum(axis=1))

    rows = []
    for cond, state, t0 in segment_windows(segments):
        e0, e1 = int(round(t0 * EDA_HZ)), int(round((t0 + WIN_S) * EDA_HZ))
        te0, te1 = int(round(t0 * TEMP_HZ)), int(round((t0 + WIN_S) * TEMP_HZ))
        a0, a1 = int(round(t0 * ACC_HZ)), int(round((t0 + WIN_S) * ACC_HZ))
        feats = window_features(t0, eda[e0:e1], eda_lp[e0:e1], temp[te0:te1],
                                acc[a0:a1], acc_mag_all[a0:a1], peak_t)
        rows.append([sid, "SESSION", t0, cond, state] + feats)
    del acc, bvp, eda, temp, eda_lp, bvp_bp, acc_mag_all
    gc.collect()
    return rows


def build_feature_table(root, subjects=SUBJECTS, verbose=True):
    processed = pd.read_csv(os.path.join(root, "Processed_data",
                                         "Improved_All_Combined_hr_rsp_binary.csv"))
    rows = []
    for sid in subjects:
        folder = os.path.join(root, "Raw_data", sid)
        if not os.path.isdir(folder):
            raise FileNotFoundError(folder)
        r = subject_rows(sid, folder, processed)
        rows.extend(r)
        if verbose:
            counts = pd.Series([x[4] for x in r]).value_counts().sort_index().to_dict()
            print(f"{sid}: {len(r)} windows, per state {counts}", flush=True)
    cols = ["subject", "session", "start_s", "condition", "state"] + FEATURE_NAMES
    raw = pd.DataFrame(rows, columns=cols)
    table, n_imputed = zscore_subject(raw)
    if verbose:
        print(f"NaN feature values imputed with subject median: {n_imputed}", flush=True)
    table, _ = drop_incomplete_subjects(table, verbose=verbose)
    return table.sort_values(["subject", "start_s"]).reset_index(drop=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True, help="the dataset's repository root")
    p.add_argument("--out", default="data/processed/spd_wrist_features.csv")
    args = p.parse_args(argv)
    table = build_feature_table(args.root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6g")
    print(f"wrote {len(table)} windows, {table['subject'].nunique()} subjects to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
