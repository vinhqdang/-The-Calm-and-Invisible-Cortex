"""Dataset 2 wrist windows and per-subject z-scored features.

Source: "Wearable Device Dataset from Induced Stress and Structured Exercise
Sessions" (PhysioNet, v1.0.1, Empatica E4, ODC-By),
https://physionet.org/content/wearable-device-dataset/1.0.1/

Usage::

    python -m calm.features_wdd --root DIR --out data/processed/wdd_wrist_features.csv

``DIR`` is the extracted ``Wearable_Dataset`` folder with ``STRESS/<sid>/`` and
``AEROBIC/<sid>/``. Each folder holds ``ACC.csv`` (32 Hz), ``BVP.csv`` (64 Hz),
``EDA.csv`` (4 Hz), ``TEMP.csv`` (4 Hz) and ``tags.csv``. A signal file has the
session start (UTC) in row 1, the sampling rate in row 2 and then the samples.
``tags.csv`` holds one UTC timestamp per button press.

Segments (tag indices are 1-based; t_k is seconds after the session start):

* STRESS version 1 (``S..``, 13 tags): calm = baseline [t1,t2], rest [t4,t5],
  rest [t6,t7]; strained = TMCT [t5,t6] and the speech/arithmetic block
  [t7,t12]. The Stroop segment [t3,t4] is not used.
* STRESS version 2 (``f..``, 9 tags): calm = baseline [t1,t2], rest [t3,t4],
  rest [t7,t8]; strained = TMCT [t2,t3]. The speech tasks [t4,t5], [t6,t7] and
  [t8,t9] are shorter than one window and are not used.
* AEROBIC (both versions): busy = [t1, t_last] (stationary cycling after warm-up).

Subjects: 16 version-1 and 12 version-2 participants (28). Excluded: S02
(duplicated data), S12 (no aerobic session), f07 (PPG/TEMP invalid), f14
(split recording, no aerobic session), f15-f18 (no aerobic session). For S11 the
aerobic session folder is ``S11_a``.

Windows are 60 s long with a 15 s hop, start-aligned within each segment, and
kept only when they lie completely inside that segment. The 17 features are the
ones of :mod:`calm.features` (same code path as WESAD), z-scored per subject over
both sessions together, with NaN values set to the subject median first.
"""

import argparse
import gc
import os
import sys

import numpy as np
import pandas as pd
from scipy import signal

from calm.features import (ACC_HZ, BVP_HZ, EDA_HZ, FEATURE_NAMES, HOP_S, MIN_IBI_S,
                           TEMP_HZ, WIN_S, _bandpass, _lowpass, window_features,
                           zscore_subject)

STATE_NAMES = {0: "calm", 1: "engaged", 2: "strained"}
CONDITION_NAMES = ("baseline", "rest1", "rest2", "tmct", "speech", "aerobic")

# (condition, state, first tag index, last tag index); last = -1 means the final tag.
SEGMENTS_STRESS_V1 = [
    ("baseline", 0, 1, 2),
    ("rest1", 0, 4, 5),
    ("rest2", 0, 6, 7),
    ("tmct", 2, 5, 6),
    ("speech", 2, 7, 12),
]
SEGMENTS_STRESS_V2 = [
    ("baseline", 0, 1, 2),
    ("rest1", 0, 3, 4),
    ("rest2", 0, 7, 8),
    ("tmct", 2, 2, 3),
]
SEGMENTS_AEROBIC = [
    ("aerobic", 1, 1, -1),
]
# Segments deliberately not used (documented for the record).
EXCLUDED_SEGMENTS = {
    "v1": {"stroop": (3, 4)},
    "v2": {"speech_1": (4, 5), "speech_2": (6, 7), "speech_3": (8, 9)},
}
EXPECTED_TAGS = {"v1": 13, "v2": 9}

V1_SUBJECTS = ["S01"] + [f"S{i:02d}" for i in range(3, 12)] + [f"S{i:02d}" for i in range(13, 19)]
V2_SUBJECTS = [f"f{i:02d}" for i in range(1, 7)] + [f"f{i:02d}" for i in range(8, 14)]
SUBJECTS = V1_SUBJECTS + V2_SUBJECTS
AEROBIC_FOLDER = {"S11": "S11_a"}
EXCLUDED_SUBJECTS = {
    "S02": "duplicated data",
    "S12": "no aerobic session",
    "f07": "PPG/TEMP invalid",
    "f14": "split recording, no aerobic session",
    "f15": "no aerobic session",
    "f16": "no aerobic session",
    "f17": "no aerobic session",
    "f18": "no aerobic session",
}


def version_of(sid):
    """Version 2 subjects have folder names starting with ``f``."""
    return "v2" if sid.startswith("f") else "v1"


def aerobic_folder(sid):
    return AEROBIC_FOLDER.get(sid, sid)


def segment_window_starts(start_s, end_s):
    """Start times (s) of 60 s windows with 15 s hop lying completely in [start_s, end_s]."""
    span = end_s - start_s
    if span < WIN_S - 1e-9:
        return np.empty(0)
    n = int(np.floor((span - WIN_S) / HOP_S + 1e-9)) + 1
    return start_s + np.arange(n) * HOP_S


def tags_to_seconds(stamps, session_start):
    """Seconds after the session start for each tag timestamp."""
    start = pd.Timestamp(session_start)
    return np.array([(pd.Timestamp(t) - start).total_seconds() for t in stamps], dtype=float)


def session_segments(sid, kind, tag_s):
    """Map a session's tag times to labelled segments.

    Returns a list of dicts with keys ``condition``, ``state``, ``start_s``,
    ``end_s`` (seconds after the session start). ``kind`` is ``"STRESS"`` or
    ``"AEROBIC"``. Raises ``ValueError`` if the tag count or order is unexpected.
    """
    tag_s = np.asarray(tag_s, dtype=float)
    if len(tag_s) < 2:
        raise ValueError(f"{sid} {kind}: needs at least 2 tags, found {len(tag_s)}")
    if not np.all(np.diff(tag_s) > 0):
        raise ValueError(f"{sid} {kind}: tags are not strictly increasing")
    if kind == "AEROBIC":
        table = SEGMENTS_AEROBIC
    else:
        ver = version_of(sid)
        if len(tag_s) != EXPECTED_TAGS[ver]:
            raise ValueError(f"{sid} STRESS: expected {EXPECTED_TAGS[ver]} tags, found {len(tag_s)}")
        table = SEGMENTS_STRESS_V1 if ver == "v1" else SEGMENTS_STRESS_V2
    out = []
    for cond, state, k0, k1 in table:
        start_s = tag_s[k0 - 1]
        end_s = tag_s[k1 - 1] if k1 != -1 else tag_s[-1]
        if end_s <= start_s:
            raise ValueError(f"{sid} {kind}: empty segment {cond}")
        out.append({"condition": cond, "state": state, "start_s": float(start_s),
                    "end_s": float(end_s)})
    return out


def segment_windows(segments):
    """Expand segments into (condition, state, window start) rows."""
    rows = []
    for seg in segments:
        for t0 in segment_window_starts(seg["start_s"], seg["end_s"]):
            rows.append((seg["condition"], seg["state"], float(t0)))
    return rows


def read_signal(path):
    """Return (session start timestamp string, sampling rate, samples array)."""
    with open(path) as fh:
        start = fh.readline().split(",")[0].strip()
        fs = float(fh.readline().split(",")[0])
    values = pd.read_csv(path, header=None, skiprows=2, dtype=float).to_numpy()
    if values.shape[1] == 1:
        values = values.ravel()
    return start, fs, values


def read_tags(path):
    with open(path) as fh:
        return [line.strip() for line in fh if line.strip()]


def load_session(folder):
    """Load the four signals and the tags of one session folder."""
    starts = {}
    data = {}
    for name in ("ACC", "BVP", "EDA", "TEMP"):
        start, fs, values = read_signal(os.path.join(folder, f"{name}.csv"))
        starts[name] = start
        data[name] = (fs, values)
    if len(set(starts.values())) != 1:
        raise ValueError(f"{folder}: signal start times differ: {starts}")
    expected = {"ACC": ACC_HZ, "BVP": BVP_HZ, "EDA": EDA_HZ, "TEMP": TEMP_HZ}
    for name, (fs, _) in data.items():
        if fs != expected[name]:
            raise ValueError(f"{folder}: {name} sampling rate {fs}, expected {expected[name]}")
    return {"start": next(iter(starts.values())), "ACC": data["ACC"][1],
            "BVP": data["BVP"][1], "EDA": data["EDA"][1], "TEMP": data["TEMP"][1],
            "tags": read_tags(os.path.join(folder, "tags.csv"))}


def session_rows(sid, kind, folder):
    """Raw (un-normalised) feature rows of one session."""
    sess = load_session(folder)
    tag_s = tags_to_seconds(sess["tags"], sess["start"])
    segments = session_segments(sid, kind, tag_s)

    acc = np.asarray(sess["ACC"], dtype=float).reshape(-1, 3)
    bvp = np.asarray(sess["BVP"], dtype=float).ravel()
    eda = np.asarray(sess["EDA"], dtype=float).ravel()
    temp = np.asarray(sess["TEMP"], dtype=float).ravel()
    duration = min(len(acc) / ACC_HZ, len(bvp) / BVP_HZ, len(eda) / EDA_HZ, len(temp) / TEMP_HZ)
    if segments[-1]["end_s"] > duration:
        raise ValueError(f"{folder}: last tag lies after the end of the recording")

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
        rows.append([sid, kind, t0, cond, state] + feats)
    del acc, bvp, eda, temp, eda_lp, bvp_bp, acc_mag_all
    gc.collect()
    return rows


def build_raw_table(root, subjects=SUBJECTS, verbose=True):
    """Raw feature table for the given subjects (both sessions where available)."""
    rows = []
    for sid in subjects:
        sessions = [("STRESS", os.path.join(root, "STRESS", sid)),
                    ("AEROBIC", os.path.join(root, "AEROBIC", aerobic_folder(sid)))]
        for kind, folder in sessions:
            if not os.path.isdir(folder):
                raise FileNotFoundError(folder)
            sess_rows = session_rows(sid, kind, folder)
            rows.extend(sess_rows)
            if verbose:
                counts = pd.Series([r[4] for r in sess_rows]).value_counts().sort_index().to_dict()
                print(f"{sid} {kind} ({os.path.basename(folder)}): {len(sess_rows)} windows, "
                      f"per state {counts}", flush=True)
    cols = ["subject", "session", "start_s", "condition", "state"] + FEATURE_NAMES
    return pd.DataFrame(rows, columns=cols)


def drop_incomplete_subjects(table, verbose=True):
    """Remove subjects that lack windows in any of the three states."""
    counts = table.groupby(["subject", "state"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[0, 1, 2], fill_value=0)
    bad = counts.index[(counts == 0).any(axis=1)].tolist()
    if verbose and bad:
        print(f"dropped subjects missing a state: {bad}", flush=True)
    return table[~table["subject"].isin(bad)].copy(), bad


def build_feature_table(root, subjects=SUBJECTS, verbose=True):
    raw = build_raw_table(root, subjects=subjects, verbose=verbose)
    table, n_imputed = zscore_subject(raw)
    if verbose:
        print(f"NaN feature values imputed with subject median: {n_imputed}", flush=True)
    table, _ = drop_incomplete_subjects(table, verbose=verbose)
    order = {s: i for i, s in enumerate(subjects)}
    table["_o"] = table["subject"].map(order)
    table = table.sort_values(["_o", "session", "start_s"]).drop(columns="_o")
    return table.reset_index(drop=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True,
                   help="extracted Wearable_Dataset folder (contains STRESS/ and AEROBIC/)")
    p.add_argument("--out", default="data/processed/wdd_wrist_features.csv")
    args = p.parse_args(argv)
    table = build_feature_table(args.root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6g")
    print(f"wrote {len(table)} windows, {table['subject'].nunique()} subjects, "
          f"x {len(table.columns)} columns to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
