"""Dataset 4 (UNIVERSE, controlled sessions) wrist windows and per-subject z-scored features.

Source: UNIVERSE dataset (Anders, Moontaha, Real and Arnrich, Scientific Data 11:1000,
2024, doi:10.1038/s41597-024-03738-7; Zenodo doi:10.5281/zenodo.10371068; CC BY 4.0).

Usage::

    python -m calm.features_universe --root DIR --out data/processed/universe_wrist_features.csv

``DIR`` holds ``UN_1xx/LabK/Labeled/<task>/e4_<signal>.pickle`` as extracted from the
Zenodo archives (only these files are needed). Each pickle is the authors' synchronised
segment of one Empatica E4 signal during one task; its index counts samples of the
64 Hz synchronisation grid. The pickles are read with :func:`calm.safe_pickle.load_series`,
which builds no pandas object and refuses every global outside a short allow-list.

Only the controlled-environment sessions (Lab1, Lab2) are used. States (mapping fixed
before any experiment was run on this dataset):

* calm     = relaxation video, eye-closing baseline
* engaged  = easy level of mental arithmetic, Sudoku, N-back and Stroop
* strained = hard level of the same four tasks
* questionnaires and the short N-back practice trials are not used.

Windows are 60 s long with a 15 s hop and must lie completely inside one task segment.
The 17 features are those of :mod:`calm.features`, z-scored per subject (both sessions
together), with NaN values set to the subject median first.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import signal

from calm.features import (ACC_HZ, BVP_HZ, EDA_HZ, FEATURE_NAMES, MIN_IBI_S, TEMP_HZ, WIN_S,
                           _bandpass, _lowpass, window_features, zscore_subject)
from calm.features_wdd import drop_incomplete_subjects, segment_window_starts
from calm.safe_pickle import load_series

GRID_HZ = 64
TASK_STATE = {"relaxation_video": 0, "eye_closing": 0}
for _task in ("arithmetix", "sudoku", "n_back", "stroop"):
    TASK_STATE[f"{_task}_easy"] = 1
    TASK_STATE[f"{_task}_hard"] = 2
SIGNALS = {"ACC_X": ACC_HZ, "ACC_Y": ACC_HZ, "ACC_Z": ACC_HZ, "BVP": BVP_HZ, "EDA": EDA_HZ,
           "TEMP": TEMP_HZ}


def load_segment(folder):
    """Signals of one task segment and its start time (s on the session grid)."""
    out, starts = {}, []
    for name, fs in SIGNALS.items():
        idx, val = load_series(os.path.join(folder, f"e4_{name}.pickle"))
        step = GRID_HZ // fs
        if len(idx) > 1 and not np.all(np.diff(idx) == step):
            raise ValueError(f"{folder}: {name} is not a contiguous {fs} Hz series")
        if np.isnan(val).any():
            raise ValueError(f"{folder}: {name} contains NaN")
        out[name] = val
        starts.append(idx[0] / GRID_HZ)
    if max(starts) - min(starts) > 1.0:
        raise ValueError(f"{folder}: signal starts differ: {starts}")
    return min(starts), out


def segment_rows(sid, session, task, folder):
    """Raw feature rows of one task segment."""
    t_seg, s = load_segment(folder)
    acc = np.column_stack([s["ACC_X"], s["ACC_Y"], s["ACC_Z"]])
    bvp, eda, temp = s["BVP"], s["EDA"], s["TEMP"]
    duration = min(len(acc) / ACC_HZ, len(bvp) / BVP_HZ, len(eda) / EDA_HZ, len(temp) / TEMP_HZ)
    if duration < WIN_S:
        return []
    eda_lp = _lowpass(eda, EDA_HZ, 1.0)
    bvp_bp = _bandpass(bvp, BVP_HZ, 0.5, 4.0)
    peak_idx, _ = signal.find_peaks(bvp_bp, distance=int(np.ceil(MIN_IBI_S * BVP_HZ)))
    peak_t = peak_idx / BVP_HZ
    mag_all = np.sqrt((acc ** 2).sum(axis=1))
    rows = []
    for u in segment_window_starts(0.0, duration):
        e0, e1 = int(round(u * EDA_HZ)), int(round((u + WIN_S) * EDA_HZ))
        a0, a1 = int(round(u * ACC_HZ)), int(round((u + WIN_S) * ACC_HZ))
        feats = window_features(u, eda[e0:e1], eda_lp[e0:e1], temp[e0:e1], acc[a0:a1],
                                mag_all[a0:a1], peak_t)
        rows.append([sid, session, t_seg + u, task, TASK_STATE[task]] + feats)
    return rows


def build_feature_table(root, verbose=True):
    subjects = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "UN_1*")))
    rows = []
    for sid in subjects:
        r = []
        for session in sorted(os.listdir(os.path.join(root, sid))):
            base = os.path.join(root, sid, session, "Labeled")
            for task in TASK_STATE:
                folder = os.path.join(base, task)
                if os.path.isdir(folder):
                    r.extend(segment_rows(sid, session, task, folder))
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
    return table.sort_values(["subject", "session", "start_s"]).reset_index(drop=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True, help="folder with the UN_1xx participant folders")
    p.add_argument("--out", default="data/processed/universe_wrist_features.csv")
    args = p.parse_args(argv)
    table = build_feature_table(args.root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6g")
    print(f"wrote {len(table)} windows, {table['subject'].nunique()} subjects to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
