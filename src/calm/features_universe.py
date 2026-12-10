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

A segment is skipped when the archive lacks one of its six signal files (one segment,
UN_124 Lab1 sudoku_easy, has no BVP).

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


def _runs(idx, step):
    """[start, end) grid indices of the contiguous runs of a sample index."""
    cut = np.flatnonzero(np.diff(idx) != step) + 1
    return [(idx[a], idx[b - 1] + step) for a, b in zip(np.r_[0, cut], np.r_[cut, len(idx)])]


def load_segment(folder):
    """Contiguous pieces of one task segment: list of (start s on the session grid, signals).

    Bluetooth drop-outs leave gaps in a few segments; a piece is a time interval in
    which every signal is contiguous, so no window spans a gap.
    """
    raw, runs = {}, None
    for name, fs in SIGNALS.items():
        idx, val = load_series(os.path.join(folder, f"e4_{name}.pickle"))
        if np.isnan(val).any():
            raise ValueError(f"{folder}: {name} contains NaN")
        step = GRID_HZ // fs
        raw[name] = (idx, val, step)
        r = _runs(idx, step)
        if runs is None:
            runs = r
        else:  # intersect the interval lists
            runs = [(max(a0, b0), min(a1, b1)) for a0, a1 in runs for b0, b1 in r
                    if min(a1, b1) > max(a0, b0)]
    pieces = []
    for g0, g1 in runs:
        sig = {}
        for name, (idx, val, step) in raw.items():
            # first sample at or after g0 on this signal's own phase of the grid
            m = (idx >= g0) & (idx < g1)
            sig[name] = val[m]
        t0 = max(raw[name][0][(raw[name][0] >= g0)][0] for name in raw) / GRID_HZ
        pieces.append((t0, sig))
    return pieces


def segment_rows(sid, session, task, folder):
    """Raw feature rows of one task segment."""
    rows = []
    missing = [n for n in SIGNALS if not os.path.isfile(os.path.join(folder, f"e4_{n}.pickle"))]
    if missing:
        print(f"skipped {folder}: no {', '.join(missing)} in the archive", flush=True)
        return rows
    for t_seg, s in load_segment(folder):
        rows.extend(_piece_rows(sid, session, task, t_seg, s))
    return rows


def _piece_rows(sid, session, task, t_seg, s):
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
