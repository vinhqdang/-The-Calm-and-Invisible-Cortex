"""WESAD wrist windows and per-subject z-scored features (spec section 2).

Usage::

    python -m calm.features --wesad DIR --out data/processed/wesad_wrist_features.csv

``DIR`` contains one folder per subject (``S2/S2.pkl`` ...). Subjects are
processed one at a time and each pickle is released before the next is read.

Feature list
------------
The spec enumerates 17 features in section 2 (its text says "16"; the
enumerated list is implemented in full):

EDA mean, EDA std, EDA slope, EDA range, SCR peak count,
TEMP mean, TEMP std, TEMP slope,
HR mean, IBI SDNN, IBI RMSSD,
ACC magnitude mean, ACC magnitude std, ACC x mean, ACC y mean, ACC z mean,
ACC magnitude 95th percentile.
"""

import argparse
import gc
import os
import sys

import numpy as np
import pandas as pd
from scipy import signal

from calm.safe_pickle import load as safe_load

SUBJECTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]

WIN_S = 60.0
HOP_S = 15.0
LABEL_HZ = 700
ACC_HZ = 32
BVP_HZ = 64
EDA_HZ = 4
TEMP_HZ = 4
PURITY = 0.95
# WESAD condition codes -> state: baseline(1), meditation(4) -> calm 0;
# amusement(3) -> engaged 1; stress(2) -> strained 2.
CONDITION_TO_STATE = {1: 0, 4: 0, 3: 1, 2: 2}

MIN_IBI_S = 0.33
MAX_IBI_S = 2.0

FEATURE_NAMES = [
    "eda_mean", "eda_std", "eda_slope", "eda_range", "eda_scr",
    "temp_mean", "temp_std", "temp_slope",
    "hr_mean", "ibi_sdnn", "ibi_rmssd",
    "acc_mag_mean", "acc_mag_std", "acc_x_mean", "acc_y_mean", "acc_z_mean",
    "acc_mag_p95",
]
# Features driven by the EDA / TEMP sensors (targets of the drift experiment).
EDA_TEMP_FEATURES = FEATURE_NAMES[:8]


def _slope(t, x):
    """Least-squares slope of x against t (NaN-safe)."""
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return np.nan
    tt = t[ok] - t[ok].mean()
    xx = x[ok]
    denom = (tt ** 2).sum()
    if denom == 0:
        return np.nan
    return float((tt * (xx - xx.mean())).sum() / denom)


def _lowpass(x, fs, cutoff, order=4):
    sos = signal.butter(order, cutoff, btype="low", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def _bandpass(x, fs, lo, hi, order=4):
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def window_starts(duration_s):
    """Start times (s) of 60 s windows with 15 s hop fully inside the recording."""
    n = int(np.floor((duration_s - WIN_S) / HOP_S)) + 1
    return np.arange(max(n, 0)) * HOP_S


def window_condition(label, t0):
    """Return (condition, purity) for the 700 Hz label segment of a window."""
    i0 = int(round(t0 * LABEL_HZ))
    seg = label[i0:i0 + int(round(WIN_S * LABEL_HZ))]
    if len(seg) == 0:
        return -1, 0.0
    counts = np.bincount(seg.astype(np.int64))
    cond = int(np.argmax(counts))
    return cond, counts[cond] / len(seg)


def window_features(t0, eda_w, eda_lp_w, temp_w, acc_w, mag, peak_t):
    """The 17 raw features of one 60 s window (shared by WESAD and dataset 2).

    ``t0`` is the window start on the same clock as ``peak_t`` (sorted BVP peak
    times in seconds). ``eda_w``, ``eda_lp_w``, ``temp_w``, ``acc_w`` (n, 3) and
    ``mag`` are the window slices of the raw EDA, 1 Hz-lowpassed EDA, TEMP, ACC
    and ACC magnitude signals.
    """
    e_t = np.arange(len(eda_w)) / EDA_HZ
    temp_t = np.arange(len(temp_w)) / TEMP_HZ
    scr_peaks, _ = signal.find_peaks(eda_lp_w, prominence=0.02)

    # IBIs from BVP peaks whose both ends lie inside the window.
    pi0 = np.searchsorted(peak_t, t0)
    pi1 = np.searchsorted(peak_t, t0 + WIN_S)
    ibi = np.diff(peak_t[pi0:pi1])
    ibi = ibi[(ibi >= MIN_IBI_S) & (ibi <= MAX_IBI_S)]
    if len(ibi) >= 3:
        hr_mean = 60.0 / ibi.mean()
        ibi_sdnn = ibi.std(ddof=1)
        ibi_rmssd = np.sqrt(np.mean(np.diff(ibi) ** 2))
    else:
        hr_mean = ibi_sdnn = ibi_rmssd = np.nan

    return [
        np.nanmean(eda_w), np.nanstd(eda_w), _slope(e_t, eda_w),
        np.nanmax(eda_w) - np.nanmin(eda_w) if len(eda_w) else np.nan,
        float(len(scr_peaks)),
        np.nanmean(temp_w), np.nanstd(temp_w), _slope(temp_t, temp_w),
        hr_mean, ibi_sdnn, ibi_rmssd,
        np.nanmean(mag), np.nanstd(mag),
        np.nanmean(acc_w[:, 0]), np.nanmean(acc_w[:, 1]), np.nanmean(acc_w[:, 2]),
        np.percentile(mag, 95) if len(mag) else np.nan,
    ]


def extract_subject(sid, path):
    """Compute the raw (un-normalised) feature table for one subject."""
    d = safe_load(path)
    wrist = d["signal"]["wrist"]
    label = np.asarray(d["label"]).ravel()
    acc = np.asarray(wrist["ACC"], dtype=float).reshape(-1, 3)
    bvp = np.asarray(wrist["BVP"], dtype=float).ravel()
    eda = np.asarray(wrist["EDA"], dtype=float).ravel()
    temp = np.asarray(wrist["TEMP"], dtype=float).ravel()
    del d
    gc.collect()

    duration = min(len(label) / LABEL_HZ, len(acc) / ACC_HZ,
                   len(bvp) / BVP_HZ, len(eda) / EDA_HZ, len(temp) / TEMP_HZ)

    # Whole-recording filtering once (zero-phase), then window slices.
    eda_lp = _lowpass(eda, EDA_HZ, 1.0)
    bvp_bp = _bandpass(bvp, BVP_HZ, 0.5, 4.0)
    peak_idx, _ = signal.find_peaks(bvp_bp, distance=int(np.ceil(MIN_IBI_S * BVP_HZ)))
    peak_t = peak_idx / BVP_HZ
    acc_mag_all = np.sqrt((acc ** 2).sum(axis=1))

    rows = []
    for t0 in window_starts(duration):
        cond, purity = window_condition(label, t0)
        if cond not in CONDITION_TO_STATE or purity < PURITY:
            continue

        e0, e1 = int(round(t0 * EDA_HZ)), int(round((t0 + WIN_S) * EDA_HZ))
        te0, te1 = int(round(t0 * TEMP_HZ)), int(round((t0 + WIN_S) * TEMP_HZ))
        a0, a1 = int(round(t0 * ACC_HZ)), int(round((t0 + WIN_S) * ACC_HZ))
        feats = window_features(t0, eda[e0:e1], eda_lp[e0:e1], temp[te0:te1],
                                acc[a0:a1], acc_mag_all[a0:a1], peak_t)
        rows.append([sid, t0, cond, CONDITION_TO_STATE[cond]] + feats)

    del label, acc, bvp, eda, temp, eda_lp, bvp_bp, acc_mag_all
    gc.collect()
    cols = ["subject", "start_s", "condition", "state"] + FEATURE_NAMES
    return pd.DataFrame(rows, columns=cols)


def zscore_subject(raw):
    """NaN-fill each feature with the subject median, then z-score per subject."""
    out = []
    n_imputed = 0
    for sid, g in raw.groupby("subject", sort=False):
        g = g.copy()
        X = g[FEATURE_NAMES].to_numpy(dtype=float)
        nan_mask = ~np.isfinite(X)
        n_imputed += int(nan_mask.sum())
        med = np.nanmedian(np.where(nan_mask, np.nan, X), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        X = np.where(nan_mask, med[None, :], X)
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        g[FEATURE_NAMES] = (X - mu) / sd
        out.append(g)
    result = pd.concat(out, ignore_index=True)
    return result, n_imputed


def build_feature_table(wesad_dir, subjects=SUBJECTS, verbose=True):
    parts = []
    for sid in subjects:
        path = os.path.join(wesad_dir, f"S{sid}", f"S{sid}.pkl")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        df = extract_subject(sid, path)
        if verbose:
            counts = df["state"].value_counts().sort_index().to_dict()
            print(f"S{sid}: {len(df)} windows, per state {counts}", flush=True)
        parts.append(df)
        gc.collect()
    raw = pd.concat(parts, ignore_index=True)
    table, n_imputed = zscore_subject(raw)
    if verbose:
        print(f"NaN feature values imputed with subject median: {n_imputed}", flush=True)
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--wesad", required=True, help="directory containing S2/ ... S17/")
    p.add_argument("--out", default="data/processed/wesad_wrist_features.csv")
    args = p.parse_args(argv)
    table = build_feature_table(args.wesad)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6g")
    print(f"wrote {len(table)} windows x {len(table.columns)} columns to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
