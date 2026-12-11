"""Dataset 5 (OFFICE, everyday office activities) wrist windows and per-subject z-scored features.

Source: Anders, Bhaduri and Arnrich, "Measuring and Quantifying Mental Workload and Stress in
Everyday Situations, focusing on typical office activities" (Zenodo doi:10.5281/zenodo.15681263;
CC BY 4.0). Empatica E4 wrist signals, one folder per session.

Usage::

    python -m calm.features_office --root DIR --out data/processed/office_wrist_features.csv

``DIR`` holds ``Participant NN/Lab K/`` folders, each with ``ACC.csv`` (32 Hz, 1/64 g,
three columns), ``BVP.csv`` (64 Hz), ``EDA.csv`` (4 Hz), ``TEMP.csv`` (4 Hz) and
``psychopy_log.log``. An E4 file has the session start (unix time, UTC) in row 1, the
sampling rate in row 2 and then the samples. The files are read as plain CSV text only.

Task timing comes from ``psychopy_log.log``. Each line is ``<seconds since psychopy start>``
TAB ``<LEVEL>`` TAB ``<message>``. The offset between psychopy time and unix time is the
median of ``start_*_logging: <unix>`` markers (the markers must agree within 1 s). Routine
lines ``Routine <name> started|finished at <datetime>`` are placed on the unix clock with
that offset; the datetime text is ignored. A routine without a ``finished`` line ends at the
next routine start that is not ``Delay``.

States (mapping fixed before any experiment was run on this dataset):

* calm     = ``video`` (Relaxation-Video, from its start to the end of its instructions) and
  ``eyes_closed`` (Eye Closing Routine)
* engaged  = ``reading_story``, ``reading_paper``, ``summary_story``, ``summary_paper``
* strained = ``nback`` (from the N-Back Trial start to Global N-Back finished) and
  ``stroop_hard`` (Stroop level HARD to Stroop_Global finished; the practice
  "Example Stroop level HARD" is not used)

A task segment is cropped to the time where all four E4 signals are present and finite.
Missing sessions or tasks are reported and skipped. A session whose E4 files are absent
(Participant 04 Lab 1 in the archive) is skipped.

Windows are 60 s long with a 15 s hop and lie completely inside one task segment and one
contiguous NaN-free stretch of signal (the signal is split at NaN gaps, as in
:mod:`calm.features_universe`). ``start_s`` is seconds after the E4 session start. The 17
features are those of :mod:`calm.features` (same helper code path as WESAD and dataset 2),
z-scored per subject (both sessions together), with NaN values set to the subject median
first. Subjects that lack a state are dropped.

Participant 05 is excluded: all its E4 and PsychoPy files are byte-identical to those of
Participant 01 in the archive, so it duplicates that participant.
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import signal

from calm.features import (ACC_HZ, BVP_HZ, EDA_HZ, FEATURE_NAMES, MIN_IBI_S, TEMP_HZ, WIN_S,
                           _bandpass, _lowpass, window_features, zscore_subject)
from calm.features_wdd import drop_incomplete_subjects, read_signal, segment_window_starts

SIGNAL_RATES = {"ACC": ACC_HZ, "BVP": BVP_HZ, "EDA": EDA_HZ, "TEMP": TEMP_HZ}
STATE_OF_CONDITION = {"video": 0, "eyes_closed": 0, "reading_story": 1, "reading_paper": 1,
                      "summary_story": 1, "summary_paper": 1, "nback": 2, "stroop_hard": 2}
# Byte-identical copies of another participant's files in the archive.
DUPLICATE_PARTICIPANTS = {5}
# (condition, start routine, end routine); an end routine without a "finished" line
# falls back to the next non-Delay routine start.
TASKS = [
    ("video", "Relaxation-Video", "Relaxation-Video with instructions"),
    ("eyes_closed", "Eye Closing Routine", "Eye Closing Routine"),
    ("reading_story", "Reading_Story", "Reading_Story"),
    ("reading_paper", "Reading_Paper", "Reading_Paper"),
    ("summary_story", "Summary_Story", "Summary_Story"),
    ("summary_paper", "Summary_Paper", "Summary_Paper"),
    ("nback", "N-Back Trial (False)", "Global N-Back"),
    ("stroop_hard", "Stroop level HARD", "Stroop_Global"),
]

LOG_LINE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*\t\s*[A-Z]+\s*\t(.*?)\s*$")
MARKER = re.compile(r"^start_\w+_logging:\s*(\d+(?:\.\d+)?)$")
ROUTINE = re.compile(r"^Routine (.+) (started|finished) at ")
MAX_MARKER_DISAGREE_S = 1.0


def parse_log(text):
    """Parse a psychopy log.

    Returns ``(offset, events)``: ``offset`` converts psychopy seconds to unix time, and
    ``events`` is a list of ``(psychopy_s, routine_name, "started" | "finished")``.
    Raises ``ValueError`` when there is no logging marker or the markers disagree by more
    than one second.
    """
    markers, events = [], []
    for line in text.splitlines():
        m = LOG_LINE.match(line)
        if not m:
            continue
        t, msg = float(m.group(1)), m.group(2)
        mk = MARKER.match(msg)
        if mk:
            markers.append(float(mk.group(1)) - t)
            continue
        rm = ROUTINE.match(msg)
        if rm:
            events.append((t, rm.group(1), rm.group(2)))
    if not markers:
        raise ValueError("psychopy log has no start_*_logging marker")
    offsets = np.asarray(markers)
    offset = float(np.median(offsets))
    spread = float(np.abs(offsets - offset).max())
    if spread > MAX_MARKER_DISAGREE_S:
        raise ValueError(f"start_*_logging markers disagree by {spread:.2f} s (limit 1 s)")
    return offset, events


def find_segments(events, label=""):
    """Map routine events (unix times) to task segments.

    Returns ``(segments, messages)``. A segment is a dict with ``condition``, ``state``,
    ``start_unix`` and ``end_unix``. Tasks that are missing or have no end are reported in
    ``messages`` and left out.
    """
    segments, messages = [], []
    for cond, s_name, e_name in TASKS:
        starts = [i for i, (_, n, k) in enumerate(events) if n == s_name and k == "started"]
        if not starts:
            messages.append(f"{label}: '{cond}' not found (no '{s_name}' start), skipped")
            continue
        if len(starts) > 1:
            messages.append(f"{label}: '{s_name}' starts {len(starts)} times, using the first")
        i = starts[0]
        t0 = events[i][0]
        ends = [t for t, n, k in events[i + 1:] if n == e_name and k == "finished"]
        if ends:
            t1 = ends[0]
        else:
            nxt = [t for t, n, k in events[i + 1:] if k == "started" and n != "Delay"]
            if not nxt:
                messages.append(f"{label}: '{cond}' has no end, skipped")
                continue
            t1 = nxt[0]
            messages.append(f"{label}: '{cond}' has no finished line, end = next routine start")
        if t1 <= t0:
            messages.append(f"{label}: '{cond}' has non-positive duration, skipped")
            continue
        segments.append({"condition": cond, "state": STATE_OF_CONDITION[cond],
                         "start_unix": t0, "end_unix": t1})
    return segments, messages


def _finite_runs(ok, fs):
    """[start, end) seconds of the runs where the boolean array ``ok`` is True."""
    d = np.diff(np.r_[0, np.asarray(ok, dtype=np.int8), 0])
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return [(a / fs, b / fs) for a, b in zip(starts, ends)]


def _intersect(a, b):
    out = []
    for a0, a1 in a:
        for b0, b1 in b:
            lo, hi = max(a0, b0), min(a1, b1)
            if hi > lo:
                out.append((lo, hi))
    return out


def load_e4(folder):
    """Return (start unix s, {name: samples}) for one session folder."""
    data, starts = {}, []
    for name, fs in SIGNAL_RATES.items():
        start, rate, values = read_signal(os.path.join(folder, f"{name}.csv"))
        if rate != fs:
            raise ValueError(f"{folder}: {name} sampling rate {rate}, expected {fs}")
        starts.append(float(start))
        data[name] = values.reshape(len(values), -1) if name == "ACC" else values.ravel()
    if max(starts) - min(starts) > 1.0:
        raise ValueError(f"{folder}: E4 signal start times differ: {starts}")
    return starts[0], data


def _session_rows(sid, session, folder, verbose=True):
    label = f"{sid} {session}"
    log_path = os.path.join(folder, "psychopy_log.log")
    missing = [n + ".csv" for n in SIGNAL_RATES if not os.path.isfile(os.path.join(folder, n + ".csv"))]
    if not os.path.isfile(log_path):
        missing.append("psychopy_log.log")
    if missing:
        print(f"skipped {label}: no {', '.join(missing)} in the archive", flush=True)
        return []

    e4_start, data = load_e4(folder)
    with open(log_path, encoding="utf-8", errors="replace") as fh:
        offset, events = parse_log(fh.read())
    events = [(t + offset, n, k) for t, n, k in events]
    segments, messages = find_segments(events, label)
    for msg in messages:
        print(msg, flush=True)
    for seg in segments:
        seg["start_s"] = seg["start_unix"] - e4_start
        seg["end_s"] = seg["end_unix"] - e4_start

    acc, bvp, eda, temp = data["ACC"], data["BVP"], data["EDA"], data["TEMP"]
    duration = min(len(acc) / ACC_HZ, len(bvp) / BVP_HZ, len(eda) / EDA_HZ, len(temp) / TEMP_HZ)
    # Good time: every signal finite (ACC: all three axes).
    good = _finite_runs(np.isfinite(acc).all(axis=1), ACC_HZ)
    for name, x, fs in (("BVP", bvp, BVP_HZ), ("EDA", eda, EDA_HZ), ("TEMP", temp, TEMP_HZ)):
        good = _intersect(good, _finite_runs(np.isfinite(x), fs))
    good = [(max(a, 0.0), min(b, duration)) for a, b in good if min(b, duration) > max(a, 0.0)]
    good_s = sum(b - a for a, b in good)
    if good_s < duration - 1e-6:
        print(f"{label}: NaN-free coverage {good_s / 60:.2f} of {duration / 60:.2f} min", flush=True)

    rows, used = [], {seg["condition"]: 0.0 for seg in segments}
    for g0, g1 in good:
        # Piece of the recording without NaN: filter and find peaks on the piece only.
        a_b, a_e = int(round(g0 * ACC_HZ)), int(round(g1 * ACC_HZ))
        b_b, b_e = int(round(g0 * BVP_HZ)), int(round(g1 * BVP_HZ))
        e_b, e_e = int(round(g0 * EDA_HZ)), int(round(g1 * EDA_HZ))
        t_b, t_e = int(round(g0 * TEMP_HZ)), int(round(g1 * TEMP_HZ))
        if g1 - g0 < WIN_S:
            continue
        acc_p, bvp_p = acc[a_b:a_e], bvp[b_b:b_e]
        eda_p, temp_p = eda[e_b:e_e], temp[t_b:t_e]
        mag_p = np.sqrt((acc_p ** 2).sum(axis=1))
        eda_lp = _lowpass(eda_p, EDA_HZ, 1.0)
        bvp_bp = _bandpass(bvp_p, BVP_HZ, 0.5, 4.0)
        peak_idx, _ = signal.find_peaks(bvp_bp, distance=int(np.ceil(MIN_IBI_S * BVP_HZ)))
        peak_t = (b_b + peak_idx) / BVP_HZ
        def loc(t, fs, base):
            return int(round(t * fs)) - base

        for seg in segments:
            c0, c1 = max(seg["start_s"], g0), min(seg["end_s"], g1)
            if c1 <= c0:
                continue
            used[seg["condition"]] += c1 - c0
            for t0 in segment_window_starts(c0, c1):
                e0, e1 = loc(t0, EDA_HZ, e_b), loc(t0 + WIN_S, EDA_HZ, e_b)
                q0, q1 = loc(t0, TEMP_HZ, t_b), loc(t0 + WIN_S, TEMP_HZ, t_b)
                a0, a1 = loc(t0, ACC_HZ, a_b), loc(t0 + WIN_S, ACC_HZ, a_b)
                feats = window_features(t0, eda_p[e0:e1], eda_lp[e0:e1], temp_p[q0:q1],
                                        acc_p[a0:a1], mag_p[a0:a1], peak_t)
                rows.append([sid, session, float(t0), seg["condition"], seg["state"]] + feats)

    for seg in segments:
        dur = (seg["end_s"] - seg["start_s"]) / 60
        n = sum(1 for r in rows if r[3] == seg["condition"])
        if used[seg["condition"]] < WIN_S:
            print(f"skipped {label} {seg['condition']}: {used[seg['condition']]:.1f} s usable, "
                  f"shorter than one window", flush=True)
        if verbose:
            print(f"{label} {seg['condition']:<14} {dur:6.2f} min (log) "
                  f"{used[seg['condition']] / 60:6.2f} min usable, {n} windows", flush=True)
    return rows


def build_feature_table(root, verbose=True):
    subjects = []
    for path in glob.glob(os.path.join(root, "Participant *")):
        m = re.fullmatch(r"Participant (\d+)", os.path.basename(path))
        if m and os.path.isdir(path) and int(m.group(1)) not in DUPLICATE_PARTICIPANTS:
            subjects.append((int(m.group(1)), path))
    rows = []
    for num, pdir in sorted(subjects):
        sid = f"OF_{num:02d}"
        r = []
        for lab in sorted(os.listdir(pdir)):
            m = re.fullmatch(r"Lab (\d+)", lab)
            folder = os.path.join(pdir, lab)
            if m and os.path.isdir(folder):
                r.extend(_session_rows(sid, f"Lab{int(m.group(1))}", folder, verbose))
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
    p.add_argument("--root", required=True, help="folder with the 'Participant NN' folders")
    p.add_argument("--out", default="data/processed/office_wrist_features.csv")
    args = p.parse_args(argv)
    table = build_feature_table(args.root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6g")
    print(f"wrote {len(table)} windows, {table['subject'].nunique()} subjects to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
