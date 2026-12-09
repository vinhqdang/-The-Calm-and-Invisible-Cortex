"""Dataset 2 (WDD) segment logic and feature table on small synthetic sessions."""

import numpy as np
import pandas as pd
import pytest

from calm.features import FEATURE_NAMES
from calm.features_wdd import (build_feature_table, segment_window_starts, session_segments,
                               tags_to_seconds)

START = "2013-02-20 17:55:19"
# Thirteen synthetic tags (seconds after the start); t3-t4 plays the Stroop block.
TAGS_V1 = [100, 300, 400, 500, 800, 900, 1000, 1010, 1050, 1080, 1100, 1150, 1200]
TAGS_V2 = [100, 300, 400, 500, 800, 900, 1000, 1010, 1050]


def _seg(segs):
    return {(s["condition"], s["state"]): (s["start_s"], s["end_s"]) for s in segs}


def test_tags_to_seconds_is_relative_to_session_start():
    stamps = ["2013-02-20 17:55:19", "2013-02-20 18:01:30", "2013-02-20 18:05:37"]
    assert np.allclose(tags_to_seconds(stamps, START), [0.0, 371.0, 618.0])


def test_stress_v1_maps_tag_indices_to_intervals():
    segs = _seg(session_segments("S01", "STRESS", TAGS_V1))
    assert segs[("baseline", 0)] == (100.0, 300.0)      # [t1, t2]
    assert segs[("rest1", 0)] == (500.0, 800.0)         # [t4, t5]
    assert segs[("rest2", 0)] == (900.0, 1000.0)        # [t6, t7]
    assert segs[("tmct", 2)] == (800.0, 900.0)          # [t5, t6]
    assert segs[("speech", 2)] == (1000.0, 1150.0)      # [t7, t12]
    # The Stroop block [t3, t4] = [400, 500] is not part of any segment.
    for start, end in segs.values():
        assert not (start < 500 and end > 400)


def test_stress_v2_maps_tag_indices_and_excludes_speech_tasks():
    segs = _seg(session_segments("f01", "STRESS", TAGS_V2))
    assert segs[("baseline", 0)] == (100.0, 300.0)      # [t1, t2]
    assert segs[("rest1", 0)] == (400.0, 500.0)         # [t3, t4]
    assert segs[("rest2", 0)] == (1000.0, 1010.0)       # [t7, t8]
    assert segs[("tmct", 2)] == (300.0, 400.0)          # [t2, t3]
    # The speech tasks [t4,t5], [t6,t7], [t8,t9] are not segments of their own.
    assert "speech" not in {s["condition"] for s in session_segments("f01", "STRESS", TAGS_V2)}


def test_aerobic_busy_runs_from_first_to_last_tag():
    tags = [50, 400, 700, 1000]
    segs = session_segments("S11", "AEROBIC", tags)
    assert _seg(segs) == {("aerobic", 1): (50.0, 1000.0)}


def test_window_starts_are_fully_inside_the_segment():
    starts = segment_window_starts(0.0, 130.0)
    assert np.allclose(starts, [0, 15, 30, 45, 60])
    assert np.all(starts + 60.0 <= 130.0)
    assert segment_window_starts(10.0, 60.0).size == 0       # shorter than one window
    assert np.allclose(segment_window_starts(10.0, 70.0), [10.0])


def test_wrong_tag_count_is_rejected():
    with pytest.raises(ValueError):
        session_segments("S01", "STRESS", TAGS_V1[:12])
    with pytest.raises(ValueError):
        session_segments("f01", "STRESS", TAGS_V1)
    with pytest.raises(ValueError):
        session_segments("S01", "STRESS", [100, 90] + TAGS_V1[2:])


def _write_signal(path, start, fs, values):
    values = np.asarray(values, dtype=float)
    cols = values.shape[1] if values.ndim == 2 else 1
    head = ",".join([start] * cols)
    rate = ",".join([f"{fs:.1f}"] * cols)
    with open(path, "w") as fh:
        fh.write(head + "\n" + rate + "\n")
        np.savetxt(fh, values.reshape(len(values), -1), fmt="%.4f", delimiter=",")


def _synthetic_root(tmp_path, rng):
    root = tmp_path / "wdd"
    stress = root / "STRESS" / "S01"
    aer = root / "AEROBIC" / "S01"
    stress.mkdir(parents=True)
    aer.mkdir(parents=True)
    dur_s, dur_a = 1300, 1100
    for folder, dur, tags in [(stress, dur_s, TAGS_V1), (aer, dur_a, [50, 400, 700, 1000])]:
        _write_signal(folder / "ACC.csv", START, 32, rng.integers(-60, 60, size=(dur * 32, 3)))
        t = np.arange(dur * 64) / 64.0
        bvp = np.sin(2 * np.pi * 1.1 * t) + 0.05 * rng.normal(size=t.size)
        _write_signal(folder / "BVP.csv", START, 64, bvp)
        _write_signal(folder / "EDA.csv", START, 4, 2 + np.cumsum(rng.normal(0, 0.01, dur * 4)))
        _write_signal(folder / "TEMP.csv", START, 4, 32 + np.cumsum(rng.normal(0, 0.005, dur * 4)))
        stamps = [(pd.Timestamp(START) + pd.Timedelta(seconds=s)).strftime("%Y-%m-%d %H:%M:%S")
                  for s in tags]
        (folder / "tags.csv").write_text("\n".join(stamps) + "\n")
    return str(root)


def test_build_feature_table_end_to_end_on_synthetic_session(tmp_path):
    rng = np.random.default_rng(0)
    root = _synthetic_root(tmp_path, rng)
    table = build_feature_table(root, subjects=["S01"], verbose=False)
    assert list(table.columns[:5]) == ["subject", "session", "start_s", "condition", "state"]
    assert list(table.columns[5:]) == FEATURE_NAMES
    assert set(table["subject"]) == {"S01"}
    assert set(table["state"]) == {0, 1, 2}
    assert np.isfinite(table[FEATURE_NAMES].to_numpy()).all()
    # Every window lies inside its own segment.
    segs = {("STRESS", s["condition"]): (s["start_s"], s["end_s"])
            for s in session_segments("S01", "STRESS", TAGS_V1)}
    segs.update({("AEROBIC", "aerobic"): (50.0, 1000.0)})
    for _, r in table.iterrows():
        a, b = segs[(r["session"], r["condition"])]
        assert a <= r["start_s"] and r["start_s"] + 60.0 <= b
    # Per-subject z-scoring: mean zero over the subject's windows.
    assert np.allclose(table[FEATURE_NAMES].mean().to_numpy(), 0.0, atol=1e-9)


def test_seed_keys_keep_wesad_numbers_and_index_string_ids():
    from calm.runner import subject_seed_keys
    assert subject_seed_keys(np.array([2, 3, 17])) == {2: 2, 3: 3, 17: 17}
    assert subject_seed_keys(["f01", "S01", "S03"]) == {"S01": 0, "S03": 1, "f01": 2}
