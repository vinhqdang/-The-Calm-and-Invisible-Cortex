"""Dataset 5 (office) psychopy log parser and task segments on a synthetic log."""

import pytest

from calm.features_office import find_segments, parse_log

# psychopy seconds 14.3078 is unix 1000.0, so the offset is 985.6922.
LOG = "\n".join([
    "9.6584\tWARNING\tRequested an unavailable screen number - using first available.",
    "14.3078\tEXP\tstart_welcome_logging: 1000.0",
    "174.8641 \tEXP \tstart_video_logging: 1160.5563",
    "20.0\tEXP\tRoutine Relaxation-Video started at 2023-01-01 00:00:20.000000",
    "620.0\tEXP\tRoutine Relaxation-Video with instructions finished at 2023-01-01 00:10:20.0",
    "620.5\tEXP\tRoutine Delay started at 2023-01-01 00:10:20.5",
    "621.0\tEXP\tRoutine Eye Closing Routine started at 2023-01-01 00:10:21.0",
    "621.2\tEXP\tRoutine Delay started at 2023-01-01 00:10:21.2",
    "681.0\tEXP\tRoutine NASA started at 2023-01-01 00:11:21.0",
    "700.0\tEXP\tRoutine Example Stroop level HARD started at 2023-01-01 00:11:40.0",
    "710.0\tEXP\tRoutine Example Stroop level HARD finished at 2023-01-01 00:11:50.0",
    "Press [SPACE] to start. started at 2023-01-01 00:11:50.0",
])


def test_parse_log_offset_segments_and_missing_tasks():
    offset, events = parse_log(LOG)
    assert offset == pytest.approx(985.6922, abs=1e-6)
    unix = [(t + offset, name, kind) for t, name, kind in events]

    segments, messages = find_segments(unix, "OF_99 Lab1")
    by_cond = {s["condition"]: s for s in segments}
    assert set(by_cond) == {"video", "eyes_closed"}
    video = by_cond["video"]
    assert video["state"] == 0
    assert video["end_unix"] - video["start_unix"] == pytest.approx(600.0, abs=1e-6)
    # No 'Eye Closing Routine finished' line: the end is the next non-Delay routine start.
    eyes = by_cond["eyes_closed"]
    assert eyes["end_unix"] - eyes["start_unix"] == pytest.approx(60.0, abs=1e-6)
    # The practice Stroop block is not the strained Stroop segment.
    assert any("'stroop_hard' not found" in m for m in messages)
    assert any("'nback' not found" in m for m in messages)
    assert any("'eyes_closed' has no finished line" in m for m in messages)


def test_parse_log_rejects_disagreeing_markers():
    bad = LOG + "\n300.0\tEXP\tstart_nback_logging: 1400.0"  # offset 1100, not 985.7
    with pytest.raises(ValueError, match="disagree"):
        parse_log(bad)
