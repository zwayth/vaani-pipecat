import json

from vaani_pipecat.metrics import CallLog, percentile


def test_percentile():
    assert percentile([], 50) is None
    assert percentile([800], 95) == 800
    assert percentile([100, 200, 300, 400, 500], 50) == 300


def test_summary_counts_events(tmp_path):
    log = CallLog(tmp_path, "abc")
    for ms in (900, 1100, 1000):
        log.event("turn", voice_to_voice_ms=ms)
    log.event("interruption", detect_ms=420, stop_ms=30)
    log.event("false_endpoint")
    log.event("silence", action="nudge", count=1)
    log.event("drop", mid_reply=True)
    log.event("resume", connection=2)

    summary = log.summarise("caller_hung_up")

    assert summary["turns"] == 3
    assert summary["voice_to_voice_ms"]["p50"] == 1000
    assert summary["voice_to_voice_ms"]["max"] == 1100
    assert summary["interruptions"] == 1
    assert summary["interruption_stop_ms_p50"] == 30
    assert summary["false_endpoints"] == 1
    assert summary["silence_nudges"] == 1
    assert (summary["drops"], summary["resumes"]) == (1, 1)
    on_disk = json.loads((tmp_path / "calls" / "abc.summary.json").read_text())
    assert on_disk == summary


def test_log_survives_reconnects(tmp_path):
    """A resumed call appends to the same file, so the summary covers every connection."""
    CallLog(tmp_path, "abc").event("turn", voice_to_voice_ms=1000)
    CallLog(tmp_path, "abc").event("turn", voice_to_voice_ms=1200)
    assert CallLog(tmp_path, "abc").summarise("caller_hung_up")["turns"] == 2


def test_turn_numbering_continues_after_resume(tmp_path):
    log = CallLog(tmp_path, "abc")
    log.event("turn", voice_to_voice_ms=1000)
    assert CallLog(tmp_path, "abc").turn == 1
