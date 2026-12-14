import pytest

from vaani_pipecat.silence import SilencePolicy


def policy(max_nudges=2):
    return SilencePolicy(["still there?", "hello?"], "goodbye", max_nudges)


def test_nudges_then_hangs_up():
    p = policy()
    assert [p.on_silence().kind for _ in range(3)] == ["nudge", "nudge", "hang_up"]


def test_nudges_escalate_in_order():
    p = policy()
    assert p.on_silence().text == "still there?"
    assert p.on_silence().text == "hello?"
    assert p.on_silence().text == "goodbye"


def test_caller_speaking_resets_the_count():
    p = policy()
    p.on_silence()
    p.on_silence()
    p.on_caller_spoke()
    assert p.on_silence().kind == "nudge"


def test_zero_nudges_hangs_up_immediately():
    assert policy(max_nudges=0).on_silence().kind == "hang_up"


def test_needs_a_line_for_each_nudge():
    with pytest.raises(ValueError):
        SilencePolicy(["one"], "bye", max_nudges=2)
