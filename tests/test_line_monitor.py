from pipecat.frames.frames import InputAudioRawFrame
from pipecat.tests.utils import SleepFrame, run_test

from vaani_pipecat.processors import LineMonitor


def audio():
    return InputAudioRawFrame(audio=b"\x00\x00" * 320, sample_rate=16000, num_channels=1)


def monitor(events):
    async def start(elapsed):
        events.append("start")

    async def long(elapsed):
        events.append("long")

    async def end(duration, was_long):
        events.append(("end", round(duration, 1), was_long))

    return LineMonitor(detect_secs=0.2, act_secs=0.5, on_gap_start=start, on_gap_long=long, on_gap_end=end)


async def test_steady_audio_is_not_a_gap():
    events = []
    frames = []
    for _ in range(10):
        frames += [audio(), SleepFrame(0.02)]
    await run_test(monitor(events), frames_to_send=frames)
    assert events == []


async def test_short_gap():
    events = []
    await run_test(monitor(events), frames_to_send=[audio(), SleepFrame(0.3), audio()])
    assert events[0] == "start"
    assert events[-1][0] == "end" and events[-1][2] is False


async def test_long_gap_fires_once_then_recovers():
    events = []
    m = monitor(events)
    await run_test(m, frames_to_send=[audio(), SleepFrame(0.8), audio()])
    assert events[:2] == ["start", "long"]
    kind, duration, was_long = events[2]
    assert kind == "end" and was_long and 0.7 <= duration <= 1.0
    assert 0.7 <= m.gap_seconds_since(0) <= 1.0


async def test_no_gap_before_the_first_frame():
    events = []
    await run_test(monitor(events), frames_to_send=[SleepFrame(0.4), audio()])
    assert events == []
