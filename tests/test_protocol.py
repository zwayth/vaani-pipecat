import json

from pipecat.frames.frames import InputAudioRawFrame, InterruptionFrame, OutputAudioRawFrame

from vaani_pipecat.protocol import CallSerializer


async def test_binary_becomes_caller_audio():
    s = CallSerializer(16000, 24000)
    frame = await s.deserialize(b"\x01\x00" * 320)
    assert isinstance(frame, InputAudioRawFrame)
    assert frame.sample_rate == 16000
    assert len(frame.audio) == 640


async def test_odd_length_audio_is_dropped():
    s = CallSerializer(16000, 24000)
    assert await s.deserialize(b"\x01\x00\x02") is None


async def test_bye_marks_a_deliberate_hang_up():
    s = CallSerializer(16000, 24000)
    assert not s.caller_said_bye
    assert await s.deserialize(json.dumps({"type": "bye"})) is None
    assert s.caller_said_bye


async def test_garbage_text_is_ignored():
    s = CallSerializer(16000, 24000)
    assert await s.deserialize("not json") is None
    assert not s.caller_said_bye


async def test_clear_is_sent_only_after_agent_audio():
    s = CallSerializer(16000, 24000)
    # a caller turn with nothing playing: nothing to clear
    assert await s.serialize(InterruptionFrame()) is None

    audio = OutputAudioRawFrame(audio=b"\x00\x00" * 480, sample_rate=24000, num_channels=1)
    assert isinstance(await s.serialize(audio), bytes)
    assert json.loads(await s.serialize(InterruptionFrame())) == {"type": "clear"}
    assert await s.serialize(InterruptionFrame()) is None
