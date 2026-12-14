"""Wire format between the agent and a client.

Binary messages are audio: 16-bit little-endian mono PCM, 16 kHz from the
client and 24 kHz to it. Text messages are JSON control events:

  client -> agent   {"type": "bye"}                 caller hung up on purpose
  agent -> client   {"type": "session", ...}        session id, and whether it resumed
                    {"type": "clear"}               interrupted: drop any queued playback
                    {"type": "transcript", ...}     role + text of a finished turn
                    {"type": "turn_latency", ...}   per-turn latency, for the client's display
                    {"type": "end", "reason": ...}  agent is ending the call

A connection that closes without "bye" (and without "end") is treated as a
dropped line, whatever the close code says: on a real network failure there
often is no close frame at all.
"""

import json

from pipecat.frames.frames import (
    AudioRawFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer


class CallSerializer(FrameSerializer):
    def __init__(self, in_rate: int, out_rate: int):
        super().__init__()
        self._in_rate = in_rate
        self._out_rate = out_rate
        self.caller_said_bye = False
        self._audio_since_clear = False

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, InterruptionFrame):
            # Pipecat interrupts at the start of every caller turn. The client only
            # needs to hear about it if agent audio went out since the last one.
            await self._reset_audio_out()
            if not self._audio_since_clear:
                return None
            self._audio_since_clear = False
            return json.dumps({"type": "clear"})
        if isinstance(frame, AudioRawFrame):
            self._audio_since_clear = True
            return await self._resample_audio_out(frame) or None
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            return json.dumps(frame.message)
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, bytes):
            if not data or len(data) % 2:
                return None
            return InputAudioRawFrame(audio=data, sample_rate=self._in_rate, num_channels=1)
        try:
            message = json.loads(data)
        except ValueError:
            return None
        if isinstance(message, dict) and message.get("type") == "bye":
            self.caller_said_bye = True
        return None
