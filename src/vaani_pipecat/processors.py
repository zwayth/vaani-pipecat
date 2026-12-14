"""Small processors that track the call for recovery and fault injection.

Processors placed after the output transport only see a frame once the
transport has sent it, so they see what the caller has actually been sent,
not what is still queued.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


@dataclass
class ReplyState:
    """The agent's reply in progress, as seen from both sides of the TTS.

    `intended` is the full text the LLM produced for the reply; `heard` is the
    part whose audio has actually been sent. TTS services without word
    timestamps release a sentence's text only after its audio, so `heard` can lag
    by up to a sentence; `intended` is what lets a resumed call still finish it.
    """

    intended: list[str] = field(default_factory=list)
    heard: list[str] = field(default_factory=list)
    in_flight: bool = False

    def cut_off(self) -> tuple[str, str] | None:
        """(intended, heard) if the reply was unfinished, else None."""
        if not self.in_flight:
            return None
        intended = "".join(self.intended).strip()
        return (intended, " ".join(self.heard).strip()) if intended else None


class ReplyCapture(FrameProcessor):
    """Between the LLM and the TTS: records the text of each reply."""

    def __init__(self, state: ReplyState, **kwargs):
        super().__init__(**kwargs)
        self._state = state

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMFullResponseStartFrame):
            self._state.intended, self._state.heard, self._state.in_flight = [], [], True
        elif isinstance(frame, LLMTextFrame):
            self._state.intended.append(frame.text)
        elif isinstance(frame, InterruptionFrame):
            self._state.in_flight = False
        await self.push_frame(frame, direction)


class PlaybackCapture(FrameProcessor):
    """After the output transport: records what has been sent, and when the reply ends."""

    def __init__(self, state: ReplyState, **kwargs):
        super().__init__(**kwargs)
        self._state = state

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSTextFrame) and self._state.in_flight:
            self._state.heard.append(frame.text)
        elif isinstance(frame, (BotStoppedSpeakingFrame, InterruptionFrame)):
            self._state.in_flight = False
        await self.push_frame(frame, direction)


class DropInjector(FrameProcessor):
    """Simulates the network dropping in the middle of an agent reply.

    In the given reply (1-based, counting the greeting), once the agent has been
    speaking for `after_ms`, calls `drop` once. The server's drop closes the
    socket without a goodbye, so it exercises the same path as a real failure.

    It times from BotStartedSpeakingFrame instead of counting audio bytes: the
    output transport paces audio in real time, so elapsed time is audio played,
    and speaking frames are system frames that can overtake queued audio, so
    counting bytes against them would be order-sensitive.
    """

    def __init__(self, turn: int, after_ms: int, drop: Callable[[], Awaitable[None]], **kwargs):
        super().__init__(**kwargs)
        self._turn = turn
        self._after = after_ms / 1000
        self._drop = drop
        self._reply = 0
        self._timer: asyncio.Task | None = None
        self._fired = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame):
            self._reply += 1
            if self._reply == self._turn and not self._fired:
                self._timer = self.create_task(self._fire_later(), name="drop-injector")
        elif isinstance(frame, (BotStoppedSpeakingFrame, InterruptionFrame)):
            await self._stop_timer()
        await self.push_frame(frame, direction)

    async def _fire_later(self):
        await asyncio.sleep(self._after)
        self._fired = True
        logger.warning(f"fault injection: dropping the connection {self._after * 1000:.0f} ms into reply {self._reply}")
        await self._drop()

    async def _stop_timer(self):
        if self._timer:
            await self.cancel_task(self._timer)
            self._timer = None

    async def cleanup(self):
        await self._stop_timer()
        await super().cleanup()
