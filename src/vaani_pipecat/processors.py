"""Small processors that track the call for recovery and fault injection.

Processors placed after the output transport only see a frame once the
transport has sent it, so they see what the caller has actually been sent,
not what is still queued.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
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
    agent_speaking: bool = False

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
        if isinstance(frame, BotStartedSpeakingFrame):
            self._state.agent_speaking = True
        elif isinstance(frame, TTSTextFrame) and self._state.in_flight:
            self._state.heard.append(frame.text)
        elif isinstance(frame, (BotStoppedSpeakingFrame, InterruptionFrame)):
            self._state.in_flight = False
            self._state.agent_speaking = False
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


class LineMonitor(FrameProcessor):
    """Tells a silent caller apart from a line that has stopped carrying audio.

    The client sends audio continuously, silence included, every 20 ms. So a
    quiet caller still produces frames, while a network or carrier dropout
    produces none. This watches frame arrival right after the input transport:

      on_gap_start(elapsed)        no audio for `detect_secs`
      on_gap_long(elapsed)         still none after `act_secs` (once per gap)
      on_gap_end(duration, long)   audio is arriving again

    It keeps the history of gaps, so the silence timer can tell how much of a
    quiet spell was really the line.
    """

    def __init__(self, detect_secs: float, act_secs: float,
                 on_gap_start: Callable[[float], Awaitable[None]],
                 on_gap_long: Callable[[float], Awaitable[None]],
                 on_gap_end: Callable[[float, bool], Awaitable[None]],
                 clock: Callable[[], float] = time.monotonic, **kwargs):
        super().__init__(**kwargs)
        self._detect, self._act = detect_secs, act_secs
        self._on_start, self._on_long, self._on_end = on_gap_start, on_gap_long, on_gap_end
        self._clock = clock
        self._last: float | None = None
        self._gap_since: float | None = None
        self._long = False
        self._gaps: list[tuple[float, float]] = []
        self._watch: asyncio.Task | None = None

    @property
    def in_gap(self) -> bool:
        return self._gap_since is not None

    def gap_seconds_since(self, t: float) -> float:
        """Seconds without audio since monotonic time `t`, including a gap still open."""
        now = self._clock()
        spans = [*self._gaps, (self._gap_since, now)] if self._gap_since is not None else self._gaps
        return sum(max(0.0, end - max(start, t)) for start, end in spans)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self._watch = self.create_task(self._watch_loop(), name="line-monitor")
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self._stop()
        elif isinstance(frame, InputAudioRawFrame):
            now = self._clock()
            if self._gap_since is not None:
                started, was_long = self._gap_since, self._long
                self._gaps.append((started, now))
                self._gap_since, self._long = None, False
                await self._on_end(now - started, was_long)
            self._last = now
        await self.push_frame(frame, direction)

    async def _watch_loop(self):
        while True:
            await asyncio.sleep(0.05)
            if self._last is None:
                continue
            silent_for = self._clock() - self._last
            if self._gap_since is None and silent_for >= self._detect:
                self._gap_since = self._last
                await self._on_start(silent_for)
            elif self._gap_since is not None and not self._long and silent_for >= self._act:
                self._long = True
                await self._on_long(silent_for)

    async def _stop(self):
        if self._watch:
            await self.cancel_task(self._watch)
            self._watch = None

    async def cleanup(self):
        await self._stop()
        await super().cleanup()
