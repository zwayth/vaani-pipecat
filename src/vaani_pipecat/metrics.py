"""Per-call event log and latency summary.

Every call writes logs/calls/<session>.jsonl, one JSON object per event, and a
<session>.summary.json when the call ends. Latency is measured on the server
from the moment voice activity stops to the moment the agent's first audio is
sent (Pipecat's UserBotLatencyObserver), with the time broken down by stage.
That excludes the network and the client's playback buffer; the test caller
measures the full round trip from its side.
"""

import json
import statistics
import time
from pathlib import Path

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(p) - 1]


class CallLog:
    def __init__(self, log_dir: Path, session_id: str):
        self.session_id = session_id
        self._dir = log_dir / "calls"
        self._dir.mkdir(parents=True, exist_ok=True)
        self.path = self._dir / f"{session_id}.jsonl"
        # A resumed call appends to the same file; keep numbering turns from there.
        self.turn = sum(r["event"] == "turn" for r in self.rows())

    def event(self, kind: str, **data) -> dict:
        row = {"t": round(time.time(), 3), "session": self.session_id, "event": kind, **data}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def write_json(self, suffix: str, data: dict) -> None:
        path = self._dir / f"{self.session_id}.{suffix}.json"
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]

    def summarise(self, reason: str) -> dict:
        rows = self.rows()
        turns = [r["voice_to_voice_ms"] for r in rows if r["event"] == "turn"]
        stops = [r["stop_ms"] for r in rows if r["event"] == "interruption" and r.get("stop_ms") is not None]
        summary = {
            "session": self.session_id,
            "ended": reason,
            "turns": len(turns),
            "voice_to_voice_ms": {
                "p50": percentile(turns, 50), "p95": percentile(turns, 95),
                "max": max(turns) if turns else None,
            },
            "interruptions": sum(r["event"] == "interruption" for r in rows),
            "interruption_stop_ms_p50": percentile(stops, 50),
            "false_endpoints": sum(r["event"] == "false_endpoint" for r in rows),
            "silence_nudges": sum(r["event"] == "silence" and r["action"] == "nudge" for r in rows),
            "errors": sum(r["event"] == "error" for r in rows),
            "line_gaps": sum(r["event"] == "line_gap" for r in rows),
            "answered_ahead": sum(len(r.get("ahead", [])) for r in rows if r["event"] == "answers"),
            "questions_reworded": sum(r["event"] == "question" and not r["verbatim"] for r in rows),
            "drops": sum(r["event"] == "drop" for r in rows),
            "resumes": sum(r["event"] == "resume" for r in rows),
        }
        (self._dir / f"{self.session_id}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info(f"call {self.session_id} ended ({reason}): {summary}")
        return summary


class InterruptionObserver(BaseObserver):
    """Records the two ways a caller's speech can cut across the agent.

    interruption: the caller talks over the agent while it is speaking.
        detect_ms: caller starts speaking -> pipeline treats it as an interruption
                   (with a min-words start strategy this waits for the transcript)
        stop_ms:   interruption -> agent audio stops going out
    false_endpoint: the caller paused mid-thought, the turn was closed, and a reply
        was being prepared, then the caller carried on. The reply is thrown away
        before any of it is spoken. Frequent false endpoints mean the end-of-turn
        timeout is too short; none at all may mean it is longer than it needs to be.
    """

    def __init__(self, log: CallLog, **kwargs):
        super().__init__(**kwargs)
        self._log = log
        self._bot_speaking = False
        self._user_started: float | None = None
        self._interrupted_at: float | None = None
        self._pending: dict | None = None
        self._reply_pending = False

    async def on_push_frame(self, data: FramePushed):
        if not data.first_push:
            return
        frame, now = data.frame, time.monotonic()
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            self._reply_pending = False
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._reply_pending = True
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self._user_started = now
        elif isinstance(frame, InterruptionFrame) and not self._bot_speaking and self._reply_pending:
            self._reply_pending = False
            self._log.event("false_endpoint")
        elif isinstance(frame, InterruptionFrame) and self._bot_speaking and self._interrupted_at is None:
            self._interrupted_at = now
            detect = (now - self._user_started) * 1000 if self._user_started else None
            self._pending = {"detect_ms": round(detect) if detect is not None else None}
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            if self._interrupted_at is not None and self._pending is not None:
                self._pending["stop_ms"] = round((now - self._interrupted_at) * 1000)
                self._log.event("interruption", **self._pending)
            self._interrupted_at = None
            self._pending = None
