"""Scripted test caller: drives real calls against the server and measures them from the caller's side.

It behaves like a phone: a continuous 20 ms audio stream (silence unless it is
"speaking"), playback-timed agent audio, and no special access to the server.

    uv run python client/caller.py happy
    uv run python client/caller.py barge_in
    uv run python client/caller.py silence
    uv run python client/caller.py drop          # caller's network dies mid-reply, reconnects
    uv run python client/caller.py stall         # half-open connection, redial before the server notices
    uv run python client/caller.py server_drop   # server started with FAULT_DROP_TURN=2
    uv run python client/caller.py line_gap      # caller's audio stops for 2.5 s while the agent talks
    uv run python client/caller.py quiet_gap     # line drops for 4 s while the caller is quiet
    uv run python client/caller.py survey        # structured interview, answers given ahead of time

Each run prints the transcript and latencies, and writes a mixed recording and a
JSON report to logs/caller/.
"""

import argparse
import asyncio
import hashlib
import json
import os
import time
import wave
from pathlib import Path

import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[1]

SEND_RATE, RECV_RATE = 16000, 24000
FRAME = SEND_RATE // 50  # 20 ms
AUDIBLE_RMS = 150
CACHE = ROOT / "client" / ".cache"
OUT = ROOT / "logs" / "caller"
CALLER_VOICE = os.environ.get("CALLER_VOICE", "am_michael")
KOKORO_DIR = Path.home() / ".cache" / "pipecat" / "kokoro-onnx"
_kokoro = None


def speech(text: str) -> np.ndarray:
    """Caller audio for `text`, synthesised locally with Kokoro and cached on disk.

    The caller's voice is deliberately a different speaker from the agent's.
    """
    global _kokoro
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (hashlib.sha1(f"kokoro-trim|{CALLER_VOICE}|{text}".encode()).hexdigest()[:16] + ".pcm")
    if not path.exists():
        if _kokoro is None:
            from kokoro_onnx import Kokoro

            _kokoro = Kokoro(str(KOKORO_DIR / "kokoro-v1.0.onnx"), str(KOKORO_DIR / "voices-v1.0.bin"))
        samples, rate = _kokoro.create(text, voice=CALLER_VOICE, speed=1.0, lang="en-us")
        # Trim leading and trailing silence so "end of speech" is the last word.
        voiced = np.flatnonzero(np.abs(samples) > 0.01)
        samples = samples[max(0, voiced[0] - rate // 50): voiced[-1] + rate // 50]
        x = samples.astype(np.float32) * 32767
        y = np.interp(np.arange(0, len(x), rate / SEND_RATE), np.arange(len(x)), x)
        path.write_bytes(np.clip(y, -32768, 32767).astype(np.int16).tobytes())
    return np.frombuffer(path.read_bytes(), dtype=np.int16)


class Caller:
    def __init__(self, url: str, agent: str = "support"):
        self.url = url
        self.agent = agent
        self.mic_open = True
        self.session: str | None = None
        self.ws = None
        self.t0 = time.monotonic()
        self.events: list[dict] = []
        self.transcript: list[tuple[str, str]] = []
        self.client_latency_ms: list[int] = []
        self.server_latency_ms: list[int] = []
        self.barge_ins: list[dict] = []
        self.last_agent_audio = float("-inf")
        self.agent_audio_since: float | None = None
        self.agent_turns = 0
        self.closed = asyncio.Event()
        self.close_reason: str | None = None
        self._speaking = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._stale: list = []
        # recording on a shared 16 kHz timeline
        self._rec_caller: list[tuple[float, np.ndarray]] = []
        self._rec_agent: list[tuple[float, np.ndarray]] = []

    def now(self) -> float:
        return time.monotonic() - self.t0

    # ---- connection -----------------------------------------------------------------
    async def connect(self) -> None:
        url = self.url + (f"?session={self.session}" if self.session else f"?agent={self.agent}")
        self.ws = await websockets.connect(url, max_size=None, ping_interval=None)
        self.closed.clear()
        self.close_reason = None
        self._speaking = asyncio.Queue()
        self._tasks = [asyncio.create_task(self._reader()), asyncio.create_task(self._mic())]

    async def drop_network(self) -> None:
        """Kill the connection without a close handshake, as a lost network would."""
        self.ws.transport.abort()
        await self.closed.wait()

    async def go_silent(self) -> None:
        """The network stops delivering in both directions but nothing is closed:
        a half-open connection. No more audio goes out, nothing is read (so the
        server's pings go unanswered), and the server gets no signal at all."""
        stale = self.ws
        for task in self._tasks:
            task.cancel()
        stale.transport.pause_reading()
        self._stale.append(stale)

    async def hang_up(self) -> None:
        await self.ws.send(json.dumps({"type": "bye"}))
        await asyncio.sleep(0.2)
        await self.ws.close()
        await self.closed.wait()

    async def _reader(self) -> None:
        try:
            async for msg in self.ws:
                t = self.now()
                if isinstance(msg, bytes):
                    pcm = np.frombuffer(msg, dtype=np.int16)
                    self._rec_agent.append((t, pcm))
                    # The transport pads the end of each reply with silence; only
                    # audible audio counts as the agent talking.
                    if pcm.size and np.sqrt(np.mean(pcm.astype(np.float32) ** 2)) > AUDIBLE_RMS:
                        if t - self.last_agent_audio > 0.4:
                            self.agent_audio_since = t
                        self.last_agent_audio = t
                    continue
                ev = json.loads(msg)
                ev["at"] = round(t, 3)
                self.events.append(ev)
                kind = ev.get("type")
                if kind == "session":
                    self.session = ev["session"]
                elif kind == "transcript":
                    self.agent_turns += ev["role"] == "agent"
                    self.transcript.append((ev["role"], ev["text"]))
                    print(f"  {ev['role']:>6}: {ev['text']}")
                elif kind == "turn_latency":
                    self.server_latency_ms.append(ev["voice_to_voice_ms"])
                elif kind == "line":
                    print(f"  [{t:6.2f}s] server: line {ev['state']}" + (f" (gap {ev['gap_ms']} ms)" if "gap_ms" in ev else ""))
                elif kind == "survey":
                    print(f"  [{t:6.2f}s] answers: {ev['answers']}" + (f"  answered ahead: {ev['ahead']}" if ev["ahead"] else ""))
                elif kind == "end":
                    print(f"  [{t:6.2f}s] agent is ending the call ({ev['reason']})")
                elif kind == "clear" and self.agent_talking(0.3):
                    print(f"  [{t:6.2f}s] agent interrupted, playback cleared")
        except websockets.ConnectionClosed as e:
            self.close_reason = f"{e.rcvd.code if e.rcvd else 'no close frame'}"
        finally:
            for task in self._tasks:
                if task is not asyncio.current_task():
                    task.cancel()
            self.closed.set()

    async def _mic(self) -> None:
        start, n, buf = time.monotonic(), 0, np.zeros(0, np.int16)
        silence = np.zeros(FRAME, np.int16)
        while True:
            if len(buf) < FRAME and not self._speaking.empty():
                buf = np.concatenate([buf, self._speaking.get_nowait()])
            if len(buf) >= FRAME:
                frame, buf = buf[:FRAME], buf[FRAME:]
            else:
                frame = silence
            self._rec_caller.append((self.now(), frame))
            if self.mic_open:  # closed: frames are lost on the way, as on a bad line
                await self.ws.send(frame.tobytes())
            n += 1
            lag = time.monotonic() - (start + n * 0.02)
            if lag > 0.1:
                # Fell behind (the process stalled). A phone does not replay lost
                # time in a burst; skip ahead instead.
                start, n = time.monotonic(), 0
            await asyncio.sleep(max(0.0, start + n * 0.02 - time.monotonic()))

    # ---- conversation -------------------------------------------------------------------
    def agent_talking(self, quiet: float = 0.6) -> bool:
        return self.now() - self.last_agent_audio < quiet

    async def wait_agent_done(self, after: int | None = None, timeout: float = 40.0, quiet: float = 0.6) -> None:
        """Wait until the agent has finished a turn (beyond `after` turns) and gone quiet.

        Audio gaps alone are not a reliable end of turn: a TTS slower than real
        time leaves pauses between sentences. The server's end-of-turn event is.
        """
        after = self.agent_turns if after is None else after
        start = self.now()
        while self.now() - start < timeout and not self.closed.is_set():
            if self.agent_turns > after and not self.agent_talking(quiet):
                return
            await asyncio.sleep(0.05)

    async def say(self, text: str, wait_reply: bool = True) -> float:
        """Speak `text`; returns the time the last word was sent."""
        audio = speech(text)
        print(f"  [{self.now():6.2f}s] caller says: {text}")
        turns = self.agent_turns
        await self._speaking.put(audio)
        await asyncio.sleep(len(audio) / SEND_RATE)
        end = self.now()
        if wait_reply:
            first = await self._first_agent_audio_after(end)
            if first is not None:
                self.client_latency_ms.append(round((first - end) * 1000))
            await self.wait_agent_done(after=turns)
        return end

    async def _first_agent_audio_after(self, t: float, timeout: float = 15.0) -> float | None:
        while self.now() - t < timeout and not self.closed.is_set():
            if self.agent_audio_since is not None and self.agent_audio_since > t:
                return self.agent_audio_since
            await asyncio.sleep(0.01)
        return None

    async def wait_agent_speaking_for(self, secs: float, timeout: float = 20.0) -> None:
        """Wait until the agent has been audibly talking, without a pause, for `secs`."""
        start = self.now()
        while self.now() - start < timeout:
            since = self.agent_audio_since
            if since is not None and self.agent_talking(0.1) and self.now() - since >= secs:
                return
            await asyncio.sleep(0.02)

    async def barge_in(self, text: str) -> None:
        """Talk over the agent and time how long it takes to stop."""
        start = self.now()
        audio = speech(text)
        print(f"  [{start:6.2f}s] caller talks over the agent: {text}")
        await self._speaking.put(audio)
        clear = None
        deadline = start + len(audio) / SEND_RATE + 3
        while self.now() < deadline:
            clear = next((e["at"] for e in self.events if e.get("type") == "clear" and e["at"] >= start), None)
            if clear is not None and not self.agent_talking(0.3):
                break
            await asyncio.sleep(0.02)
        stopped = self.last_agent_audio
        self.barge_ins.append({
            "clear_after_ms": round((clear - start) * 1000) if clear is not None else None,
            "audio_stopped_after_ms": round((stopped - start) * 1000) if stopped >= start else 0,
        })
        await asyncio.sleep(max(0.0, start + len(audio) / SEND_RATE - self.now()))
        end = self.now()
        turns = self.agent_turns
        first = await self._first_agent_audio_after(end)
        if first is not None:
            self.client_latency_ms.append(round((first - end) * 1000))
        await self.wait_agent_done(after=turns)

    # ---- report ------------------------------------------------------------------------------
    def save(self, scenario: str) -> Path:
        OUT.mkdir(parents=True, exist_ok=True)
        total = int((self.now() + 1) * SEND_RATE)
        mix = np.zeros(total, np.float32)
        for t, pcm in self._rec_caller:
            i = int(t * SEND_RATE)
            mix[i:i + len(pcm)] += pcm[: max(0, total - i)].astype(np.float32)
        for t, pcm in self._rec_agent:
            x = pcm.astype(np.float32)
            y = np.interp(np.linspace(0, len(x), int(len(x) * SEND_RATE / RECV_RATE), endpoint=False), np.arange(len(x)), x)
            i = int(t * SEND_RATE)
            mix[i:i + len(y)] += y[: max(0, total - i)]
        mix = np.clip(mix, -32768, 32767).astype(np.int16)
        name = f"{scenario}-{self.session or 'nosession'}"
        with wave.open(str(OUT / f"{name}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SEND_RATE)
            w.writeframes(mix.tobytes())
        report = {
            "scenario": scenario, "session": self.session,
            "client_latency_ms": self.client_latency_ms,
            "server_voice_to_voice_ms": self.server_latency_ms,
            "barge_ins": self.barge_ins,
            "transcript": self.transcript,
            "events": [e for e in self.events if e.get("type") != "turn_latency"],
        }
        (OUT / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return OUT / f"{name}.wav"


LINES = {
    "lamp": "Hi Aria. I ordered a table lamp last week and it still hasn't arrived.",
    "order_id": "Sure, it's four eight two nine one seven.",
    "refund_yes": "Yes, please refund the delivery fee.",
    "bye": "No, that's everything. Thank you so much.",
    "policy": "Hi. Can you explain how your return policy works, and how long refunds take?",
    "barge": "Sorry, actually, I just want to know if I can return a lamp.",
    "thanks_bye": "Okay, thanks. That's all, bye.",
    "lamp_with_id": "My table lamp hasn't arrived. The order ID is four eight two nine one seven.",
    "after_resume": "Okay. No, that's all, thanks. Bye.",
    "survey_consent": "Yes, that's fine.",
    "survey_town": "I live in Kisangani. It's me, my wife and our three children, and two of them are under five.",
    "survey_vaccines": "Yes, they've had all of them.",
    "survey_clinic": "About two hours by bus, and the fare is expensive, so we don't go very often.",
    "survey_extra": "No, I think that's everything.",
}


async def scenario_happy(c: Caller):
    await c.connect()
    await c.wait_agent_done()
    await c.say(LINES["lamp"])
    await c.say(LINES["order_id"])
    await c.say(LINES["refund_yes"])
    await c.say(LINES["bye"])
    await c.hang_up()


async def scenario_barge_in(c: Caller):
    await c.connect()
    await c.wait_agent_done()
    await c.say(LINES["policy"], wait_reply=False)
    await c.wait_agent_speaking_for(0.8)
    await c.barge_in(LINES["barge"])
    await c.say(LINES["thanks_bye"])
    await c.hang_up()


async def scenario_silence(c: Caller):
    await c.connect()
    await c.wait_agent_done()
    print(f"  [{c.now():6.2f}s] caller goes silent")
    await asyncio.wait_for(c.closed.wait(), timeout=90)
    ended = [e for e in c.events if e.get("type") == "end"]
    print(f"  [{c.now():6.2f}s] call closed by agent: {bool(ended)}")


async def scenario_drop(c: Caller):
    await c.connect()
    await c.wait_agent_done()
    await c.say(LINES["lamp_with_id"], wait_reply=False)
    await c._first_agent_audio_after(c.now() - 0.1)
    await asyncio.sleep(1.2)
    print(f"  [{c.now():6.2f}s] caller's network drops (no close frame)")
    await c.drop_network()
    await asyncio.sleep(3)
    print(f"  [{c.now():6.2f}s] caller reconnects to session {c.session}")
    await c.connect()
    await c.wait_agent_done()
    await c.say(LINES["after_resume"])
    await c.hang_up()


async def scenario_stall(c: Caller):
    """Half-open connection: the caller's network goes dead without a reset, and the
    caller redials before the server's ping timeout has noticed. The server must
    hand the session to the new connection, not reject it as a duplicate."""
    await c.connect()
    await c.wait_agent_done()
    await c.say(LINES["lamp_with_id"], wait_reply=False)
    await c.wait_agent_speaking_for(1.0)
    print(f"  [{c.now():6.2f}s] caller's network goes dead (half-open: no close, no reset)")
    await c.go_silent()
    await asyncio.sleep(2)
    print(f"  [{c.now():6.2f}s] caller redials session {c.session} before the server has noticed")
    await c.connect()
    await c.wait_agent_done()
    await c.say(LINES["after_resume"])
    await c.hang_up()
    for ws in c._stale:
        ws.transport.abort()


async def scenario_server_drop(c: Caller):
    await c.connect()
    await c.wait_agent_done()
    await c.say(LINES["lamp_with_id"], wait_reply=False)
    await asyncio.wait_for(c.closed.wait(), timeout=40)
    print(f"  [{c.now():6.2f}s] connection closed by server (code {c.close_reason}); reconnecting")
    await asyncio.sleep(1)
    await c.connect()
    await c.wait_agent_done()
    await c.say(LINES["after_resume"])
    await c.hang_up()


async def scenario_line_gap(c: Caller):
    """The caller's audio stops arriving for 2.5 s while the agent is talking (the
    socket stays up). The agent should stop, then repeat what was lost."""
    await c.connect()
    await c.wait_agent_done()
    await c.say(LINES["policy"], wait_reply=False)
    await c.wait_agent_speaking_for(0.8)
    print(f"  [{c.now():6.2f}s] caller's audio stops arriving (line breaks up)")
    turns = c.agent_turns
    c.mic_open = False
    await asyncio.sleep(2.5)
    c.mic_open = True
    print(f"  [{c.now():6.2f}s] caller's audio is back")
    await c.wait_agent_done(after=turns + 1)
    await c.say(LINES["thanks_bye"])
    await c.hang_up()


async def scenario_quiet_gap(c: Caller):
    """The line drops for 4 s while nobody is talking. Those seconds should not
    count as the caller being silent, so the check-in comes later than usual."""
    await c.connect()
    await c.wait_agent_done()
    done = c.now()
    await asyncio.sleep(3)
    print(f"  [{c.now():6.2f}s] caller's audio stops arriving")
    c.mic_open = False
    await asyncio.sleep(4)
    c.mic_open = True
    print(f"  [{c.now():6.2f}s] caller's audio is back")
    turns = c.agent_turns
    await c.wait_agent_done(after=turns, timeout=30)
    print(f"  [{c.now():6.2f}s] check-in came {c.now() - done:.1f}s after the agent finished (7 s without the gap)")
    await c.hang_up()


async def scenario_survey(c: Caller):
    """Structured interview where one answer covers several questions."""
    c.agent = "survey"
    await c.connect()
    await c.wait_agent_done()
    for key in ("survey_consent", "survey_town", "survey_vaccines", "survey_clinic", "survey_extra"):
        await c.say(LINES[key])
        if c.closed.is_set():
            break
    await asyncio.wait_for(c.closed.wait(), timeout=30)


SCENARIOS = {"happy": scenario_happy, "barge_in": scenario_barge_in, "silence": scenario_silence,
             "drop": scenario_drop, "stall": scenario_stall, "server_drop": scenario_server_drop,
             "line_gap": scenario_line_gap, "quiet_gap": scenario_quiet_gap, "survey": scenario_survey}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", choices=SCENARIOS)
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    args = ap.parse_args()
    for text in LINES.values():  # render before dialling, so nothing stalls mid-call
        speech(text)
    c = Caller(args.url)
    print(f"== {args.scenario}")
    await SCENARIOS[args.scenario](c)
    path = c.save(args.scenario)
    print(f"\nclient round-trip latency (ms): {c.client_latency_ms}")
    print(f"server voice-to-voice (ms):     {c.server_latency_ms}")
    if c.barge_ins:
        print(f"barge-ins: {c.barge_ins}")
    print(f"recording: {path}")


if __name__ == "__main__":
    asyncio.run(main())
