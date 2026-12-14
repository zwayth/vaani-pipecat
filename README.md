# vaani-pipecat

A real-time voice support agent built on [Pipecat](https://github.com/pipecat-ai/pipecat), focused on the parts of a voice call that break in practice: callers talking over the agent, callers going quiet, and connections dropping mid-sentence. Every call is logged with per-turn latency broken down by stage.

The agent is Aria, a support agent for a fictional home decor store. She can check an order, handle a delay, issue a delivery-fee refund and explain returns.

```
caller ─► WebSocket ─► STT ─► turn-taking ─► LLM ─► TTS ─► WebSocket ─► caller
            16 kHz PCM16       (VAD, barge-in,            24 kHz PCM16
            + JSON events       idle timer)                + "clear" on interruption
```

## What it handles

| | How |
|---|---|
| **Interruptions** | The caller can talk over the agent. The server stops sending audio and tells the client to flush what it has buffered (`{"type": "clear"}`), then answers what the caller said instead of finishing its old sentence. With a streaming STT, barge-in needs at least 2 real words, so "mm-hmm" and coughs don't cut the agent off. |
| **Silence** | If the caller says nothing for 7 s after the agent finishes, the agent checks in, then checks in again, then says goodbye and ends the call. Speech resets the count. |
| **Dropped connections** | A connection that closes without the client's `bye` is a drop, not a hang-up. The session is held for 30 s. Reconnecting with `?session=<id>` restores the conversation, including the reply the agent was in the middle of: it says the line cut out and finishes the point without repeating what the caller already heard. A half-open connection (network gone, no reset) is detected by WebSocket pings, and a redial that arrives before the server notices takes over the old session. |
| **Latency logging** | Every caller turn logs voice-to-voice time (end of caller speech to first agent audio) with a per-stage breakdown: endpointing, STT, turn detection, LLM, TTS. Each call gets a JSONL event log and a summary with p50/p95. A report command aggregates across calls. |
| **Fault injection** | `FAULT_DROP_TURN=N` makes the server kill the socket partway through the agent's Nth reply, so the recovery path can be exercised on demand. The test caller can also drop its own network, either abruptly or as a half-open connection. |

The design choices, and what turned out to be hard, are in [DESIGN.md](DESIGN.md).

## Run it

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env        # add GROQ_API_KEY at minimum
uv sync
uv run python -m vaani_pipecat.server
```

Open http://localhost:8000 to talk to the agent from the browser. The page shows the transcript, interruptions and the per-turn latency table, and has a button that drops the connection and resumes it.

### Providers

Only a Groq key is required. Speech providers are chosen from what is configured:

| | default | used when its key is set |
|---|---|---|
| STT | Groq Whisper (segmented) | Deepgram (streaming, interim words) |
| LLM | Groq, `qwen/qwen3.8-27b`, reasoning off | |
| TTS | Kokoro, runs locally on the CPU | Cartesia (streaming) |

The streaming providers are what a production deployment should use. The defaults exist so the project runs with a single free key. Kokoro downloads its model (about 350 MB) on first start.

## Test it

```bash
uv run pytest                                  # unit and pipeline tests
uv run python client/caller.py happy           # scripted calls against a running server
uv run python client/caller.py barge_in
uv run python client/caller.py silence
uv run python client/caller.py drop            # caller's network dies mid-reply, redials
uv run python client/caller.py stall           # half-open connection, redial before the server notices
uv run python client/caller.py server_drop     # server started with FAULT_DROP_TURN=2
uv run python -m vaani_pipecat.report          # latency across all logged calls
```

The scripted caller behaves like a phone line. It sends a continuous 20 ms audio stream (silence when not speaking) and renders its lines with a different voice from the agent's. It measures round-trip latency from its own side, which lets you cross-check the server's numbers. Each run saves a mixed recording and a JSON report under `logs/caller/`.

## Measured

From the scripted calls above, run locally on a 6-core laptop. Turns are the caller's turns; the greeting, nudges and resume lines are excluded.

| stage | median | max |
|---|---|---|
| endpointing (VAD silence) | 200 ms | 200 ms |
| transcription (Groq Whisper) | 241 ms | 326 ms |
| turn detection | 348 ms | 407 ms |
| LLM first token (Groq Qwen) | 166 ms | 229 ms |
| TTS first audio (Kokoro on CPU) | 1087 ms | 2310 ms |
| **voice-to-voice** | **p50 2076 ms, p95 3029 ms** | |

- **Where the time goes:** Kokoro on a CPU accounts for about half of the total, and every other stage adds up to about 1 s. A streaming TTS is the change that matters most.
- **Barge-in:** the client's audio was cleared 391 ms after the caller started talking over the agent. Most of that is the 200 ms of speech that voice activity detection needs before it believes it.
- **Reconnects:** after a server-side drop, the caller was back and resumed within about 1 s.
- **Cross-check:** the client and server measurements of voice-to-voice agreed within 30 ms on most turns, and within 90 ms on all of them.

## Layout

```
src/vaani_pipecat/
  server.py      FastAPI app: /ws endpoint, health, session sweeper
  bot.py         one connection's pipeline and its event handlers
  sessions.py    session store: suspend on drop, resume, supersede, expire
  providers.py   STT / LLM / TTS selection and the matching turn strategies
  processors.py  reply capture (for mid-reply resume) and the drop injector
  protocol.py    wire format: PCM16 audio + JSON control events
  silence.py     escalating silence policy
  metrics.py     per-call event log, interruption timing, call summary
  report.py      latency report across calls
  persona.py     prompt, greeting, nudges, resume notes
client/caller.py scripted test caller
static/          browser test console
tests/           pytest
```
