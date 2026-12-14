# vaani-pipecat

A real-time voice agent built on [Pipecat](https://github.com/pipecat-ai/pipecat), focused on the parts of a voice call that break in practice: callers talking over the agent, callers going quiet, callers answering questions out of order, audio cutting out, and connections dropping mid-sentence. Every call is logged with per-turn latency broken down by stage.

There are two agents on the same pipeline, picked per call with `?agent=`:
- **support** (default): Aria, a support agent for a fictional home decor store. She can check an order, handle a delay, issue a delivery-fee refund and explain returns.
- **survey**: Aria as an interviewer running a short, fictional health-access questionnaire. Questions are asked word for word, in order, and answers given early are recorded and not asked again.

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
| **Out-of-order answers** (survey) | After each caller turn, a separate fast LLM call extracts answers to *any* open question, not just the one asked. Asked where they live, a caller who says "Kisangani, it's me, my wife and three kids, two under five" has answered three questions, and the next one asked is the follow-up about the children. The next question is chosen in plain code (order, skip logic, refusals, corrections) and appended to the reply word for word, so the model never rewords it. Answers are kept in the session, so they survive a dropped connection, and written to `logs/calls/<id>.answers.json`. |
| **Audio cutting out** | The client streams audio continuously, silence included, so a quiet caller still sends frames and a bad line sends none. After 0.5 s with no frames the call is marked as having a line gap. If the agent is talking and the gap passes 1 s, it stops instead of talking into a dead line, and when audio returns it says the line broke up and repeats what was lost. If the caller was mid-sentence, the agent is told their words may be missing. If nobody was talking, the gap doesn't count as the caller being silent, so they don't get a "are you still there?" for a gap they couldn't help. |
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
uv run python client/caller.py line_gap        # caller's audio stops for 2.5 s while the agent talks
uv run python client/caller.py quiet_gap       # caller's audio stops for 4 s while nobody talks
uv run python client/caller.py survey          # interview where one answer covers three questions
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
- **Survey:** answer extraction took 235 to 313 ms per turn, which is added to every survey turn because it runs before the reply. Survey turns came in at 1.5 to 2.1 s voice-to-voice. In the scripted interview, one answer filled three questions, the agent skipped the two it no longer needed, and all four questions it asked were word for word.
- **Line gaps:** with the caller's audio cut for 2.5 s mid-reply, the gap was flagged 0.5 s after the last frame and the agent stopped talking about 1 s after it. When audio came back, it said the line had cut out and gave the answer again. With a 4 s gap during a quiet spell, the silence check-in moved back until 7 s after audio returned.

## Layout

```
src/vaani_pipecat/
  server.py      FastAPI app: /ws endpoint, health, session sweeper
  bot.py         one connection's pipeline and its event handlers
  sessions.py    session store: suspend on drop, resume, supersede, expire
  providers.py   STT / LLM / TTS selection and the matching turn strategies
  processors.py  reply capture (for mid-reply resume), line monitor, drop injector
  survey.py      questionnaire: questions, skip logic, answers, refusals
  interview.py   interview director (answer extraction) and question appender
  protocol.py    wire format: PCM16 audio + JSON control events
  silence.py     escalating silence policy
  metrics.py     per-call event log, interruption timing, call summary
  report.py      latency report across calls
  persona.py     prompts, greetings, nudges, resume and line-gap notes
client/caller.py scripted test caller
static/          browser test console
tests/           pytest
```
