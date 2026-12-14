# Design notes

These notes cover how the agent is put together, the decisions behind it, and the problems that took the most work. All numbers are from the scripted test calls described in the README.

## Shape of the system

One WebSocket connection runs one Pipecat pipeline:

```
caller ─► input ─► STT ─► user turn aggregator ─► LLM ─► reply capture ─► TTS ─► output ─┐
                          (VAD, turn strategies,                                         │
                           idle detection)                                               ▼
                                      assistant aggregator ◄─ [drop injector] ◄─ playback capture
```

A **call** is not a connection. A call is a session (`sessions.py`) that can outlive several connections. That split drives the rest of the design. The pipeline is disposable and is rebuilt on every connection. Everything that has to survive a drop lives in the session:
- the conversation so far
- the reply that was cut off
- counters

Session states:

```
            claim(new)                connection closed without "bye"
  (none) ─────────────► LIVE ──────────────────────────────────► SUSPENDED
                         ▲  │ "bye", or silence hang-up               │  │
                         │  ▼                                         │  │ grace period (30 s) passes
                         │ ENDED ◄────────────────────────────────────┼──┘
                         │                                            │
                         └────────── claim(same id) within grace ─────┘
```

The store is in-process. With more than one server instance it would move to Redis, keyed by session id. A load balancer would route by session id (sticky sessions), so the resumed connection lands where the session is, or any instance could rebuild the pipeline from the stored context, which is all a resume needs.

## Decisions

**A plain WebSocket protocol, not WebRTC.** The protocol is binary frames of PCM16 plus a few JSON events (`protocol.py`). That's close to what telephony media streams (Twilio, Plivo) look like, so the same pipeline sits behind a phone number by swapping the serializer. It also makes failures easy to produce on purpose. The cost is TCP head-of-line blocking on bad networks, which WebRTC avoids.

**The client owns its playback buffer, so interruption needs an explicit message.** The server streams audio at playback pace, but the client always holds some of it in a jitter buffer. Stopping the server's stream isn't enough, because the caller would still hear what was buffered. On an interruption the server sends `{"type": "clear"}` and the client drops everything it has queued. Pipecat emits an interruption at the start of every caller turn, so the serializer only forwards `clear` if agent audio has actually gone out since the last one.

**Barge-in policy depends on the STT.**
- With a streaming STT (Deepgram), interim transcripts make it possible to require 2 real words before the caller takes the turn. "Mm-hmm", a cough or a TV in the room doesn't cut the agent off.
- A segmented STT (Groq Whisper) produces no words until the caller pauses. There, barge-in falls back to voice activity lasting at least 200 ms. That reacts faster but is easier to trigger with noise.

The choice is made in `providers.py`, next to the service it depends on.

**Silence is escalated, not timed out.** The idle timer starts when the agent finishes speaking and never runs during a caller's turn. That's important, because a timer that runs while the agent is still talking fires early on long answers. Escalation goes check in, check in again, then a goodbye that is allowed to finish before the call ends (`EndFrame` flushes queued audio). The policy is a small class with its own tests.

**A drop is anything that isn't a goodbye.** Close codes can't be trusted. A real network failure often produces no close frame at all, and some clients close "normally" when they crash. The client sends `bye` when the caller hangs up, and the agent marks the call ended when it hangs up. Every other way a connection can end is a drop and gets the grace period.

**Latency is measured on both sides.**
- **Server:** Pipecat's `UserBotLatencyObserver` times the gap from VAD end-of-speech to the first audio frame sent, broken down by stage.
- **Client:** the test caller times the gap from the last sample it sent to the first audible sample it received.

The server number excludes the network and the client's buffer; the client number includes them. When the two disagree, one of the measurements is wrong. That has already caught two bugs (see below).

## What was hard

### 1. Ending the caller's turn at the right moment

The agent has to decide when the caller has finished. Decide too early and it answers half a sentence. Decide too late and every turn feels slow.

The first runs had callers cut off at ordinary pauses between sentences. The cause was an interaction between three settings:
- The end-of-turn timer starts when voice activity detection reports silence (after `vad_stop_secs`).
- Only resumed speech that VAD has *confirmed*, which takes `vad_start_secs` of it, cancels the timer.

So the longest pause a caller can safely make is

```
vad_stop_secs + turn_end_secs − vad_start_secs
```

With the values I started with (0.2 + 0.5 − 0.3) that came to **0.4 s**, but the caller's natural pauses between sentences measured 0.48–0.52 s. Lowering `vad_start_secs` to 0.2 and raising `turn_end_secs` to 0.6 moved the limit to 0.6 s, at a cost of 100 ms on every turn.

There's no setting that removes the problem, so it's measured instead. When the turn closes, the LLM starts a reply, and the caller then carries on, the reply is thrown away before any of it is spoken and the call log records a `false_endpoint`. This never talks over the caller; the cost is the wasted LLM call and the added delay. A run of false endpoints means the timeout is too short; none at all suggests it may be longer than it needs to be.

The next step would be a turn-completion model, which judges from the audio whether the caller sounds finished. Pipecat supports one. It trades CPU for fewer false endpoints at the same latency.

### 2. Resuming mid-reply: what did the caller actually hear?

To resume cleanly, the agent needs to know where the caller lost it. The first version watched the text frames coming out after the output transport, which carry what has been sent. In testing, a drop 1.2 s into a reply came back as "the caller heard nothing".

The reason: a TTS without word timestamps (Kokoro, in this setup) only releases a sentence's text *after* its audio, so mid-sentence, nothing has been released yet.

The fix is to capture the reply on both sides of the TTS, into one shared `ReplyState`:
- `ReplyCapture` sits between the LLM and the TTS and records the full reply the agent *intended* to say.
- `PlaybackCapture` sits after the output transport and records what has been *sent*.

On a drop mid-reply, the session stores both. On resume, the model gets a short note saying the line cut out, what the full reply was, and what was heard, and it finishes the point. If the drop came after the caller spoke but before the agent answered, it answers. If nothing was in flight, it checks in.

### 3. Telling a dead connection from a slow one

There are three ways a connection ends, and each needs different handling:

| What happened | What the server sees | Handling |
|---|---|---|
| Caller hung up | `bye`, then close | End the call |
| Network failed with a reset | Socket error, immediately | Suspend, wait for the redial |
| Network went silent (Wi-Fi gone, laptop lid shut) | Nothing at all | WebSocket pings every 5 s; if a pong doesn't come back within 5 s, the server drops the connection and suspends |

The third row hides a race. A caller on a flaky network often redials *before* the ping timeout fires. At that moment the server still thinks the old connection is live. Rejecting the redial as a duplicate would turn a two-second blip into a dropped call.

So the newer connection wins. `SessionStore.claim` cancels the old pipeline, waits for it to save its state, then hands the session over. The `stall` scenario in the test caller reproduces exactly this: a half-open connection followed by a redial 2 s later.

### 4. Frame ordering in Pipecat

Pipecat's "the agent started or stopped speaking" frames are system frames, and system frames skip ahead of queued audio. The first version of the drop injector counted audio bytes and reset its count on `BotStartedSpeakingFrame`. Its tests failed because the reset could arrive *before* the previous reply's audio had drained.

In production this rarely bites, because the output transport releases audio in real time and the queue stays near empty. Still, any logic that compares system frames with data frames depends on ordering it shouldn't assume. The injector now times from `BotStartedSpeakingFrame` instead. Since output is paced in real time, elapsed time *is* audio played, and the logic no longer depends on the order the two kinds of frame arrive in.

### 5. Measuring latency honestly

The client and server disagreed on the first runs: the client reported 593 ms on a turn the server timed at 2.5 s. That's physically impossible, so the client was wrong. The transport pads the end of each reply with silence frames, and the client counted silence as the agent talking.

After switching to *audible* audio, two more corrections made the numbers line up:
- trimming the trailing silence from the caller's rendered lines, so "end of speech" means the last word
- fixing a stall in the test caller itself

The stall: rendering a caller line blocked its event loop, and the mic clock then caught up by sending a burst. A phone never sends lost time in a burst, so the caller now skips ahead instead. After those fixes, client and server agreed within 30 ms on most turns, and within 90 ms on all of them.

### 6. Model behaviour that only shows up on a live call

Two failures came from the LLM, not the pipeline:
- **Phantom tool calls from gpt-oss.** Given a system message *after* the conversation had started (the first version of the resume note), it tried to answer through a tool call that didn't exist, and the request failed. The same failure also showed up occasionally on ordinary turns. Resume notes now go in as user-role messages marked as call events, and the default model is Qwen with reasoning off. Its first token arrived in about 160 ms with no failures in testing, against 570–810 ms for gpt-oss.
- **Reasoning tokens.** On a call, everything a reasoning model thinks before its first token is latency, so reasoning effort is a setting, and it's off by default.

A failed LLM call is also handled on the line itself. The agent says a short "sorry, could you say that again" instead of leaving dead air, at most once every 10 s.

## What I would do next

- **Streaming TTS** (Cartesia or similar). On these runs, local CPU synthesis took about 1.1 s at the median, half the total, and every other stage adds up to about 1 s. This is the biggest single gain available.
- **TTS failover.** One provider failing, or running out of quota as Gemini's free tier did during development (10 requests a day), silences the agent. A second provider behind a switcher would fix that.
- **Turn-completion model**, to reduce false endpoints without a longer timeout.
- **Shared session store and sticky routing**, for more than one instance.
- **Metrics export.** The per-call JSONL is enough for a report, but production wants histograms in Prometheus or traces in OpenTelemetry (Pipecat supports tracing).
- **A telephony transport.** The pipeline is transport-agnostic; a phone number is a serializer change and a webhook.
