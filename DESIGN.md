# Design notes

These notes cover how the agent is put together, the decisions behind it, and the problems that took the most work. All numbers are from the scripted test calls described in the README.

## Shape of the system

One WebSocket connection runs one Pipecat pipeline:

```
caller ─► input ─► line monitor ─► STT ─► user turn aggregator ─► [interview director] ─► LLM ─┐
                                          (VAD, turn strategies,                              │
                                           idle detection)                                    ▼
caller ◄─ output ◄─ TTS ◄─ reply capture ◄─────────────────────────────── [question appender] ◄┘
            │
            └─► playback capture ─► [drop injector] ─► assistant aggregator
```

The bracketed stages are only there when they're needed: the interview stages on survey calls, the drop injector when fault injection is on.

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

**The survey's questions belong to code, not the model.** The questionnaire is state (`survey.py`), not a script: each question is open, answered or declined, and the next one is the first open question whose condition holds. The LLM writes only the short acknowledgement before the question, and the question text is appended after it unchanged (`interview.py`). For a survey that matters beyond tidiness, because a reworded question can lead the answer. Each asked question is still checked against the spoken text and logged as `verbatim: true/false`, so a regression would show up in the call summary.

**Answer extraction runs before the reply, not alongside it.** Running it in parallel would hide its 200 to 300 ms. But then the director would pick the next question before knowing what the caller just answered, and would ask something they had already covered. Correct order wins over 250 ms here. The extractor has a 3 s timeout, and if it fails the turn goes ahead with the state it already had.

**Missing audio is detected from frame arrival, not from audio level.** Silence and a dead line are the same to VAD and STT. They differ only in whether frames arrive. That depends on the client sending silence rather than nothing, which phone media streams do and the browser client and test caller also do. Thresholds are 0.5 s to flag a gap (a few lost packets shouldn't count) and 1 s before the agent stops talking. Both are settings.

A failed LLM call is also handled on the line itself. The agent says a short "sorry, could you say that again" instead of leaving dead air, at most once every 10 s.

### 7. Callers who answer the question you were saving for later

The first version of the survey put the next question in the system instruction, marked "ask exactly as written", and let the model say it. The extraction was right every time. In the call log, though, one reply asked whether there were children under five when the caller had said so a turn earlier. Other replies asked the question twice, or closed with only "Thanks." with no goodbye.

The instruction was correct each time, so it wasn't a state bug. The model had followed the conversation instead of the instruction. Wording the prompt harder would have made this rarer, not impossible. So the model stopped owning question text. It writes the acknowledgement, and code adds the question, the closing line, or the polite exit if the caller declines. If the model asks the question anyway, the appender sees the question is already there and doesn't add it again.

The extraction prompt needed one change. With "do not guess" alone, it ignored answers the caller gave in passing ("two hours by bus, and the fare is expensive" answered the travel question but not the barrier question). Saying that callers often answer later questions early fixed that, and a check on a non-answer ("sorry, who is this?") still extracted nothing.

### 8. A quiet caller and a broken line sound the same

To the pipeline both look like silence, so before this the agent handled a 3 s audio dropout as a caller who had stopped talking. It kept talking into the gap, and the caller lost that part of the answer. If the dropout fell in a quiet spell, it counted toward the "are you still there?" timer.

The difference is whether frames arrive at all, so the line monitor sits right after the input transport and watches arrival times. What to do about a gap depends on who was speaking when it started:
- **Agent:** stop after 1 s, keep what was cut off (using the same reply capture as the reconnect path), and when audio returns, say the line broke up and repeat it.
- **Caller:** let them finish, but tell the model their words may be missing, so it asks them to repeat instead of answering half a sentence.
- **Nobody:** the silence timer looks at how much of its window was gap. If it was more than half a second, it waits for audio to return and starts the window again.

The silence timer was the subtle part. Pipecat's idle event fires once per agent turn, so a check-in skipped during a gap wouldn't come back by itself. The deferred check-in runs on its own timer and is dropped if either side speaks before it fires.

## What I would do next

- **Streaming TTS** (Cartesia or similar). On these runs, local CPU synthesis took about 1.1 s at the median, half the total, and every other stage adds up to about 1 s. This is the biggest single gain available.
- **TTS failover.** One provider failing, or running out of quota as Gemini's free tier did during development (10 requests a day), silences the agent. A second provider behind a switcher would fix that.
- **Turn-completion model**, to reduce false endpoints without a longer timeout.
- **Shared session store and sticky routing**, for more than one instance.
- **Metrics export.** The per-call JSONL is enough for a report, but production wants histograms in Prometheus or traces in OpenTelemetry (Pipecat supports tracing).
- **Multilingual extraction.** The extractor works on transcripts, so it inherits STT quality. For low-resource languages I'd test extraction on real transcripts per language before trusting the "answered ahead" path, and fall back to asking the question when confidence is low.
- **Packet-loss signals from the transport.** The line monitor sees only arrival gaps. A telephony or WebRTC transport also reports jitter and loss, which would catch a line that is degrading before it cuts out.
- **A telephony transport.** The pipeline is transport-agnostic; a phone number is a serializer change and a webhook.
