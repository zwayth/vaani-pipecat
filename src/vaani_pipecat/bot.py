"""One connection's pipeline: transport in -> STT -> LLM -> TTS -> transport out.

    caller ─► input ─► STT ─► user turn aggregator ─► LLM ─► reply capture ─► TTS ─► output ─┐
                             (VAD, turn strategies,                                           │
                              idle detection)                                                 ▼
                                         assistant aggregator ◄─ [drop injector] ◄─ playback capture

The two capture stages share a ReplyState: what the agent meant to say, and how
much of it has been sent. That is what lets a dropped call resume mid-reply.

A session (sessions.py) outlives this pipeline. When the connection ends, the
conversation is saved back to the session: ended if someone hung up on
purpose, suspended (resumable) if the line dropped.
"""

import asyncio

from fastapi import WebSocket
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    EndFrame,
    LLMMessagesAppendFrame,
    OutputTransportMessageUrgentFrame,
    TTSSpeakFrame,
)
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport

from . import persona, providers
from .config import Settings
from .metrics import CallLog, InterruptionObserver
from .processors import DropInjector, PlaybackCapture, ReplyCapture, ReplyState
from .protocol import CallSerializer
from .sessions import Session, SessionStore
from .silence import SilencePolicy


def _message_text(message) -> str:
    content = getattr(message, "content", message)
    return content if isinstance(content, str) else str(content or "")


def _resume_note(session: Session) -> str:
    if session.cut_off_reply:
        intended, heard = session.cut_off_reply
        return persona.RESUME_MID_REPLY.format(intended=intended, heard=heard or "nothing yet")
    last = session.messages[-1] if session.messages else None
    role = last.get("role") if isinstance(last, dict) else getattr(last, "role", None)
    return persona.RESUME_UNANSWERED if role == "user" else persona.RESUME_IDLE


async def run_call(ws: WebSocket, store: SessionStore, session: Session, resumed: bool, cfg: Settings) -> None:
    log = CallLog(cfg.log_dir, session.id)
    serializer = CallSerializer(cfg.in_rate, cfg.out_rate)
    ended_by_agent = asyncio.Event()

    transport = FastAPIWebsocketTransport(
        websocket=ws,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_sample_rate=cfg.in_rate,
            audio_out_enabled=True,
            audio_out_sample_rate=cfg.out_rate,
            add_wav_header=False,
            serializer=serializer,
        ),
    )

    stt = providers.make_stt(cfg)
    llm = providers.make_llm(cfg, persona.SYSTEM_PROMPT.format(company=cfg.company))
    tts = providers.make_tts(cfg)

    context = LLMContext(list(session.messages) if resumed else [])

    # Interruptions and turn ending depend on the STT in use; see providers.py.
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=providers.vad_params(cfg)),
            user_turn_strategies=providers.turn_strategies(cfg),
            user_idle_timeout=cfg.silence_timeout,
        ),
    )
    user_agg, assistant_agg = aggregators.user(), aggregators.assistant()

    reply = ReplyState()

    async def drop_connection():
        log.event("fault_injected", reply=cfg.fault_drop_turn, after_ms=cfg.fault_drop_after_ms)
        await ws.close(code=4000, reason="simulated network drop")

    stages = [transport.input(), stt, user_agg, llm, ReplyCapture(reply), tts, transport.output(), PlaybackCapture(reply)]
    if cfg.fault_drop_turn > 0 and session.connections == 1:
        stages.append(DropInjector(cfg.fault_drop_turn, cfg.fault_drop_after_ms, drop_connection))
    stages.append(assistant_agg)

    latency = UserBotLatencyObserver()
    worker = PipelineWorker(
        Pipeline(stages),
        params=PipelineParams(
            audio_in_sample_rate=cfg.in_rate,
            audio_out_sample_rate=cfg.out_rate,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[latency, InterruptionObserver(log)],
        enable_rtvi=False,
    )
    store.attach(session, worker.cancel)

    async def send(message: dict) -> None:
        await worker.queue_frame(OutputTransportMessageUrgentFrame(message=message))

    # ---- latency -------------------------------------------------------------------
    @latency.event_handler("on_latency_breakdown")
    async def on_latency_breakdown(_observer, breakdown):
        total_ms = round(breakdown.total_secs * 1000)
        if breakdown.user_turn_secs is None:
            # The agent spoke without the caller having spoken: the greeting, a
            # silence nudge or a resume line. Not a response time, so kept apart.
            log.event("agent_initiated_speech", first_audio_ms=total_ms)
            return
        log.turn += 1
        stages_ms = {c.label: round(c.duration_secs * 1000) for c in breakdown.contributions}
        log.event("turn", turn=log.turn, voice_to_voice_ms=total_ms, stages_ms=stages_ms,
                  ttfb_ms={t.processor: round(t.duration_secs * 1000) for t in breakdown.ttfb})
        for line in breakdown.turn_contribution_lines():
            logger.info(f"[{session.id} turn {log.turn}] {line}")
        await send({"type": "turn_latency", "turn": log.turn, "voice_to_voice_ms": total_ms, "stages_ms": stages_ms})

    # ---- failed replies -----------------------------------------------------------------
    last_recovery = 0.0

    @worker.event_handler("on_pipeline_error")
    async def on_pipeline_error(_worker, frame):
        # A failed LLM call leaves the caller in silence, which on a phone sounds
        # like a dead line. Say something instead, at most once every few seconds
        # (if the LLM is down for good, repeating the line would only make noise).
        nonlocal last_recovery
        log.event("error", source=str(frame.processor), fatal=frame.fatal, error=str(frame.error)[:300])
        now = asyncio.get_running_loop().time()
        if frame.processor is llm and not frame.fatal and now - last_recovery > 10:
            last_recovery = now
            await worker.queue_frame(TTSSpeakFrame(persona.RECOVERY_LINE, append_to_context=True))

    # ---- silence -----------------------------------------------------------------------
    silence = SilencePolicy(persona.SILENCE_NUDGES, persona.SILENCE_GOODBYE, cfg.silence_max_nudges)

    @user_agg.event_handler("on_user_turn_idle")
    async def on_user_turn_idle(_aggregator):
        action = silence.on_silence()
        log.event("silence", action=action.kind, count=action.count, after_secs=cfg.silence_timeout)
        if action.kind == "nudge":
            await worker.queue_frame(TTSSpeakFrame(action.text, append_to_context=True))
            return
        ended_by_agent.set()
        await send({"type": "end", "reason": "silence"})
        await worker.queue_frames([TTSSpeakFrame(action.text, append_to_context=True), EndFrame()])

    @user_agg.event_handler("on_user_turn_started")
    async def on_user_turn_started(_aggregator, _strategy):
        silence.on_caller_spoke()

    # ---- transcripts -------------------------------------------------------------------
    @user_agg.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(_aggregator, _strategy, message):
        if text := _message_text(message):
            await send({"type": "transcript", "role": "caller", "text": text})

    @assistant_agg.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(_aggregator, message):
        # Sent even when empty (a reply dropped before it was spoken): clients use
        # it as the end of the agent's turn.
        await send({"type": "transcript", "role": "agent", "text": _message_text(message)})

    # ---- connection lifecycle ----------------------------------------------------------
    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, _client):
        await send({"type": "session", "session": session.id, "resumed": resumed})
        if not resumed:
            log.event("call_start")
            await worker.queue_frame(TTSSpeakFrame(persona.GREETING.format(company=cfg.company), append_to_context=True))
            return
        gap_ms = round(session.resume_gap_secs * 1000) if session.resume_gap_secs is not None else None
        log.event("resume", connection=session.connections, gap_ms=gap_ms, superseded=session.superseded,
                  cut_off_reply=session.cut_off_reply)
        await worker.queue_frame(LLMMessagesAppendFrame([{"role": "user", "content": _resume_note(session)}], run_llm=True))
        logger.info(f"session {session.id} resumed on connection {session.connections} (gap {gap_ms} ms)")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client):
        await worker.cancel()

    runner = PipelineRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()

    messages = context.get_messages()
    if serializer.caller_said_bye or ended_by_agent.is_set():
        reason = "caller_hung_up" if serializer.caller_said_bye else "silence_timeout"
        log.event("call_end", reason=reason)
        store.end(session, messages)
        log.summarise(reason)
    else:
        cut = reply.cut_off()
        log.event("drop", mid_reply=cut is not None, intended=cut[0] if cut else None, heard=cut[1] if cut else None)
        store.suspend(session, messages, cut)
        logger.warning(f"session {session.id}: connection lost, holding for {cfg.resume_grace_secs:.0f}s")
