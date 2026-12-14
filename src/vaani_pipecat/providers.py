"""Speech and language services, chosen by configuration.

The choice of STT changes how barge-in can work, so it is made here, next to
the services, rather than left for the pipeline to discover:

- Streaming STT (Deepgram) produces words while the caller is still talking, so
  a barge-in can require a minimum number of real words. Coughs, "mm-hmm" and
  background speech that does not form words do not interrupt the agent.
- Segmented STT (Groq Whisper) only transcribes after the caller pauses. There
  are no words to count mid-utterance, so barge-in falls back to voice activity
  that has to last `vad_start_secs`. It reacts sooner, but is easier to trigger
  with noise.
"""

import functools

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.services.groq.llm import GroqLLMService
from pipecat.turns.user_start.min_words_user_turn_start_strategy import MinWordsUserTurnStartStrategy
from pipecat.turns.user_start.vad_user_turn_start_strategy import VADUserTurnStartStrategy
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from .config import Settings


def make_stt(cfg: Settings):
    if cfg.stt == "deepgram":
        from pipecat.services.deepgram.stt import DeepgramSTTService

        return DeepgramSTTService(
            api_key=cfg.deepgram_key,
            settings=DeepgramSTTService.Settings(
                model=cfg.deepgram_model, language="en", smart_format=True, interim_results=True,
            ),
        )
    if cfg.stt == "groq":
        from pipecat.services.groq.stt import GroqSTTService

        return GroqSTTService(api_key=cfg.groq_key, settings=GroqSTTService.Settings(model=cfg.groq_stt_model, language="en"))
    raise ValueError(f"unknown STT provider {cfg.stt!r}")


def make_tts(cfg: Settings):
    if cfg.tts == "cartesia":
        from pipecat.services.cartesia.tts import CartesiaTTSService

        return CartesiaTTSService(api_key=cfg.cartesia_key, settings=CartesiaTTSService.Settings(voice=cfg.cartesia_voice))
    if cfg.tts == "kokoro":
        from pipecat.services.kokoro import tts as kokoro

        # The service loads the ONNX model in its constructor. One copy per call
        # would cost seconds at connect time and ~300 MB per caller, so the
        # model is loaded once per process and shared (ONNX Runtime sessions are
        # safe to run from several threads).
        if not isinstance(kokoro.Kokoro, functools._lru_cache_wrapper):
            kokoro.Kokoro = functools.cache(kokoro.Kokoro)
        return kokoro.KokoroTTSService(settings=kokoro.KokoroTTSService.Settings(voice=cfg.kokoro_voice))
    if cfg.tts == "gemini":
        from pipecat.services.google.tts import GeminiTTSService

        return GeminiTTSService(
            api_key=cfg.gemini_key,
            settings=GeminiTTSService.Settings(model=cfg.gemini_tts_model, voice=cfg.gemini_tts_voice),
        )
    if cfg.tts == "groq":
        from pipecat.services.groq.tts import GroqTTSService

        return GroqTTSService(
            api_key=cfg.groq_key,
            settings=GroqTTSService.Settings(model=cfg.groq_tts_model, voice=cfg.groq_tts_voice),
        )
    raise ValueError(f"unknown TTS provider {cfg.tts!r}")


def make_llm(cfg: Settings, system_prompt: str) -> GroqLLMService:
    return GroqLLMService(
        api_key=cfg.groq_key,
        settings=GroqLLMService.Settings(
            model=cfg.llm_model,
            system_instruction=system_prompt,
            temperature=0.4,
            # Reasoning tokens count against this too, so it is set well above
            # what a two-sentence spoken reply needs.
            max_tokens=600,
            reasoning_effort=cfg.llm_reasoning or None,
        ),
    )


def streaming_stt(cfg: Settings) -> bool:
    return cfg.stt == "deepgram"


def vad_params(cfg: Settings) -> VADParams:
    if streaming_stt(cfg):
        return VADParams(stop_secs=cfg.vad_stop_secs)
    return VADParams(stop_secs=cfg.vad_stop_secs, start_secs=cfg.vad_start_secs)


def turn_strategies(cfg: Settings) -> UserTurnStrategies:
    start = (MinWordsUserTurnStartStrategy(min_words=cfg.barge_in_min_words)
             if streaming_stt(cfg) else VADUserTurnStartStrategy())
    return UserTurnStrategies(
        start=[start],
        stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=cfg.turn_end_secs)],
    )
