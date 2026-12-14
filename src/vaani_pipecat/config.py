"""Runtime settings, read once from the environment (and an optional .env file)."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]

load_dotenv(os.environ.get("VAANI_ENV_FILE", ROOT / ".env"))


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _i(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    deepgram_key: str = os.environ.get("DEEPGRAM_API_KEY", "")
    groq_key: str = os.environ.get("GROQ_API_KEY", "")
    cartesia_key: str = os.environ.get("CARTESIA_API_KEY", "")
    gemini_key: str = os.environ.get("GEMINI_API_KEY", "")

    llm_model: str = os.environ.get("LLM_MODEL", "qwen/qwen3.8-27b")
    # Reasoning happens before the first token, so on a call it is all latency.
    # "none" turns it off on Qwen; gpt-oss models accept "low" at the least.
    llm_reasoning: str = os.environ.get("LLM_REASONING_EFFORT", "none")

    # Speech providers. "auto" prefers Deepgram for STT and Cartesia for TTS when
    # their keys are set; otherwise Groq Whisper for STT and Kokoro, a small TTS
    # model that runs locally on the CPU, for TTS.
    stt_provider: str = os.environ.get("STT_PROVIDER", "auto")
    tts_provider: str = os.environ.get("TTS_PROVIDER", "auto")
    deepgram_model: str = os.environ.get("DEEPGRAM_MODEL", "nova-3")
    cartesia_voice: str = os.environ.get("CARTESIA_VOICE_EN", "")
    groq_stt_model: str = os.environ.get("GROQ_STT_MODEL", "whisper-large-v3-turbo")
    groq_tts_model: str = os.environ.get("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")
    groq_tts_voice: str = os.environ.get("GROQ_TTS_VOICE", "autumn")
    gemini_tts_model: str = os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")
    gemini_tts_voice: str = os.environ.get("GEMINI_TTS_VOICE", "Kore")
    kokoro_voice: str = os.environ.get("KOKORO_VOICE", "af_heart")
    company: str = os.environ.get("AGENT_COMPANY", "Larkspur Home")
    survey_org: str = os.environ.get("SURVEY_ORG", "Riverside District Health Office")

    in_rate: int = 16000
    out_rate: int = 24000

    # Turn taking. The longest mid-sentence pause that does not end the caller's
    # turn is about vad_stop_secs + turn_end_secs - vad_start_secs: the end-of-turn
    # timer starts when VAD reports silence, and only resumed speech that VAD has
    # confirmed (vad_start_secs of it) cancels the timer.
    vad_stop_secs: float = _f("VAD_STOP_SECS", 0.2)
    # With a segmented STT there are no interim words to count, so barge-in falls
    # back to voice activity that must last this long before it counts.
    vad_start_secs: float = _f("VAD_START_SECS", 0.2)
    turn_end_secs: float = _f("TURN_END_SECS", 0.6)
    barge_in_min_words: int = _i("BARGE_IN_MIN_WORDS", 2)

    # Silence handling: seconds of caller silence after the agent stops talking,
    # and how many nudges before the agent hangs up.
    silence_timeout: float = _f("SILENCE_TIMEOUT_SECS", 7.0)
    silence_max_nudges: int = _i("SILENCE_MAX_NUDGES", 2)

    # Missing audio. The client streams continuously, so no frames for this long
    # means the line, not the caller, went quiet. After line_act_secs the agent
    # stops talking into it, and picks up again when audio returns.
    line_gap_secs: float = _f("LINE_GAP_SECS", 0.5)
    line_act_secs: float = _f("LINE_ACT_SECS", 1.0)

    # Dropped connections
    resume_grace_secs: float = _f("RESUME_GRACE_SECS", 30.0)
    ws_ping_interval: float = _f("WS_PING_INTERVAL_SECS", 5.0)
    ws_ping_timeout: float = _f("WS_PING_TIMEOUT_SECS", 5.0)

    # Server-side fault injection (off unless set): drop the socket once the agent
    # has streamed this many ms of audio in turn N.
    fault_drop_turn: int = _i("FAULT_DROP_TURN", 0)
    fault_drop_after_ms: int = _i("FAULT_DROP_AFTER_MS", 800)

    log_dir: Path = field(default_factory=lambda: Path(os.environ.get("LOG_DIR", ROOT / "logs")))

    @property
    def stt(self) -> str:
        if self.stt_provider != "auto":
            return self.stt_provider
        return "deepgram" if self.deepgram_key else "groq"

    @property
    def tts(self) -> str:
        if self.tts_provider != "auto":
            return self.tts_provider
        if self.cartesia_key and self.cartesia_voice:
            return "cartesia"
        return "kokoro"

    def missing_keys(self) -> list[str]:
        need = {"GROQ_API_KEY": self.groq_key}
        if self.stt == "deepgram":
            need["DEEPGRAM_API_KEY"] = self.deepgram_key
        if self.tts == "cartesia":
            need |= {"CARTESIA_API_KEY": self.cartesia_key, "CARTESIA_VOICE_EN": self.cartesia_voice}
        if self.tts == "gemini":
            need["GEMINI_API_KEY"] = self.gemini_key
        return [k for k, v in need.items() if not v]


settings = Settings()
