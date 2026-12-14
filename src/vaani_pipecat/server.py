"""HTTP + WebSocket entry point.

    GET  /            browser test client (static/index.html)
    GET  /health      liveness, and whether provider keys are configured
    WS   /ws          a call; ?agent=support|survey picks the agent for a new call,
                      ?session=<id> resumes a dropped one

Run:  uv run python -m vaani_pipecat.server
"""

import asyncio
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from .bot import run_call
from .config import ROOT, settings
from .metrics import CallLog
from .providers import make_tts
from .sessions import SessionStore

store = SessionStore(grace_secs=settings.resume_grace_secs)


async def _sweep_expired_sessions() -> None:
    while True:
        await asyncio.sleep(2)
        for session in store.expire():
            log = CallLog(settings.log_dir, session.id)
            log.event("call_end", reason="dropped_not_resumed")
            log.summarise("dropped_not_resumed")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    missing = settings.missing_keys()
    if missing:
        logger.error(f"missing settings: {', '.join(missing)} (see .env.example)")
    logger.info(f"providers: stt={settings.stt} llm=groq/{settings.llm_model} tts={settings.tts}")
    if settings.tts == "kokoro":
        # Load the local TTS model now, not inside the first call's event loop.
        await asyncio.to_thread(make_tts, settings)
    sweeper = asyncio.create_task(_sweep_expired_sessions())
    yield
    sweeper.cancel()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
async def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
async def health():
    missing = settings.missing_keys()
    return {"ok": not missing, "missing": missing}


@app.websocket("/ws")
async def call(ws: WebSocket, session: str | None = None, agent: str = "support"):
    await ws.accept()
    if agent not in ("support", "survey"):
        await ws.close(code=1008, reason="unknown agent")
        return
    if settings.missing_keys():
        await ws.close(code=1011, reason="server not configured")
        return
    current, resumed = await store.claim(session)
    if not resumed:
        current.agent = agent
    if session and not resumed:
        logger.info(f"session {session} unknown or expired; starting a new call {current.id}")
    try:
        await run_call(ws, store, current, resumed, settings)
    except Exception:
        logger.exception(f"session {current.id}: call crashed")
        store.suspend(current, current.messages, None)


def main() -> None:
    uvicorn.run(
        "vaani_pipecat.server:app",
        host="0.0.0.0",
        port=8000,
        # Pings find a connection that died without closing (laptop lid shut,
        # Wi-Fi gone): after interval + timeout seconds the server drops it,
        # which suspends the session for resumption.
        ws_ping_interval=settings.ws_ping_interval,
        ws_ping_timeout=settings.ws_ping_timeout,
        log_level="info",
    )


if __name__ == "__main__":
    main()
