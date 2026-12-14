"""Conversation state that outlives a single WebSocket connection.

A call is a session; a session can span several connections. When a connection
drops without a goodbye, the session is suspended for a grace period. A client
that reconnects with the same session id inside that window gets the same
conversation back, including what the agent was saying when the line went.

The store is in-process. Running more than one server instance would need it in
a shared store (e.g. Redis) and sticky routing by session id.
"""

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum

from .survey import Questionnaire


class State(StrEnum):
    LIVE = "live"
    SUSPENDED = "suspended"
    ENDED = "ended"


@dataclass
class Session:
    id: str
    agent: str = "support"
    # Interview progress, for survey calls. Lives here so it survives a dropped line.
    survey: Questionnaire | None = None
    created_at: float = field(default_factory=time.time)
    state: State = State.LIVE
    messages: list[dict] = field(default_factory=list)
    connections: int = 0
    drops: int = 0
    suspended_at: float | None = None
    # How long the line was down before the latest resume (None if the old
    # connection was superseded before the server saw it drop).
    resume_gap_secs: float | None = None
    # True if the latest resume replaced a connection the server still thought
    # was alive (a half-open connection the ping timeout had not caught yet).
    superseded: bool = False
    # The agent's unfinished reply when the line dropped: (intended, heard).
    cut_off_reply: tuple[str, str] | None = None
    # Set while a connection owns the session; cancelling it frees the session
    # for a newer connection (see SessionStore.claim).
    _cancel_live: Callable[[], Awaitable[None]] | None = None
    _released: asyncio.Event = field(default_factory=asyncio.Event)


class SessionStore:
    def __init__(self, grace_secs: float, clock: Callable[[], float] = time.time):
        self._grace = grace_secs
        self._clock = clock
        self._sessions: dict[str, Session] = {}
        self._lock = asyncio.Lock()

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    async def claim(self, session_id: str | None) -> tuple[Session, bool]:
        """Return the session a new connection should run, and whether it is a resume.

        A reconnect can arrive before the server has noticed the old connection is
        dead (the ping timeout has not fired yet). Rejecting it would turn a 2-second
        network blip into a dropped call, so the newer connection wins: the old one
        is cancelled, and its state is saved before the new one starts.
        """
        async with self._lock:
            session = self._sessions.get(session_id) if session_id else None
            if session is None or session.state == State.ENDED:
                session = Session(id=uuid.uuid4().hex[:12])
                self._sessions[session.id] = session
                session.connections = 1
                session._released.clear()
                return session, False

            if session.state == State.LIVE and session._cancel_live is not None:
                cancel = session._cancel_live
            else:
                cancel = None

        if cancel is not None:
            await cancel()
            await session._released.wait()

        async with self._lock:
            session.superseded = cancel is not None
            session.resume_gap_secs = None if cancel else self._clock() - session.suspended_at
            session.state = State.LIVE
            session.connections += 1
            session.suspended_at = None
            session._released.clear()
            return session, True

    def attach(self, session: Session, cancel: Callable[[], Awaitable[None]]) -> None:
        session._cancel_live = cancel

    def suspend(self, session: Session, messages: list[dict], cut_off_reply: tuple[str, str] | None) -> None:
        session.messages = messages
        session.cut_off_reply = cut_off_reply
        session.state = State.SUSPENDED
        session.suspended_at = self._clock()
        session.drops += 1
        self._release(session)

    def end(self, session: Session, messages: list[dict]) -> None:
        session.messages = messages
        session.state = State.ENDED
        self._release(session)

    def expire(self) -> list[Session]:
        """End and return sessions whose grace period has run out."""
        now = self._clock()
        expired = [s for s in self._sessions.values()
                   if s.state == State.SUSPENDED and s.suspended_at is not None
                   and now - s.suspended_at > self._grace]
        for s in expired:
            s.state = State.ENDED
        for s in [s for s in self._sessions.values() if s.state == State.ENDED]:
            del self._sessions[s.id]
        return expired

    @staticmethod
    def _release(session: Session) -> None:
        session._cancel_live = None
        session._released.set()
