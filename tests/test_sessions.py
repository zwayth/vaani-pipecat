import asyncio

import pytest

from vaani_pipecat.sessions import SessionStore, State


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def store(clock):
    return SessionStore(grace_secs=30, clock=clock)


async def test_new_connection_without_id_starts_a_call(store):
    session, resumed = await store.claim(None)
    assert not resumed
    assert session.state == State.LIVE
    assert session.connections == 1


async def test_unknown_id_starts_a_new_call(store):
    session, resumed = await store.claim("does-not-exist")
    assert not resumed
    assert session.id != "does-not-exist"


async def test_resume_within_grace_keeps_conversation(store, clock):
    session, _ = await store.claim(None)
    history = [{"role": "user", "content": "my lamp has not arrived"}]
    store.suspend(session, history, ("Your order is delayed by one day.", "Your order is"))

    clock.now += 10
    again, resumed = await store.claim(session.id)

    assert resumed
    assert again is session
    assert again.messages == history
    assert again.cut_off_reply == ("Your order is delayed by one day.", "Your order is")
    assert again.connections == 2
    assert again.resume_gap_secs == pytest.approx(10)


async def test_session_expires_after_grace(store, clock):
    session, _ = await store.claim(None)
    store.suspend(session, [], None)

    clock.now += 29
    assert store.expire() == []

    clock.now += 2
    assert [s.id for s in store.expire()] == [session.id]
    fresh, resumed = await store.claim(session.id)
    assert not resumed
    assert fresh.id != session.id


async def test_ended_session_cannot_be_resumed(store):
    session, _ = await store.claim(None)
    store.end(session, [])
    again, resumed = await store.claim(session.id)
    assert not resumed
    assert again.id != session.id


async def test_reconnect_before_drop_is_noticed_supersedes_old_connection(store):
    """The new connection arrives while the old one still looks live (ping timeout
    not reached). The old pipeline is cancelled, saves its state, and the new
    connection resumes from it."""
    session, _ = await store.claim(None)
    cancelled = []

    async def cancel_old():
        cancelled.append(True)
        # what the old pipeline does on its way out
        asyncio.get_running_loop().call_soon(store.suspend, session, [{"role": "user", "content": "hi"}], None)

    store.attach(session, cancel_old)

    again, resumed = await asyncio.wait_for(store.claim(session.id), timeout=1)

    assert cancelled == [True]
    assert resumed
    assert again.superseded
    assert again.messages == [{"role": "user", "content": "hi"}]
    assert again.state == State.LIVE
