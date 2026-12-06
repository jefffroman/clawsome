"""PUBLIC MIRROR: neutral placeholders."""
import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest

from claw.config import MailboxConfig, MailConfig, MailInboundConfig
from claw.ingress import make_reply_to
from claw.mail.backend import MailMessage, Screening
from claw.mail.listener import ArrivalListener, compose_arrival
from claw.mail.service import Mailbox, MailService
from claw.mail.state import MailState


def _msg(i, thread=None, **kw):
    return MailMessage(mailbox="", id=f"<m{i}@example.org>", thread_id=thread or f"t{i}",
                       sender=f"Sender {i} <s{i}@example.org>", subject=f"Subject {i}",
                       unread=True, authenticated=True,
                       date=datetime(2026, 1, 1, 0, i, tzinfo=timezone.utc), **kw)


class WatchBackend:
    """watch(): each session yields None (subscribed) then the queued
    messages, then fails, like a dropped socket."""

    def __init__(self, waiting=(), sessions=()):
        self.waiting = list(waiting)
        self.sessions = [list(s) for s in sessions]

    async def list(self, *, unread_only=False, limit=20, query=None):
        return list(self.waiting)

    async def watch(self):
        if not self.sessions:
            await asyncio.Event().wait()           # park forever
        batch = self.sessions.pop(0)
        yield None
        for m in batch:
            yield m
        raise ConnectionError("dropped")


class FakeAgent:
    def __init__(self, id):
        self.id = id
        self.got = []

    async def handle_inbound(self, msg):
        self.got.append(msg)


def _setup(tmp_path, backend, perms=None):
    cfg = MailboxConfig(name="main", backend="agentmail", address="inbox@example.org",
                        credentials_file=Path("/x"),
                        agents=perms or {"agent-1": ("list", "read", "send")},
                        inbound=MailInboundConfig("agent-1", "@user-1:example.org"))
    svc = MailService(MailConfig(state_file=tmp_path / "s.db"), MailState(tmp_path / "s.db"))
    box = Mailbox(cfg, backend, "ready")
    svc.mailboxes["main"] = box
    agents = {"agent-1": FakeAgent("agent-1"), "agent-2": FakeAgent("agent-2")}
    return svc, box, agents


async def test_first_run_records_the_backlog_without_announcing(tmp_path):
    svc, box, agents = _setup(tmp_path, WatchBackend(waiting=[_msg(1), _msg(2)]))
    listener = ArrivalListener(svc, box, agents)
    await listener.catch_up()
    assert agents["agent-1"].got == []
    # Later: a reconnect's catch-up announces only what is new, oldest first.
    box.backend.waiting = [_msg(4), _msg(1), _msg(3)]
    await listener.catch_up()
    assert [m.text.count("Subject 3") + 3 * m.text.count("Subject 4")
            for m in agents["agent-1"].got] == [1, 3]


async def test_arrival_is_a_stateless_email_turn_with_no_body(tmp_path):
    svc, box, agents = _setup(tmp_path, WatchBackend())
    svc.state.mark_seeded("main")
    msg = _msg(1, text="BODY SECRET", full_text="BODY SECRET",
               screening=Screening("review", "asks for credentials"))
    await ArrivalListener(svc, box, agents).arrive(msg)
    await ArrivalListener(svc, box, agents).arrive(msg)          # never twice
    [got] = agents["agent-1"].got
    assert (got.channel, got.peer_id, got.stateless, got.is_event) == (
        "email", "@user-1:example.org", True, True)
    assert "BODY SECRET" not in got.text
    ours, fenced = got.text.split("<external", 1)
    assert "New email in mailbox main (inbox@example.org): em:main:" in ours
    assert "Sender verified." in ours and "Provider screening: review" in ours
    assert "delivered to @user-1:example.org" in ours
    assert "From: Sender 1 <s1@example.org>\nSubject: Subject 1" in fenced


async def test_unverified_sender_is_said_outside_the_fence(tmp_path):
    svc, box, agents = _setup(tmp_path, WatchBackend())
    forged = MailMessage(**{**_msg(1).__dict__, "authenticated": False})
    text = compose_arrival(box, box.stamp(forged), "em:main:aaaaaaaa",
                           deliver_to="@user-1:example.org", in_thread=False)
    assert text.index("Sender NOT verified") < text.index("<external")


async def test_a_reply_in_a_thread_goes_back_to_its_conversation(tmp_path):
    svc, box, agents = _setup(tmp_path, WatchBackend(),
                              perms={"agent-1": ("read",), "agent-2": ("read", "send")})
    origin = make_reply_to("agent-2", "matrix", "!room:example.org", "matrix_!room:example.org")
    svc.state.set_origin("main", "t9", origin)
    await ArrivalListener(svc, box, agents).arrive(_msg(1, thread="t9"))
    assert agents["agent-1"].got == []
    [got] = agents["agent-2"].got
    assert (got.channel, got.peer_id, got.session_key, got.stateless) == (
        "matrix", "!room:example.org", "matrix_!room:example.org", False)
    assert "reply in a thread you started" in got.text
    # An origin agent that may not read this mailbox is not trusted with it.
    svc.state.set_origin("main", "t8", make_reply_to("agent-3", "matrix", "!r:x", "s"))
    await ArrivalListener(svc, box, agents).arrive(_msg(2, thread="t8"))
    assert len(agents["agent-1"].got) == 1


async def test_run_reconnects_catches_up_and_records_errors(tmp_path, monkeypatch):
    import claw.mail.listener as mod
    monkeypatch.setattr(mod, "_BACKOFF_START_S", 0.0)
    backend = WatchBackend(sessions=[[_msg(1)], [_msg(1), _msg(2)]])
    svc, box, agents = _setup(tmp_path, backend)
    svc.state.mark_seeded("main")
    task = asyncio.create_task(ArrivalListener(svc, box, agents).run())
    for _ in range(50):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [m.text.count("Subject 2") for m in agents["agent-1"].got] == [0, 1]
    # The third session never subscribes (it parks), so the drop stays reported.
    assert box.last_error == "ConnectionError: dropped"
