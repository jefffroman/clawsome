"""Arrival turns: each new message starts a system turn for its mailbox's agent.

The turn carries what claw knows about the message — its handle, whether the
sender was verified, a provider's screening verdict, the local screening score
(claw/screening.py), how many attachments —
and the sender and subject inside a fence. Never the body: the agent decides
whether the mail is worth reading (``email_read``).

Routing follows cron. An arrival is a stateless turn whose reply is delivered
to the mailbox's ``deliver_to`` and mirrored into that peer's own session, so
a follow-up ("read it to me") has context. A message in a thread the agent
started from some conversation goes back into that conversation instead
(the same return address ``claw.ingress`` events use).

The listener owns reconnection: a backend's ``watch`` is one session. Each
time a session is established it catches up on unread mail, and ``seen``
in the state file makes sure nothing is announced twice. On a mailbox's very
first run, mail already waiting is recorded as seen without being announced —
otherwise switching arrivals on would announce the whole backlog.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

from claw.channel.base import InboundMessage
from claw.fence import fence
from claw.ingress import parse_reply_to
from claw.mail.backend import MailMessage
from claw.screening import LocalScreening
from claw.mail.service import Mailbox, MailService
from claw.tools.email import screening_line, verification_line

log = logging.getLogger("claw.mail.listener")

_BACKOFF_START_S = 5.0
_BACKOFF_MAX_S = 300.0
_CATCH_UP_LIMIT = 50


def compose_arrival(box: Mailbox, msg: MailMessage, handle: str, *,
                    deliver_to: str | None, in_thread: bool,
                    local: LocalScreening | None = None) -> str:
    lines = [f"⚙️ System note — not from the user. New email in mailbox "
             f"{box.name} ({box.cfg.address}): {handle}."]
    if in_thread:
        lines.append("It is a reply in a thread you started from this conversation.")
    lines.append(verification_line(msg))
    if (screen := screening_line(msg)) is not None:
        lines.append(screen)
    if local is not None:
        lines.append(local.line())
    if msg.attachments:
        n = len(msg.attachments)
        lines.append(f"It has {n} attachment{'s' if n != 1 else ''}.")
    lines.append(f"Read it with email_read {handle} if it may matter; that is your call.")
    if deliver_to:
        lines.append(f"Your reply is delivered to {deliver_to}: say briefly what arrived and "
                     "whether anything needs their attention.")
    return "\n".join(lines) + "\n" + fence(
        "email", f"From: {msg.sender}\nSubject: {msg.subject}", mailbox=box.name,
        screening="flagged" if local is not None and local.flagged else None)


class ArrivalListener:
    def __init__(self, service: MailService, box: Mailbox, agents: Mapping[str, Any]) -> None:
        assert box.cfg.inbound is not None
        self.service = service
        self.box = box
        self.agents = agents

    async def run(self) -> None:
        backoff = _BACKOFF_START_S
        backend = self.box.require()
        while True:
            try:
                async for item in backend.watch():
                    if item is None:
                        self.box.last_error = ""
                        backoff = _BACKOFF_START_S
                        log.info("mail: %s: subscribed to new mail", self.box.name)
                        await self.catch_up()
                    else:
                        await self.arrive(item)
                self.box.last_error = "connection closed"
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.box.last_error = f"{type(e).__name__}: {e}"[:300]
                log.warning("mail: %s: new-mail session failed: %s; retrying in %.0fs",
                            self.box.name, self.box.last_error, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, _BACKOFF_MAX_S)

    async def catch_up(self) -> None:
        state, name = self.service.state, self.box.name
        waiting = await self.box.require().list(unread_only=True, limit=_CATCH_UP_LIMIT)
        if not state.is_seeded(name):
            for msg in waiting:
                state.first_sight(name, msg.id)
            state.mark_seeded(name)
            log.info("mail: %s: first run; %d waiting message(s) recorded, not announced",
                     name, len(waiting))
            return
        for msg in sorted(waiting, key=lambda m: m.date.timestamp() if m.date else 0.0):
            await self.arrive(msg)

    async def arrive(self, msg: MailMessage) -> None:
        state, box = self.service.state, self.box
        msg = box.stamp(msg)
        if not state.first_sight(box.name, msg.id):
            return
        handle = state.handle_for(box.name, msg.id)
        # Scored before the turn, so the agent decides whether to read with
        # the score in front of it. Fails open (None) and is bounded by the
        # screener's own deadline.
        local = await self.service.screening_for(box, msg)
        inbound = box.cfg.inbound
        origin = parse_reply_to(state.origin(box.name, msg.thread_id)) if msg.thread_id else None
        if (origin is not None and origin["agent"] in self.agents
                and box.permits(origin["agent"], "read")):
            agent = self.agents[origin["agent"]]
            inbound_msg = InboundMessage(
                peer_id=origin["peer"], sender_name="email", channel=origin["channel"],
                text=compose_arrival(box, msg, handle, deliver_to=None, in_thread=True,
                                     local=local),
                sender_id=f"email:{box.name}", modality="event",
                session_key=origin["session"], is_event=True)
            where = f"thread origin {origin['session']}"
        else:
            agent = self.agents.get(inbound.agent)
            if agent is None:
                log.warning("mail: %s: arrival %s for unknown agent %s", box.name, handle,
                            inbound.agent)
                return
            inbound_msg = InboundMessage(
                peer_id=inbound.deliver_to, sender_name="email", channel="email",
                text=compose_arrival(box, msg, handle, deliver_to=inbound.deliver_to,
                                     in_thread=False, local=local),
                sender_id=f"email:{box.name}", modality="event", is_event=True,
                stateless=True)
            where = inbound.deliver_to
        await agent.handle_inbound(inbound_msg)
        log.info("mail: %s: arrival %s (%s%s) -> %s/%s", box.name, handle,
                 "verified" if msg.authenticated else "UNVERIFIED",
                 f", screened {local.score:.2f}{' FLAGGED' if local.flagged else ''}"
                 if local is not None else "", agent.id, where)


def start_listeners(service: MailService, agents: Mapping[str, Any]) -> list[asyncio.Task]:
    tasks = []
    for box in service.mailboxes.values():
        if box.cfg.inbound is None:
            continue
        if box.backend is None:
            log.warning("mail: %s: arrivals off — %s", box.name, box.status)
            continue
        tasks.append(asyncio.create_task(ArrivalListener(service, box, agents).run(),
                                         name=f"mail-arrivals-{box.name}"))
    return tasks
