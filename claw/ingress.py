"""claw's HTTP ingress: one server, a registry of interfaces.

Each interface owns its routes and its reply path; the server only binds and
mounts them. Today there are two:

- ``VoiceTurn`` (``claw.voice_http``) — ``POST /voice/turn``, a device's
  transcript in, the agent's reply out (the caller waits).
- ``EventInterface`` (below) — ``POST /event``, a local service reports
  something that happened; accepted at once (202), the agent takes a turn in
  the source's own session, and nothing is sent back.

The caller of either states only who it is and what happened. Which agent
answers, in which session, with which modality, is this gateway's config
(``devices:`` / ``sources:``), never the request's.
"""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from contextlib import suppress
from typing import AsyncContextManager, Protocol

from claw.channel.base import InboundHandler, InboundMessage, no_typing
from claw.config import SourceConfig
from claw.fence import fence
from claw.screening import LocalScreening, Screening

log = logging.getLogger("claw.ingress")

# Ids remembered for dedupe. A source retries until it sees a 2xx, so a reply
# lost in flight brings the same event back; anything older than this window
# would have been delivered long ago.
_SEEN_IDS = 4096


class Interface(Protocol):
    def routes(self) -> list[tuple[str, str, object]]: ...


def _err(status: int, message: str):
    from aiohttp import web

    return web.json_response({"error": message}, status=status)


class Ingress:
    """The aiohttp server every interface mounts onto."""

    def __init__(self, *, bind_host: str, bind_port: int,
                 interfaces: list[Interface]) -> None:
        self.bind_host = bind_host
        self.bind_port = bind_port
        self.interfaces = list(interfaces)
        self._runner: object | None = None

    async def start(self) -> None:
        # Import here so claw without an ingress doesn't require aiohttp.
        from aiohttp import web

        app = web.Application()
        paths = []
        for interface in self.interfaces:
            for method, path, handler in interface.routes():
                app.router.add_route(method, path, handler)
                paths.append(f"{method} {path}")
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, self.bind_host, self.bind_port).start()
        self._runner = runner
        log.info("ingress listening on %s:%d (%s)",
                 self.bind_host, self.bind_port, ", ".join(paths))

    async def shutdown(self) -> None:
        if self._runner is not None:
            from aiohttp.web import AppRunner
            assert isinstance(self._runner, AppRunner)
            with suppress(Exception):
                await self._runner.cleanup()
            self._runner = None


class RecordOnlyChannel:
    """Outbound channel for sessions nobody reads live.

    An event turn's reply has no one to go to: the turn's work is done through
    tools, and its words stay in the session transcript. ``send`` writes them
    to the log so an operator can follow along, and drops them.
    """

    name = "event"

    async def start(self, on_message: InboundHandler | None = None) -> None:
        _ = on_message

    async def send(self, peer_id: str, text: str) -> None:
        log.info("event-session reply (%s): %s", peer_id, text[:1000])

    async def shutdown(self) -> None:
        pass

    def typing(self, peer_id: str) -> AsyncContextManager[None]:
        return no_typing(peer_id)

    async def clear_typing(self, peer_id: str) -> None:
        _ = peer_id


def compose_event(source: SourceConfig, kind: str, text: str,
                  local: LocalScreening | None = None) -> str:
    """The turn an event becomes: the system-note marker every synthetic
    user-slot turn carries (so neither the agent nor the gate reads it as a
    person speaking), the kind's instructions (if any), then the report."""
    head = (f"\u2699\ufe0f System note \u2014 not from the user. "
            f"An event from {source.id}: {kind}.")
    instructions = (source.instructions.get(kind) or "").strip()
    report = fence(source.id, text, kind=kind,
                   screening=local.attr if local is not None else None)
    if local is not None:
        report = f"{local.line()}\n{report}"
    if instructions:
        return f"{head}\n{instructions}\n\nReport:\n{report}"
    return f"{head}\n{report}"


# Channels an event may be delivered back into. A voice turn's peer is a
# one-request HTTP future, gone long before a download finishes, so a report
# for a voice-started request goes to the source's own session instead.
_ROUTABLE_CHANNELS = ("matrix",)
_REPLY_TO_MAX = 1024
# An event's screening deadline: reports are a window or two (~0.4 s), and a
# sender's POST may time out at 10 s.
_EVENT_SCREEN_S = 4.0


def make_reply_to(agent_id: str, channel: str, peer_id: str, session_key: str) -> str:
    """The return address a local service stores with a request and echoes in
    every event about it. Opaque to the service; never shown to the agent."""
    return json.dumps({"agent": agent_id, "channel": channel, "peer": peer_id,
                       "session": session_key}, separators=(",", ":"))


def parse_reply_to(value: object) -> dict[str, str] | None:
    """A valid, routable return address, or None (deliver to the source's own
    session). Anything malformed is ignored rather than refused: the event
    still matters even if its address does not."""
    if not isinstance(value, str) or not value or len(value) > _REPLY_TO_MAX:
        return None
    try:
        d = json.loads(value)
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    keys = ("agent", "channel", "peer", "session")
    if not all(isinstance(d.get(k), str) and d[k] for k in keys):
        return None
    if d["channel"] not in _ROUTABLE_CHANNELS:
        return None
    return {k: d[k] for k in keys}


class EventInterface:
    """``POST /event`` — ``{source, kind, id, text[, reply_to]}`` → 202.

    ``source`` must be configured (``sources:``); it decides the agent and the
    session. ``kind`` labels the event, and selects the source's configured
    instructions for it, which go first: the gateway's own words, ahead of a
    report that may quote strangers (tags, folder names). ``id`` makes delivery
    idempotent: a repeat is acknowledged and not re-run.

    ``reply_to`` is the return address claw gave the service with the request
    this event is about (see :func:`make_reply_to`). When it is valid and
    routable the event is delivered into that conversation, so the agent that
    asked is the one told; otherwise into the source's configured session.
    """

    def __init__(self, *, sources: dict[str, SourceConfig],
                 handlers: dict[str, InboundHandler],
                 origin_handlers: dict[str, InboundHandler] | None = None,
                 screening: Screening | None = None) -> None:
        self.sources = dict(sources)
        # Reports quote strangers (tags, folder names); a source listed in
        # screening.sources is screened before it is enqueued.
        self.screening = screening
        self.handlers = dict(handlers)
        # Every agent an event may be delivered back to (its own conversations).
        self.origin_handlers = dict(origin_handlers or handlers)
        self._seen: OrderedDict[str, None] = OrderedDict()

    def routes(self) -> list[tuple[str, str, object]]:
        return [("POST", "/event", self._handle_event)]

    async def _handle_event(self, request):
        from aiohttp import web

        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError):
            return _err(400, "body is not valid JSON")
        if not isinstance(body, dict):
            return _err(400, "body must be a JSON object")
        source_id, kind = body.get("source"), body.get("kind")
        event_id, text = body.get("id"), body.get("text")
        for key, value in (("source", source_id), ("kind", kind), ("id", event_id)):
            if not isinstance(value, str) or not value:
                return _err(400, f"missing {key!r}")
        if not isinstance(text, str) or not text.strip():
            return _err(400, "missing or empty 'text'")

        source = self.sources.get(source_id)
        if source is None:
            return _err(404, f"unknown source {source_id!r}")
        handler = self.handlers.get(source.agent)
        if handler is None:
            return _err(503, f"source {source_id!r} binds to agent {source.agent!r} "
                             f"with no registered handler")

        key = f"{source_id}\0{event_id}"
        if key in self._seen:
            return web.json_response({"accepted": event_id, "duplicate": True}, status=202)

        # Screened inside the request, under a deadline well short of a
        # caller's own POST timeout; a miss just means no screening line.
        local = (await self.screening.check(source_id, text, timeout_s=_EVENT_SCREEN_S)
                 if self.screening is not None else None)
        origin = parse_reply_to(body.get("reply_to"))
        if origin is not None and origin["agent"] in self.origin_handlers:
            handler = self.origin_handlers[origin["agent"]]
            msg = InboundMessage(
                peer_id=origin["peer"],
                sender_name=source_id,
                text=compose_event(source, kind, text, local),
                channel=origin["channel"],
                sender_id=source_id,
                modality="event",
                session_key=origin["session"],
                is_event=True,
            )
        else:
            msg = InboundMessage(
                peer_id=f"event:{source_id}",
                sender_name=source_id,
                text=compose_event(source, kind, text, local),
                channel="event",
                sender_id=source_id,
                modality="event",
                session_key=source.session,
                is_event=True,
            )
        await handler(msg)  # enqueue into the agent's drainer; the turn runs later
        # Remembered only once enqueued: an event whose enqueue raised must be
        # accepted when the source retries it.
        self._seen[key] = None
        while len(self._seen) > _SEEN_IDS:
            self._seen.popitem(last=False)
        log.info("event %s from %s accepted into %s/%s",
                 event_id, source_id, source.agent, source.session)
        return web.json_response({"accepted": event_id}, status=202)
