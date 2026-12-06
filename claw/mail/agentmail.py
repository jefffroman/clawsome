"""AgentMail backend (https://agentmail.to), over its async Python SDK.

- Sender authentication is AgentMail's: mail failing DMARC under an enforcing
  policy never arrives, and weaker failures arrive labelled
  ``unauthenticated``. Per-mechanism verdicts are in ``authentication_results``,
  a field the SDK does not model, so it is read from the model's extras.
- ``agent_armor`` (AgentMail's own injection scan) is mapped to ``screening``
  when the account has it on, and is otherwise absent. Nothing depends on it.
- New mail arrives over AgentMail's websocket, which needs no public URL. The
  SDK does not reconnect; the caller does (see ``MailboxBackend.watch``).
"""

from __future__ import annotations

import base64
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from claw.mail.backend import (
    MailAttachment, MailError, MailMessage, OutgoingAttachment, Screening, Sent,
)

log = logging.getLogger("claw.mail.agentmail")

_EVENTS = ["message.received", "message.received.unauthenticated"]
_DOWNLOAD_TIMEOUT_S = 60.0


def _extra(obj: Any, key: str) -> Any:
    value = getattr(obj, key, None)
    if value is None:
        value = (getattr(obj, "model_extra", None) or {}).get(key)
    return value


def _auth_detail(results: Any) -> str:
    if not isinstance(results, dict):
        return ""
    parts = []
    for mech in ("spf", "dkim", "dmarc"):
        verdict = results.get(mech)
        if verdict:
            domain = results.get(f"{mech}_domain")
            parts.append(f"{mech} {verdict}" + (f" ({domain})" if domain else ""))
    return ", ".join(parts)


def _screening(armor: Any) -> Screening | None:
    if armor is None:
        return None
    status = getattr(armor, "status", None)
    if status == "complete":
        return Screening(str(getattr(armor, "verdict", "")), str(getattr(armor, "reason", "") or ""))
    if status == "unavailable":
        return Screening("unavailable", str(getattr(armor, "unavailable_reason", "") or ""))
    if status == "pending":
        return Screening("pending", "scan not finished")
    return None


def _as_tuple(value: Any) -> tuple[str, ...]:
    if not value:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(v) for v in value)


def to_message(mailbox: str, m: Any) -> MailMessage:
    """Map an SDK ``Message`` or ``MessageItem`` to the neutral type."""
    labels = set(getattr(m, "labels", None) or ())
    return MailMessage(
        mailbox=mailbox,
        id=m.message_id,
        thread_id=getattr(m, "thread_id", None),
        sender=str(getattr(m, "from_", "") or ""),
        to=_as_tuple(getattr(m, "to", None)),
        cc=_as_tuple(getattr(m, "cc", None)),
        subject=str(getattr(m, "subject", "") or ""),
        date=getattr(m, "timestamp", None),
        unread="unread" in labels,
        authenticated="unauthenticated" not in labels,
        auth_detail=_auth_detail(_extra(m, "authentication_results")),
        screening=_screening(getattr(m, "agent_armor", None)),
        preview=str(getattr(m, "preview", "") or ""),
        text=getattr(m, "extracted_text", None),
        full_text=getattr(m, "text", None),
        attachments=tuple(
            MailAttachment(a.attachment_id, a.filename or a.attachment_id,
                           getattr(a, "size", None), getattr(a, "content_type", None))
            for a in (getattr(m, "attachments", None) or ())
        ),
    )


def _send_attachments(attachments: list[OutgoingAttachment] | None) -> list[Any] | None:
    if not attachments:
        return None
    from agentmail import SendAttachment
    return [SendAttachment(filename=a.filename, content_type=a.content_type,
                           content=base64.b64encode(a.data).decode())
            for a in attachments]


class AgentMailBackend:
    def __init__(self, address: str, api_key: str) -> None:
        from agentmail import AsyncAgentMail
        self.address = address
        self._api_key = api_key
        self.client = AsyncAgentMail(api_key=api_key)

    async def _call(self, what: str, coro: Any) -> Any:
        try:
            return await coro
        except MailError:
            raise
        except Exception as e:
            log.warning("agentmail %s failed: %r", what, e)
            raise MailError(f"{what} failed: {type(e).__name__}: {e}") from e

    async def list(self, *, unread_only: bool = False, limit: int = 20,
                   query: str | None = None) -> list[MailMessage]:
        msgs = self.client.inboxes.messages
        if query:
            resp = await self._call("search", msgs.search(self.address, q=query, limit=limit))
            items = [m for m in resp.messages
                     if "received" in (getattr(m, "labels", None) or ("received",))]
        else:
            labels = ["received", "unread"] if unread_only else ["received"]
            resp = await self._call("list", msgs.list(
                self.address, labels=labels, limit=limit, include_unauthenticated=True))
            items = resp.messages
        return [to_message("", m) for m in items]

    async def get(self, message_id: str) -> MailMessage:
        m = await self._call("get", self.client.inboxes.messages.get(self.address, message_id))
        return to_message("", m)

    async def send(self, *, to: list[str], subject: str, text: str,
                   cc: list[str] | None = None,
                   attachments: list[OutgoingAttachment] | None = None) -> Sent:
        kwargs: dict[str, Any] = {"to": to, "subject": subject, "text": text}
        if cc:
            kwargs["cc"] = cc
        if attachments:
            kwargs["attachments"] = _send_attachments(attachments)
        r = await self._call("send", self.client.inboxes.messages.send(self.address, **kwargs))
        return Sent(r.message_id, r.thread_id)

    async def reply(self, message_id: str, *, text: str, reply_all: bool = False,
                    attachments: list[OutgoingAttachment] | None = None) -> Sent:
        kwargs: dict[str, Any] = {"text": text}
        if reply_all:
            kwargs["reply_all"] = True
        if attachments:
            kwargs["attachments"] = _send_attachments(attachments)
        r = await self._call("reply", self.client.inboxes.messages.reply(
            self.address, message_id, **kwargs))
        return Sent(r.message_id, r.thread_id)

    async def attachment(self, message_id: str,
                         attachment_id: str) -> tuple[MailAttachment, bytes]:
        a = await self._call("attachment", self.client.inboxes.messages.get_attachment(
            self.address, message_id, attachment_id))
        try:
            async with httpx.AsyncClient(timeout=_DOWNLOAD_TIMEOUT_S) as http:
                resp = await http.get(a.download_url)
                resp.raise_for_status()
        except httpx.HTTPError as e:
            raise MailError(f"attachment download failed: {type(e).__name__}") from e
        return (MailAttachment(a.attachment_id, a.filename or a.attachment_id, a.size,
                               a.content_type), resp.content)

    async def mark_read(self, message_id: str, read: bool = True) -> None:
        change = {"remove_labels": ["unread"]} if read else {"add_labels": ["unread"]}
        await self._call("mark read", self.client.inboxes.messages.update(
            self.address, message_id, **change))

    async def watch(self) -> AsyncIterator[MailMessage | None]:
        from agentmail import MessageReceivedEvent, Subscribe, Subscribed
        async with self.client.websockets.connect(api_key=self._api_key) as socket:
            await socket.send_subscribe(Subscribe(inbox_ids=[self.address], event_types=_EVENTS))
            async for event in socket:
                if isinstance(event, Subscribed):
                    yield None
                elif isinstance(event, MessageReceivedEvent):
                    if event.message.inbox_id == self.address:
                        yield to_message("", event.message)
                else:
                    log.debug("agentmail websocket: %s", type(event).__name__)
