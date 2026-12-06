"""The mailbox backend contract: what every email service plugin provides.

The ``email_*`` tools and the arrival listener speak only this contract and
the neutral types below; nothing above a backend sees an SDK object. A backend
is one connection to one mailbox.

Shape of the plugin space (only ``agentmail`` exists today):

- **Own-API services** (AgentMail): a backend of their own.
- **IMAP/SMTP** (planned): one shared core (IDLE plus UID catch-up for
  ``watch``, MIME parsing, threading from Message-ID / In-Reply-To /
  References, SMTP send) with thin per-provider profiles on top — hosts, how
  to log in (password, app password, OAuth2), and quirks such as who files
  sent mail or how labels map to folders. Most providers would be presets
  rather than code.

So the contract deliberately avoids one service's vocabulary: ``unread`` and
``authenticated`` are booleans, not labels, and ``screening`` is any
provider-side scan verdict, optional by nature.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol


class MailError(Exception):
    """A backend call that failed; the message is fit to show the agent."""


@dataclass(frozen=True)
class MailAttachment:
    id: str
    filename: str
    size: int | None = None
    content_type: str | None = None


@dataclass(frozen=True)
class Screening:
    """A provider-side scan of a received message for attempts to manipulate
    an AI agent. ``verdict`` is the provider's word (``clear``, ``review``,
    or a non-result such as ``pending`` / ``unavailable``); ``reason`` says
    why. Advisory only: nothing may depend on a provider offering one."""
    verdict: str
    reason: str = ""


@dataclass(frozen=True)
class MailMessage:
    mailbox: str
    id: str
    thread_id: str | None
    sender: str
    to: tuple[str, ...] = ()
    cc: tuple[str, ...] = ()
    subject: str = ""
    date: datetime | None = None
    unread: bool = False
    # Did the sender's domain vouch for it (SPF/DKIM/DMARC)? None = unknown.
    authenticated: bool | None = None
    auth_detail: str = ""
    screening: Screening | None = None
    preview: str = ""
    # The new text only (quoted reply chain dropped), when the backend can
    # tell; and the whole text body. Both None on list results.
    text: str | None = None
    full_text: str | None = None
    attachments: tuple[MailAttachment, ...] = ()


@dataclass(frozen=True)
class OutgoingAttachment:
    filename: str
    data: bytes
    content_type: str = "application/octet-stream"


@dataclass(frozen=True)
class Sent:
    id: str
    thread_id: str | None


class MailboxBackend(Protocol):
    async def list(self, *, unread_only: bool = False, limit: int = 20,
                   query: str | None = None) -> list[MailMessage]:
        """Received mail, newest first. ``query`` is the service's search."""

    async def get(self, message_id: str) -> MailMessage:
        """One message, with its bodies."""

    async def send(self, *, to: list[str], subject: str, text: str,
                   cc: list[str] | None = None,
                   attachments: list[OutgoingAttachment] | None = None) -> Sent: ...

    async def reply(self, message_id: str, *, text: str, reply_all: bool = False,
                    attachments: list[OutgoingAttachment] | None = None) -> Sent: ...

    async def attachment(self, message_id: str,
                         attachment_id: str) -> tuple[MailAttachment, bytes]: ...

    async def mark_read(self, message_id: str, read: bool = True) -> None: ...

    def watch(self) -> AsyncIterator[MailMessage | None]:
        """One live session of new-mail notifications. Yields ``None`` once
        the subscription is established (the caller then catches up with
        ``list``, so nothing that arrived while disconnected is lost), then
        each message as it arrives. Returns or raises when the session ends;
        the caller reconnects."""


@dataclass(frozen=True)
class BackendSpec:
    """How to build a backend: ``factory(address, secret)``. ``requires``
    names the package the factory imports, for a clear status when it is
    missing."""
    factory: Callable[[str, str], MailboxBackend]
    requires: str = ""
    notes: dict[str, str] = field(default_factory=dict)


def _agentmail(address: str, secret: str) -> MailboxBackend:
    from claw.mail.agentmail import AgentMailBackend
    return AgentMailBackend(address, secret)


BACKENDS: dict[str, BackendSpec] = {
    "agentmail": BackendSpec(_agentmail, requires="agentmail"),
}
