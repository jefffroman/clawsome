"""The configured mailboxes, as live objects shared by every agent.

Built once per process from the ``email:`` block. A mailbox whose backend
cannot be built (credentials missing or unreadable, backend package absent)
is kept with a ``status`` saying why: agents can see it exists and what is
wrong, and every call on it is refused with that reason.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import logging
from dataclasses import dataclass, field

from claw.config import MailboxConfig, MailConfig
from claw.mail.backend import BACKENDS, MailboxBackend, MailError, MailMessage
from claw.screening import LocalScreening, Screening
from claw.mail.state import MailState

log = logging.getLogger("claw.mail")


@dataclass
class Mailbox:
    cfg: MailboxConfig
    backend: MailboxBackend | None
    # "ready", or why the mailbox cannot be used.
    status: str
    # The last connection error from the arrival listener, if any.
    last_error: str = ""

    @property
    def name(self) -> str:
        return self.cfg.name

    def permits(self, agent_id: str, perm: str) -> bool:
        return perm in self.cfg.agents.get(agent_id, ())

    def require(self) -> MailboxBackend:
        if self.backend is None:
            raise MailError(f"mailbox {self.name!r} is unavailable: {self.status}")
        return self.backend

    def stamp(self, msg: MailMessage) -> MailMessage:
        return dataclasses.replace(msg, mailbox=self.name)


def _read_secret(cfg: MailboxConfig) -> tuple[str | None, str]:
    path = cfg.credentials_file
    try:
        secret = path.read_text().strip()
    except FileNotFoundError:
        return None, f"no credentials: {path} not found"
    except OSError as e:
        return None, f"no credentials: {path} unreadable ({e.strerror or e})"
    if not secret:
        return None, f"no credentials: {path} is empty"
    return secret, "ready"


def build_mailbox(cfg: MailboxConfig) -> Mailbox:
    spec = BACKENDS[cfg.backend]
    if spec.requires and importlib.util.find_spec(spec.requires) is None:
        status = f"backend unavailable: the {spec.requires!r} package is not installed"
        log.warning("mail: mailbox %s: %s", cfg.name, status)
        return Mailbox(cfg, None, status)
    secret, status = _read_secret(cfg)
    if secret is None:
        log.warning("mail: mailbox %s: %s", cfg.name, status)
        return Mailbox(cfg, None, status)
    try:
        backend = spec.factory(cfg.address, secret)
    except Exception as e:
        status = f"backend failed to start: {type(e).__name__}: {e}"
        log.exception("mail: mailbox %s: %s", cfg.name, status)
        return Mailbox(cfg, None, status)
    return Mailbox(cfg, backend, "ready")


@dataclass
class MailService:
    cfg: MailConfig
    state: MailState
    mailboxes: dict[str, Mailbox] = field(default_factory=dict)
    # The shared local screening (claw/screening.py); mail is source "email".
    screening: Screening | None = None

    def cached_screening(self, box: Mailbox, msg: MailMessage) -> LocalScreening | None:
        """A score already on record (no scoring), for list flags."""
        if self.screening is None or self.screening.threshold("email") is None:
            return None
        found = self.state.screened(box.name, msg.id, self.screening.classifier)
        if found is None:
            return None
        return self.screening.result("email", *found)

    async def screening_for(self, box: Mailbox, msg: MailMessage) -> LocalScreening | None:
        """The local screening of ``msg``: from the record, else scored now
        (fetching the body first if ``msg`` is a list result) and recorded.
        None when mail is not screened or screening failed."""
        if self.screening is None or self.screening.threshold("email") is None:
            return None
        cached = self.cached_screening(box, msg)
        if cached is not None:
            return cached
        if msg.full_text is None and msg.text is None:
            try:
                msg = await box.require().get(msg.id)
            except MailError as e:
                log.warning("mail: %s: cannot fetch %s to screen it: %s", box.name, msg.id, e)
                return None
        body = msg.full_text or msg.text or ""
        result = await self.screening.check("email", f"Subject: {msg.subject}\n\n{body}")
        if result is not None:
            self.state.set_screened(box.name, msg.id, result.classifier, result.score,
                                    result.coverage)
        return result

    def for_agent(self, agent_id: str) -> list[Mailbox]:
        """The mailboxes this agent holds any permission on, in config order
        (so the first is its default)."""
        return [b for b in self.mailboxes.values() if b.cfg.agents.get(agent_id)]


def build_mail_service(cfg: MailConfig, screening: Screening | None = None) -> MailService:
    service = MailService(cfg, MailState(cfg.state_file), screening=screening)
    for box in cfg.mailboxes:
        service.mailboxes[box.name] = build_mailbox(box)
        log.info("mail: mailbox %s (%s, %s): %s", box.name, box.backend, box.address,
                 service.mailboxes[box.name].status)
    return service
