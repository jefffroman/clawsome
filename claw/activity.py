"""What the gateway is doing right now — the answer to "is it safe to stop?".

A turn is not the only work in flight. A reply is sent, the turn ends, and
the memory flush or compaction it triggered runs on in the background, by
design (spawned at turn-end so it never contends with the reply). Subagents
outlive the turn that spawned them; the nightly curator, a memory reindex, an
in-band command or a DJ set still rendering its links run outside any turn.
Inferring busyness from the log's turn markers sees none of that, and a
restart in that window cuts the work off mid-request.

So the gateway keeps the list itself: every such piece of work registers here
while it runs, and ``GET /inflight`` on the HTTP ingress reports it. Anything
that starts long-lived work outside a turn should register it — a task with
``track_task``, an awaited stretch with ``track``.
"""
from __future__ import annotations

import asyncio
import itertools
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterator


@dataclass(frozen=True)
class Work:
    kind: str       # turn, flush, compaction, subagent, curation, ...
    agent: str      # agent id, or "*" for gateway-wide work
    label: str      # what it is, for a person reading the list
    started: float  # time.monotonic()
    started_at: str  # wall clock, ISO 8601 UTC


class Activity:
    def __init__(self) -> None:
        self._work: dict[int, Work] = {}
        self._ids = itertools.count()

    def _add(self, kind: str, agent: str, label: str) -> int:
        key = next(self._ids)
        self._work[key] = Work(kind, agent, label, time.monotonic(),
                               datetime.now(timezone.utc).isoformat(timespec="seconds"))
        return key

    @contextmanager
    def track(self, kind: str, agent: str, label: str) -> Iterator[None]:
        """Registered for the duration of the ``with`` block."""
        key = self._add(kind, agent, label)
        try:
            yield
        finally:
            self._work.pop(key, None)

    async def wrap(self, coro, kind: str, agent: str, label: str):
        """Await ``coro`` registered — for an expression that must stay one
        (inside ``asyncio.wait_for``, say)."""
        with self.track(kind, agent, label):
            return await coro

    def track_task(self, task: asyncio.Task, kind: str, agent: str, label: str) -> asyncio.Task:
        """Registered until ``task`` finishes, however it finishes."""
        key = self._add(kind, agent, label)
        task.add_done_callback(lambda _t: self._work.pop(key, None))
        return task

    def snapshot(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        return [
            {"kind": w.kind, "agent": w.agent, "label": w.label,
             "started_at": w.started_at, "seconds": round(now - w.started, 1)}
            for w in sorted(self._work.values(), key=lambda w: w.started)
        ]


# One per process: agents, subagents and the gateway loops all report here.
ACTIVITY = Activity()


class InflightInterface:
    """``GET /inflight`` — the work in progress, for a restart to wait on.

    Loopback callers only: the ingress binds wide for voice devices, and what
    the gateway is doing is nobody else's business.
    """

    def routes(self) -> list[tuple[str, str, object]]:
        return [("GET", "/inflight", self._handle)]

    async def _handle(self, request):
        from aiohttp import web

        if request.remote not in ("127.0.0.1", "::1"):
            return web.json_response({"error": "loopback only"}, status=403)
        work = ACTIVITY.snapshot()
        return web.json_response({"busy": bool(work), "work": work})
