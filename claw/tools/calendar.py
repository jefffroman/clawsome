"""calendar_* — events, views, conflicts and reminders (see claw.calendar).

Five tools over one store: ``calendar_add``, ``calendar_edit``,
``calendar_remove``, ``calendar_list`` and ``calendar_remind``. Each returns
text for the model; a refusal starts with ``error:`` and says what to do
instead. ``preview`` on add/edit runs everything — parsing, conflicts,
reminder times — and writes nothing, which is what a confirm-first
conversation needs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

from claw.calendar import RANGES, CalendarError, CalendarStore
from claw.config import CalendarConfig
from claw.tools.base import Tool

log = logging.getLogger("claw.tools.calendar")


def build_calendar_store(cfg: CalendarConfig, workspace: Path, agent_id: str,
                         runner: Any, gateway_tz: str | None,
                         cron_deliver_to: str | None) -> CalendarStore:
    return CalendarStore(
        workspace / cfg.file,
        agent_id=agent_id,
        runner=runner,
        tz=cfg.tz or gateway_tz or "UTC",
        deliver_to=cfg.deliver_to or cron_deliver_to or "",
        default_reminders=cfg.default_reminders,
        default_reminders_all_day=cfg.default_reminders_all_day,
        all_day_at=cfg.all_day_at,
        default_duration_min=cfg.default_duration_min,
    )


def _wrap(op: Callable[[dict[str, Any]], str], name: str):
    async def run(args: dict[str, Any]) -> str:
        try:
            return op(args or {})
        except CalendarError as e:
            return f"error: {e}"
        except Exception as e:
            log.exception("%s failed", name)
            return f"error: {name} failed: {e}"
    return run


_EVENT_FIELDS: dict[str, Any] = {
    "title": {"type": "string"},
    "date": {"type": "string", "description": "First day, YYYY-MM-DD, in the event's zone."},
    "time": {"type": "string", "description": "Start, 24-hour HH:MM. Omit for an all-day event."},
    "duration_min": {"type": "integer", "description": "Timed events. Default {dur}."},
    "end": {"type": "string", "description": "Timed events, instead of duration_min: HH:MM the same day, or YYYY-MM-DDTHH:MM for one that runs past midnight."},
    "end_date": {"type": "string", "description": "All-day events spanning several days: the last day, YYYY-MM-DD, inclusive. One event per trip or holiday, never one per day."},
    "tz": {"type": "string", "description": "IANA zone the date and time are in, e.g. 'America/Denver'. Default {tz}. Set it when the event happens somewhere else; reminders and conflicts are then computed in real time."},
    "location": {"type": "string"},
    "notes": {"type": "string", "description": "Shown with the event and in its reminders."},
}


def build_calendar_tools(store: CalendarStore, cfg: CalendarConfig) -> dict[str, Tool]:
    fields = {k: dict(v) for k, v in _EVENT_FIELDS.items()}
    for v in fields.values():
        if "description" in v:
            v["description"] = v["description"].format(
                dur=cfg.default_duration_min, tz=store.tz)
    rem_doc = (
        "Offsets before the event ('1d', '1h', '30m', '2h30m', '1w') or absolute "
        "local times (YYYY-MM-DDTHH:MM). The calendar computes every fire time. "
        f"Default {list(cfg.default_reminders)} for timed events, "
        f"{list(cfg.default_reminders_all_day)} for all-day ones (counted back from "
        f"{cfg.all_day_at} on the first day); [] for none."
    )
    preview = {"type": "boolean", "description": "Check without writing: shows the event, its reminder times and any conflicts. Use it to confirm before saving."}

    add = Tool(
        name="calendar_add",
        description=(
            "Add an event. Returns it with its id, the weekday spelled out (check "
            "it is the day meant), each reminder's fire time, and any conflicts "
            "with overlapping events. Reminders are scheduled for you — never "
            "call cron_add for a calendar event."
        ),
        input_schema={
            "type": "object",
            "properties": {**fields,
                           "reminders": {"type": "array", "items": {"type": "string"}, "description": rem_doc},
                           "preview": preview},
            "required": ["title", "date"],
        },
        run=_wrap(store.add, "calendar_add"),
    )
    edit = Tool(
        name="calendar_edit",
        description=(
            "Change an event by id; only the fields given change. Its reminders "
            "move with it. `reminders` replaces the whole set ([] clears it; "
            "reminders that stay keep their ids and notes). Turn a timed event "
            "all-day with time='all-day'; clear end_date with ''."
        ),
        input_schema={
            "type": "object",
            "properties": {"id": {"type": "string", "description": "evt-… id from calendar_list."},
                           **fields,
                           "reminders": {"type": "array", "items": {"type": "string"}, "description": rem_doc},
                           "preview": preview},
            "required": ["id"],
        },
        run=_wrap(store.edit, "calendar_edit"),
    )
    remove = Tool(
        name="calendar_remove",
        description="Delete an event by id, with all its reminders.",
        input_schema={
            "type": "object",
            "properties": {"id": {"type": "string", "description": "evt-… id from calendar_list."}},
            "required": ["id"],
        },
        run=_wrap(store.remove, "calendar_remove"),
    )
    listing = Tool(
        name="calendar_list",
        description=(
            "Show events with their ids, reminders and any conflicts. Give a "
            "range, or from/to dates, or `query` to search titles, places and "
            "notes (upcoming by default), or `id` for one event in full with "
            "each reminder's id, fire time and status. this-week and next-week "
            "are Mon–Fri; coming-week and coming-month start today. Default: today."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "range": {"type": "string", "enum": list(RANGES)},
                "from": {"type": "string", "description": "YYYY-MM-DD."},
                "to": {"type": "string", "description": "YYYY-MM-DD, inclusive. Default: same as from."},
                "query": {"type": "string"},
                "id": {"type": "string"},
            },
        },
        run=_wrap(store.list, "calendar_list"),
    )
    remind = Tool(
        name="calendar_remind",
        description=(
            "Add or remove one reminder on an event. add: give `before` (an "
            "offset such as '2h' — the calendar does the date math) or `at` "
            "(YYYY-MM-DDTHH:MM in the event's zone), and optionally a `note` "
            "it will carry. remove: give `reminder`, its rem-… id or its offset."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "remove"]},
                "event_id": {"type": "string"},
                "before": {"type": "string", "description": "e.g. '2h', '1d', '45m', '2h30m'."},
                "at": {"type": "string", "description": "YYYY-MM-DDTHH:MM, the event's zone."},
                "note": {"type": "string", "description": "add only: extra words to deliver with it, e.g. 'stop caffeine now'."},
                "reminder": {"type": "string", "description": "remove only: rem-… id, or an offset such as '1h'."},
            },
            "required": ["action", "event_id"],
        },
        run=_wrap(store.remind, "calendar_remind"),
    )
    return {t.name: t for t in (add, edit, remove, listing, remind)}
