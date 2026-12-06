"""The calendar: events in a per-agent JSON file, reminders as cron jobs it owns.

Every date computation lives here. The model gives an event's own date and
time (and, at most, an offset such as ``2h``); when a reminder fires, how far
it sits from its event, what a week is, and whether two events overlap are all
computed in code, in each event's own zone.

**Reminders are offsets, not times.** ``{"before": "1h"}`` is stored on the
event; its fire time is derived whenever it is needed, so moving an event moves
its reminders and nothing can be left pointing at the old time. A reminder can
also be absolute (``{"at": "2026-05-14T09:00"}``, read in the event's zone).

**Offsets mix two kinds of arithmetic on purpose.** Days and weeks are counted
on the wall clock — "1d before 7 PM" is 7 PM the day before, even across a DST
change — while hours and minutes are elapsed time, so "1h before" is always an
hour before however the clocks move.

**Ownership.** A reminder's job in the scheduler carries ``calendar:
{event_id, reminder_id}`` and is changed only through the calendar. The job
message is a fallback: the text a reminder actually sends is rendered from the
event *when it fires* (:meth:`CalendarStore.render_reminder`), so an edited
event cannot send out what it used to say. At boot :meth:`reconcile` puts every
future reminder back on the scheduler and removes calendar jobs whose reminder
is gone, so the file and the jobs cannot drift apart for longer than a restart.

File format::

    {"version": 2, "events": [
      {"id": "evt-a3f82c", "title": "Dentist", "date": "2026-04-10",
       "time": "14:00", "duration_min": 60, "end_date": null,
       "tz": "America/New_York", "location": "", "notes": "",
       "reminders": [{"id": "rem-1c2d3e", "before": "1d", "at": null,
                      "note": "", "job_id": "…"}],
       "created_at": "…", "modified_at": "…"}]}

``time: null`` is an all-day event, spanning ``date`` … ``end_date``
(inclusive; null = one day). A timed event has ``duration_min`` instead.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

log = logging.getLogger("claw.calendar")

VERSION = 2

# Ranges calendar_list understands. Work weeks are Mon–Fri; the "coming"
# ranges start today and include every day.
RANGES = ("today", "tomorrow", "this-week", "next-week", "coming-week",
          "this-month", "next-month", "coming-month", "upcoming")


class CalendarError(ValueError):
    """A refusal whose text is written for the model."""


# --- parsing ---------------------------------------------------------------

_UNITS = {
    "w": "w", "wk": "w", "wks": "w", "week": "w", "weeks": "w",
    "d": "d", "day": "d", "days": "d",
    "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "m": "m", "min": "m", "mins": "m", "minute": "m", "minutes": "m",
}
_PART = re.compile(r"\s*(\d+)\s*([a-z]+)\s*")


@dataclass(frozen=True)
class Offset:
    days: int      # wall-clock part (weeks folded in)
    minutes: int   # elapsed part
    text: str      # canonical, e.g. "1d", "2h30m"

    @property
    def total_minutes(self) -> int:
        return self.days * 1440 + self.minutes


def parse_offset(s: str) -> Offset:
    """``"2h"``, ``"90m"``, ``"1d"``, ``"1w"``, ``"2h30m"``, ``"2 hours"``…"""
    raw = (s or "").strip().lower()
    if raw.endswith(" before"):
        raw = raw[: -len(" before")]
    pos, parts = 0, {"w": 0, "d": 0, "h": 0, "m": 0}
    seen = False
    while pos < len(raw):
        m = _PART.match(raw, pos)
        if not m or m.group(2) not in _UNITS:
            raise CalendarError(
                f"can't read {s!r} as an offset — use e.g. '30m', '2h', '1d', "
                "'1w', '2h30m'")
        parts[_UNITS[m.group(2)]] += int(m.group(1))
        pos, seen = m.end(), True
    if not seen:
        raise CalendarError(f"can't read {s!r} as an offset — use e.g. '30m', '2h', '1d'")
    days = parts["w"] * 7 + parts["d"]
    minutes = parts["h"] * 60 + parts["m"]
    if days == 0 and minutes == 0:
        raise CalendarError(f"offset {s!r} is zero — a reminder has to come before the event")
    text = "".join(f"{v}{u}" for u, v in
                   (("d", days), ("h", minutes // 60), ("m", minutes % 60)) if v)
    if days and days % 7 == 0 and not minutes:
        text = f"{days // 7}w"
    return Offset(days, minutes, text)


def parse_hhmm(s: str) -> time:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", (s or "").strip())
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        raise CalendarError(f"time {s!r} must be 24-hour HH:MM, e.g. '14:30'")
    return time(int(m.group(1)), int(m.group(2)))


def parse_date(s: str) -> date:
    try:
        return date.fromisoformat((s or "").strip())
    except ValueError:
        raise CalendarError(f"date {s!r} must be YYYY-MM-DD") from None


def parse_naive(s: str) -> datetime:
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})[T ](\d{1,2}:\d{2})(:\d{2})?", (s or "").strip())
    if not m:
        raise CalendarError(f"{s!r} must be a local date and time, YYYY-MM-DDTHH:MM")
    return datetime.combine(parse_date(m.group(1)), parse_hhmm(m.group(2)))


def zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except Exception:
        raise CalendarError(f"unknown timezone {name!r} — use an IANA name like "
                            "'America/Denver'") from None


# --- formatting ------------------------------------------------------------

def fmt_time(dt: datetime | time) -> str:
    h = dt.hour % 12 or 12
    return f"{h}:{dt.minute:02d} {'AM' if dt.hour < 12 else 'PM'}"


def fmt_day(d: date) -> str:
    return f"{d:%a} {d:%b} {d.day}"


def fmt_long_day(d: date) -> str:
    return f"{d:%A}, {d:%B} {d.day}, {d.year}"


def fmt_duration(minutes: int) -> str:
    if minutes < 60:
        return f"{minutes}m"
    h, m = divmod(minutes, 60)
    return f"{h}h{m:02d}m" if m else f"{h}h"


def fmt_span(minutes: float) -> str:
    """Human distance, e.g. '45 minutes', '2 hours', '1 hour 30 minutes', '3 days'."""
    minutes = int(round(minutes))
    if minutes < 60:
        return f"{minutes} minute{'s' * (minutes != 1)}"
    if minutes < 36 * 60:
        h, m = divmod(minutes, 60)
        m = int(round(m / 15) * 15)
        if m == 60:
            h, m = h + 1, 0
        out = f"{h} hour{'s' * (h != 1)}"
        return out + (f" {m} minutes" if m else "")
    d = int(round(minutes / 1440))
    return f"{d} day{'s' * (d != 1)}"


# --- one event's times -----------------------------------------------------

def is_all_day(ev: dict[str, Any]) -> bool:
    return not ev.get("time")


def first_day(ev: dict[str, Any]) -> date:
    return date.fromisoformat(ev["date"])


def last_day(ev: dict[str, Any]) -> date:
    """Inclusive. A timed event's last day is the local day it ends on."""
    if is_all_day(ev):
        return date.fromisoformat(ev.get("end_date") or ev["date"])
    end = end_dt(ev) - timedelta(minutes=1)  # 23:00–00:00 ends on its first day
    return max(end.date(), first_day(ev))


def start_dt(ev: dict[str, Any]) -> datetime:
    """Aware start of a timed event in its own zone."""
    return datetime.combine(first_day(ev), parse_hhmm(ev["time"]), zone(ev["tz"]))


def end_dt(ev: dict[str, Any]) -> datetime:
    s = start_dt(ev)
    # Elapsed time: a 2h meeting across a DST change still lasts two hours.
    return (s.astimezone(timezone.utc)
            + timedelta(minutes=int(ev.get("duration_min") or 0))).astimezone(s.tzinfo)


def anchor_dt(ev: dict[str, Any], all_day_at: time) -> datetime:
    """What a reminder offset counts back from."""
    if is_all_day(ev):
        return datetime.combine(first_day(ev), all_day_at, zone(ev["tz"]))
    return start_dt(ev)


def fire_dt(ev: dict[str, Any], rem: dict[str, Any], all_day_at: time) -> datetime:
    """Aware fire time of one reminder, in the event's zone."""
    tz = zone(ev["tz"])
    if rem.get("at"):
        return parse_naive(rem["at"]).replace(tzinfo=tz)
    off = parse_offset(rem["before"])
    a = anchor_dt(ev, all_day_at)
    # Days on the wall clock, hours and minutes in elapsed time — see the
    # module docstring.
    wall = datetime.combine(a.date() - timedelta(days=off.days), a.timetz())
    return (wall.astimezone(timezone.utc) - timedelta(minutes=off.minutes)).astimezone(tz)


def reminder_label(rem: dict[str, Any]) -> str:
    return f"{rem['before']} before" if rem.get("before") else f"at {rem['at']}"


def overlaps(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Timed events only: half-open intervals on real instants, so a meeting
    ending at 3 and one starting at 3 do not conflict, and two zones compare
    correctly. All-day events never conflict — they mark days."""
    if is_all_day(a) or is_all_day(b):
        return False
    return start_dt(a) < end_dt(b) and start_dt(b) < end_dt(a)


def covers(all_day: dict[str, Any], d: date) -> bool:
    return is_all_day(all_day) and first_day(all_day) <= d <= last_day(all_day)


# --- the store -------------------------------------------------------------

class CalendarStore:
    """One agent's calendar. ``runner`` is the cron JobRunner (duck-typed:
    ``list_jobs``, ``add_job(job, dedupe=False)``, ``remove_job``)."""

    def __init__(self, path: Path, *, agent_id: str, runner: Any, tz: str,
                 deliver_to: str, default_reminders: tuple[str, ...],
                 default_reminders_all_day: tuple[str, ...], all_day_at: str,
                 default_duration_min: int) -> None:
        self.path = path
        self.agent_id = agent_id
        self.runner = runner
        self.tz = tz
        self.deliver_to = deliver_to
        self.default_reminders = default_reminders
        self.default_reminders_all_day = default_reminders_all_day
        self.all_day_at = parse_hhmm(all_day_at)
        self.default_duration_min = default_duration_min

    # --- file ------------------------------------------------------------

    def load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text() or "{}")
        except json.JSONDecodeError as e:
            raise CalendarError(f"calendar file {self.path} is not valid JSON: {e}") from None
        if isinstance(data, list):
            raise CalendarError(
                f"calendar file {self.path} is a bare list (the pre-tool format); "
                f"it must be converted to {{\"version\": {VERSION}, \"events\": [...]}} first")
        if data.get("version") != VERSION:
            raise CalendarError(f"calendar file {self.path} has version "
                                f"{data.get('version')!r}; this code reads {VERSION}")
        return list(data.get("events") or [])

    def save(self, events: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        events = sorted(events, key=self._sort_key)
        tmp = self.path.with_name(self.path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"version": VERSION, "events": events}, f, indent=1, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, self.path)

    @staticmethod
    def _sort_key(ev: dict[str, Any]) -> tuple:
        return (ev["date"], ev.get("time") or "", ev["id"])

    def _now(self) -> datetime:
        return datetime.now(zone(self.tz))

    def _stamp(self) -> str:
        return self._now().isoformat(timespec="seconds")

    @staticmethod
    def _new_id(prefix: str, taken: set[str]) -> str:
        while True:
            i = f"{prefix}-{secrets.token_hex(3)}"
            if i not in taken:
                return i

    def _all_ids(self, events: list[dict[str, Any]]) -> set[str]:
        out = {e["id"] for e in events}
        out |= {r["id"] for e in events for r in e.get("reminders") or ()}
        return out

    @staticmethod
    def find(events: list[dict[str, Any]], event_id: str) -> dict[str, Any]:
        eid = (event_id or "").strip()
        hit = [e for e in events if e["id"] == eid]
        if not hit:
            raise CalendarError(f"no event {eid!r} — calendar_list shows ids")
        return hit[0]

    # --- building and validating an event ----------------------------------

    def _apply_fields(self, ev: dict[str, Any], args: dict[str, Any], *, new: bool) -> None:
        """Set the event's own fields from tool args, validating as it goes.
        On an edit only the keys present change."""
        def has(k: str) -> bool:
            return k in args and args[k] is not None

        if new or has("title"):
            title = (args.get("title") or "").strip()
            if not title:
                raise CalendarError("title is required")
            ev["title"] = title
        if new or has("tz"):
            ev["tz"] = (args.get("tz") or "").strip() or ev.get("tz") or self.tz
            zone(ev["tz"])
        if new or has("date"):
            ev["date"] = parse_date(args.get("date") or "").isoformat()
        for k in ("location", "notes"):
            if new or has(k):
                ev[k] = (args.get(k) or "").strip()

        # time: absent on an add = all-day; on an edit, "" or "all-day" turns a
        # timed event into an all-day one.
        # A null argument means "unchanged" on an edit — tool callers often
        # send every key — so turning a timed event all-day takes "all-day".
        if new or has("time"):
            t = args.get("time")
            if t in (None, "", "all-day", "all day"):
                ev["time"] = None
            else:
                ev["time"] = parse_hhmm(t).strftime("%H:%M")

        if is_all_day(ev):
            ev["duration_min"] = None
            if args.get("end") is not None:
                raise CalendarError("end is for timed events; an all-day event spans "
                                    "date … end_date")
            if new or has("end_date"):
                ed = args.get("end_date")  # "" clears it
                ev["end_date"] = parse_date(ed).isoformat() if ed else None
            if ev.get("end_date") and ev["end_date"] <= ev["date"]:
                if ev["end_date"] == ev["date"]:
                    ev["end_date"] = None
                else:
                    raise CalendarError(f"end_date {ev['end_date']} is before date {ev['date']}")
        else:
            if args.get("end_date"):
                raise CalendarError("end_date is for all-day events; a timed event that "
                                    "runs past midnight gives end as YYYY-MM-DDTHH:MM")
            ev["end_date"] = None
            if args.get("end") is not None and has("duration_min"):
                raise CalendarError("give end or duration_min, not both")
            if args.get("end") is not None:
                e = str(args["end"]).strip()
                tz = zone(ev["tz"])
                end = (parse_naive(e) if "T" in e or " " in e
                       else datetime.combine(first_day(ev), parse_hhmm(e))).replace(tzinfo=tz)
                start = start_dt(ev)
                mins = int((end.astimezone(timezone.utc)
                            - start.astimezone(timezone.utc)).total_seconds() // 60)
                if mins <= 0:
                    raise CalendarError(
                        f"end {e} is not after the start ({ev['date']} {ev['time']}); an "
                        "overnight event gives end as YYYY-MM-DDTHH:MM")
                ev["duration_min"] = mins
            elif has("duration_min"):
                d = int(args["duration_min"])
                if d <= 0:
                    raise CalendarError("duration_min must be positive")
                ev["duration_min"] = d
            elif not ev.get("duration_min"):
                ev["duration_min"] = self.default_duration_min

    def _reminders_from_specs(self, ev: dict[str, Any], specs: list[str],
                              taken: set[str]) -> list[dict[str, Any]]:
        """A reminder set from specs, keeping existing reminders (their ids and
        notes) whose spec matches. Duplicates by fire time collapse."""
        old = list(ev.get("reminders") or ())
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in specs:
            spec = self._spec(raw)
            key = self._spec_key(spec)
            if key in seen:
                continue
            seen.add(key)
            keep = next((r for r in old if self._spec_key(r) == key), None)
            if keep is None:
                keep = {"id": self._new_id("rem", taken), **spec, "note": "", "job_id": None}
                taken.add(keep["id"])
            out.append(keep)
        return out

    @staticmethod
    def _spec(raw: Any) -> dict[str, Any]:
        s = str(raw or "").strip()
        if re.match(r"\d{4}-\d{2}-\d{2}", s):
            return {"before": None, "at": parse_naive(s).strftime("%Y-%m-%dT%H:%M")}
        return {"before": parse_offset(s).text, "at": None}

    @staticmethod
    def _spec_key(r: dict[str, Any]) -> str:
        if r.get("at"):
            return "at:" + r["at"]
        return f"before:{parse_offset(r['before']).total_minutes}"

    # --- scheduler sync ----------------------------------------------------

    def _job_ids(self) -> set[str]:
        return {j.get("id") for j in self.runner.list_jobs()}

    def _unschedule(self, rem: dict[str, Any]) -> None:
        if rem.get("job_id"):
            try:
                self.runner.remove_job(rem["job_id"])
            except Exception:
                log.exception("calendar: removing job %s raised", rem["job_id"])
            rem["job_id"] = None

    def _schedule(self, ev: dict[str, Any], rem: dict[str, Any]) -> None:
        """(Re)schedule one reminder; a past fire time leaves it unscheduled."""
        self._unschedule(rem)
        when = fire_dt(ev, rem, self.all_day_at)
        if when <= self._now():
            return
        job = {
            "agent": self.agent_id,
            "kind": "at",
            "tz": ev["tz"],
            "run_date": when.strftime("%Y-%m-%dT%H:%M:%S"),
            "message": self._message(ev, rem, now=None),
            "deliver_to": self.deliver_to,
            "enabled": True,
            "deleteAfterRun": True,
            "calendar": {"event_id": ev["id"], "reminder_id": rem["id"]},
        }
        self.runner.add_job(job, dedupe=False)
        rem["job_id"] = job["id"]

    def _resync(self, ev: dict[str, Any]) -> None:
        for rem in ev.get("reminders") or ():
            self._schedule(ev, rem)

    def reconcile(self) -> dict[str, int]:
        """Make the scheduler match the file: every future reminder has its job
        at the right time, and no calendar job of ours lacks a reminder."""
        try:
            events = self.load()
        except CalendarError as e:
            log.error("calendar[%s]: not reconciling — %s", self.agent_id, e)
            return {}
        jobs = {j.get("id"): j for j in self.runner.list_jobs()}
        now = self._now()
        wanted: set[str] = set()
        added = fixed = 0
        for ev in events:
            for rem in ev.get("reminders") or ():
                try:
                    when = fire_dt(ev, rem, self.all_day_at)
                except CalendarError:
                    log.exception("calendar: bad reminder %s on %s", rem.get("id"), ev.get("id"))
                    continue
                job = jobs.get(rem.get("job_id"))
                if when <= now:
                    if job is not None:
                        wanted.add(job["id"])  # due now; the scheduler has it
                    continue
                if (job is not None and job.get("tz") == ev["tz"]
                        and job.get("run_date") == when.strftime("%Y-%m-%dT%H:%M:%S")):
                    wanted.add(job["id"])
                    continue
                fixed += job is not None
                added += job is None
                self._schedule(ev, rem)
                wanted.add(rem["job_id"])
        removed = 0
        for jid, j in jobs.items():
            ref = j.get("calendar")
            if ref and j.get("agent") == self.agent_id and jid not in wanted:
                # A job _schedule just replaced is already gone; don't count it.
                removed += self.runner.remove_job(jid) is not None
        if added or fixed:
            self.save(events)
        out = {"added": added, "fixed": fixed, "removed": removed}
        log.info("calendar[%s]: reconciled %s", self.agent_id, out)
        return out

    # --- conflicts ---------------------------------------------------------

    @staticmethod
    def conflicts(events: list[dict[str, Any]], ev: dict[str, Any]) -> list[dict[str, Any]]:
        return [o for o in events if o["id"] != ev["id"] and overlaps(o, ev)]

    @staticmethod
    def during(events: list[dict[str, Any]], ev: dict[str, Any]) -> list[dict[str, Any]]:
        """All-day events covering any day of this one — context, not conflict."""
        days = {first_day(ev) + timedelta(days=i)
                for i in range((last_day(ev) - first_day(ev)).days + 1)}
        return [o for o in events if o["id"] != ev["id"] and is_all_day(o)
                and any(covers(o, d) for d in days)]

    # --- operations (each returns text for the model) -----------------------

    def add(self, args: dict[str, Any]) -> str:
        events = self.load()
        taken = self._all_ids(events)
        ev: dict[str, Any] = {"id": self._new_id("evt", taken)}
        taken.add(ev["id"])
        self._apply_fields(ev, args, new=True)
        specs = args.get("reminders")
        if specs is None:
            specs = list(self.default_reminders_all_day if is_all_day(ev)
                         else self.default_reminders)
        ev["reminders"] = self._reminders_from_specs(ev, list(specs), taken)
        ev["created_at"] = ev["modified_at"] = self._stamp()
        if args.get("preview"):
            return "PREVIEW — nothing written.\n" + self.card(ev, events, preview=True)
        self._resync(ev)
        events.append(ev)
        self.save(events)
        return "Added.\n" + self.card(ev, events)

    def edit(self, args: dict[str, Any]) -> str:
        events = self.load()
        ev = self.find(events, args.get("id"))
        draft = json.loads(json.dumps(ev))
        self._apply_fields(draft, args, new=False)
        if args.get("reminders") is not None:
            draft["reminders"] = self._reminders_from_specs(
                draft, list(args["reminders"]), self._all_ids(events))
        if draft == ev:
            return "Nothing changed.\n" + self.card(ev, events)
        others = [e for e in events if e["id"] != ev["id"]]
        if args.get("preview"):
            return "PREVIEW — nothing written.\n" + self.card(draft, others + [draft], preview=True)
        # Reminders dropped from the set lose their jobs; the rest reschedule
        # against the new times.
        kept = {r["id"] for r in draft["reminders"]}
        for r in ev.get("reminders") or ():
            if r["id"] not in kept:
                self._unschedule(r)
        draft["modified_at"] = self._stamp()
        self._resync(draft)
        events = others + [draft]
        self.save(events)
        return "Updated.\n" + self.card(draft, events)

    def remove(self, args: dict[str, Any]) -> str:
        events = self.load()
        ev = self.find(events, args.get("id"))
        for r in ev.get("reminders") or ():
            self._unschedule(r)
        self.save([e for e in events if e["id"] != ev["id"]])
        return f"Removed {ev['title']} [{ev['id']}] ({self._when(ev)})."

    def remind(self, args: dict[str, Any]) -> str:
        action = (args.get("action") or "").strip().lower()
        events = self.load()
        ev = self.find(events, args.get("event_id"))
        rems = ev.setdefault("reminders", [])
        if action == "add":
            before, at = args.get("before"), args.get("at")
            if bool(before) == bool(at):
                raise CalendarError("give exactly one of before (e.g. '2h') or at "
                                    "(YYYY-MM-DDTHH:MM, in the event's zone)")
            spec = self._spec(at or before)
            if before and spec.get("at"):
                raise CalendarError(f"before {before!r} looks like a date; use at for that")
            key = self._spec_key(spec)
            if dup := next((r for r in rems if self._spec_key(r) == key), None):
                raise CalendarError(f"{ev['title']} already has that reminder "
                                    f"({dup['id']}, {reminder_label(dup)})")
            rem = {"id": self._new_id("rem", self._all_ids(events)), **spec,
                   "note": (args.get("note") or "").strip(), "job_id": None}
            if fire_dt(ev, rem, self.all_day_at) <= self._now():
                raise CalendarError(
                    f"{reminder_label(rem)} {ev['title']} would fire "
                    f"{self._fmt_at(fire_dt(ev, rem, self.all_day_at), ev)} — already past")
            self._schedule(ev, rem)
            rems.append(rem)
            verb = "Reminder added"
        elif action == "remove":
            which = (args.get("reminder") or "").strip()
            if not which:
                raise CalendarError("reminder is required: its rem- id, or its offset "
                                    "(e.g. '1h')")
            if which.startswith("rem-"):
                rem = next((r for r in rems if r["id"] == which), None)
            else:
                key = self._spec_key(self._spec(which))
                rem = next((r for r in rems if self._spec_key(r) == key), None)
            if rem is None:
                have = ", ".join(f"{r['id']} ({reminder_label(r)})" for r in rems) or "none"
                raise CalendarError(f"{ev['title']} has no reminder {which!r}; it has: {have}")
            self._unschedule(rem)
            rems.remove(rem)
            verb = "Reminder removed"
        else:
            raise CalendarError("action must be 'add' or 'remove'")
        ev["modified_at"] = self._stamp()
        self.save(events)
        return f"{verb}.\n" + self.card(ev, events)

    # --- views ---------------------------------------------------------------

    def _range(self, args: dict[str, Any]) -> tuple[date, date, str]:
        today = self._now().date()
        frm, to = args.get("from"), args.get("to")
        if frm or to:
            a = parse_date(frm) if frm else today
            b = parse_date(to) if to else a
            if b < a:
                raise CalendarError(f"to {b} is before from {a}")
            return a, b, (fmt_day(a) if a == b else f"{fmt_day(a)} – {fmt_day(b)}")
        r = (args.get("range") or ("upcoming" if args.get("query") else "today")).strip().lower()
        mon = today - timedelta(days=today.weekday())
        if r == "today":
            return today, today, fmt_long_day(today)
        if r == "tomorrow":
            t = today + timedelta(days=1)
            return t, t, fmt_long_day(t)
        if r in ("this-week", "next-week"):
            m = mon + timedelta(days=7 * (r == "next-week"))
            return m, m + timedelta(days=4), f"Work week of {fmt_day(m)} – {fmt_day(m + timedelta(days=4))}"
        if r == "coming-week":
            return today, today + timedelta(days=6), f"{fmt_day(today)} – {fmt_day(today + timedelta(days=6))}"
        if r in ("this-month", "next-month"):
            first = today.replace(day=1)
            if r == "next-month":
                first = (first + timedelta(days=32)).replace(day=1)
            last = (first + timedelta(days=32)).replace(day=1) - timedelta(days=1)
            return first, last, f"{first:%B %Y}"
        if r == "coming-month":
            return today, today + timedelta(days=29), f"{fmt_day(today)} – {fmt_day(today + timedelta(days=29))}"
        if r == "upcoming":
            return today, date(9999, 12, 31), "Upcoming"
        raise CalendarError(f"range must be one of {', '.join(RANGES)}, or give from/to")

    def _local_days(self, ev: dict[str, Any]) -> tuple[date, date]:
        """The event's days as the calendar's zone sees them."""
        if is_all_day(ev):
            return first_day(ev), last_day(ev)
        tz = zone(self.tz)
        s = start_dt(ev).astimezone(tz)
        e = (end_dt(ev) - timedelta(minutes=1)).astimezone(tz)
        return s.date(), max(s.date(), e.date())

    def list(self, args: dict[str, Any]) -> str:
        events = self.load()
        if args.get("id"):
            return self.card(self.find(events, args["id"]), events, detail=True)
        a, b, label = self._range(args)
        q = (args.get("query") or "").strip().lower()
        shown = []
        for ev in events:
            s, e = self._local_days(ev)
            if e < a or s > b:
                continue
            if q and not any(q in (ev.get(k) or "").lower() for k in ("title", "location", "notes")):
                continue
            shown.append(ev)
        tz = zone(self.tz)
        shown.sort(key=lambda ev: (max(self._local_days(ev)[0], a),
                                   start_dt(ev).astimezone(tz).time() if not is_all_day(ev) else time(0),
                                   not is_all_day(ev)))
        head = f"📅 {label}" + (f" — matching {q!r}" if q else "")
        if not shown:
            return head + "\n\n  Nothing scheduled."
        lines = [head, ""]
        for ev in shown:
            lines.append("  " + self._line(ev, a))
        clashes = []
        timed = [e for e in shown if not is_all_day(e)]
        for i, x in enumerate(timed):
            for y in timed[i + 1:]:
                if overlaps(x, y):
                    clashes.append(f"  {fmt_day(self._local_days(x)[0])}: {x['title']} "
                                   f"({self._clock(x)}) overlaps {y['title']} ({self._clock(y)})")
        if clashes:
            lines += ["", "⚠️ Conflicts:"] + clashes
        lines += ["", f"{len(shown)} event{'s' * (len(shown) != 1)}. Times in {self._zone_abbr()} "
                  "unless marked."]
        return "\n".join(lines)

    # --- rendering pieces -------------------------------------------------

    def _zone_abbr(self, when: datetime | None = None) -> str:
        return (when or self._now()).strftime("%Z")

    def _fmt_at(self, dt: datetime, ev: dict[str, Any] | None = None) -> str:
        """A time in the calendar's zone, with the event's own beside it when
        they differ."""
        home = dt.astimezone(zone(self.tz))
        out = f"{fmt_day(home.date())}, {fmt_time(home)} {home:%Z}"
        if ev and ev["tz"] != self.tz:
            own = dt.astimezone(zone(ev["tz"]))
            out += f" ({fmt_time(own)} {own:%Z})"
        return out

    def _clock(self, ev: dict[str, Any]) -> str:
        """Start–end on the clock of the calendar's zone (+ the event's own)."""
        tz = zone(self.tz)
        s, e = start_dt(ev).astimezone(tz), end_dt(ev).astimezone(tz)
        out = f"{fmt_time(s)}–{fmt_time(e)}"
        if ev["tz"] != self.tz:
            so, eo = start_dt(ev), end_dt(ev)
            out += f" {s:%Z} ({fmt_time(so)}–{fmt_time(eo)} {so:%Z})"
        return out

    def _when(self, ev: dict[str, Any]) -> str:
        if is_all_day(ev):
            a, b = first_day(ev), last_day(ev)
            span = fmt_long_day(a) if a == b else f"{fmt_long_day(a)} – {fmt_long_day(b)}"
            return f"{span}, all day"
        tz = zone(self.tz)
        s, e = start_dt(ev).astimezone(tz), end_dt(ev).astimezone(tz)
        day = fmt_long_day(s.date())
        if e.date() != s.date() and (e - timedelta(minutes=1)).date() != s.date():
            return (f"{day}, {fmt_time(s)} – {fmt_long_day(e.date())}, {fmt_time(e)} {e:%Z}"
                    + (f" (event's own zone: {ev['tz']})" if ev["tz"] != self.tz else ""))
        return f"{day}, {self._clock(ev)}" + ("" if ev["tz"] != self.tz else f" {s:%Z}")

    def _line(self, ev: dict[str, Any], range_start: date) -> str:
        s, e = self._local_days(ev)
        if is_all_day(ev):
            day = fmt_day(s) if s == e else f"{fmt_day(s)}–{fmt_day(e)}"
            when = "all day"
        else:
            day = fmt_day(s)
            st = start_dt(ev).astimezone(zone(self.tz))
            when = fmt_time(st)
            if ev["tz"] != self.tz:
                when += f" ({fmt_time(start_dt(ev))} {start_dt(ev):%Z})"
            when += f" ({fmt_duration(int(ev['duration_min']))})"
        loc = f" · {ev['location']}" if ev.get("location") else ""
        rems = " ".join(r.get("before") or "at" for r in self._in_firing_order(ev))
        rem = f"  ⏰ {rems}" if rems else ""
        return f"{day:<13} {when:<10} {ev['title']}{loc}{rem}  [{ev['id']}]"

    def _in_firing_order(self, ev: dict[str, Any]) -> list[dict[str, Any]]:
        return sorted(ev.get("reminders") or (), key=lambda r: fire_dt(ev, r, self.all_day_at))

    def card(self, ev: dict[str, Any], events: list[dict[str, Any]], *,
             detail: bool = False, preview: bool = False) -> str:
        lines = [f"📅 {ev['title']}  [{ev['id']}]", f"   When: {self._when(ev)}"]
        if ev["tz"] != self.tz:
            lines.append(f"   Zone: {ev['tz']}")
        if ev.get("location"):
            lines.append(f"   Where: {ev['location']}")
        if ev.get("notes"):
            lines.append(f"   Notes: {ev['notes']}")
        rems = self._in_firing_order(ev)
        if not rems:
            lines.append("   Reminders: none")
        else:
            job_ids = set() if preview else self._job_ids()
            now = self._now()
            lines.append("   Reminders:")
            for r in rems:
                when = fire_dt(ev, r, self.all_day_at)
                if when <= now:
                    tail = "  (already past — not scheduled)" if preview else "  (past)"
                elif preview:
                    tail = ""
                else:
                    tail = "" if r.get("job_id") in job_ids else "  (not scheduled — fixed at next restart)"
                note = f" — note: {r['note']}" if r.get("note") else ""
                lines.append(f"     {r['id']}  {reminder_label(r):<12} → "
                             f"{self._fmt_at(when, ev)}{tail}{note}")
        if detail:
            lines.append(f"   Created {ev.get('created_at', '?')}, modified {ev.get('modified_at', '?')}")
        if clash := self.conflicts(events, ev):
            lines.append("⚠️ Conflicts with:")
            lines += [f"   - {o['title']} [{o['id']}] {fmt_day(self._local_days(o)[0])}, "
                      f"{self._clock(o)}" for o in clash]
        if not is_all_day(ev) and (ctx := self.during(events, ev)):
            lines.append("   During: " + "; ".join(f"{o['title']} [{o['id']}]" for o in ctx))
        return "\n".join(lines)

    # --- the scheduler's side ------------------------------------------------

    def _lookup(self, ref: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
        try:
            events = self.load()
        except CalendarError:
            return None
        ev = next((e for e in events if e["id"] == ref.get("event_id")), None)
        if ev is None:
            return None
        rem = next((r for r in ev.get("reminders") or () if r["id"] == ref.get("reminder_id")), None)
        return (ev, rem) if rem is not None else None

    def describe(self, ref: dict[str, Any]) -> str | None:
        hit = self._lookup(ref)
        if hit is None:
            return None
        ev, rem = hit
        return (f"reminder {rem['id']} ({reminder_label(rem)}) on calendar event "
                f"{ev['id']} \"{ev['title']}\"")

    def render_reminder(self, ref: dict[str, Any]) -> str | None:
        """The fired reminder's turn, from the event as it is now. None when
        the event or reminder is gone (the job should not fire)."""
        hit = self._lookup(ref)
        if hit is None:
            return None
        return self._message(*hit, now=self._now())

    def _message(self, ev: dict[str, Any], rem: dict[str, Any], now: datetime | None) -> str:
        if now is None:  # the stored fallback: phrased as of the fire time
            now = fire_dt(ev, rem, self.all_day_at)
        lines = [
            "⏰ Calendar reminder — automated, not a message from a person. Pass it "
            "on in your own words; your reply is what they receive. Do not "
            "schedule anything: this reminder is already firing.",
            "",
            f"{ev['title']} — {self._relative(ev, now)}.",
        ]
        if ev.get("location"):
            lines.append(f"Where: {ev['location']}")
        if ev.get("notes"):
            lines.append(f"Notes: {ev['notes']}")
        if rem.get("note"):
            lines.append(f"Reminder note: {rem['note']}")
        lines.append(f"(calendar event {ev['id']})")
        return "\n".join(lines)

    def _relative(self, ev: dict[str, Any], now: datetime) -> str:
        tz = zone(self.tz)
        today = now.astimezone(tz).date()

        def dayword(d: date) -> str:
            if d == today:
                return "today"
            if d == today + timedelta(days=1):
                return "tomorrow"
            return f"on {fmt_day(d)}"

        if is_all_day(ev):
            a, b = first_day(ev), last_day(ev)
            if a <= today <= b:
                return "today (all day)" if a == b else f"now, through {fmt_day(b)} (all day)"
            span = "" if a == b else f" through {fmt_day(b)}"
            return f"{dayword(a)}{span} (all day)"
        s = start_dt(ev)
        mins = (s - now).total_seconds() / 60
        home = s.astimezone(tz)
        at = f"{fmt_time(home)} {home:%Z}"
        if ev["tz"] != self.tz:
            at += f" ({fmt_time(s)} {s:%Z})"
        if mins < 0:
            return f"started {fmt_span(-mins)} ago ({at})"
        return f"{dayword(home.date())} at {at} — in {fmt_span(mins)}"
