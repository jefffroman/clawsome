"""claw.calendar + calendar_* tools + their cron jobs.

PUBLIC MIRROR: neutral placeholders only.
"""
from __future__ import annotations

import asyncio
import json
import textwrap
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from claw import config
from claw.calendar import CalendarError, CalendarStore, fire_dt, parse_offset
from claw.config import BluetoothConfig, CalendarConfig, CronConfig
from claw.tools.calendar import build_calendar_store, build_calendar_tools
from claw.triggers.scheduler import JobRunner, build_cron_list_tool, build_cron_remove_tool

NY = ZoneInfo("America/New_York")
DEN = ZoneInfo("America/Denver")


class _FakeAgent:
    def __init__(self) -> None:
        self.inbound: list = []

    async def handle_inbound(self, msg) -> None:
        self.inbound.append(msg)


@pytest.fixture
def cal(make_cfg, tmp_path):
    """(store, tools, runner, jobs_file), with the clock frozen at
    2030-06-03 (a Monday) 09:00 New York."""
    jobs_file = tmp_path / "jobs.json"
    cfg = make_cfg(tmp_path, tz="America/New_York",
                   cron=CronConfig(enabled=True, jobs_file=jobs_file,
                                   default_deliver_to="@user-1:example.org"),
                   bluetooth=BluetoothConfig())
    agent = _FakeAgent()
    runner = JobRunner(cfg, {"a": agent})
    ccfg = CalendarConfig(exposed_to=("a",))
    store = build_calendar_store(ccfg, tmp_path / "ws", "a", runner, cfg.tz,
                                 cfg.cron.default_deliver_to)
    now = {"t": datetime(2030, 6, 3, 9, 0, tzinfo=NY)}
    store._now = lambda: now["t"].astimezone(ZoneInfo(store.tz))
    runner.calendars["a"] = store
    tools = build_calendar_tools(store, ccfg)
    return store, tools, runner, jobs_file, now, agent


def run(tools, name, **args) -> str:
    return asyncio.run(tools[name].run(args))


def jobs(jobs_file) -> list[dict]:
    return json.loads(jobs_file.read_text()) if jobs_file.exists() else []


def events(store) -> list[dict]:
    return store.load()


def eid(out: str) -> str:
    return out.split("[", 1)[1].split("]", 1)[0]


# --- offsets and fire times -------------------------------------------------

def test_parse_offset_forms():
    assert parse_offset("2h").text == "2h"
    assert parse_offset("90m").text == "1h30m"
    assert parse_offset("2 hours").text == "2h"
    assert parse_offset("2hrs before").text == "2h"
    assert parse_offset("1d").text == "1d"
    assert parse_offset("7d").text == "1w"
    assert parse_offset("1 day 2 hours").text == "1d2h"
    assert parse_offset("24h").total_minutes == parse_offset("1d").total_minutes
    for bad in ("", "soon", "0h", "2x", "-1h"):
        with pytest.raises(CalendarError):
            parse_offset(bad)


def test_days_are_wall_clock_hours_are_elapsed_across_dst():
    # US DST starts 2031-03-09 02:00.
    ev = {"date": "2031-03-09", "time": "03:30", "tz": "America/New_York", "duration_min": 60}
    two_h = fire_dt(ev, {"before": "2h"}, None)
    assert (two_h.hour, two_h.minute, two_h.strftime("%Z")) == (0, 30, "EST")  # elapsed
    one_d = fire_dt(ev, {"before": "1d"}, None)
    assert (one_d.day, one_d.hour, one_d.minute) == (8, 3, 30)  # same clock time


# --- add: defaults, timezone math, preview ----------------------------------

def test_add_schedules_default_reminders_at_the_right_times(cal):
    store, tools, runner, jobs_file, now, _ = cal
    out = run(tools, "calendar_add", title="Call", date="2030-06-08", time="19:00")
    assert out.startswith("Added.")
    assert "Saturday, June 8, 2030" in out
    js = sorted(jobs(jobs_file), key=lambda j: j["run_date"])
    assert [(j["run_date"], j["tz"]) for j in js] == [
        ("2030-06-07T19:00:00", "America/New_York"),
        ("2030-06-08T18:00:00", "America/New_York"),
    ]
    ev = events(store)[0]
    assert {r["job_id"] for r in ev["reminders"]} == {j["id"] for j in js}
    assert all(j["calendar"]["event_id"] == ev["id"] for j in js)


def test_event_in_another_zone(cal):
    store, tools, runner, jobs_file, *_ = cal
    out = run(tools, "calendar_add", title="Offsite", date="2030-06-10", time="17:00",
              tz="America/Denver", reminders=["1h"])
    j = jobs(jobs_file)[0]
    assert (j["run_date"], j["tz"]) == ("2030-06-10T16:00:00", "America/Denver")
    assert "7:00 PM–8:00 PM EDT (5:00 PM–6:00 PM MDT)" in out  # home zone first, own beside it


def test_all_day_defaults_and_multi_day(cal):
    store, tools, runner, jobs_file, *_ = cal
    out = run(tools, "calendar_add", title="Trip", date="2030-06-10", end_date="2030-06-13")
    assert "Monday, June 10, 2030 – Thursday, June 13, 2030, all day" in out
    (j,) = jobs(jobs_file)  # default all-day set is just 1d, at 09:00 the day before
    assert j["run_date"] == "2030-06-09T09:00:00"


def test_preview_writes_nothing(cal):
    store, tools, runner, jobs_file, *_ = cal
    out = run(tools, "calendar_add", title="X", date="2030-06-08", time="10:00", preview=True)
    assert out.startswith("PREVIEW")
    assert events(store) == [] and jobs(jobs_file) == []


def test_past_reminder_is_kept_but_not_scheduled(cal):
    store, tools, runner, jobs_file, *_ = cal
    out = run(tools, "calendar_add", title="Soon", date="2030-06-03", time="10:30")
    assert "already" not in out and "(past)" in out  # the 1d one
    assert len(jobs(jobs_file)) == 1  # only the 1h one


def test_bad_input_is_an_error_not_an_exception(cal):
    _, tools, *_ = cal
    assert run(tools, "calendar_add", title="X", date="June 8").startswith("error:")
    assert run(tools, "calendar_add", title="X", date="2030-06-08", time="7pm").startswith("error:")
    assert run(tools, "calendar_add", title="X", date="2030-06-08", time="10:00",
               end="09:00").startswith("error:")
    assert run(tools, "calendar_add", title="X", date="2030-06-08", tz="Mars/Base").startswith("error:")


# --- conflicts ----------------------------------------------------------------

def test_conflicts_overlap_across_zones_adjacent_does_not(cal):
    store, tools, *_ = cal
    run(tools, "calendar_add", title="A", date="2030-06-10", time="14:00", duration_min=60)
    adj = run(tools, "calendar_add", title="B", date="2030-06-10", time="15:00", preview=True)
    assert "Conflicts" not in adj
    # 12:30 Denver = 14:30 New York, inside A.
    out = run(tools, "calendar_add", title="C", date="2030-06-10", time="12:30",
              tz="America/Denver", preview=True)
    assert "⚠️ Conflicts with:" in out and "A [" in out


def test_all_day_is_context_not_conflict(cal):
    store, tools, *_ = cal
    run(tools, "calendar_add", title="Trip", date="2030-06-10", end_date="2030-06-12")
    out = run(tools, "calendar_add", title="Call", date="2030-06-11", time="10:00", preview=True)
    assert "Conflicts" not in out and "During: Trip" in out


def test_edit_does_not_conflict_with_itself(cal):
    store, tools, *_ = cal
    e = eid(run(tools, "calendar_add", title="A", date="2030-06-10", time="14:00"))
    assert "Conflicts" not in run(tools, "calendar_edit", id=e, time="14:30")


# --- edit / remove / remind ----------------------------------------------------

def test_edit_moves_reminders_and_keeps_their_ids(cal):
    store, tools, runner, jobs_file, *_ = cal
    e = eid(run(tools, "calendar_add", title="A", date="2030-06-10", time="14:00"))
    before = {r["id"] for r in events(store)[0]["reminders"]}
    run(tools, "calendar_edit", id=e, time="16:00", title=None, location=None)
    ev = events(store)[0]
    assert {r["id"] for r in ev["reminders"]} == before
    assert ev["title"] == "A" and ev["time"] == "16:00"  # nulls left the rest alone
    assert sorted(j["run_date"] for j in jobs(jobs_file)) == [
        "2030-06-09T16:00:00", "2030-06-10T15:00:00"]


def test_edit_reminders_replaces_the_set(cal):
    store, tools, runner, jobs_file, *_ = cal
    e = eid(run(tools, "calendar_add", title="A", date="2030-06-10", time="14:00"))
    one_h = next(r["id"] for r in events(store)[0]["reminders"] if r["before"] == "1h")
    run(tools, "calendar_edit", id=e, reminders=["60m", "3h"])
    rems = events(store)[0]["reminders"]
    assert [r["before"] for r in rems] == ["1h", "3h"]
    assert rems[0]["id"] == one_h  # "60m" is the same reminder
    assert sorted(j["run_date"] for j in jobs(jobs_file)) == [
        "2030-06-10T11:00:00", "2030-06-10T13:00:00"]
    run(tools, "calendar_edit", id=e, reminders=[])
    assert jobs(jobs_file) == []


def test_remind_add_and_remove(cal):
    store, tools, runner, jobs_file, *_ = cal
    e = eid(run(tools, "calendar_add", title="Scan", date="2030-06-10", time="08:30", reminders=[]))
    out = run(tools, "calendar_remind", action="add", event_id=e, before="12h", note="no caffeine from now")
    assert "Reminder added" in out and "no caffeine" in out
    (j,) = jobs(jobs_file)
    assert j["run_date"] == "2030-06-09T20:30:00"
    assert run(tools, "calendar_remind", action="add", event_id=e,
               before="720m").startswith("error:")  # same reminder
    assert run(tools, "calendar_remind", action="add", event_id=e,
               at="2030-06-01T09:00").startswith("error:")  # already past
    run(tools, "calendar_remind", action="add", event_id=e, at="2030-06-09T07:00")
    assert len(jobs(jobs_file)) == 2
    rid = events(store)[0]["reminders"][0]["id"]
    run(tools, "calendar_remind", action="remove", event_id=e, reminder=rid)
    run(tools, "calendar_remind", action="remove", event_id=e, reminder="2030-06-09T07:00")
    assert jobs(jobs_file) == [] and events(store)[0]["reminders"] == []
    assert run(tools, "calendar_remind", action="remove", event_id=e,
               reminder="1h").startswith("error:")


def test_remove_takes_its_jobs(cal):
    store, tools, runner, jobs_file, *_ = cal
    e = eid(run(tools, "calendar_add", title="A", date="2030-06-10", time="14:00"))
    assert len(jobs(jobs_file)) == 2
    assert "Removed A" in run(tools, "calendar_remove", id=e)
    assert jobs(jobs_file) == [] and events(store) == []


# --- the cron side ------------------------------------------------------------

def test_cron_remove_refuses_a_calendar_job_and_names_the_call(cal):
    store, tools, runner, jobs_file, *_ = cal
    e = eid(run(tools, "calendar_add", title="Call", date="2030-06-10", time="14:00", reminders=["1h"]))
    (j,) = jobs(jobs_file)
    rid = j["calendar"]["reminder_id"]
    out = asyncio.run(build_cron_remove_tool(runner).run({"id": j["id"][:8]}))
    assert out.startswith("refused:") and '"Call"' in out
    assert f'calendar_remind(action="remove", event_id="{e}", reminder="{rid}")' in out
    assert len(jobs(jobs_file)) == 1
    listed = asyncio.run(build_cron_list_tool(runner).run({}))
    assert f"calendar reminder {rid} on event {e}" in listed


def test_dispatch_renders_from_the_event_as_it_is_now(cal):
    store, tools, runner, jobs_file, now, agent = cal
    e = eid(run(tools, "calendar_add", title="Dentist", date="2030-06-10", time="14:00", reminders=["1h"]))
    run(tools, "calendar_edit", id=e, title="Dentist (moved room)", location="Room 4")
    (j,) = jobs(jobs_file)
    now["t"] = datetime(2030, 6, 10, 13, 0, tzinfo=NY)
    asyncio.run(runner._dispatch("a", j["message"], j["id"], j["deliver_to"], j["calendar"]))
    text = agent.inbound[0].text
    assert "Dentist (moved room) — today at 2:00 PM EDT — in 1 hour" in text
    assert "Where: Room 4" in text and "not a message from a person" in text


def test_dispatch_skips_a_reminder_that_is_gone(cal):
    store, tools, runner, jobs_file, now, agent = cal
    run(tools, "calendar_add", title="A", date="2030-06-10", time="14:00", reminders=["1h"])
    (j,) = jobs(jobs_file)
    store.save([])
    asyncio.run(runner._dispatch("a", j["message"], j["id"], j["deliver_to"], j["calendar"]))
    assert agent.inbound == []


def test_reconcile_restores_fixes_and_prunes(cal):
    store, tools, runner, jobs_file, *_ = cal
    run(tools, "calendar_add", title="A", date="2030-06-10", time="14:00")
    js = jobs(jobs_file)
    # One job lost, one at the wrong time, plus an orphan.
    js = [js[0] | {"run_date": "2030-06-09T11:00:00"},
          {"id": "orphan", "agent": "a", "kind": "at", "tz": "UTC", "message": "m",
           "deliver_to": "@d:x", "run_date": "2030-07-01T00:00:00",
           "calendar": {"event_id": "evt-gone", "reminder_id": "rem-gone"}},
          {"id": "plain", "agent": "a", "kind": "cron", "cron": "0 8 * * *", "message": "m"}]
    jobs_file.write_text(json.dumps(js))
    assert store.reconcile() == {"added": 1, "fixed": 1, "removed": 1}
    left = jobs(jobs_file)
    assert "orphan" not in {j["id"] for j in left} and "plain" in {j["id"] for j in left}
    assert sorted(j["run_date"] for j in left if j.get("calendar")) == [
        "2030-06-09T14:00:00", "2030-06-10T13:00:00"]
    assert store.reconcile() == {"added": 0, "fixed": 0, "removed": 0}


# --- views ---------------------------------------------------------------------

def test_list_ranges_query_and_detail(cal):
    store, tools, *_ = cal
    run(tools, "calendar_add", title="Standup", date="2030-06-04", time="09:00", duration_min=30)
    run(tools, "calendar_add", title="Weekend hike", date="2030-06-08", time="08:00")
    run(tools, "calendar_add", title="Trip", date="2030-06-10", end_date="2030-06-12", location="Park City")
    week = run(tools, "calendar_list", range="this-week")
    assert "Standup" in week and "Weekend hike" not in week  # Mon–Fri
    assert "Weekend hike" in run(tools, "calendar_list", range="coming-week")
    nxt = run(tools, "calendar_list", range="next-week")
    assert nxt.count("Trip") == 1 and "Mon Jun 10–Wed Jun 12" in nxt
    assert "Trip" in run(tools, "calendar_list", query="park city")
    e = eid(run(tools, "calendar_list", query="standup").split("Standup", 1)[1])
    detail = run(tools, "calendar_list", id=e)
    assert "rem-" in detail and "Created" in detail
    assert "Nothing scheduled" in run(tools, "calendar_list", **{"from": "2031-01-01"})


def test_list_reports_conflicts(cal):
    _, tools, *_ = cal
    run(tools, "calendar_add", title="A", date="2030-06-04", time="10:30")
    run(tools, "calendar_add", title="B", date="2030-06-04", time="10:30")
    assert "⚠️ Conflicts:" in run(tools, "calendar_list", range="this-week")


def test_old_bare_list_file_is_refused(cal, tmp_path):
    store, tools, *_ = cal
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text("[]")
    out = run(tools, "calendar_list")
    assert out.startswith("error:") and "bare list" in out


# --- config ------------------------------------------------------------------------

def _yaml(tmp_path, extra: str, cron_enabled: bool = True) -> str:
    return textwrap.dedent(f"""
    ollama: {{base_url: http://ollama.invalid, default_compaction_model: m}}
    searxng: {{base_url: http://searx.invalid}}
    tz: America/New_York
    cron:
      enabled: {str(cron_enabled).lower()}
      jobs_file: {tmp_path}/jobs.json
      default_deliver_to: "@user-1:example.org"
      misfire_grace_time: 120
    subagents: {{max_concurrent: 1, max_children_per_agent: 1, default_model: m, personas: {{}}}}
    agents:
      - id: example
        workspace: {tmp_path}/ws
        primary_model: m
        matrix:
          user_id: "@bot:example.org"
          homeserver: https://example.org
          access_token_file: {tmp_path}/bot.token
          device_id: X
          device_name: X
          store_path: {tmp_path}/store
    """) + textwrap.dedent(extra)


def test_config_calendar_block(tmp_path):
    p = tmp_path / "claw.yaml"
    p.write_text(_yaml(tmp_path, "calendar: {exposed_to: [example], default_reminders: [2h]}\n"))
    cfg = config.load(p)
    assert cfg.calendar.default_reminders == ("2h",)
    assert cfg.cron.misfire_grace_time == 120  # was rendered but never read


@pytest.mark.parametrize("extra, cron, msg", [
    ("calendar: {exposed_to: [nobody]}\n", True, "unknown agent"),
    ("calendar: {exposed_to: [example]}\n", False, "cron.enabled"),
    ("calendar: {exposed_to: [example], default_reminders: [soon]}\n", True, "offset"),
    ("calendar: {exposed_to: [example], tz: Mars/Base}\n", True, "Mars"),
    ("calendar: {exposed_to: [example], colour: blue}\n", True, "colour"),
])
def test_config_calendar_rejects(tmp_path, extra, cron, msg):
    p = tmp_path / "claw.yaml"
    p.write_text(_yaml(tmp_path, extra, cron_enabled=cron))
    with pytest.raises(Exception, match=msg):
        config.load(p)
