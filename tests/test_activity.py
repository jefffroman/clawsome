"""What the gateway is doing right now, and GET /inflight.

The case this exists for: a reply is sent, the turn ends, and the memory flush
it triggered is still running — so a restart that waits only for turns cuts
the flush off. Every kind of work a restart must wait for registers itself.

PUBLIC MIRROR: neutral placeholders only.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from claw.activity import ACTIVITY, Activity, InflightInterface
from claw.agent import Agent
from claw.channel.base import InboundMessage


async def test_track_registers_for_the_block_only():
    a = Activity()
    with a.track("flush", "agent-1", "a flush"):
        (w,) = a.snapshot()
        assert (w["kind"], w["agent"], w["label"]) == ("flush", "agent-1", "a flush")
        assert w["seconds"] >= 0 and w["started_at"].endswith("+00:00")
    assert a.snapshot() == []


async def test_track_unregisters_when_the_block_raises():
    a = Activity()
    with pytest.raises(RuntimeError):
        with a.track("flush", "agent-1", "x"):
            raise RuntimeError("boom")
    assert a.snapshot() == []


@pytest.mark.parametrize("ending", ["return", "raise", "cancel"])
async def test_a_tracked_task_stays_listed_until_it_ends_however_it_ends(ending):
    a = Activity()
    release = asyncio.Event()

    async def work():
        await release.wait()
        if ending == "raise":
            raise RuntimeError("boom")

    task = a.track_task(asyncio.create_task(work()), "subagent", "agent-1", "researcher t1")
    await asyncio.sleep(0)
    assert [w["kind"] for w in a.snapshot()] == ["subagent"]
    if ending == "cancel":
        task.cancel()
    else:
        release.set()
    await asyncio.gather(task, return_exceptions=True)
    assert a.snapshot() == []


async def test_wrap_keeps_an_awaited_expression_whole():
    a = Activity()
    seen = []

    async def flush():
        seen.append(a.snapshot())
        return "ok"

    assert await asyncio.wait_for(a.wrap(flush(), "flush", "agent-1", "x"), 1) == "ok"
    assert [w["kind"] for w in seen[0]] == ["flush"] and a.snapshot() == []


async def test_snapshot_lists_oldest_first():
    a = Activity()
    with a.track("turn", "agent-1", "first"), a.track("flush", "agent-1", "second"):
        assert [w["label"] for w in a.snapshot()] == ["first", "second"]


# --- GET /inflight -------------------------------------------------------------

class _Req:
    def __init__(self, remote):
        self.remote = remote


async def _get(remote="127.0.0.1"):
    resp = await InflightInterface()._handle(_Req(remote))
    return resp.status, json.loads(resp.body)


async def test_inflight_reports_the_work():
    assert await _get() == (200, {"busy": False, "work": []})
    with ACTIVITY.track("flush", "agent-1", "periodic-growth memory flush of s"):
        status, body = await _get("::1")
    assert status == 200 and body["busy"] is True
    assert [(w["kind"], w["label"]) for w in body["work"]] == [
        ("flush", "periodic-growth memory flush of s")]


async def test_inflight_is_loopback_only():
    """The ingress binds wide for voice devices; this is nobody else's business."""
    assert (await _get("192.0.2.7"))[0] == 403


# --- the agent registers its own work ----------------------------------------

def _agent(tmp_path, make_cfg, fake_ollama, fake_memory, fake_channel, transcripts):
    cfg = make_cfg(tmp_path)
    cfg.agents[0].workspace.mkdir(parents=True, exist_ok=True)
    return Agent(cfg=cfg, agent_cfg=cfg.agents[0], ollama=fake_ollama,
                 memory=fake_memory, tools={}, transcripts=transcripts,
                 channel=fake_channel, spawner=None, job_runner=None)


async def test_a_flush_spawned_at_turn_end_is_listed_until_it_finishes(
    tmp_path, make_cfg, fake_ollama, fake_memory, fake_channel, transcripts, monkeypatch,
):
    """The 2026-10-06 restart: turn complete at :27.167, flush started at
    :27.168, restart at :30 — the flush was invisible to a turn count."""
    a = _agent(tmp_path, make_cfg, fake_ollama, fake_memory, fake_channel, transcripts)
    release = asyncio.Event()

    async def slow_flush(**_kw):
        await release.wait()
        return True

    monkeypatch.setattr(a, "_run_flush_guarded", slow_flush)
    from claw.transcript import estimate_tokens
    row = {"role": "user", "content": "word " * 200}
    rows = [dict(row)] * (a.cfg.memory_flush.periodic_growth_threshold * 2
                          // estimate_tokens([row]) + 1)
    assert a._spawn_bg_maintenance_if_needed("s", rows) == "flush"
    await asyncio.sleep(0)
    assert [(w["kind"], w["agent"]) for w in ACTIVITY.snapshot()] == [("flush", a.id)]
    release.set()
    await a._bg_compaction["s"]
    assert ACTIVITY.snapshot() == []


async def test_a_turn_is_listed_while_it_runs(
    tmp_path, make_cfg, fake_ollama, fake_memory, fake_channel, transcripts, monkeypatch,
):
    a = _agent(tmp_path, make_cfg, fake_ollama, fake_memory, fake_channel, transcripts)
    seen = []

    async def process(sid, batch, turn_id, channel, sink):
        seen.append(ACTIVITY.snapshot())

    monkeypatch.setattr(a, "_process_batch", process)
    await a.handle_inbound(InboundMessage(
        peer_id="!room:example.org", sender_name="user-1", text="hello",
        channel="matrix", sender_id="@user-1:example.org"))
    for _ in range(100):
        if seen:
            break
        await asyncio.sleep(0.01)
    assert [w["kind"] for w in seen[0]] == ["turn"]
    # The channel's name, not the channel object's repr.
    assert seen[0][0]["label"].startswith("matrix turn in ")
    for _ in range(100):
        if not ACTIVITY.snapshot():
            break
        await asyncio.sleep(0.01)
    assert ACTIVITY.snapshot() == []
