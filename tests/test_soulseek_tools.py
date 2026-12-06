"""soulseek_* tools against a mocked daemon API. PUBLIC MIRROR: neutral placeholders."""
from __future__ import annotations

import json

import httpx
import pytest

from claw import config
from claw.config import SoulseekConfig
from claw.tools import soulseek as mod
from claw.tools.soulseek import build_soulseek_tools

from test_config_voice import _yaml

RESULT = {
    "handle": "dl:abc123", "peer": "peer-1", "folder": "Artist\\Album", "kind": "folder",
    "tracks": 2, "formats": ["flac"], "lossless": True,
    "files": [{"n": 1, "name": "01.flac", "size_mb": 30.0, "minutes": 4.1, "bitrate_kbps": None},
              {"n": 2, "name": "02.flac", "size_mb": 30.0, "minutes": 4.2, "bitrate_kbps": None}],
    "more": 0,
    "size_mb": 60.0, "minutes": 8.3, "bitrate_kbps": None, "sample_rate": [44100, 44100],
    "bit_depth": [16, 16], "peer_free_slots": True, "peer_queue": 0, "peer_speed_kbs": 900,
    "active_with_peer": 1,
}


@pytest.fixture
def daemon(monkeypatch):
    """Route every request to a handler table: {(method, path): (status, json)}."""
    routes: dict[tuple[str, str], tuple[int, dict]] = {}
    seen: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, body))
        status, payload = routes.get((request.method, request.url.path), (404, {"error": "nope"}))
        return httpx.Response(status, json=payload)

    real = httpx.AsyncClient

    def factory(*a, **kw):
        kw["transport"] = httpx.MockTransport(handler)
        return real(*a, **kw)

    monkeypatch.setattr(mod.httpx, "AsyncClient", factory)
    return routes, seen


def _tools(tmp_path, library=None, reply_to=None):
    return build_soulseek_tools(SoulseekConfig(), tmp_path, library, reply_to)


async def test_search_renders_results_and_library(daemon, tmp_path):
    routes, seen = daemon
    routes[("POST", "/search")] = (200, {"query": "q", "results": [RESULT], "below_bar": 3})

    async def library(q):
        return "al:7  Artist — Album (1977)"

    out = await _tools(tmp_path, library)["soulseek_search"].run({"query": "artist album"})
    assert "dl:abc123" in out and "lossless flac 16-bit/44.1kHz" in out
    assert "dl:abc123#2  02.flac (4.2 min, 30.0 MB)" in out
    assert "1 download already with this peer" in out and "2 files," in out
    assert "Already in the library" in out and "al:7" in out
    assert "3 more results below the quality bar" in out
    assert seen[0] == ("POST", "/search", {"query": "artist album"})
    # Peers' folder and file names are fenced; our own framing and the library
    # lookup are not.
    fenced = out[out.index('<external source="soulseek"'):out.index("(End of external content")]
    assert "dl:abc123#2  02.flac" in fenced and "Already in the library" not in fenced
    assert out.index("result for 'artist album'") < out.index("<external")


async def test_search_errors(daemon, tmp_path):
    routes, _ = daemon
    routes[("POST", "/search")] = (503, {"error": "not logged in yet"})
    tools = _tools(tmp_path)
    assert (await tools["soulseek_search"].run({"query": "x"})).startswith(
        "error: Soulseek is not connected")
    assert (await tools["soulseek_search"].run({"query": " "})) == "error: query is required"


async def test_daemon_down(monkeypatch, tmp_path):
    def boom(request):
        raise httpx.ConnectError("refused")
    real = httpx.AsyncClient
    monkeypatch.setattr(mod.httpx, "AsyncClient",
                        lambda *a, **kw: real(*a, **{**kw, "transport": httpx.MockTransport(boom)}))
    out = await _tools(tmp_path)["soulseek_status"].run({})
    assert out == "error: the Soulseek daemon is not reachable (ConnectError)"


async def test_download_and_cancel(daemon, tmp_path):
    routes, seen = daemon
    routes[("POST", "/downloads")] = (200, {
        "started": [{"handle": "dl:a", "files": 2, "size_mb": 60.0, "peer": "p"}],
        "refused": [{"handle": "dl:b", "reason": "unknown handle"}]})
    routes[("DELETE", "/downloads/dl:a")] = (200, {"handle": "dl:a", "state": "cancelled"})
    routes[("DELETE", "/downloads/dl:a#3+5")] = (200, {"handle": "dl:a#3+5", "state": "cancelled"})
    tool = _tools(tmp_path)["soulseek_download"]
    out = await tool.run({"handles": ["dl:a", "dl:b"]})
    assert "dl:a: started — 2 files" in out and "dl:b: refused — unknown handle" in out
    assert "notification comes back to this conversation automatically" in out
    assert "st:" not in out and "music_add" not in out       # that belongs to the notification
    assert (await tool.run({"handles": ["dl:a"], "cancel": True})
            == "dl:a: cancelled, partial files deleted")
    assert (await tool.run({"handles": ["dl:a#3+5"], "cancel": True})
            == "dl:a#3+5: cancelled, partial files deleted")
    assert seen[-1][1] == "/downloads/dl:a#3+5"            # arrived intact, not as a fragment
    assert (await tool.run({"handles": ["st:x"]})).startswith("error: handles must be dl:")


async def test_status(daemon, tmp_path):
    routes, seen = daemon
    routes[("GET", "/status")] = (200, {
        "username": "me", "logged_in": True, "shares": {"files": 10, "folders": 2},
        "uploads": {"active": 1, "queued": 0, "slots": 2,
                    "last_24h": {"complete": 3, "failed": 1}},
        "downloads": [{"handle": "dl:a", "peer": "p", "files": 2, "folder": "Artist\\Album",
                       "states": {"queued": 2}, "queue_position": 4}],
        "wishlist": 3, "attention": []})
    out = await _tools(tmp_path)["soulseek_status"].run({"since_hours": 24})   # ignored
    assert seen[-1][1] == "/status"
    assert "Connected as me. Sharing 10 files in 2 folders." in out
    assert "ended in the last 24 hours: 3 complete, 1 failed." in out
    assert "- Artist\\Album (dl:a) from p: 2 queued, place 4" in out
    assert "Wishlist: 3 entries." in out
    assert out.endswith("Nothing needs attention.")
    assert "staged as" not in out and "Recently" not in out


async def test_status_attention(daemon, tmp_path):
    routes, _ = daemon
    routes[("GET", "/status")] = (200, {
        "username": "me", "logged_in": False, "shares": {}, "uploads": {}, "downloads": [],
        "wishlist": 0, "attention": [
            {"kind": "not-connected", "detail": "login refused: INVALIDPASS"},
            {"kind": "staged-waiting", "st": "st:1", "handle": "dl:z", "folder": "Other\\LP",
             "peer": "q", "files": 9, "missing": 1, "hours": 7.5, "reported": True},
            {"kind": "staged-waiting", "st": "st:2", "handle": "dl:y", "folder": "",
             "peer": "r", "files": 1, "missing": 0, "hours": 30, "reported": False},
            {"kind": "undelivered", "event": 12, "event_kind": "failed", "hours": 2.0,
             "attempts": 5, "last_error": "ConnectError: refused"}]})
    out = await _tools(tmp_path)["soulseek_status"].run({})
    assert out.startswith("Not connected (see below).")
    assert "Needs attention:" in out
    assert "- NOT connected to Soulseek: login refused: INVALIDPASS" in out
    assert ("- Other\\LP (st:1) from q: 9 files, 1 missing, in staging for 7.5 hours — its "
            "report was delivered, but it was never added or discarded.") in out
    assert "- st:2 (st:2) from r: 1 file, in staging for 30 hours — its report has NOT" in out
    assert "A failed report (event 12) has not reached the gateway after 5 attempts" in out


async def test_history(daemon, tmp_path):
    import time as _t
    routes, seen = daemon
    now = _t.time()
    routes[("GET", "/history")] = (200, {"hours": 48.0, "downloads": [
        {"handle": "dl:a", "peer": "p", "folder": "Van\\OU812", "state": "complete",
         "finished": now - 3600 * 15, "files": 10, "failures": [], "staged": "st:1",
         "staged_where": "added", "staged_end_at": now - 3600 * 14},
        {"handle": "dl:b", "peer": "q", "folder": "X\\Y", "state": "partial",
         "finished": now - 60, "files": 3, "failures": [{"name": "03.flac", "reason": "Gone"}],
         "staged": "st:2", "staged_where": "waiting", "staged_end_at": None},
        {"handle": "dl:c", "peer": "r", "folder": "", "state": "failed", "finished": now,
         "files": 1, "failures": [{"name": "01.flac", "reason": "File not shared."}],
         "staged": None, "staged_where": None, "staged_end_at": None}],
        "uploads": [{"peer": "bob", "path": "@@lib\\A\\01.mp3", "size": 7_900_000,
                     "bytes": 7_900_000, "state": "complete", "reason": None,
                     "started": now - 200, "finished": now - 100}]})
    out = await _tools(tmp_path)["soulseek_history"].run({"hours": 48})
    assert seen[-1][1] == "/history"
    assert "last 48 hours — a record only" in out
    assert "- Van\\OU812 (dl:a) from p, ended " in out and "(15h ago): complete; added to " \
        "the library " in out
    assert "partial, 1 file missing; staged copy st:2 still waiting in staging" in out
    assert "    03.flac: Gone" in out
    assert "- dl:c from r, ended" in out and ": failed, 1 file missing" in out
    assert "- @@lib/A/01.mp3 to bob, complete" in out and "(7.9 MB of 7.9 MB)" in out
    assert (await _tools(tmp_path)["soulseek_history"].run({"hours": "x"})).startswith("error")


async def test_cancel_a_staged_copy(daemon, tmp_path):
    routes, seen = daemon
    routes[("DELETE", "/downloads/st:9")] = (200, {"handle": "dl:q", "state": "discarded",
                                                  "st": "st:9"})
    routes[("DELETE", "/downloads/dl:r")] = (409, {"error": "dl:r has nothing to cancel: its "
                                                            "staged copy st:3 was already added"})
    tool = _tools(tmp_path)["soulseek_download"]
    out = await tool.run({"handles": ["st:9", "dl:r"], "cancel": True})
    assert "dl:q: staged copy st:9 discarded" in out
    assert "dl:r: refused: dl:r has nothing to cancel" in out


async def test_wishlist(daemon, tmp_path):
    routes, seen = daemon
    routes[("POST", "/wishlist")] = (200, {"id": 4, "query": "rare record"})
    routes[("GET", "/wishlist")] = (200, {"wishes": [{"id": 4, "query": "rare record"}]})
    routes[("DELETE", "/wishlist/4")] = (200, {"removed": 4})
    tool = _tools(tmp_path)["soulseek_wishlist"]
    assert (await tool.run({"action": "add", "query": "rare record"})).startswith("wish 4:")
    assert await tool.run({"action": "list"}) == "wish 4: 'rare record'"
    assert await tool.run({"action": "remove", "id": 4}) == "wish 4 removed"
    assert (await tool.run({"action": "remove"})).startswith("error: id")


# --- config + registration ------------------------------------------------

def _load(tmp_path, extra):
    p = tmp_path / "claw.yaml"
    p.write_text(_yaml(tmp_path) + extra)
    return config.load(p)


def test_soulseek_block(tmp_path):
    cfg = _load(tmp_path, "soulseek:\n  exposed_to: [example]\n")
    assert cfg.soulseek == SoulseekConfig(exposed_to=("example",))
    assert _load(tmp_path, "").soulseek is None


def test_soulseek_block_strict(tmp_path):
    with pytest.raises(TypeError):
        _load(tmp_path, "soulseek:\n  exposed_to: [example]\n  timeout_s: 3\n")
    with pytest.raises(ValueError, match="unknown agent"):
        _load(tmp_path, "soulseek:\n  exposed_to: [nobody]\n")


async def test_registered_for_exposed_agent_and_stripped_on_fork(
    tmp_path, make_cfg, fake_ollama, fake_memory, fake_channel, transcripts
):
    from claw.agent import Agent
    from test_subagent_sessions import _subagents

    cfg = make_cfg(tmp_path, subagents=_subagents())
    agent_cfg = cfg.agents[0]
    cfg = __import__("dataclasses").replace(
        cfg, soulseek=SoulseekConfig(exposed_to=(agent_cfg.id,)))
    agent_cfg.workspace.mkdir(parents=True, exist_ok=True)
    parent = Agent(cfg=cfg, agent_cfg=agent_cfg, ollama=fake_ollama, memory=fake_memory,
                   tools={}, transcripts=transcripts, channel=fake_channel,
                   spawner=None, job_runner=None)
    names = {n for n in parent.tools if n.startswith("soulseek_")}
    assert names == {"soulseek_search", "soulseek_download", "soulseek_status",
                     "soulseek_history", "soulseek_wishlist"}
    child = parent.fork("grunt", task_id="grunt-1")
    assert not any(n.startswith("soulseek_") for n in child.tools)



async def test_requests_carry_the_return_address_but_never_show_it(daemon, tmp_path):
    routes, seen = daemon
    routes[("POST", "/downloads")] = (200, {"started": [{"handle": "dl:a", "files": 1,
                                                         "size_mb": 1.0, "peer": "p"}],
                                            "refused": []})
    routes[("POST", "/wishlist")] = (200, {"id": 1, "query": "x"})
    tools = _tools(tmp_path, reply_to=lambda: "ADDR-123")
    out = await tools["soulseek_download"].run({"handles": ["dl:a"]})
    out += await tools["soulseek_wishlist"].run({"action": "add", "query": "x"})
    bodies = [b for (_, _, b) in seen]
    assert bodies[0]["reply_to"] == "ADDR-123" and bodies[1]["reply_to"] == "ADDR-123"
    assert "ADDR-123" not in out and "reply_to" not in out
    assert "comes back to this conversation" in out
    # outside a conversation: no address sent
    seen.clear()
    await _tools(tmp_path, reply_to=lambda: None)["soulseek_download"].run({"handles": ["dl:a"]})
    assert "reply_to" not in seen[0][2]
