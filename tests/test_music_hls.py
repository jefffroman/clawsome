"""music tools with an ``hls`` output: routing, the phone branch of play and
DJ, status and outputs, and what is refused.

The encoder is stubbed (the library fixture's files are empty); what ffmpeg
does with the stream is covered in test_hls.py.

PUBLIC MIRROR: neutral placeholders only.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path

import pytest

import claw.hls as hls_mod
import claw.music as music_mod
import claw.tools.music as tools_mod
from claw.config import HlsConfig, MusicOutput
from claw.hls import BYTES_PER_S, HlsSet, HlsSets
from claw.runctx import current_sid
from claw.tools.music import build_music_tools

from test_music import (  # noqa: F401 (fixtures)
    BT, WIRED, FakeMpv, FakePlayer, catalog, cfg, library_root,
)

PHONE = MusicOutput(id="remote", name="Remote", kind="hls")


class _Proc:
    stdin = None
    returncode = 0

    async def wait(self):
        return 0


@pytest.fixture
def stub_encoder(monkeypatch):
    """No ffmpeg: a set 'encodes' each entry as its catalogue duration."""
    fed: list[tuple[str, float]] = []

    async def start(self, encoder):
        self.dir.mkdir(parents=True, exist_ok=True)
        self._proc = _Proc()
        self._write_manifest()

    async def decode(self, path, gain):
        n = int(240 * BYTES_PER_S)
        fed.append((Path(path).stem, gain))
        self.fed_bytes += n
        return n

    async def ready(self, timeout=30.0):
        return not self.failed

    monkeypatch.setattr(HlsSet, "_start", start)
    monkeypatch.setattr(HlsSet, "_decode_into", decode)
    monkeypatch.setattr(HlsSet, "wait_ready", ready)
    return fed


@pytest.fixture
def phone(cfg, library_root, tmp_path, monkeypatch, stub_encoder):
    mpv = FakeMpv()
    monkeypatch.setattr(music_mod, "ipc", mpv.ipc)
    monkeypatch.setattr(tools_mod, "_LAST_OUTPUT", {})
    monkeypatch.setattr("claw.tools.music.Player",
                        lambda cc, b: FakePlayer(cc, devices={BT.mpv_device, WIRED.mpv_device},
                                                 bt_table={"--is-connected": (0, "1", "")}))
    c = replace(cfg, library_root=library_root, outputs=(BT, WIRED, PHONE),
                hls=HlsConfig(enabled=True, dir=tmp_path / "hls", base_url="http://h:1"))
    sets = HlsSets(c.hls)
    built = build_music_tools(c, Path("/nonexistent/blueutil"), "example",
                              reply_to=lambda: "origin-1", hls_sets=sets)
    yield built, sets, mpv, stub_encoder
    for t in list(tools_mod._DJ_TASKS):
        t.cancel()


async def _settle():
    for t in list(tools_mod._DJ_TASKS):
        await asyncio.wait({t}, timeout=5)


async def test_a_play_on_the_phone_replies_with_the_link_and_feeds_the_set(phone):
    built, sets, mpv, fed = phone
    out = await built["music_play"].run({"query": "ace of spades", "output": "remote"})
    await _settle()
    s = sets.current
    assert s is not None and s.url() in out and "give it to the listener" in out
    assert s.origin == "origin-1"
    assert [name for name, _ in fed][0].startswith("01")          # the album, in order
    assert not any(c[0] == "loadfile" for c in mpv.calls)          # mpv untouched
    assert len(s.entries) == len(fed) and s.entries[0]["kind"] == "track"
    assert s.planned_s == pytest.approx(0, abs=1e-6)


async def test_an_append_joins_the_open_set_and_keeps_the_link(phone):
    built, sets, _, fed = phone
    await built["music_play"].run({"query": "ace of spades", "output": "remote"})
    await _settle()
    first = sets.current
    out = await built["music_play"].run({"query": "overkill", "output": "remote", "append": True})
    await _settle()
    assert sets.current is first and "same link" in out
    assert first.entries[-1]["title"] == "Overkill"


async def test_an_append_after_the_set_finished_starts_a_new_one_and_says_so(phone):
    built, sets, _, _ = phone
    await built["music_play"].run({"query": "ace of spades", "output": "remote"})
    await _settle()
    first = sets.current
    await first.close()
    out = await built["music_play"].run({"query": "overkill", "output": "remote", "append": True})
    await _settle()
    assert sets.current is not first and sets.current.url() in out
    assert "previous set had already finished" in out


async def test_a_volume_on_a_phone_play_is_refused(phone):
    built, sets, _, _ = phone
    out = await built["music_play"].run({"query": "overkill", "output": "remote", "volume": 50})
    assert out.startswith("refused:") and "listening device's own volume" in out
    assert sets.current is None


async def test_the_volume_action_never_reaches_the_phone(phone):
    built, *_ = phone
    out = await built["music_control"].run({"action": "volume", "volume": 50, "output": "remote"})
    assert out.startswith("error:") and "listening device's own volume" in out
    schema = built["music_control"].input_schema["properties"]["output"]["description"]
    assert "remote" not in schema and "room-a" in schema


async def test_without_the_gateways_sets_the_phone_is_refused(cfg, library_root, tmp_path,
                                                             monkeypatch, stub_encoder):
    # The CLI: a set fed by a process about to exit would stop minutes in.
    mpv = FakeMpv()
    monkeypatch.setattr(music_mod, "ipc", mpv.ipc)
    c = replace(cfg, library_root=library_root, outputs=(BT, WIRED, PHONE),
                hls=HlsConfig(enabled=True, dir=tmp_path / "hls", base_url="http://h:1"))
    built = build_music_tools(c, Path("/nonexistent/blueutil"), "example")
    out = await built["music_play"].run({"query": "overkill", "output": "remote"})
    assert out.startswith("refused:") and "only the agent" in out


async def test_status_reports_the_phone_with_time_left(phone):
    built, sets, _, _ = phone
    await built["music_play"].run({"query": "ace of spades", "output": "remote"})
    await _settle()
    s = sets.current
    sets.beacon(s.id, 250.0, paused=False)                         # into track 2
    out = await built["music_status"].run({})
    phone_line = out.splitlines()[-1]
    assert phone_line.startswith("On Remote: playing")
    assert s.entries[1]["title"] in phone_line
    assert f"about {round((s.fed_s - 250) / 60)} min left" in phone_line
    assert s.url() in phone_line


async def test_status_says_nothing_about_the_phone_with_no_set(phone):
    built, *_ = phone
    assert "Remote" not in await built["music_status"].run({})


async def test_outputs_lists_the_phone_without_probing_a_device(phone):
    built, *_ = phone
    out = await built["music_outputs"].run({})
    assert "remote — Remote: ready" in out


async def test_a_failure_partway_is_reported_to_whoever_asked(phone, monkeypatch):
    built, sets, _, _ = phone
    reported = []

    async def on_failure(s, reason):
        reported.append((s.origin, reason))
    sets.on_failure = on_failure

    async def broken(self, path, gain):
        raise hls_mod.HlsFailed("the encoder stopped (BrokenPipeError)")
    monkeypatch.setattr(HlsSet, "_decode_into", broken)
    await built["music_play"].run({"query": "ace of spades", "output": "remote"})
    await _settle()
    assert reported == [("origin-1", "the encoder stopped (BrokenPipeError)")]
    assert sets.current.closed and sets.current.failed


# --- which output a play goes to when none is named -------------------------

def _mpv_playing(mpv, paused=False):
    mpv.playlist = [{"filename": "/x.mp3", "id": 1, "current": True}]
    orig = mpv._one

    def one(c):
        if c[0] == "get_property" and c[1] == "pause":
            return paused
        return orig(c)
    mpv._one = one


async def _phone_listening(sets, cfg):
    s = await sets.new_set()
    s.fed_bytes = 600 * BYTES_PER_S
    sets.beacon(s.id, 10.0, paused=False)
    return s


@pytest.mark.parametrize("speaker,phone_on,last,want", [
    (False, False, None, "room-a"),        # nothing playing, no history: the default
    (False, False, "room-b", "room-b"),    # nothing playing: this session's last
    (False, False, "remote", "remote"),
    (True, False, "remote", "room-a"),     # only the speaker playing: there
    (False, True, "room-b", "remote"),     # only the phone playing: there
    (True, True, None, "room-a"),          # both, no history: the speaker
    (True, True, "remote", "remote"),      # both: this session's last
    (True, True, "room-a", "room-a"),
])
async def test_an_unnamed_output_follows_the_agreed_rule(phone, speaker, phone_on, last, want):
    built, sets, mpv, _ = phone
    if speaker:
        _mpv_playing(mpv)
    if phone_on:
        await _phone_listening(sets, None)
    token = current_sid.set("session-1")
    try:
        if last:
            tools_mod._LAST_OUTPUT["session-1"] = last
        tools_mod._LAST_OUTPUT["other-session"] = "room-b"         # never consulted
        out = await built["music_play"].run({"query": "overkill", "append": True})
        await _settle()
    finally:
        current_sid.reset(token)
    names = {"room-a": "Room A", "room-b": "Room B", "remote": "Remote"}
    assert f"on {names[want]}" in out, out


async def test_a_paused_speaker_does_not_count_as_playing(phone):
    built, sets, mpv, _ = phone
    _mpv_playing(mpv, paused=True)
    await _phone_listening(sets, None)
    out = await built["music_play"].run({"query": "overkill", "append": True})
    await _settle()
    assert "on Remote" in out


async def test_a_stale_beacon_does_not_count_as_listening(phone):
    built, sets, mpv, _ = phone
    s = await _phone_listening(sets, None)
    s.beacon = replace(s.beacon, at=time.time() - 3600)
    out = await built["music_play"].run({"query": "overkill"})
    assert "on Room A" in out                                     # the default



async def test_a_dj_set_on_the_phone_renders_links_into_the_stream(
        cfg, library_root, tmp_path, monkeypatch, stub_encoder):
    from claw import dj as dj_mod
    from claw.config import DjConfig
    from claw.music import Library
    mpv = FakeMpv()
    monkeypatch.setattr(music_mod, "ipc", mpv.ipc)
    monkeypatch.setattr(tools_mod, "_LAST_OUTPUT", {})

    async def fake_render_one(self, text, voice, session, n, **kw):
        p = session / f"{n:02d}.wav"
        p.write_bytes(b"")
        return dj_mod.Clip(path=p, text=text, duration_s=5.0)
    monkeypatch.setattr(dj_mod.Announcer, "render_one", fake_render_one)
    c = replace(cfg, library_root=library_root, outputs=(BT, WIRED, PHONE),
                hls=HlsConfig(enabled=True, dir=tmp_path / "hls", base_url="http://h:1"),
                dj=DjConfig(enabled=True, tts_uri="tcp://127.0.0.1:9", voice="house",
                            voices={"house": "the house voice"}, render_dir=tmp_path / "dj"))
    sets = HlsSets(c.hls)
    built = build_music_tools(c, Path("/nonexistent/blueutil"), "example",
                              reply_to=lambda: "origin-1", hls_sets=sets)
    lib = Library(c.db_path)
    h = {t.title: t.handle for t in lib.tracks(library_root)}
    out = await built["music_dj"].run({"output": "remote", "set": [
        {"say": "Opening.", "play": h["Overkill"]},
        {"say": "And now.", "play": h["Hells Bells"]},
        {"play": h["Shoot to Thrill"]},
    ]})
    await _settle()
    s = sets.current
    assert out.startswith("playing a DJ set on Remote") and s.url() in out
    assert [e["kind"] for e in s.entries] == ["link", "track", "link", "track", "track"]
    assert [e.get("text") for e in s.entries if e["kind"] == "link"] == ["Opening.", "And now."]
    gains = [g for _, g in stub_encoder]
    assert gains[0] == 0.0 and gains[2] == 0.0                     # links at unity
    assert s.pending_links == 0 and s.planned_s == pytest.approx(0, abs=1e-6)
    assert not any(cc[0] == "loadfile" for cc in mpv.calls)


async def test_stream_links_get_the_same_timeouts(
        cfg, library_root, tmp_path, monkeypatch, stub_encoder):
    """The web stream is usually rendered long before anyone listens, so the
    music ahead of a link is a generous bound there, never a tight one."""
    from claw import dj as dj_mod
    from claw.config import DjConfig
    from claw.music import Library
    monkeypatch.setattr(music_mod, "ipc", FakeMpv().ipc)
    monkeypatch.setattr(tools_mod, "_LAST_OUTPUT", {})
    seen: dict = {}

    async def spy(self, text, voice, session, n, **kw):
        seen[n] = kw.get("timeout")
        p = session / f"{n:02d}.wav"
        p.write_bytes(b"")
        return dj_mod.Clip(path=p, text=text, duration_s=5.0)
    monkeypatch.setattr(dj_mod.Announcer, "render_one", spy)
    c = replace(cfg, library_root=library_root, outputs=(BT, WIRED, PHONE),
                hls=HlsConfig(enabled=True, dir=tmp_path / "hls", base_url="http://h:1"),
                dj=DjConfig(enabled=True, tts_uri="tcp://127.0.0.1:9", voice="house",
                            voices={"house": "the house voice"}, render_dir=tmp_path / "dj"))
    built = build_music_tools(c, Path("/nonexistent/blueutil"), "example",
                              reply_to=lambda: "origin-1", hls_sets=HlsSets(c.hls))
    h = {t.title: t.handle for t in Library(c.db_path).tracks(library_root)}
    await built["music_dj"].run({"output": "remote", "set": [
        {"say": "Opening.", "play": h["Overkill"]},
        {"say": "And now.", "play": h["Hells Bells"]},
    ]})
    await _settle()
    assert seen[1] is None
    assert seen[2] == pytest.approx(240 - tools_mod.DJ_LINK_MARGIN_S, abs=1)


async def test_the_gateway_reports_a_failed_set_to_its_origin():
    import json
    from claw.hls import failure_reporter as _hls_failure_reporter
    got = []

    class Agent:
        async def handle_inbound(self, msg):
            got.append(msg)

    origin = json.dumps({"agent": "example", "channel": "matrix", "peer": "!room",
                         "session": "sess-1"})
    s = HlsSet(id="x" * 12, dir=Path("/nonexistent"), cfg=HlsConfig(), title="t", origin=origin)
    s.fed_bytes = 34 * 60 * BYTES_PER_S
    await _hls_failure_reporter({"example": Agent()})(s, "the encoder stopped")
    (msg,) = got
    assert msg.is_event and msg.session_key == "sess-1" and msg.peer_id == "!room"
    assert "34 min" in msg.text and "the encoder stopped" in msg.text
    # No routable origin: logged, nobody is messaged.
    s.origin = None
    await _hls_failure_reporter({"example": Agent()})(s, "x")
    assert len(got) == 1
