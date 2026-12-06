"""claw.dj — rendering the links a DJ speaks between songs.

The TTS server is a real Wyoming server on loopback with a fake voice behind
it; ffmpeg is faked where a test is not about the audio chain. What is worth
testing here is that each link is rendered with its own words and voice, that
a refusal says why and leaves nothing behind, and that clips a live playlist
is still holding are never deleted.

PUBLIC MIRROR: neutral placeholders only.
"""
from __future__ import annotations

import asyncio
import socket
import time

import pytest
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.server import AsyncEventHandler, AsyncTcpServer
from wyoming.tts import Synthesize

from claw import dj
from claw.config import DjConfig


class _Voice(AsyncEventHandler):
    """Speaks any text in voice 'house' or 'guest': 0.1 s of PCM per word."""
    heard: list[tuple[str, str | None]] = []

    async def handle_event(self, event):
        if not Synthesize.is_type(event.type):
            return True
        req = Synthesize.from_event(event)
        name = req.voice.name if req.voice else None
        _Voice.heard.append((req.text, name))
        if name not in ("house", "guest"):
            await self.write_event(Error(text=f"unknown voice {name!r}").event())
            return False
        fmt = dict(rate=24000, width=2, channels=1)
        await self.write_event(AudioStart(**fmt).event())
        for _ in req.text.split():
            await self.write_event(AudioChunk(audio=b"\x00\x10" * 2400, **fmt).event())
        await self.write_event(AudioStop().event())
        return True


@pytest.fixture
def tts_uri():
    """A Wyoming TTS server on a free loopback port, in its own thread's loop
    so the synchronous tests below can asyncio.run() against it."""
    import threading

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    loop = asyncio.new_event_loop()
    server = AsyncTcpServer("127.0.0.1", port)
    ready = threading.Event()

    def run():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(server.start(_Voice))
        ready.set()
        loop.run_forever()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    ready.wait(5)
    _Voice.heard = []
    yield f"tcp://127.0.0.1:{port}"
    asyncio.run_coroutine_threadsafe(server.stop(), loop).result(5)
    loop.call_soon_threadsafe(loop.stop)
    t.join(5)


def _cfg(tmp_path, uri="tcp://127.0.0.1:9", **over) -> DjConfig:
    return DjConfig(
        enabled=True,
        tts_uri=uri,
        voice="house",
        voices={"house": "the house voice", "guest": "a guest"},
        render_dir=tmp_path / "dj",
        **{"render_timeout_s": 5.0, **over},
    )


@pytest.fixture
def no_ffmpeg(monkeypatch):
    """``_finish`` just copies the render, so the TTS half is what is tested."""
    async def finish(self, src, dst, text):
        dst.write_bytes(src.read_bytes())
        return dj.Clip(path=dst, text=text, duration_s=1.0, lufs=-14.0)

    monkeypatch.setattr(dj.Announcer, "_finish", finish)


# --- one line per link ------------------------------------------------

@pytest.mark.parametrize("raw,flat", [
    ("that was one.\nhere is the next", "that was one. here is the next"),
    ("  padded  ", "padded"),
    ("tabs\tand\r\nnewlines", "tabs and newlines"),
    ("already one line", "already one line"),
])
def test_links_are_flattened_to_one_line(raw, flat):
    # A TTS model may render text on either side of a newline as separate
    # segments, each at its own pace.
    assert dj._one_line(raw) == flat


# --- rendering through the TTS server ---------------------------------

def test_a_link_renders_in_the_voice_asked_for(tmp_path, tts_uri, no_ffmpeg):
    a = dj.Announcer(_cfg(tmp_path, tts_uri))
    session = a.new_session()
    clip = asyncio.run(a.render_one("that was\none. here is two", "guest", session, 3))
    assert _Voice.heard == [("that was one. here is two", "guest")]
    assert clip.text == "that was one. here is two"
    assert clip.path == session / "03.wav"
    assert clip.path.read_bytes()[:4] == b"RIFF"
    # The raw render is scratch; only the finished clip stays.
    assert sorted(p.name for p in session.iterdir()) == ["03.wav"]


def test_the_raw_render_is_a_wav_of_what_the_server_sent(tmp_path, tts_uri):
    import wave
    from claw.tts import synthesize_to_wav

    out = tmp_path / "x.wav"
    seconds = asyncio.run(synthesize_to_wav(tts_uri, "one two three", "house", out, 5.0))
    assert seconds == pytest.approx(0.3)
    with wave.open(str(out)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (24000, 1, 2)


def test_a_refused_voice_fails_with_the_servers_reason(tmp_path, tts_uri, no_ffmpeg):
    a = dj.Announcer(_cfg(tmp_path, tts_uri))
    session = a.new_session()
    with pytest.raises(dj.RenderFailed, match="unknown voice 'nobody'"):
        asyncio.run(a.render_one("hello", "nobody", session, 1))
    assert list(session.iterdir()) == []


def test_an_unreachable_server_fails_cleanly(tmp_path, no_ffmpeg):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # nothing listens here once closed
    a = dj.Announcer(_cfg(tmp_path, f"tcp://127.0.0.1:{port}"))
    session = a.new_session()
    with pytest.raises(dj.RenderFailed, match="cannot reach the TTS server"):
        asyncio.run(a.render_one("hello", "house", session, 1))
    assert list(session.iterdir()) == []


def test_a_failed_finish_leaves_nothing_behind(tmp_path, tts_uri, monkeypatch):
    async def finish(self, src, dst, text):
        dst.write_bytes(b"half")
        raise OSError("disk went away")

    monkeypatch.setattr(dj.Announcer, "_finish", finish)
    a = dj.Announcer(_cfg(tmp_path, tts_uri))
    session = a.new_session()
    with pytest.raises(dj.RenderFailed, match="disk went away"):
        asyncio.run(a.render_one("hello", "house", session, 1))
    assert list(session.iterdir()) == []


def test_a_blank_link_is_refused(tmp_path, tts_uri, no_ffmpeg):
    a = dj.Announcer(_cfg(tmp_path, tts_uri))
    with pytest.raises(dj.RenderFailed, match="says nothing"):
        asyncio.run(a.render_one("   ", "house", a.new_session(), 1))
    assert _Voice.heard == []


# --- telling a clip from a track --------------------------------------

def test_is_clip_recognises_our_own_renders(tmp_path, tts_uri, no_ffmpeg):
    a = dj.Announcer(_cfg(tmp_path, tts_uri))
    clip = asyncio.run(a.render_one("hello", "house", a.new_session(), 1))
    assert a.is_clip(clip.path)
    assert a.is_clip(str(clip.path))


def test_is_clip_rejects_tracks_and_nothing(tmp_path):
    a = dj.Announcer(_cfg(tmp_path))
    assert not a.is_clip(tmp_path / "music" / "Artist" / "Album" / "01 - Title.mp3")
    assert not a.is_clip(None)
    assert not a.is_clip("")


def test_is_clip_works_before_anything_is_rendered(tmp_path):
    # The render dir does not exist yet on a fresh install; status still has to
    # be able to ask the question.
    a = dj.Announcer(_cfg(tmp_path))
    assert not a.is_clip(tmp_path / "elsewhere.wav")


# --- reaping -----------------------------------------------------------

def test_reap_takes_old_sessions_and_leaves_fresh_ones(tmp_path):
    cfg = _cfg(tmp_path, keep_hours=24.0)
    old = cfg.render_dir / "20200101-000000-aaaaaa"
    new = cfg.render_dir / "20990101-000000-bbbbbb"
    for d in (old, new):
        d.mkdir(parents=True)
        (d / "01.wav").write_bytes(b"RIFF")
    stale = time.time() - 25 * 3600
    import os
    os.utime(old, (stale, stale))

    assert dj.Announcer(cfg).reap() == 1
    assert not old.exists()
    assert new.exists()


def test_reap_keeps_a_recent_session_even_though_it_looks_idle(tmp_path):
    # A queue that is still playing holds paths into a session that is
    # indistinguishable from an abandoned one from out here. Age is the only
    # signal that cannot delete links out from under a live playlist.
    cfg = _cfg(tmp_path)
    session = cfg.render_dir / "20990101-000000-cccccc"
    session.mkdir(parents=True)
    assert dj.Announcer(cfg).reap() == 0
    assert session.exists()


def test_reap_on_a_missing_render_dir_is_quiet(tmp_path):
    assert dj.Announcer(_cfg(tmp_path)).reap() == 0


def test_sessions_do_not_collide_within_one_second(tmp_path):
    a = dj.Announcer(_cfg(tmp_path))
    assert len({a.new_session() for _ in range(5)}) == 5


# --- the loudness assertion, and the one it deliberately is not ---------

def test_a_hot_clip_warns_but_still_plays(tmp_path, caplog):
    # Peak, not loudness. Warns rather than refuses: losing a set over a
    # decibel would be worse than the fault being reported.
    a = dj.Announcer(_cfg(tmp_path, max_true_peak_dbfs=-1.0))
    with caplog.at_level("WARNING"):
        a._check_peak(dj.Clip(tmp_path / "01.wav", "hi", 1.0, -9.0, 0.4))
    assert "above the -1.0 ceiling" in caplog.text


def test_a_quiet_clip_is_not_a_fault(tmp_path, caplog):
    # A low LUFS figure says the material is dynamic, not that it is quiet, so
    # there is nothing here to warn about. Asserting on it is the trap.
    a = dj.Announcer(_cfg(tmp_path))
    with caplog.at_level("WARNING"):
        a._check_peak(dj.Clip(tmp_path / "01.wav", "hi", 1.0, -21.7, -3.1))
    assert caplog.text == ""


def test_an_unmeasurable_clip_says_so(tmp_path, caplog):
    a = dj.Announcer(_cfg(tmp_path))
    with caplog.at_level("WARNING"):
        a._check_peak(dj.Clip(tmp_path / "01.wav", "hi", 1.0, None, None))
    assert "unverified" in caplog.text


def test_saturation_is_off_by_default():
    # Off until somebody listens: the level argument for raising it does not
    # survive how this collection measures, and what remains is an ear question.
    assert DjConfig().drive == 1.0


def test_saturation_is_absent_from_the_chain_when_off(tmp_path, monkeypatch):
    # ffmpeg's asoftclip at param=1.0 still applies the tanh curve (-0.4 LU,
    # peaks 2.4 dB down), so "off" has to mean absent, not param=1.0.
    seen = {}

    async def fake_exec(program, args, timeout):
        seen["args"] = [str(a) for a in args]
        open(seen["args"][-1], "wb").write(b"RIFF")   # the output is the last arg
        return 0, "", ""

    monkeypatch.setattr(dj, "_exec", fake_exec)
    monkeypatch.setattr(dj.music_ingest, "measure",
                        lambda p, **k: {"lufs": -21.7, "true_peak_dbfs": -3.0})
    monkeypatch.setattr(dj.music_ingest, "probe", lambda p, **k: {"duration_s": 1.0})

    src = tmp_path / "in.wav"; src.write_bytes(b"RIFF")
    a = dj.Announcer(_cfg(tmp_path, drive=1.0, pad_ms=0))
    asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    assert "-af" not in seen["args"]

    a = dj.Announcer(_cfg(tmp_path, drive=1.75, pad_ms=0))
    asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    assert "asoftclip=type=tanh:param=1.75" in seen["args"]


# --- drive shapes the voice, never its level ---------------------------

def _level_rig(tmp_path, monkeypatch, *, flat, saturated, peak=-6.0):
    """Fake ffmpeg (every call recorded) and a measure that tells the flat
    source apart from the saturated probe by path."""
    calls = []

    async def fake_exec(program, args, timeout):
        args = [str(a) for a in args]
        calls.append(args)
        open(args[-1], "wb").write(b"RIFF")          # the output is the last arg
        return 0, "", ""

    def measure(p, **k):
        lufs = saturated if ".level-probe" in str(p) else flat
        return {"lufs": lufs, "true_peak_dbfs": peak}

    monkeypatch.setattr(dj, "_exec", fake_exec)
    monkeypatch.setattr(dj.music_ingest, "measure", measure)
    monkeypatch.setattr(dj.music_ingest, "probe", lambda p, **k: {"duration_s": 1.0})
    src = tmp_path / "in.wav"
    src.write_bytes(b"RIFF")
    return calls, src


def _final_filters(calls):
    final = calls[-1]
    return final[final.index("-af") + 1].split(",")


def test_saturation_is_cut_back_to_the_flat_level(tmp_path, monkeypatch):
    calls, src = _level_rig(tmp_path, monkeypatch, flat=-20.1, saturated=-18.8)
    a = dj.Announcer(_cfg(tmp_path, drive=1.2, pad_ms=0))
    asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    # Saturate first, then take the added loudness back off.
    assert _final_filters(calls) == ["asoftclip=type=tanh:param=1.2", "volume=-1.30dB"]


def test_level_match_never_boosts(tmp_path, monkeypatch):
    # If saturation ever measured quieter, lifting it would spend headroom the
    # flat render never had. Leave it be.
    calls, src = _level_rig(tmp_path, monkeypatch, flat=-20.0, saturated=-20.4)
    a = dj.Announcer(_cfg(tmp_path, drive=1.2, pad_ms=0))
    asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    assert not any(f.startswith("volume=") for f in _final_filters(calls))


def test_unmeasurable_level_match_says_so_and_still_renders(tmp_path, monkeypatch, caplog):
    calls, src = _level_rig(tmp_path, monkeypatch, flat=None, saturated=-18.8)
    a = dj.Announcer(_cfg(tmp_path, drive=1.2, pad_ms=0))
    clip = asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    assert clip.path.is_file()
    assert "un-matched" in caplog.text
    assert not any(f.startswith("volume=") for f in _final_filters(calls))


def test_level_probe_is_not_left_beside_the_clip(tmp_path, monkeypatch):
    # The render dir is how a playlist entry is recognised as a link, so a
    # stray probe there would be one more "clip" nobody queued.
    calls, src = _level_rig(tmp_path, monkeypatch, flat=-20.1, saturated=-18.8)
    a = dj.Announcer(_cfg(tmp_path, drive=1.2, pad_ms=0))
    asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    assert not list(tmp_path.glob("*.level-probe.wav"))


def test_flat_renders_skip_the_level_match_entirely(tmp_path, monkeypatch):
    calls, src = _level_rig(tmp_path, monkeypatch, flat=-20.1, saturated=-18.8)
    a = dj.Announcer(_cfg(tmp_path, drive=1.0, pad_ms=0))
    asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    assert len(calls) == 1                          # no probe render


# --- target_lufs sets the level --------------------------------------------

def test_there_is_no_target_by_default():
    # Unset, a link keeps the flat render's level — the pre-target behaviour.
    assert DjConfig().target_lufs is None


def test_a_quiet_link_is_raised_to_the_target(tmp_path, monkeypatch):
    calls, src = _level_rig(tmp_path, monkeypatch, flat=None, saturated=-20.2, peak=-5.6)
    a = dj.Announcer(_cfg(tmp_path, drive=1.2, target_lufs=-17.0, pad_ms=0))
    asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    # Timbre first, then the level. The target replaces the flat level-match:
    # one probe render, not two measurements of it.
    assert _final_filters(calls) == ["asoftclip=type=tanh:param=1.2", "volume=3.20dB"]
    assert len(calls) == 2


def test_the_raise_stops_at_the_peak_ceiling(tmp_path, monkeypatch):
    # -22.4 wants +5.4, but a -5.7 peak has only 4.7 dB to the -1 ceiling. No
    # limiter: it lands short of the target instead.
    calls, src = _level_rig(tmp_path, monkeypatch, flat=None, saturated=-22.4, peak=-5.7)
    a = dj.Announcer(_cfg(tmp_path, target_lufs=-17.0, max_true_peak_dbfs=-1.0, pad_ms=0))
    asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    assert _final_filters(calls) == ["volume=4.70dB"]


def test_a_loud_link_is_cut_to_the_target_whatever_its_peak(tmp_path, monkeypatch):
    calls, src = _level_rig(tmp_path, monkeypatch, flat=None, saturated=-15.0, peak=0.5)
    a = dj.Announcer(_cfg(tmp_path, target_lufs=-17.0, pad_ms=0))
    asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    assert _final_filters(calls) == ["volume=-2.00dB"]


def test_the_target_is_measured_in_the_final_format(tmp_path, monkeypatch):
    # An absolute reading: a mono render upmixed to stereo can move it, so the
    # probe carries the library's rate and channels, not the source's.
    calls, src = _level_rig(tmp_path, monkeypatch, flat=None, saturated=-20.0)
    a = dj.Announcer(_cfg(tmp_path, target_lufs=-17.0, pad_ms=0))
    asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    probe = calls[0]
    assert probe[-1].endswith(".level-probe.wav")
    assert probe[probe.index("-ar") + 1] == "44100" and probe[probe.index("-ac") + 1] == "2"
    assert not list(tmp_path.glob("*.level-probe.wav"))


def test_an_unmeasurable_target_probe_says_so_and_still_renders(tmp_path, monkeypatch, caplog):
    calls, src = _level_rig(tmp_path, monkeypatch, flat=None, saturated=None)
    a = dj.Announcer(_cfg(tmp_path, target_lufs=-17.0, pad_ms=0))
    clip = asyncio.run(a._finish(src, tmp_path / "out.wav", "hi"))
    assert clip.path.is_file() and "render level" in caplog.text
    assert "-af" not in calls[-1]


def test_target_lufs_parses_from_config():
    from claw.config import _parse_dj
    assert _parse_dj({"target_lufs": "-17"}).target_lufs == -17.0
    assert _parse_dj({"target_lufs": None}).target_lufs is None



# --- the caller sets a link's timeout ------------------------------------

def _record_timeout(monkeypatch) -> list:
    seen: list = []

    async def fake(uri, text, voice, path, timeout):
        seen.append(timeout)
        path.write_bytes(b"raw")
        return 1.0
    monkeypatch.setattr(dj, "synthesize_to_wav", fake)
    return seen


def test_a_link_takes_the_timeout_it_is_given(tmp_path, monkeypatch, no_ffmpeg):
    seen = _record_timeout(monkeypatch)
    a = dj.Announcer(_cfg(tmp_path, render_timeout_s=7.0))
    asyncio.run(a.render_one("hello", "house", a.new_session(), 2, timeout=235.0))
    asyncio.run(a.render_one("hello", "house", a.new_session(), 1))
    assert seen == [235.0, 7.0]                   # given; else render_timeout_s
