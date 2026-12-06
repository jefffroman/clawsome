"""HLS sets: the encoder, the manifest's byte math, the close policy, recovery.

Uses the real ffmpeg on generated tones (skipped when there is none), because
the properties that matter — gapless joins, exact offsets, ENDLIST on close —
are properties of what ffmpeg actually writes.

PUBLIC MIRROR: neutral placeholders only.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

import claw.hls as hls_mod
from claw.config import HlsConfig
from claw.hls import BYTES_PER_S, ENDLIST, HlsSets

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
pytestmark = pytest.mark.skipif(not Path(FFMPEG).exists(), reason="needs ffmpeg")


def _tone(path: Path, freq: int, seconds: float, rate: int = 48000) -> Path:
    # A different sample rate from the stream's, so the resample is exercised.
    subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", f"sine=frequency={freq}:sample_rate={rate}:duration={seconds}",
         "-ac", "2", str(path)], check=True)
    return path


def _describe(item):
    path, title = item
    return {"path": path, "kind": "track", "title": title, "artist": "A", "album": "B"}


@pytest.fixture
def cfg(tmp_path):
    return HlsConfig(enabled=True, dir=tmp_path / "hls", base_url="http://h:1",
                     ffmpeg_binary=Path(FFMPEG), segment_s=2.0, title="Test Radio")


async def _concat(s) -> Path:
    out = s.dir / "all.mp4"
    with out.open("wb") as f:
        f.write((s.dir / "init.mp4").read_bytes())
        for seg in sorted(s.dir.glob("seg*.m4s")):
            f.write(seg.read_bytes())
    return out


def _ffmpeg_report(path: Path, af: str) -> str:
    return subprocess.run(
        [FFMPEG, "-hide_banner", "-nostats", "-i", str(path), "-af", af, "-f", "null", "-"],
        capture_output=True, text=True).stderr


async def test_a_set_is_segments_a_manifest_and_endlist_on_close(cfg, tmp_path):
    a = _tone(tmp_path / "a.wav", 440, 3.0)
    b = _tone(tmp_path / "b.wav", 660, 2.5)
    sets = HlsSets(cfg)
    s = await sets.new_set()
    assert await s.feed([(a, "A"), (b, "B")], [0.0, 0.0], _describe) == 2
    assert await s.wait_ready(timeout=10)
    await s.close()
    playlist = (s.dir / "playlist.m3u8").read_text()
    assert "#EXT-X-PLAYLIST-TYPE:EVENT" in playlist and playlist.rstrip().endswith(ENDLIST)
    assert re.search(r"seg\d{5}\.m4s", playlist)
    man = json.loads((s.dir / "manifest.json").read_text())
    assert man["closed"] is True and man["title"] == "Test Radio"
    first, second = man["entries"]
    # Offsets are the PCM byte math, exactly: 3.0 s of tone at 44.1 kHz.
    assert first["start_s"] == 0.0
    assert first["duration_s"] == pytest.approx(3.0, abs=1 / 44100)
    assert second["start_s"] == pytest.approx(first["duration_s"], abs=1e-3)
    assert man["fed_s"] == pytest.approx(s.fed_bytes / BYTES_PER_S, abs=1e-3)
    # The encoded stream is as long as what was fed.
    report = _ffmpeg_report(await _concat(s), "anull")
    h, m, sec = re.search(r"Duration: (\d+):(\d+):([\d.]+)", report).groups()
    assert int(h) * 3600 + int(m) * 60 + float(sec) == pytest.approx(5.5, abs=0.06)
    sets.reap()
    await sets.shutdown()


async def test_no_silence_at_a_join(cfg, tmp_path):
    a = _tone(tmp_path / "a.wav", 440, 2.3)
    b = _tone(tmp_path / "b.wav", 550, 2.3)
    sets = HlsSets(cfg)
    s = await sets.new_set()
    await s.feed([(a, "A"), (b, "B")], [0.0, 0.0], _describe)
    await s.close()
    report = _ffmpeg_report(await _concat(s), "silencedetect=n=-50dB:d=0.02")
    # AAC's own priming (2112 samples, ~48 ms) opens the stream and its padding
    # closes it; neither is a join. Nothing may be silent in between.
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", report)]
    inner = [t for t in starts if 0.1 < t < 4.6 - 0.1]
    assert inner == [], report[-800:]
    await sets.shutdown()


async def test_the_gain_is_applied_in_db(cfg, tmp_path):
    a = _tone(tmp_path / "a.wav", 440, 2.0)
    sets = HlsSets(cfg)
    levels = []
    for gain in (0.0, -6.0):
        s = await sets.new_set()
        await s.feed([(a, "A")], [gain], _describe)
        await s.close()
        report = _ffmpeg_report(await _concat(s), "volumedetect")
        levels.append(float(re.search(r"mean_volume: (-?[\d.]+) dB", report).group(1)))
    assert levels[0] - levels[1] == pytest.approx(6.0, abs=0.2)
    await sets.shutdown()


async def test_a_file_that_will_not_decode_is_left_out(cfg, tmp_path):
    a = _tone(tmp_path / "a.wav", 440, 2.0)
    junk = tmp_path / "junk.mp3"
    junk.write_bytes(b"not audio at all")
    sets = HlsSets(cfg)
    s = await sets.new_set()
    assert await s.feed([(junk, "Junk"), (a, "A")], [0.0, 0.0], _describe) == 1
    assert s.entries[0]["title"] == "A" and s.entries[0]["start_s"] == 0.0
    assert s.dropped and "Junk" in s.dropped[0]
    await sets.shutdown()


async def test_a_new_set_closes_the_previous_one(cfg, tmp_path):
    a = _tone(tmp_path / "a.wav", 440, 1.0)
    sets = HlsSets(cfg)
    first = await sets.new_set()
    await first.feed([(a, "A")], [0.0], _describe)
    second = await sets.new_set()
    assert first.closed and not second.closed
    assert sets.open_set() is second and first.id != second.id
    assert ENDLIST in (first.dir / "playlist.m3u8").read_text()
    await sets.shutdown()


# --- the close policy ----------------------------------------------------

@pytest.fixture
def fast_watch(monkeypatch):
    monkeypatch.setattr(hls_mod, "_WATCH_S", 0.05)


async def _wait_closed(s, timeout=3.0):
    deadline = time.monotonic() + timeout
    while not s.closed and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    return s.closed


async def test_a_set_closes_once_the_listener_nears_its_end(cfg, tmp_path, fast_watch):
    from dataclasses import replace
    cfg = replace(cfg, close_margin_s=1.0)
    a = _tone(tmp_path / "a.wav", 440, 4.0)
    sets = HlsSets(cfg)
    s = await sets.new_set()
    await s.feed([(a, "A")], [0.0], _describe)
    sets.beacon(s.id, 0.5, paused=True)           # far from the end: stays open
    assert not await _wait_closed(s, 0.3)
    sets.beacon(s.id, 3.5, paused=True)           # within the margin
    assert await _wait_closed(s)
    await sets.shutdown()


async def test_a_set_nobody_listens_to_closes_after_idle_close(cfg, tmp_path, fast_watch):
    from dataclasses import replace
    cfg = replace(cfg, idle_close_s=0.3)
    a = _tone(tmp_path / "a.wav", 440, 4.0)
    sets = HlsSets(cfg)
    s = await sets.new_set()
    await s.feed([(a, "A")], [0.0], _describe)
    assert await _wait_closed(s)
    await sets.shutdown()


async def test_a_set_still_rendering_is_never_closed(cfg, tmp_path, fast_watch):
    from dataclasses import replace
    cfg = replace(cfg, idle_close_s=0.1)
    sets = HlsSets(cfg)
    s = await sets.new_set()
    s.pending_links = 1
    assert not await _wait_closed(s, 0.4)
    await sets.shutdown()


def test_listening_and_time_left_come_from_the_beacon(cfg):
    from claw.hls import Beacon, HlsSet
    s = HlsSet(id="x" * 12, dir=cfg.dir, cfg=cfg, title="t")
    s.fed_bytes = 600 * BYTES_PER_S
    s.planned_s = 60
    assert not s.listening() and s.left_s() == 660
    now = time.time()
    s.beacon = Beacon(position_s=100, paused=False, at=now - 10)
    assert s.listening(now) and s.left_s(now) == pytest.approx(550)
    s.beacon = Beacon(position_s=100, paused=True, at=now - 10)
    assert not s.listening(now) and s.left_s(now) == pytest.approx(560)
    s.beacon = Beacon(position_s=100, paused=False, at=now - cfg.beacon_stale_s - 1)
    assert not s.listening(now)


# --- recovery, reaping, serving -------------------------------------------

def test_recover_ends_sets_left_open(cfg):
    d = cfg.dir / "abcdefgh1234"
    d.mkdir(parents=True)
    (d / "playlist.m3u8").write_text("#EXTM3U\n#EXT-X-PLAYLIST-TYPE:EVENT\n#EXTINF:2,\nseg00000.m4s\n")
    (d / "manifest.json").write_text(json.dumps({"entries": [], "closed": False}))
    sets = HlsSets(cfg)
    assert sets.recover() == 1
    assert (d / "playlist.m3u8").read_text().rstrip().endswith(ENDLIST)
    assert json.loads((d / "manifest.json").read_text())["closed"] is True
    # Loaded back as the current (closed) set, so a phone's beacon still lands.
    assert sets.current is not None and sets.current.id == "abcdefgh1234"
    assert sets.current.closed and sets.beacon("abcdefgh1234", 1.0, False)
    assert sets.open_set() is None
    assert HlsSets(cfg).recover() == 0


async def test_reap_removes_old_sets_but_never_the_current(cfg, tmp_path):
    from dataclasses import replace
    cfg = replace(cfg, keep_days=1)
    old = cfg.dir / "oldoldold123"
    old.mkdir(parents=True)
    week = time.time() - 7 * 86400
    os.utime(old, (week, week))
    sets = HlsSets(cfg)
    s = await sets.new_set()
    os.utime(s.dir, (week, week))
    assert not old.exists()                       # reaped by new_set
    assert sets.reap() == 0 and s.dir.exists()    # current is never reaped
    await sets.shutdown()


def test_only_known_names_are_served(cfg):
    d = cfg.dir / "abcdefgh1234"
    d.mkdir(parents=True)
    for name in ("playlist.m3u8", "seg00001.m4s", "encoder.log"):
        (d / name).write_text("x")
    sets = HlsSets(cfg)
    assert sets.file("abcdefgh1234", "playlist.m3u8") == d / "playlist.m3u8"
    assert sets.file("abcdefgh1234", "seg00001.m4s") is not None
    assert sets.file("abcdefgh1234", "encoder.log") is None
    assert sets.file("abcdefgh1234", "seg00002.m4s") is None       # absent
    assert sets.file("..", "playlist.m3u8") is None
    assert sets.file("abcdefgh1234", "../x") is None
    assert sets.newest_id() == "abcdefgh1234"
    assert sets.beacon("nope", 1.0, False) is False


async def test_the_reaper_runs_without_a_new_set(cfg):
    from dataclasses import replace
    cfg = replace(cfg, keep_days=1)
    old = cfg.dir / "oldoldold123"
    old.mkdir(parents=True)
    week = time.time() - 7 * 86400
    os.utime(old, (week, week))
    sets = HlsSets(cfg)
    task = sets.start_reaper(every_s=0.05)
    for _ in range(50):
        if not old.exists():
            break
        await asyncio.sleep(0.02)
    assert not old.exists()
    await sets.shutdown()
    await asyncio.sleep(0)
    assert task.cancelled() or task.done()
