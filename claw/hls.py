"""Music sets rendered to HLS, for a player that is not on this machine.

A set is one ``ffmpeg`` encoder fed one continuous PCM stream: each queue entry
is decoded (at its loudness gain) and its samples copied into the encoder's
stdin. That makes the joins gapless by construction — there is one AAC encode,
so no encoder priming gap at a segue — and it means everything the mpv path
does to the sound (normalisation, album gain, DJ links at their own level) is
baked into the stream rather than left to the player.

The encoder writes an ``EVENT`` playlist that grows as entries are fed. Feeding
runs far faster than real time, so a set is normally complete within seconds
of being asked for; the one slow step is a DJ link rendering, during which the
playlist simply stops growing and the player plays from its buffer.

Beside the playlist sits ``manifest.json``: what is where in the stream
(``start_s`` is exact — it is the PCM byte count), what is still rendering, and
whether the set is closed. The player page reads it for its now-playing line
and for next/previous; ``music_status`` reads the same object in memory.

**The gateway never commands the player.** It learns where the listener is
only from the page's beacon, and uses that for two things: reporting time left,
and deciding when to close a set (write ``#EXT-X-ENDLIST``) so it plays out
cleanly instead of stalling at a live edge.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

from claw.config import HlsConfig

log = logging.getLogger(__name__)

RATE = 44100
CHANNELS = 2
BYTES_PER_S = RATE * CHANNELS * 2          # s16le
PCM = ["-f", "s16le", "-ar", str(RATE), "-ac", str(CHANNELS)]

# What may appear in a URL under /hls/<id>/. Everything else is a 404, which is
# the whole of the traversal defence: no path is ever joined from a request
# without matching one of these first.
SET_ID = re.compile(r"[A-Za-z0-9_-]{8,32}")
SET_FILE = re.compile(r"playlist\.m3u8|init\.mp4|seg\d{5}\.m4s|manifest\.json")

PLAYLIST = "playlist.m3u8"
MANIFEST = "manifest.json"
ENDLIST = "#EXT-X-ENDLIST"
# How often the close watcher looks at an idle set.
_WATCH_S = 5.0
_CHUNK = 1 << 16


class HlsFailed(RuntimeError):
    """The set's encoder is gone; nothing more can be added to it. The message
    is safe to show a human."""


@dataclass(frozen=True)
class Beacon:
    position_s: float
    paused: bool
    at: float                              # time.time() when it arrived


@dataclass
class HlsSet:
    """One rendered set: a directory, an encoder, and what has been fed to it."""
    id: str
    dir: Path
    cfg: HlsConfig
    title: str
    created: float = field(default_factory=time.time)
    entries: list[dict[str, Any]] = field(default_factory=list)
    fed_bytes: int = 0
    # Music submitted but not fed yet (a DJ set's later groups), in seconds —
    # an estimate from catalogue durations, for "time left" only.
    planned_s: float = 0.0
    pending_links: int = 0
    dropped: list[str] = field(default_factory=list)
    closed: bool = False
    failed: str | None = None
    beacon: Beacon | None = None
    # Who asked, so a failure partway can be reported back there (opaque here).
    origin: Any = None
    # When the last batch finished feeding — the idle clock for a set nobody
    # has beaconed from yet.
    idle_since: float = field(default_factory=time.time)
    # A DJ set still rendering its later links into this set: an append waits
    # for it, or its music would land between the set's own entries.
    dj_task: asyncio.Task | None = None
    _proc: asyncio.subprocess.Process | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _busy: int = 0

    # --- state ----------------------------------------------------------

    @property
    def fed_s(self) -> float:
        return self.fed_bytes / BYTES_PER_S

    @property
    def busy(self) -> bool:
        """A batch is feeding or waiting to (links still rendering count)."""
        return self._busy > 0 or self.pending_links > 0

    def playhead(self, now: float | None = None) -> float | None:
        """Where the listener is, extrapolated from the last beacon."""
        b = self.beacon
        if b is None:
            return None
        now = time.time() if now is None else now
        return b.position_s + (0.0 if b.paused else max(0.0, now - b.at))

    def listening(self, now: float | None = None) -> bool:
        """Known to be playing: a fresh beacon that is not paused."""
        b = self.beacon
        now = time.time() if now is None else now
        return b is not None and not b.paused and now - b.at < self.cfg.beacon_stale_s

    def left_s(self, now: float | None = None) -> float:
        """Approximate audio left for the listener (everything if never heard from)."""
        total = self.fed_s + self.planned_s
        head = self.playhead(now)
        return max(0.0, total - (head or 0.0))

    def entry_at(self, position_s: float) -> dict[str, Any] | None:
        cur = None
        for e in self.entries:
            if position_s + 1e-6 >= e["start_s"]:
                cur = e
        return cur

    def url(self) -> str:
        return f"{self.cfg.base_url.rstrip('/')}/hls/{self.id}/"

    def manifest(self) -> dict[str, Any]:
        return {
            "id": self.id, "title": self.title, "entries": self.entries,
            "fed_s": round(self.fed_s, 3), "planned_s": round(self.planned_s, 1),
            "pending_links": self.pending_links, "dropped": self.dropped,
            "closed": self.closed, "failed": self.failed,
        }

    def _write_manifest(self) -> None:
        tmp = self.dir / f".{MANIFEST}.tmp"
        tmp.write_text(json.dumps(self.manifest()))
        os.replace(tmp, self.dir / MANIFEST)

    # --- encoder --------------------------------------------------------

    async def _start(self, encoder: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        err = open(self.dir / "encoder.log", "ab")
        try:
            self._proc = await asyncio.create_subprocess_exec(
                str(self.cfg.ffmpeg_binary), "-hide_banner", "-loglevel", "error",
                *PCM, "-i", "pipe:0",
                "-c:a", encoder, "-b:a", self.cfg.bitrate,
                "-f", "hls", "-hls_time", f"{self.cfg.segment_s:g}",
                "-hls_playlist_type", "event", "-hls_segment_type", "fmp4",
                "-hls_fmp4_init_filename", "init.mp4",
                "-hls_segment_filename", str(self.dir / "seg%05d.m4s"),
                "-hls_flags", "independent_segments+temp_file",
                str(self.dir / PLAYLIST),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL, stderr=err,
            )
        finally:
            err.close()
        self._write_manifest()

    async def feed(
        self, items: Sequence[Any], gains: Sequence[float],
        describe: Callable[[Any], dict[str, Any]],
    ) -> int:
        """Decode *items* at *gains* into the stream, in order. Returns how many
        made it in. Batches run one at a time, in the order they were called.

        An entry whose file will not decode is left out and listed in
        ``dropped`` — the set plays on without it, as a DJ set does without a
        link that will not render. An encoder that has died fails the whole
        set (:class:`HlsFailed`): nothing after this point can be heard.
        """
        self._busy += 1
        try:
            async with self._lock:
                fed = 0
                for item, gain in zip(items, gains):
                    if self.closed or self._proc is None:
                        raise HlsFailed(self.failed or "the set is already closed")
                    meta = describe(item)
                    planned = float(meta.pop("planned_s", 0) or 0)
                    start = self.fed_bytes
                    n = await self._decode_into(Path(meta.pop("path")), gain)
                    self.planned_s = max(0.0, self.planned_s - planned)
                    if n == 0:
                        self.dropped.append(f"{meta.get('title') or 'an entry'} (would not decode)")
                        self._write_manifest()
                        continue
                    self.entries.append({
                        "start_s": round(start / BYTES_PER_S, 3),
                        "duration_s": round(n / BYTES_PER_S, 3), **meta,
                    })
                    self._write_manifest()
                    fed += 1
                return fed
        finally:
            self._busy -= 1
            self.idle_since = time.time()

    async def _decode_into(self, path: Path, gain_db: float) -> int:
        """Copy one file's samples into the encoder. Returns the bytes written."""
        assert self._proc is not None and self._proc.stdin is not None
        dec = await asyncio.create_subprocess_exec(
            str(self.cfg.ffmpeg_binary), "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", str(path), "-af", f"volume={gain_db:.2f}dB", *PCM, "-",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        assert dec.stdout is not None
        n = 0
        carry = b""
        try:
            while chunk := await dec.stdout.read(_CHUNK):
                # Whole frames only, so a short read can never shift the stream
                # off its sample boundary (start_s is computed from bytes).
                chunk = carry + chunk
                cut = len(chunk) - len(chunk) % (CHANNELS * 2)
                chunk, carry = chunk[:cut], chunk[cut:]
                if not chunk:
                    continue
                try:
                    self._proc.stdin.write(chunk)
                    await self._proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError) as exc:
                    await self._fail(f"the encoder stopped ({exc.__class__.__name__})")
                    raise HlsFailed(self.failed or "the encoder stopped") from exc
                n += len(chunk)
                self.fed_bytes += len(chunk)
        finally:
            if dec.returncode is None:
                try:
                    dec.kill()
                except ProcessLookupError:
                    pass
            _, err = await dec.communicate()
        if dec.returncode not in (0, None) and n == 0:
            log.warning("hls: %s would not decode: %s", path,
                        (err or b"").decode(errors="replace").strip()[-300:])
        return n

    async def _fail(self, reason: str) -> None:
        if self.failed is None:
            self.failed = reason
            log.warning("hls: set %s failed: %s", self.id, reason)
        await self.close()

    async def close(self) -> None:
        """End the stream: ffmpeg writes its last segment and ``#EXT-X-ENDLIST``."""
        if self.closed:
            return
        self.closed = True
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                await asyncio.wait_for(proc.wait(), timeout=30)
            except (asyncio.TimeoutError, ProcessLookupError, BrokenPipeError,
                    ConnectionResetError):
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
        _ensure_endlist(self.dir / PLAYLIST)
        self._write_manifest()
        log.info("hls: set %s closed at %.0f s%s", self.id, self.fed_s,
                 f" ({self.failed})" if self.failed else "")

    async def wait_ready(self, timeout: float = 30.0) -> bool:
        """Until the playlist lists its first segment (or the set closes)."""
        deadline = time.monotonic() + timeout
        path = self.dir / PLAYLIST
        while time.monotonic() < deadline:
            try:
                if ".m4s" in path.read_text():
                    return True
            except OSError:
                pass
            if self.closed and self.failed:
                return False
            if self.closed:
                # A set shorter than one segment is written at close.
                try:
                    return ".m4s" in path.read_text()
                except OSError:
                    return False
            await asyncio.sleep(0.1)
        return False


def _ensure_endlist(playlist: Path) -> None:
    try:
        text = playlist.read_text()
    except OSError:
        return
    if ENDLIST not in text:
        with playlist.open("a") as f:
            f.write(("" if text.endswith("\n") else "\n") + ENDLIST + "\n")


class HlsSets:
    """Every set this gateway has made, and the one being added to now.

    One per deployment (sets are a property of the output, not of an agent).
    ``on_failure(set, reason)`` is how a set that breaks partway gets reported
    to whoever asked for it; it must not raise.
    """

    def __init__(self, cfg: HlsConfig,
                 on_failure: Callable[[HlsSet, str], Awaitable[None]] | None = None) -> None:
        self.cfg = cfg
        self.on_failure = on_failure
        self.sets: dict[str, HlsSet] = {}
        self.current: HlsSet | None = None
        self._encoder: str | None = None
        self._watchers: set[asyncio.Task] = set()

    # --- lifecycle ------------------------------------------------------

    async def encoder(self) -> str:
        """``aac_at`` (AudioToolbox) when this ffmpeg has it, else ``aac``."""
        if self._encoder is None:
            try:
                proc = await asyncio.create_subprocess_exec(
                    str(self.cfg.ffmpeg_binary), "-hide_banner", "-encoders",
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
                out, _ = await proc.communicate()
                self._encoder = "aac_at" if re.search(rb"\baac_at\b", out) else "aac"
            except OSError:
                self._encoder = "aac"
        return self._encoder

    async def new_set(self, origin: Any = None) -> HlsSet:
        """Close the current set (the player plays out what it has) and start one."""
        if self.current is not None:
            await self.current.close()
        self.reap()
        sid = secrets.token_urlsafe(9)
        s = HlsSet(id=sid, dir=self.cfg.dir / sid, cfg=self.cfg, title=self.cfg.title,
                   origin=origin)
        await s._start(await self.encoder())
        self.sets[sid] = s
        self.current = s
        task = asyncio.create_task(self._watch(s))
        self._watchers.add(task)
        task.add_done_callback(self._watchers.discard)
        log.info("hls: set %s started", sid)
        return s

    def open_set(self) -> HlsSet | None:
        """The set an append may join: the current one, if it is still open."""
        s = self.current
        return s if s is not None and not s.closed else None

    def live(self, now: float | None = None) -> HlsSet | None:
        """The set worth reporting: open, or closed with audio left at the last beacon."""
        s = self.current
        if s is None:
            return None
        if not s.closed or (s.beacon is not None and s.left_s(now) > 0):
            return s
        return None

    async def fail(self, s: HlsSet, reason: str) -> None:
        await s._fail(reason)
        if self.on_failure is not None:
            try:
                await self.on_failure(s, reason)
            except Exception:
                log.exception("hls: could not report the failure of set %s", s.id)

    async def _watch(self, s: HlsSet) -> None:
        """Close an open set once it has been played out to near its end, or
        once nobody has been heard from for ``idle_close_s``.

        Deliberately NOT tracked as in-flight work: a set someone is listening
        to can stay open for an hour, and a restart must not wait for that.
        """
        while not s.closed:
            await asyncio.sleep(_WATCH_S)
            if s.closed or s.busy:
                continue
            now = time.time()
            if (head := s.playhead(now)) is not None and s.fed_s - head < self.cfg.close_margin_s:
                log.info("hls: set %s played out to within %.0f s; closing", s.id, s.fed_s - head)
                await s.close()
                break
            heard = s.beacon.at if s.beacon is not None else s.idle_since
            if now - max(heard, s.idle_since) > self.cfg.idle_close_s:
                log.info("hls: set %s idle for %.0f s; closing", s.id, now - heard)
                await s.close()
                break

    async def shutdown(self) -> None:
        """Close every open set, so none is left at a live edge by a restart."""
        for s in list(self.sets.values()):
            await s.close()
        for t in list(self._watchers):
            t.cancel()

    def start_reaper(self, every_s: float = 86400.0) -> asyncio.Task:
        """Reap now and then every *every_s*, so old sets go even when no new
        one is ever started (a new set reaps too). Removing a set's directory
        is what takes down its page: ``/hls/<id>/`` is a 404 without it."""
        async def loop() -> None:
            while True:
                try:
                    if n := self.reap():
                        log.info("hls: reaped %d set(s) older than %g days", n,
                                 self.cfg.keep_days)
                except Exception:
                    log.exception("hls: reaping failed")
                await asyncio.sleep(every_s)
        task = asyncio.create_task(loop(), name="hls-reaper")
        self._watchers.add(task)
        task.add_done_callback(self._watchers.discard)
        return task

    def recover(self) -> int:
        """At boot: end every set a previous process left open, and load every
        set back in as a closed one — a phone still playing one keeps sending
        beacons, and ``music_status`` should still be able to say where it is.
        The newest becomes ``current``. Returns how many had to be ended."""
        n = 0
        try:
            dirs = [d for d in self.cfg.dir.iterdir() if d.is_dir() and SET_ID.fullmatch(d.name)]
        except OSError:
            return 0
        newest: tuple[float, HlsSet] | None = None
        for d in dirs:
            pl = d / PLAYLIST
            try:
                if pl.exists() and ENDLIST not in pl.read_text():
                    _ensure_endlist(pl)
                    n += 1
                m = d / MANIFEST
                if not m.exists():
                    continue
                data = json.loads(m.read_text())
                if not data.get("closed"):
                    data["closed"] = True
                    m.write_text(json.dumps(data))
                s = HlsSet(id=d.name, dir=d, cfg=self.cfg, title=self.cfg.title,
                           created=d.stat().st_mtime, entries=list(data.get("entries") or ()),
                           fed_bytes=int(round(float(data.get("fed_s") or 0) * BYTES_PER_S)),
                           dropped=list(data.get("dropped") or ()), closed=True,
                           failed=data.get("failed"))
                self.sets[s.id] = s
                if newest is None or s.created > newest[0]:
                    newest = (s.created, s)
            except (OSError, ValueError, TypeError) as exc:
                log.warning("hls: could not recover %s: %s", d, exc)
        if newest is not None and self.current is None:
            self.current = newest[1]
        if n:
            log.info("hls: closed %d set(s) left open by the previous process", n)
        return n

    def reap(self) -> int:
        """Delete sets older than ``keep_days``, never the current one."""
        cutoff = time.time() - self.cfg.keep_days * 86400
        gone = 0
        try:
            dirs = list(self.cfg.dir.iterdir())
        except OSError:
            return 0
        for d in dirs:
            if not d.is_dir() or not SET_ID.fullmatch(d.name):
                continue
            if self.current is not None and d.name == self.current.id:
                continue
            try:
                if d.stat().st_mtime >= cutoff:
                    continue
                shutil.rmtree(d)
                self.sets.pop(d.name, None)
                gone += 1
            except OSError as exc:
                log.warning("hls: could not reap %s: %s", d, exc)
        return gone

    # --- serving --------------------------------------------------------

    def newest_id(self) -> str | None:
        if self.current is not None:
            return self.current.id
        try:
            dirs = [d for d in self.cfg.dir.iterdir()
                    if d.is_dir() and SET_ID.fullmatch(d.name) and (d / PLAYLIST).exists()]
        except OSError:
            return None
        return max(dirs, key=lambda d: d.stat().st_mtime).name if dirs else None

    def file(self, sid: str, name: str) -> Path | None:
        """The file to serve for ``/hls/<sid>/<name>``, or None (404)."""
        if not SET_ID.fullmatch(sid) or not SET_FILE.fullmatch(name):
            return None
        p = self.cfg.dir / sid / name
        return p if p.is_file() else None

    def beacon(self, sid: str, position_s: float, paused: bool) -> bool:
        s = self.sets.get(sid)
        if s is None:
            return False
        s.beacon = Beacon(position_s=position_s, paused=paused, at=time.time())
        return True


_SHARED: dict[Path, HlsSets] = {}


def shared(cfg: HlsConfig) -> HlsSets:
    """The one :class:`HlsSets` for this deployment's set directory.

    Sets belong to the output, not to an agent: every agent's music tools and
    the ingress must see the same current set, as every agent shares one mpv.
    """
    sets = _SHARED.get(cfg.dir)
    if sets is None:
        sets = _SHARED[cfg.dir] = HlsSets(cfg)
    return sets

def failure_reporter(agents_by_id: dict[str, Any]):
    """``on_failure`` for web-stream sets: a set that stops partway is told to
    the conversation that asked for it (its ``reply_to``), as an event turn —
    the same route an email reply or a finished download takes back."""
    from claw.channel.base import InboundMessage
    from claw.ingress import parse_reply_to

    async def report(s: Any, reason: str) -> None:
        origin = parse_reply_to(s.origin)
        if origin is None or origin["agent"] not in agents_by_id:
            log.warning("hls: set %s failed (%s) and has no conversation to report to",
                        s.id, reason)
            return
        mins = int(s.fed_s // 60)
        text = (f"[music] The web stream set stopped being rendered at {mins} min: "
                f"{reason}. What was already rendered still plays to the end; music_status "
                "says where it stops. Let the listener know, and offer to start it again.")
        await agents_by_id[origin["agent"]].handle_inbound(InboundMessage(
            peer_id=origin["peer"], sender_name="music", channel=origin["channel"],
            text=text, sender_id="music:hls", modality="event",
            session_key=origin["session"], is_event=True))
    return report
