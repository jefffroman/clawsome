"""Speech between the songs — rendering a DJ's links to WAV files.

A **link** sits between two tracks, so it is always both a back-announce and an
intro; only the head and the tail of a set are one-sided. It is queued as a
playlist entry of its own rather than mixed over the music, which is what makes
the whole-song rule structural: an entry cannot overlap another entry, so there
is nothing to enforce and no ducking to get wrong.

Three things happen here and nothing else. A Wyoming TTS server turns text
into a WAV (:mod:`claw.tts`), ffmpeg sets its level and matches the library's
format, and the result is measured to confirm it landed. No mpv, no playlist,
and no tool-shaped strings: what a refusal reads like is the caller's
business, the same way :class:`claw.music.Player` leaves that to
:mod:`claw.tools.music`.

**One link at a time.** Each link is its own request, so a clip is born paired
with its words — there is no batch whose output order has to be recovered —
and the caller can play the first link while the rest render. The voice is a
*name* on the server, whose profile carries everything about how it sounds;
the DJ can share the server that speaks an agent's replies and still sound
like someone else.

**Loudness: two axes, and only one of them is ours to assert.** A ``tanh``
soft-clip is available (``drive``, the same curve as the voice-gateway's
``loudness.apply_drive``, reached through ffmpeg so claw needs no numpy and no
second copy of it).

**``drive`` shapes the voice; it never moves its level.** Saturation makes
speech louder as well as denser, and those are two different decisions. The
level was chosen by ear with saturation off — links spliced between a dynamic
record, a mid one and a brickwalled one, and the voice was never buried — so a
saturated link is measured against the same text rendered flat, and the
difference is cut back off (:meth:`Announcer._level_match_db`). Measured on
the real chain — the same render finished at each drive, 1.2 to 2.0 — a
matched link lands within 0.2 LU of flat, with 2.5-5.4 dB *more* peak headroom.
It has to be the same render: TTS engines sample, so two renders of one line
differ by up to ~0.7 LU on their own, and comparing across them measures the
engine, not the match. Because the level is pinned, a ladder of drives compares only
what saturation does to the voice, which is the only question it should answer.

A flat TTS render typically measures ~-19 to -24 LUFS — quieter than a typical
record, since LUFS is how loud something sounds — and speech (~1.2 LU of
loudness range) is already flatter than any music it sits beside. An earlier version of
this note argued that a LUFS gap "is not level" in this collection. That was
wrong — see the collection's loudness note — and the level stands on the
listening, not on that argument.

**``target_lufs`` is the level lever**, and the only one: a link is cut or
raised to it on the finished clip, the raise bounded by the peak ceiling, never
limited. Unset, a link keeps the flat render's own level. Set, it replaces the
level-match — the target pins the level whatever the drive — and it evens out
the render-to-render spread as well.

What is asserted automatically is the axis entirely in our gift: a rendered
clip must not clip.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from claw import music_ingest
from claw.config import DjConfig
from claw.tts import TtsError, synthesize_to_wav

# Borrowed rather than declared again: two paths to the same subprocess helper
# is two things to keep in step, and the one that is wrong is always the one
# nobody is looking at. (Player borrows blueutil from the bluetooth block for
# the same reason.)
from claw.music import _exec

log = logging.getLogger(__name__)

# One line per link: a TTS model may treat a newline as a break between
# separately rendered segments, each picking its own pace.
_WHITESPACE = re.compile(r"\s+")


class RenderFailed(RuntimeError):
    """A link could not be rendered. The message is safe to show a human."""


@dataclass(frozen=True)
class Clip:
    """One rendered link, ready to be queued as a playlist entry."""
    path: Path
    text: str
    duration_s: float | None = None
    # Recorded, not asserted on: how loud a link should sit against music is an
    # ear question. Kept because comparing a ladder of drives, or noticing that
    # a voice has moved, needs a number rather than a memory of last time.
    lufs: float | None = None
    true_peak_dbfs: float | None = None


def _one_line(text: str) -> str:
    """Collapse a link to a single line. See ``_WHITESPACE`` for why."""
    return _WHITESPACE.sub(" ", text).strip()


class Announcer:
    """Renders links. Holds no state beyond its config; safe to build per call."""

    def __init__(self, cfg: DjConfig) -> None:
        self.cfg = cfg

    # --- identity -------------------------------------------------------

    def is_clip(self, path: str | Path | None) -> bool:
        """Whether *path* is one of our clips rather than a track.

        Path is the whole mechanism, deliberately — no metadata, no registry,
        nothing to keep in step. It is what lets the player recognise a link in
        a playlist it did not build: to report "the DJ is talking" instead of an
        unrecognised file, and to drop a trailing sign-off when a set is
        appended to rather than leaving a goodbye in the middle of an evening.
        """
        if not path:
            return False
        try:
            candidate = Path(path).resolve()
            root = self.cfg.render_dir.resolve()
        except OSError:
            return False
        return candidate.is_relative_to(root)

    # --- rendering ------------------------------------------------------

    def new_session(self) -> Path:
        """A directory per set. The suffix is not decoration — two sets can
        start inside the same second, and a collision would have one overwrite
        the other's clips while both were queued."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = self.cfg.render_dir / f"{stamp}-{uuid4().hex[:6]}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    async def render_one(self, text: str, voice: str, session: Path, n: int, *,
                         timeout: float | None = None) -> Clip:
        """Render one link in *voice* into *session* as ``NN.wav``.

        Raises :class:`RenderFailed` and leaves nothing behind. What a failed
        link costs is the caller's call: a missing sentence is never a wrong
        one, so a set can play on without it.

        *timeout* is the caller's — how long this link may take before it is
        no longer worth waiting for; None is the configured
        ``render_timeout_s``.
        """
        text = _one_line(text)
        if not text:
            raise RenderFailed("a link that says nothing should be left out of the run sheet")
        raw = session / f"{n:02d}.raw.wav"
        dst = session / f"{n:02d}.wav"
        try:
            await synthesize_to_wav(self.cfg.tts_uri, text, voice, raw,
                                    timeout=timeout or self.cfg.render_timeout_s)
            return await self._finish(raw, dst, text)
        except RenderFailed:
            dst.unlink(missing_ok=True)
            raise
        except TtsError as exc:
            raise RenderFailed(str(exc)) from exc
        except Exception as exc:
            dst.unlink(missing_ok=True)
            raise RenderFailed(f"could not render the link: {exc}") from exc
        finally:
            raw.unlink(missing_ok=True)

    async def _finish(self, src: Path, dst: Path, text: str) -> Clip:
        """Saturate, set the level, pad, match the library's format, then measure."""
        filters = []
        gain = 0.0
        if self.cfg.drive > 1.0:
            # Only when actually asked for. ffmpeg's asoftclip at param=1.0 is
            # NOT a passthrough — it still applies the tanh curve, measured at
            # -0.4 LU and 2.4 dB off the peaks. The voice-gateway's apply_drive
            # returns early below unity; this filter has no such courtesy, so
            # "off" has to mean "not in the chain".
            filters.append(f"asoftclip=type=tanh:param={self.cfg.drive:g}")
        if self.cfg.target_lufs is not None:
            # A target pins the level outright, so there is nothing for the
            # flat level-match to protect.
            gain = await self._target_gain_db(src, dst, filters)
        elif filters:
            gain = await self._level_match_db(src, dst, filters[0])
        if round(gain, 2):
            filters.append(f"volume={gain:.2f}dB")
        if self.cfg.pad_ms:
            # Breathing room on either side of the cut into music. NOT ducking,
            # which was considered and rejected: this moves nothing's level.
            filters.append(f"adelay=all=1:delays={self.cfg.pad_ms}")
            filters.append(f"apad=pad_dur={self.cfg.pad_ms / 1000:g}")
        argv = ["-y", "-loglevel", "error", "-i", src]
        if filters:
            argv += ["-af", ",".join(filters)]
        argv += ["-ar", self.cfg.sample_rate, "-ac", self.cfg.channels, dst]
        rc, out, err = await _exec(music_ingest.FFMPEG, argv, timeout=60.0)
        if rc != 0 or not dst.is_file():
            raise RenderFailed(f"ffmpeg failed ({rc}): {err or out or 'no output'}")

        # Both are pure ffmpeg wall-clock, so they belong on a thread — the same
        # reason the collection sweep measures on a thread pool.
        measured, probed = await asyncio.gather(
            asyncio.to_thread(music_ingest.measure, dst),
            asyncio.to_thread(music_ingest.probe, dst),
        )
        clip = Clip(
            path=dst, text=text, duration_s=probed.get("duration_s"),
            lufs=measured.get("lufs"), true_peak_dbfs=measured.get("true_peak_dbfs"),
        )
        self._check_peak(clip)
        return clip

    async def _level_match_db(self, src: Path, dst: Path, soften: str) -> float:
        """The cut that puts a saturated link back at its flat loudness.

        Saturation changes two things at once — how the voice sounds and how
        loud it is — and only the first is what ``drive`` is for. The level was
        chosen with it off; raising it would quietly move the voice against the
        music. So the same text is measured flat and saturated, and the
        difference comes back off. Saturation only ever adds loudness, so this
        is always a cut and can never clip; it lowers the peaks further still.

        Measured in the source's own format: channel count and rate change a
        LUFS reading, but by the same amount for both, so the difference holds
        once the final chain upmixes and resamples. Unmeasurable returns 0 and
        says so — the link then plays saturated at the louder level, which is
        worth a warning and not worth losing the set over.
        """
        probe = dst.with_name(dst.stem + ".level-probe.wav")
        try:
            rc, out, err = await _exec(
                music_ingest.FFMPEG,
                ["-y", "-loglevel", "error", "-i", src, "-af", soften, probe],
                timeout=60.0,
            )
            if rc != 0 or not probe.is_file():
                raise RenderFailed(f"ffmpeg failed ({rc}): {err or out or 'no output'}")
            flat, saturated = await asyncio.gather(
                asyncio.to_thread(music_ingest.measure, src),
                asyncio.to_thread(music_ingest.measure, probe),
            )
        finally:
            probe.unlink(missing_ok=True)
        if flat.get("lufs") is None or saturated.get("lufs") is None:
            log.warning("dj: could not measure %s flat and saturated; queuing it "
                        "un-matched, so it will play louder than the flat level", dst.name)
            return 0.0
        return min(0.0, flat["lufs"] - saturated["lufs"])

    async def _target_gain_db(self, src: Path, dst: Path, timbre: list[str]) -> float:
        """The gain that puts a link at ``target_lufs``, bounded by its peak.

        The music's rule (:func:`claw.music.gain_db`): a louder link is cut to
        the target, a quieter one raised toward it only until its true peak
        reaches ``max_true_peak_dbfs``. Going further would need a limiter,
        which changes the voice rather than its level.

        Measured on a probe in the FINAL format, not the source's: this is an
        absolute reading, and upmixing the render's mono to the library's stereo
        can move it — unlike the level-match, which compares two readings in
        the same format and so is immune. Everything after the probe is linear
        (gain, silence), so the clip lands where the probe says. Unmeasurable
        returns 0 and says so: the link plays at its render level.
        """
        probe = dst.with_name(dst.stem + ".level-probe.wav")
        try:
            argv = ["-y", "-loglevel", "error", "-i", src]
            if timbre:
                argv += ["-af", ",".join(timbre)]
            argv += ["-ar", self.cfg.sample_rate, "-ac", self.cfg.channels, probe]
            rc, out, err = await _exec(music_ingest.FFMPEG, argv, timeout=60.0)
            if rc != 0 or not probe.is_file():
                raise RenderFailed(f"ffmpeg failed ({rc}): {err or out or 'no output'}")
            got = await asyncio.to_thread(music_ingest.measure, probe)
        finally:
            probe.unlink(missing_ok=True)
        lufs, peak = got.get("lufs"), got.get("true_peak_dbfs")
        if lufs is None or peak is None:
            log.warning("dj: could not measure %s; queuing it at its render level, "
                        "not at %g LUFS", dst.name, self.cfg.target_lufs)
            return 0.0
        want = self.cfg.target_lufs - lufs
        if want <= 0:
            return want
        return max(0.0, min(want, self.cfg.max_true_peak_dbfs - peak))

    def _check_peak(self, clip: Clip) -> None:
        """Warn when a clip is hotter than it should be. Peak, not loudness.

        The only loudness assertion made here, deliberately. Where a link
        should sit against a record is decided by ear; a true peak above the
        ceiling is unambiguous, and the plausible way to cause it is raising
        ``drive`` and not listening for what it cost.

        Warns rather than refuses: a hot clip is still a clip, and losing a set
        over a decibel would be a worse failure than the one being reported.
        """
        if clip.true_peak_dbfs is None:
            log.warning("dj: could not measure %s; queuing it unverified", clip.path.name)
            return
        if clip.true_peak_dbfs > self.cfg.max_true_peak_dbfs:
            log.warning(
                "dj: %s peaks at %+.1f dBFS, above the %+.1f ceiling, at drive %g "
                "(%.1f LUFS) — back the drive off rather than living with it",
                clip.path.name, clip.true_peak_dbfs, self.cfg.max_true_peak_dbfs,
                self.cfg.drive, clip.lufs if clip.lufs is not None else float("nan"),
            )

    # --- housekeeping ---------------------------------------------------

    def reap(self) -> int:
        """Delete abandoned sessions. Returns how many went.

        **By age only.** A queue that was replaced leaves its clips behind and
        nothing will ever come for them, but a queue that is still *playing*
        holds paths into a session that looks equally idle from here — so
        clearing "everything but the current set" would delete links out from
        under a live playlist. Age is the one signal that cannot get that wrong:
        the queue is capped at 200 tracks, around thirteen hours of music,
        comfortably inside the default day.
        """
        cutoff = time.time() - self.cfg.keep_hours * 3600
        gone = 0
        try:
            sessions = list(self.cfg.render_dir.iterdir())
        except OSError:
            return 0
        for session in sessions:
            try:
                if not session.is_dir() or session.stat().st_mtime >= cutoff:
                    continue
                shutil.rmtree(session)
                gone += 1
            except OSError as exc:
                # Housekeeping must never be the reason a set does not play.
                log.warning("dj: could not reap %s: %s", session, exc)
        if gone:
            log.info("dj: reaped %d abandoned session(s) from %s", gone, self.cfg.render_dir)
        return gone
