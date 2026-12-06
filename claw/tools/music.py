"""The ``music_*`` tool family: play the local library on a named speaker.

One idea across the family — **the agent names a thing, never a device**. It asks for
``exodus`` on ``room-a``; it never sees a file path, a CoreAudio device
string, or a MAC address. All three exist, and all three are things a model
would otherwise have to guess at, mistype, or quote correctly on a shell line.

The tool descriptions are generated from config, so the ids they list are the
ids that actually exist. That is the half of the surface that must not drift,
which is why the companion skill is a guide to *taste* — when to play an album
in order, when to build a set — and deliberately restates none of it.

Refusals are load-bearing. When a speaker cannot be woken the tool says which
one and why, plays nothing, and switches nothing: quietly falling back to
another room turns "the speaker is off" into "why is the kitchen shouting".
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

from claw.activity import ACTIVITY
from claw.config import MusicConfig, MusicOutput
from claw.coreaudio import CoreAudioError
from claw import music_db
import json
import random
import time
import re
from datetime import datetime, timedelta, timezone

from claw.music import (
    Hit, MpvUnavailable, Player, SearchResult, Track, _fold, album_gain_db,
    entry_gains, is_furniture, is_handle, render_skip, shuffled,
)
from claw.runctx import current_sid
from claw.tools.base import Tool

if TYPE_CHECKING:
    from claw.hls import HlsSet, HlsSets

log = logging.getLogger(__name__)

ACTIONS: tuple[str, ...] = ("pause", "resume", "next", "stop", "volume")

# What the model is told it may set, per level. Reads from the schema so the
# message cannot drift from what curate() will actually accept.
_SCOPE_FIELDS = {
    "track": music_db.TRACK_CURATABLE,
    "album": music_db.ALBUM_CURATABLE,
    "artist": music_db.ARTIST_CURATABLE,
}

# A queue is a listening session, not the whole collection. Loading thousands of
# entries costs mpv nothing to hold but makes every status read and every
# "what's on" answer useless, and nobody has ever wanted track 900.
MAX_QUEUE = 200

_DOWN = (
    "error: the music player is not running — it is a separate service "
    "holding mpv open, and nothing can be played until it is back. Report that rather "
    "than retrying."
)


def _hms(seconds: Any) -> str:
    try:
        total = int(float(seconds))
    except (TypeError, ValueError):
        return "?"
    if total >= 3600:
        return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"
    return f"{total // 60}:{total % 60:02d}"


# How many rows of each kind a search shows. A display limit, not a filter —
# whenever one is hit the reply states the true total.
SEARCH_SHOW = {"artists": 20, "albums": 30, "tracks": 40}

# Candidate pools are drawn at random so asking twice offers a different one.
# Module-level so a test can seed it.
_RNG = random.Random()


# How many log entries music_history shows by default, and at most.
HISTORY_DEFAULT = 20
HISTORY_MAX = 200


def _zone(name: str | None):
    from zoneinfo import ZoneInfo
    try:
        return ZoneInfo(name) if name else timezone.utc
    except Exception:
        return timezone.utc


# How far a DJ set's music may run from the `minutes` it was asked for before it
# is sent back. Checked after resolving and before rendering, so a miss costs
# milliseconds rather than a wasted synthesis.
DJ_MINUTES_TOLERANCE = 0.10

# A link after a set's opening renders while the set's earlier music plays, so
# its timeout is that music's running time, less this margin for its finishing
# pass and the append — and never less than render_timeout_s.
DJ_LINK_MARGIN_S = 5.0


@dataclass
class DjProgress:
    """A DJ set whose later links are still rendering — for music_status.

    Kept per player socket, not per agent: every caller shares one mpv, so a
    set started by one agent is what another one hears.
    """
    set_id: str
    voice: str
    pending: int
    dropped: list[str] = field(default_factory=list)
    done: bool = False
    stopped: bool = False
    task: asyncio.Task | None = None


_DJ_SETS: dict[str, DjProgress] = {}
# The output each session last played to (session id -> output id), for a play
# that names none while nothing is playing. In memory: lost on restart, after
# which the configured default applies.
_LAST_OUTPUT: dict[str, str] = {}
# Strong references: the event loop holds only weak ones to running tasks.
_DJ_TASKS: set[asyncio.Task] = set()

_BAD_HANDLE = (
    "error: no such handle {h}. Handles come from music_search and "
    "music_candidates, and change only if a file is renamed — search again."
)


def _ago(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        then = datetime.fromisoformat(iso)
    except ValueError:
        return ""
    secs = (datetime.now(timezone.utc) - then).total_seconds()
    if secs < 3600:
        return f"{max(1, int(secs // 60))}m ago"
    if secs < 86400:
        return f"{int(secs // 3600)}h ago"
    return f"{int(secs // 86400)}d ago"


# A list row shows each level's note cut to this; the full text is one call
# away — music_search with the handle.
NOTE_ROW_CHARS = 90


def _note(t: Track, levels: tuple[str, ...] = ("track", "album", "artist")) -> str:
    """Every applicable note, lowest level first, each labelled and cut short.

    Notes add up across levels, so a row shows all of them rather than one.
    """
    out = ""
    for lvl, text in t.notes_by_level:
        if lvl in levels:
            short = text if len(text) <= NOTE_ROW_CHARS else text[:NOTE_ROW_CHARS - 3] + "..."
            out += f" · note ({lvl}): {short}"
    return out


def _filter_words(f: dict[str, Any]) -> str:
    bits = []
    if f.get("genre"): bits.append(f"genre {f['genre']}")
    if f.get("mood"): bits.append(f"mood {f['mood']}")
    if f.get("energy"): bits.append("energy %d-%d" % f["energy"])
    return " + ".join(bits) or "no filter"


def _describe(outputs: Sequence[MusicOutput]) -> str:
    return ", ".join(
        f"'{o.id}' ({o.name}){' — the default' if o.default else ''}"
        + (" — not a speaker: the set is rendered as a web stream, played in a browser "
           "on any device (a phone, say) from a link" if o.kind == "hls" else "")
        for o in outputs
    ) or "none configured"


_HLS_NO_VOLUME = ("refused: {name} has no volume here — the listening device's own volume "
                  "is the control. Nothing was queued.")


def build_music_tools(
    cfg: MusicConfig, blueutil: Path, agent_id: str, tz: str | None = None,
    *, reply_to: Callable[[], str | None] | None = None,
    hls_sets: "HlsSets | None" = None,
) -> dict[str, Tool]:
    """Build the ``music_*`` family for one agent.

    ``agent_id`` is recorded as the author of every curation edit, so the
    audit log says who formed the opinion rather than just that someone did.
    ``tz`` is the deployment's display timezone (``Config.tz``); the log itself
    stays in UTC.

    ``hls_sets`` is the deployment's one :class:`claw.hls.HlsSets` — given
    only in the gateway, which outlives a set. Without it (the CLI) an ``hls``
    output is refused: a set fed by a process that is about to exit would stop
    a few minutes in. ``reply_to`` returns the current conversation's return
    address, so a set that fails partway is reported where it was asked for.
    """
    player = Player(cfg, blueutil)
    output_list = _describe(cfg.outputs)
    speaker_list = _describe(cfg.speakers)
    hls_out = cfg.hls_output

    async def _resolve_output(requested: str | None) -> MusicOutput | str:
        """Pick the output for a play. Returns an error string rather than raising.

        With none named, prefer whatever is playing now over the configured
        default: a follow-up request during a listening session means *more of
        this, here*, and jumping rooms mid-session because an argument was
        omitted is the kind of surprise that makes an agent feel unsafe to use.

        1. Exactly one place playing (a speaker: mpv neither idle nor paused;
           the phone: a fresh beacon, not paused) — there.
        2. Both playing — this session's last-used output, else the speaker.
        3. Nothing playing — this session's last-used output, else the default.
        """
        if requested:
            if (found := cfg.by_id(requested.strip())) is None:
                return f"error: no output called {requested!r}. Configured: {output_list}"
            if found.kind == "hls" and hls_sets is None:
                return (f"refused: {found.name} is rendered by the gateway, and only "
                        "the agent can start a set there. Nothing was queued.")
            return found
        speaker: MusicOutput | None = None
        try:
            st = await player.status()
            if st.get("path") and not st.get("pause"):
                speaker = st.get("output")
        except MpvUnavailable:
            pass
        phone = hls_out if (hls_out is not None and hls_sets is not None
                            and (live := hls_sets.live()) is not None
                            and live.listening()) else None
        last = cfg.by_id(_LAST_OUTPUT.get(current_sid.get(), ""))
        if last is not None and last.kind == "hls" and hls_sets is None:
            last = None
        if speaker is not None and phone is not None:
            return last if last in (speaker, phone) else speaker
        if speaker is not None or phone is not None:
            return speaker or phone
        if last is not None:
            return last
        if (fallback := cfg.default_output) is None:
            return f"error: no default output is configured. Name one: {output_list}"
        return fallback

    async def _resolve_speaker(requested: str | None) -> MusicOutput | str:
        """The speaker for a volume change: the named one, else wherever mpv is
        routed (playing or not), else the default. Never the phone."""
        if requested:
            if (found := cfg.by_id(requested.strip())) is None:
                return f"error: no output called {requested!r}. Speakers: {speaker_list}"
            if found.kind != "speaker":
                return (f"error: {found.name} has no volume here — the listening device's own "
                        "volume is the control. Nothing was changed.")
            return found
        try:
            current = (await player.status()).get("output")
        except MpvUnavailable:
            current = None
        if current is not None:
            return current
        if (fallback := cfg.default_output) is None:
            return f"error: no default output is configured. Name one: {speaker_list}"
        return fallback

    # --- the web stream (hls) --------------------------------------------------

    def _hls_meta(item: Any) -> dict[str, Any]:
        if isinstance(item, Track):
            return {"path": item.path, "kind": "track", "title": item.title,
                    "artist": item.artist, "album": item.album, "handle": item.handle,
                    "planned_s": item.duration_s or 0}
        return {"path": item.path, "kind": "link", "text": getattr(item, "text", "")}

    async def _hls_target(append: bool) -> tuple["HlsSet", str]:
        """The set to feed, and how the reply should name it."""
        assert hls_sets is not None
        if append and (s := hls_sets.open_set()) is not None:
            if s.dj_task is not None and not s.dj_task.done():
                # Its later links are still rendering; land after them.
                await asyncio.wait({s.dj_task}, timeout=cfg.dj.render_timeout_s * max(
                    1, s.pending_links))
            return s, "same"
        origin = reply_to() if reply_to is not None else None
        s = await hls_sets.new_set(origin=origin)
        return s, ("restarted" if append else "new")

    async def _hls_feed(s: "HlsSet", items: Sequence[Any], gains: Sequence[float]) -> None:
        """Feed one batch; report a failure partway to whoever asked."""
        assert hls_sets is not None
        from claw.hls import HlsFailed
        try:
            await s.feed(items, gains, _hls_meta)
        except HlsFailed as exc:
            await hls_sets.fail(s, str(exc))
        except Exception as exc:
            log.exception("hls: set %s: feeding failed", s.id)
            await hls_sets.fail(s, f"rendering failed ({exc.__class__.__name__})")

    def _hls_start(s: "HlsSet", items: Sequence[Any], gains: Sequence[float]) -> asyncio.Task:
        s.planned_s += sum((t.duration_s or 0) for t in items if isinstance(t, Track))
        task = ACTIVITY.track_task(asyncio.create_task(_hls_feed(s, items, gains)),
                                   "hls", "*", f"web stream {s.id}: rendering")
        _DJ_TASKS.add(task)
        task.add_done_callback(_DJ_TASKS.discard)
        return task

    async def _hls_ready(s: "HlsSet", how: str) -> str:
        """The reply's tail: the link, once the set can be played (or why not)."""
        if how == "same":
            return (f" — added to the set already on {hls_out.name}; same link ({s.url()}), "
                    "nothing to resend")
        if not await s.wait_ready():
            return (f" — but the set could not be started: {s.failed or 'no audio was written'}. "
                    "Nothing will play.")
        again = (" The previous set had already finished, so this is a new one with a new link."
                 if how == "restarted" else "")
        return (f". It plays in a browser from this link, on a phone or any device — give "
                f"it to the listener: {s.url()} . The listening device's own controls (the "
                "page, lock screen, headset, car) run it; pause, skip "
                f"and volume here do not reach it.{again}")

    def _filters(args: dict[str, Any]) -> dict[str, Any]:
        lo, hi = args.get("energy_min"), args.get("energy_max")
        return {
            "genre": (args.get("genre") or "").strip() or None,
            "mood": (args.get("mood") or "").strip() or None,
            "energy": (int(lo or 1), int(hi or 5)) if (lo or hi) else None,
        }

    def _level_arg(v: Any) -> tuple[bool, int] | None:
        """Parse a volume value: (relative, n), or None if it is not one.

        An integer (or a whole float) is absolute. A string is ``"N"`` —
        absolute — or ``"+N"`` / ``"-N"``, a change from the current level. A
        bare negative integer is NOT read as a change: the sign has to be
        written, so -10 cannot be a typo for 10 that turns the room down."""
        if isinstance(v, bool):
            return None
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        if isinstance(v, int):
            return (False, v)
        if isinstance(v, str) and (m := re.fullmatch(r"\s*([+-]?)(\d+)\s*", v)):
            n = int(m.group(2))
            return (True, -n if m.group(1) == "-" else n) if m.group(1) else (False, n)
        return None

    def _volume(args: dict[str, Any], nothing: str = "Nothing was queued.") -> int | None | str:
        """A play's volume: absolute 0-100, None when not given, or an error
        string ending in *nothing* — what the refusal left undone."""
        v = args.get("volume")
        if v is None:
            return None
        got = _level_arg(v)
        if got is not None and got[0]:
            return (f"error: a play takes an absolute volume, 0-100 (got {v!r}). To "
                    "change the level of what is on by an amount, use music_control's "
                    f"volume action. {nothing}")
        if got is None or not 0 <= got[1] <= 100:
            return f"error: volume is a whole number 0-100 (got {v!r}). {nothing}"
        return got[1]

    async def _route(chosen: MusicOutput, append: bool, volume: int | None) -> str | None:
        """Route to *chosen* and set its volume — or, when appending, leave the
        routing alone and apply an asked-for volume to wherever music already is.
        Returns a refusal string, or None."""
        if not append:
            if (refusal := await player.ensure_output(chosen, volume)) is not None:
                return f"refused: {refusal}"
            return None
        if volume is None:
            return None
        here = await player.current_output()
        if here is None:
            return ("refused: nothing is routed to a configured speaker, so there is "
                    "no volume to set — play without append. Nothing was queued.")
        try:
            await player.set_volume(here, volume)
        except CoreAudioError as exc:
            return f"refused: could not set {here.name} to volume {volume}: {exc}. Nothing was queued."
        return None

    async def _level(chosen: MusicOutput, append: bool, volume: int | None) -> str:
        """The reply's volume clause: what the device is at now — and, when no
        volume was asked for and it is not at its configured one, why not."""
        where = (await player.current_output() if append else chosen) or chosen
        got = await player.volume_of(where)
        if got is None:
            return ", volume unknown"
        want = where.device_volume
        if volume is not None or want is None or got == want:
            return f", at volume {got}"
        if append:
            # Append does not route, so nothing tried to restore it — most
            # likely someone set this level on purpose. Neutral, not a fault.
            return f", at volume {got} (a new queue play without a volume restores {want})"
        return f", at volume {got} — not its configured {want}: setting it failed (see the log)"

    async def _play(args: dict[str, Any]) -> str:
        if args.get("handles"):
            return await _play_handles(args)
        query = (args.get("query") or "").strip()
        filters = _filters(args)
        if not query and not any(filters.values()):
            return (
                "error: say what to play — a query (artist, album or song), or "
                "at least one of genre / mood / energy_min / energy_max"
            )
        want_album = bool(args.get("album"))
        append = bool(args.get("append"))
        root = cfg.library_root
        if isinstance(volume := _volume(args), str):
            return volume

        chosen = await _resolve_output(args.get("output"))
        if isinstance(chosen, str):
            return chosen

        if query:
            tracks, kind, label = player.library.resolve(root, query, album=want_album)
            if tracks and any(filters.values()):
                keep = set(player.library.select(root, limit=10**6, **filters))
                narrowed = [t for t in tracks if t in keep]
                if not narrowed:
                    return (
                        f"{label or query} is in the library, but nothing in it matches "
                        f"{_filter_words(filters)}. Play it unfiltered, or drop the filter — "
                        "do not quietly substitute a different artist."
                    )
                tracks, kind = narrowed, "selection" if len(narrowed) < len(tracks) else kind
        else:
            tracks = player.library.select(root, **filters)
            kind, label = "selection", _filter_words(filters)

        if not tracks and is_handle(query):
            return _BAD_HANDLE.format(h=query)
        if not tracks:
            total, artists, albums = player.library.stats(root)
            return (
                f"nothing in the library matches {query or _filter_words(filters)}. "
                f"It holds {total} tracks by {artists} artists across {albums} albums — "
                "it is one person's collection, not a streaming catalogue, so a "
                "miss usually means it genuinely is not here. Say so rather than "
                "guessing at a near-miss."
            )

        # An album was sequenced on purpose; anything else is a pile of songs.
        # An explicit shuffle argument overrides either way — except where the
        # record itself is marked never_shuffle, which is curation saying so.
        shuffle = args.get("shuffle")
        if shuffle is None:
            shuffle = kind != "album"
        pinned = kind == "album" and any(t.never_shuffle for t in tracks)
        if pinned:
            shuffle = False
        if shuffle:
            # Codas, segues and spoken intros belong to a running order. In a
            # shuffle they are a dead half-minute; in album order they are the
            # joins, so this only ever applies here.
            tracks = player.library.drop_furniture(root, tracks, cfg.loudness)
        queue = (shuffled(tracks) if shuffle else list(tracks))[:MAX_QUEUE]

        if chosen.kind == "hls":
            if volume is not None:
                return _HLS_NO_VOLUME.format(name=chosen.name)
            s, how = await _hls_target(append)
            _hls_start(s, queue, entry_gains(queue, cfg.loudness,
                                             album_gain=(kind == "album" and not shuffle)))
            level = await _hls_ready(s, how)
        else:
            if append:
                await _await_dj_set()
            try:
                if (refusal := await _route(chosen, append, volume)) is not None:
                    return refusal
                await player.play(queue, append=append,
                                  album_gain=(kind == "album" and not shuffle))
                level = await _level(chosen, append, volume)
            except MpvUnavailable:
                return _DOWN
        _remember(queue, chosen)

        verb = "queued" if append else "playing"
        how = "shuffled" if shuffle else "in order"
        head = queue[0].full_label()
        what = (f"the album {label}" if kind == "album"
                else label if kind in ("artist", "selection") else head)
        note = " (marked never-shuffle, so in order)" if pinned else ""
        return (
            f"{verb} {what} on {chosen.name} — {len(queue)} track"
            f"{'s' if len(queue) != 1 else ''} {how}{note}"
            + ("" if append else f", starting with {head}") + level
        )

    async def _play_handles(args: dict[str, Any]) -> str:
        """A set chosen by the caller: exactly these, in exactly this order.

        All or nothing. One bad handle refuses the whole set, because the
        caller chose an order and a set with a hole in it is a different set.
        Nothing is dropped as an interlude either — every entry was picked.
        """
        handles = [str(h).strip() for h in args["handles"] if str(h).strip()]
        if (args.get("query") or "").strip() or any(_filters(args).values()):
            return "error: pass handles OR a query/filters, not both"
        root = cfg.library_root
        queue: list[Track] = []
        bad, whole_artist = [], []
        for h in handles:
            if h.startswith("ar:"):
                whole_artist.append(h)
                continue
            got, _, _ = player.library.by_handle(root, h)
            if not got:
                bad.append(h)
            queue.extend(got)
        if whole_artist:
            return (f"error: {', '.join(whole_artist)} is a whole artist, not a pick — "
                    "play it as the query instead. Nothing was queued.")
        if bad:
            return (f"error: no such handle(s): {', '.join(bad)}. Handles come from "
                    "music_search and music_candidates. Nothing was queued.")
        if args.get("shuffle"):
            queue = shuffled(queue)
        queue = queue[:MAX_QUEUE]
        append = bool(args.get("append"))
        if isinstance(volume := _volume(args), str):
            return volume
        chosen = await _resolve_output(args.get("output"))
        if isinstance(chosen, str):
            return chosen
        if chosen.kind == "hls":
            if volume is not None:
                return _HLS_NO_VOLUME.format(name=chosen.name)
            s, how = await _hls_target(append)
            _hls_start(s, queue, entry_gains(queue, cfg.loudness))
            level = await _hls_ready(s, how)
        else:
            if append:
                await _await_dj_set()
            try:
                if (refusal := await _route(chosen, append, volume)) is not None:
                    return refusal
                await player.play(queue, append=append)
                level = await _level(chosen, append, volume)
            except MpvUnavailable:
                return _DOWN
        _remember(queue, chosen)
        secs = sum(t.duration_s or 0 for t in queue)
        verb = "queued" if append else "playing"
        how = "shuffled" if args.get("shuffle") else "in your order"
        return (f"{verb} {len(queue)} track{'s' if len(queue) != 1 else ''} on {chosen.name}, "
                f"{how}, {_hms(secs)}" + ("" if append else f", starting with {queue[0].full_label()}")
                + level)

    async def _candidates(args: dict[str, Any]) -> str:
        c = cfg.candidates
        root = cfg.library_root
        library = player.library.tracks(root)

        def words(key: str) -> list[str]:
            return [w.strip() for w in str(args.get(key) or "").split(",") if w.strip()]

        genres = [_fold(g) for g in words("genre")]
        artists: set[str] = set()
        for a in words("artist"):
            got, kind, name = (player.library.by_handle(root, a) if is_handle(a)
                               else player.library.resolve_artist(root, a))
            if kind != "artist":
                return (f"error: no artist matching {a!r} in the library — music_search "
                        "shows what is there. Nothing was filtered on a guess.")
            artists.add(name)
        lo, hi = args.get("year_min"), args.get("year_max")
        years = (int(lo or 0), int(hi or 9999)) if (lo or hi) else None
        f = _filters(args)
        mood = _fold(f["mood"]) if f["mood"] else None

        matched = [
            t for t in library
            if (not genres or (t.genre and any(g in _fold(t.genre) for g in genres)))
            and (not artists or t.artist in artists)
            and (not years or (t.year is not None and years[0] <= t.year <= years[1]))
            and (not mood or any(mood in _fold(w) for w in t.mood))
            and (not f["energy"] or (t.energy is not None
                                     and f["energy"][0] <= t.energy <= f["energy"][1]))
        ]
        asked = []
        if genres: asked.append("genre " + " or ".join(repr(g) for g in words("genre")))
        if artists: asked.append("artist " + " or ".join(sorted(artists)))
        if years: asked.append(f"years {years[0]}-{years[1]}")
        if mood: asked.append(f"mood {f['mood']!r}")
        if f["energy"]: asked.append("energy %d-%d" % f["energy"])
        source = " + ".join(asked) or "the whole library"
        if not matched:
            return (f"nothing matches {source} — music_search shows what the library "
                    "holds. (Mood and energy only match what somebody has curated.)")

        # The exclusions — each one config, each one counted in the reply.
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=c.fresh_hours)).isoformat()
        queued = {root / k: v for k, v in _last_queued().items()}
        skip_genres = {_fold(g) for g in c.exclude_genres
                       if not any(q in _fold(g) for q in genres)}   # asking for one overrides
        means = player.library.album_means(root)
        counts = {"recent": 0, "interlude": 0, "genre": 0, "no duration": 0}
        eligible = []
        for t in matched:
            if queued.get(t.path, "") > cutoff:
                counts["recent"] += 1
            elif is_furniture(t, means.get((t.artist, t.album)), cfg.loudness):
                counts["interlude"] += 1
            elif t.genre and _fold(t.genre) in skip_genres:
                counts["genre"] += 1
            elif not t.duration_s:
                counts["no duration"] += 1
            else:
                eligible.append(t)

        limit = args.get("limit")
        minutes = float(args.get("minutes") or c.default_minutes)
        want_s = None if limit else minutes * 60 * c.pool_factor
        cap = min(int(limit), c.max_tracks) if limit else c.max_tracks
        # A uniform sample, in random order: each eligible track equally likely,
        # so each artist comes up in its share of what the request matched.
        # Choosing — fresh or not, which artists — is the agent's, from the
        # dates on each line; the tool keeps no preference of its own.
        drawn = list(eligible)
        _RNG.shuffle(drawn)
        pool: list[Track] = []
        secs = 0.0
        for t in drawn:
            if len(pool) >= cap or (want_s is not None and secs >= want_s):
                break
            pool.append(t)
            secs += t.duration_s or 0

        dropped = [f"{n} {what}" for what, n in (
            ("queued in the last %gh" % c.fresh_hours, counts["recent"]),
            ("interlude" if counts["interlude"] == 1 else "interludes", counts["interlude"]),
            (f"in excluded genres ({', '.join(c.exclude_genres)})", counts["genre"]),
            ("with no duration", counts["no duration"]),
        ) if n]
        head = (f"candidates from {source}: {len(matched)} tracks matched"
                + (f"; left out {', '.join(dropped)}" if dropped else "; nothing left out")
                + ".")
        if not pool:
            return head + " Nothing is left to offer — music_search shows everything, unfiltered."
        n_artists = len({t.artist for t in pool})
        n_albums = len({t.album_id for t in pool})
        size = (f"pool of {len(pool)} tracks, {_hms(secs)}, from {n_artists} artist"
                f"{'s' if n_artists != 1 else ''} and {n_albums} record{'s' if n_albums != 1 else ''}")
        if want_s is not None:
            short = secs < minutes * 60
            size += (f" — for a set of about {minutes:g} min"
                     + (f"; that is ALL that is eligible, less than the {minutes:g} min asked"
                        if short else ""))
        lines = [head, size + ".",
                 "Choose by taste, in your order, and play them with music_play(handles=[...]). "
                 "For whether something specific is in the library, use music_search."]
        # In the order drawn: grouping by artist put a narrow crate's eight
        # tracks per artist on consecutive lines, and sets came back as
        # same-artist pairs taken from neighbouring lines.
        #
        # A record's and an artist's last queue is read across the whole
        # library, not this crate: the crate has already dropped what played
        # today, so judged from it alone an artist heard this morning looks
        # unheard.
        artist_last: dict[str, str] = {}
        album_last: dict[Any, str] = {}
        for t in library:
            q = queued.get(t.path, "")
            if q > artist_last.get(t.artist, ""):
                artist_last[t.artist] = q
            if q > album_last.get(t.album_id, ""):
                album_last[t.album_id] = q
        for t in pool:
            where = ", ".join(str(x) for x in (t.album, t.year) if x)
            extra = ""
            if t.mood:
                extra += f" · mood: {', '.join(t.mood)}"
            if t.energy is not None:
                extra += f" · energy {t.energy}"
            extra += (f" · last queued: track {_ago(queued.get(t.path)) or 'never'}, "
                      f"record {_ago(album_last.get(t.album_id)) or 'never'}, "
                      f"artist {_ago(artist_last.get(t.artist)) or 'never'}")
            lines.append(f"  {t.handle}  {t.artist} — {t.title}{f' ({where})' if where else ''} "
                         f"{_hms(t.duration_s)}{extra}{_note(t)}")
        return "\n".join(lines)

    async def _await_dj_set() -> None:
        """Let a DJ set that is still queuing its links finish first.

        An append lands at the end of the queue, and a set still rendering
        would read that as someone else's queue and stop — dropping its last
        links, and putting the appended music in the middle of the set. A set
        finishes queuing within seconds of starting, so waiting is cheap."""
        prog = _DJ_SETS.get(str(cfg.mpv_socket))
        if prog is not None and prog.task is not None and not prog.task.done():
            await asyncio.wait({prog.task},
                               timeout=cfg.dj.render_timeout_s * max(1, prog.pending))

    def _music_s(entries) -> float:
        return sum((t.duration_s or 0) for _, got, _ in entries for t in got)

    def _link_timeouts(head, groups) -> Callable[[int], float]:
        """Each later group's render timeout, from the set's own metadata.

        The set's music starts when this is called; group *i*'s link must be
        ready by the time the music before it has played. That is a lower
        bound — anything already queued ahead of an appended set only adds
        time — and a pause makes it early. Either way it is floored at
        render_timeout_s, so no link gets less than the flat bound did; what
        changes is that a link with minutes of music ahead of it gets those
        minutes (2026-11-23: an image render slowed TTS tenfold, and links
        with minutes to spare were dropped at 60 s)."""
        start = time.monotonic()
        before, ahead = _music_s(head), []
        for group in groups:
            ahead.append(before)
            before += _music_s(group)

        def timeout(i: int) -> float:
            left = start + ahead[i] - DJ_LINK_MARGIN_S - time.monotonic()
            return max(cfg.dj.render_timeout_s, left)
        return timeout

    async def _dj(args: dict[str, Any]) -> str:
        """A run sheet: checked whole, then played as soon as its opening is ready.

        Everything that can make a set *wrong* — a bad handle, two links with
        no music between them, the wrong length, an unknown voice — is checked
        before anything renders, and refuses the whole set. Rendering is the
        one step that is slow, so only what stands before the first music (at
        most one link) is rendered before playback starts; each later link
        renders while the music plays and joins the queue ahead of its record.
        A link that cannot be rendered is left out and its record plays
        anyway: a missing sentence is never a wrong one.
        """
        from claw.dj import Announcer, RenderFailed

        sheet = args.get("set")
        if not isinstance(sheet, list) or not sheet:
            return "error: set is required — a list of entries, each with say, play, or both"
        root = cfg.library_root
        # (say, tracks, record label or None). A record is one entry holding its
        # whole running order; a track entry holds one track.
        plan: list[tuple[str | None, list[Track], str | None]] = []
        problems: list[str] = []
        for i, raw in enumerate(sheet, 1):
            if not isinstance(raw, dict):
                problems.append(f"entry {i} is not an object")
                continue
            say = str(raw.get("say") or "").strip() or None
            handle = str(raw.get("play") or "").strip() or None
            if not say and not handle:
                problems.append(f"entry {i} has neither say nor play")
                continue
            got: list[Track] = []
            record = None
            if handle:
                if not handle.startswith(("t:", "al:")):
                    problems.append(
                        f"entry {i}: {handle!r} is not a track or record handle — a DJ "
                        "entry plays one track (t:…) or one whole record in its own "
                        "order (al:…), from music_candidates or music_search."
                    )
                    continue
                got, kind, label = player.library.by_handle(root, handle)
                if not got:
                    problems.append(f"entry {i}: no such handle {handle}")
                    continue
                record = label if kind == "album" else None
            plan.append((say, got, record))
        if problems:
            return "error: nothing was queued — " + "; ".join(problems)

        # Two links with no music between them is one long link, badly split.
        for i in range(1, len(plan)):
            if plan[i][0] and not plan[i - 1][1]:
                return (f"error: entries {i} and {i + 1} are two links with no track "
                        "between them — merge them into one. Nothing was queued.")
        tracks = [t for _, got, _ in plan for t in got]
        append = bool(args.get("append"))
        if not tracks and not append:
            return ("error: a set with no tracks — to add a link to what is already "
                    "playing, pass append. Nothing was queued.")
        links = sum(1 for say, _, _ in plan if say)
        if links > cfg.dj.max_links:
            return (f"error: {links} links is more than the {cfg.dj.max_links} allowed. "
                    "A set that talks this often is a worse set; say less, less often. "
                    "Nothing was queued.")
        voice = str(args.get("voice") or cfg.dj.voice or "").strip()
        if voice not in cfg.dj.voices:
            return (f"error: no DJ voice called {voice!r}. Voices: "
                    f"{', '.join(cfg.dj.voices)}. Nothing was queued.")

        music_s = sum(t.duration_s or 0 for t in tracks)
        if (minutes := args.get("minutes")) is not None:
            want = float(minutes) * 60
            if abs(music_s - want) > want * DJ_MINUTES_TOLERANCE:
                return (f"error: the set runs {_hms(music_s)} of music against the "
                        f"{float(minutes):g} min asked — {'add' if music_s < want else 'drop'} "
                        f"about {abs(music_s - want) / 60:.0f} min and send it again. "
                        "Nothing was rendered or queued.")

        if isinstance(volume := _volume(args), str):
            return volume
        chosen = await _resolve_output(args.get("output"))
        if isinstance(chosen, str):
            return chosen
        if chosen.kind == "hls" and volume is not None:
            return _HLS_NO_VOLUME.format(name=chosen.name)

        if append and chosen.kind != "hls":
            await _await_dj_set()
        announcer = Announcer(cfg.dj)
        announcer.reap()
        session = announcer.new_session()
        progress = DjProgress(set_id=session.name, voice=voice, pending=links)
        n = 0

        async def chunk(entries, timeout=None) -> tuple[list[Any], list[float | None]]:
            """Render the links in *entries* and lay them out with their music.
            A record plays at ONE gain for its whole running order, the figure
            music_play gives it; everything else takes the usual rule (None).
            *timeout* bounds each render; None is render_timeout_s."""
            nonlocal n
            queue: list[Any] = []
            gains: list[float | None] = []
            for say, got, record in entries:
                if say:
                    n += 1
                    try:
                        queue.append(await announcer.render_one(say, voice, session, n,
                                                                timeout=timeout))
                        gains.append(None)
                    except RenderFailed as exc:
                        log.warning("dj: link %d of set %s left out: %s", n, session.name, exc)
                        progress.dropped.append(f"link {n} ({exc})")
                    progress.pending -= 1
                one = (album_gain_db(got, cfg.loudness)
                       if record is not None and cfg.loudness.normalize else None)
                queue.extend(got)
                gains.extend([one] * len(got))
            return queue, gains

        # What stands before the first music: entries up to and including the
        # first with tracks. The adjacency rule means at most one link.
        first = next((i for i, (_, got, _) in enumerate(plan) if got), len(plan) - 1)
        head, rest = plan[:first + 1], plan[first + 1:]
        if chosen.kind == "hls":
            return await _dj_hls(head, rest, chunk, progress, chosen, append, voice,
                                 tracks, links, music_s,
                                 [r for _, _, r in plan if r is not None])
        queue, gains = await chunk(head)
        if not queue:
            return (f"error: the link could not be rendered — {progress.dropped[0]}. "
                    "Nothing was queued.")
        try:
            if (refusal := await _route(chosen, append, volume)) is not None:
                return refusal
            last_id = await player.play(queue[:MAX_QUEUE], append=append, gains=gains[:MAX_QUEUE])
            if last_id is None:
                last_id = await player.tail_id()
            level = await _level(chosen, append, volume)
        except MpvUnavailable:
            return _DOWN
        head_tracks = [t for t in queue if isinstance(t, Track)]
        if head_tracks:
            _remember(head_tracks, chosen)
        _DJ_SETS[str(cfg.mpv_socket)] = progress
        if rest:
            task = ACTIVITY.track_task(
                asyncio.create_task(_dj_rest(head, rest, chunk, last_id, progress, chosen)),
                "dj", "*", f"DJ set: rendering {len(rest)} more entries")
            progress.task = task
            _DJ_TASKS.add(task)
            task.add_done_callback(_DJ_TASKS.discard)
        else:
            progress.done = True

        verb = "queued" if append else "playing"
        records = [r for _, _, r in plan if r is not None]
        reply = (f"{verb} a DJ set on {chosen.name} in the {voice} voice: {len(tracks)} track"
                 f"{'s' if len(tracks) != 1 else ''} and {links} link"
                 f"{'s' if links != 1 else ''}, {_hms(music_s)} of music"
                 + (f", with {', '.join(records)} whole and in order" if records else "")
                 + (f", starting with {queue[0].full_label() if isinstance(queue[0], Track) else 'your opening'}"
                    if not append else ""))
        if progress.dropped:
            reply += f". Left out because it could not be rendered: {progress.dropped[0]}"
        if progress.pending:
            reply += (f". {progress.pending} link{'s' if progress.pending != 1 else ''} "
                      "still rendering — each joins the queue ahead of its music as it "
                      "is ready; music_status reports any left out")
        return reply + level

    async def _dj_hls(head, rest, chunk, progress, chosen, append, voice,
                      tracks, links, music_s, records) -> str:
        """A DJ set for the web stream: the same run sheet, rendered into one stream.

        The opening renders and feeds first; the reply goes back once the
        stream can be played; every later group renders and feeds in order in
        the background — the playlist pauses growing while a link renders, and
        the player plays from its buffer meanwhile."""
        s, how = await _hls_target(append)
        s.pending_links += progress.pending
        s.planned_s += music_s
        groups: list[list[Any]] = [[]]
        for entry in rest:
            groups[-1].append(entry)
            if entry[1]:
                groups.append([])
        groups = [g for g in groups if g]

        async def run() -> None:
            from claw.hls import HlsFailed
            copied = 0
            timeout = _link_timeouts(head, groups)
            try:
                for i, group in enumerate([head, *groups]):
                    before = progress.pending
                    queue, gains = await chunk(group, None if i == 0 else timeout(i - 1))
                    s.pending_links = max(0, s.pending_links - (before - progress.pending))
                    s.dropped.extend(progress.dropped[copied:])
                    copied = len(progress.dropped)
                    if not queue:
                        continue
                    music = [t for t in queue if isinstance(t, Track)]
                    # planned_s already counts this music; feed() takes it off
                    # entry by entry as it lands.
                    await s.feed(queue, entry_gains(queue, cfg.loudness, gains=gains), _hls_meta)
                    if music:
                        _remember(music, chosen)
            except HlsFailed as exc:
                await hls_sets.fail(s, str(exc))
            except Exception as exc:
                log.exception("hls: DJ set %s: rendering failed", s.id)
                await hls_sets.fail(s, f"rendering failed ({exc.__class__.__name__})")
            finally:
                s.pending_links = 0

        task = ACTIVITY.track_task(asyncio.create_task(run()), "dj", "*",
                                   f"DJ set for the web stream ({s.id}): rendering")
        s.dj_task = task
        _DJ_TASKS.add(task)
        task.add_done_callback(_DJ_TASKS.discard)
        tail = await _hls_ready(s, how)
        verb = "queued" if append else "playing"
        reply = (f"{verb} a DJ set on {chosen.name} in the {voice} voice: {len(tracks)} track"
                 f"{'s' if len(tracks) != 1 else ''} and {links} link"
                 f"{'s' if links != 1 else ''}, {_hms(music_s)} of music"
                 + (f", with {', '.join(records)} whole and in order" if records else ""))
        if progress.dropped:
            reply += f". Left out because it could not be rendered: {progress.dropped[0]}"
        return reply + tail

    async def _dj_rest(head, entries, chunk, last_id, progress, chosen) -> None:
        """Render and append the rest of a set, in order, while it plays.

        Before every append the queue must still end with what this set last
        put there: anything else means it was stopped, replaced or appended to
        by someone else — the CLI and the decision gate act on mpv directly —
        and appending now would land a link in someone else's queue.

        A link joins the queue in ONE append with the music it introduces.
        Appended alone it would sit at the tail, and the very next append — its
        own music — would take it for a trailing sign-off and remove it
        (Player._drop_trailing_signoff), silencing every standalone link but
        the set's last."""
        groups: list[list[Any]] = [[]]
        for entry in entries:
            groups[-1].append(entry)
            if entry[1]:                      # has tracks: the group is complete
                groups.append([])
        groups = [g for g in groups if g]
        timeout = _link_timeouts(head, groups)
        try:
            for i, group in enumerate(groups):
                queue, gains = await chunk(group, timeout(i))
                if not queue:
                    continue
                if await player.tail_id() != last_id:
                    progress.stopped = True
                    log.info("dj: set %s stopped — the queue changed under it", progress.set_id)
                    return
                last_id = await player.play(queue, append=True, gains=gains)
                if last_id is None:
                    last_id = await player.tail_id()
                if got := [t for t in queue if isinstance(t, Track)]:
                    _remember(got, chosen)
            progress.done = True
        except MpvUnavailable:
            progress.stopped = True
            log.warning("dj: set %s stopped — the player went away", progress.set_id)
        except Exception:
            progress.stopped = True
            log.exception("dj: set %s failed while rendering the rest", progress.set_id)

    def _remember(queue: Sequence[Track], output: MusicOutput) -> None:
        """Record the queue, and this session's last-used output. Best-effort —
        losing history must not fail a play."""
        _LAST_OUTPUT[current_sid.get()] = output.id
        try:
            con = music_db.connect(cfg.db_path)
        except Exception:
            log.warning("music: could not open the catalogue to record plays", exc_info=True)
            return
        try:
            music_db.record_plays(
                con, [str(t.path.relative_to(cfg.library_root)) for t in queue], output.id
            )
        except Exception:
            log.warning("music: could not record plays", exc_info=True)
        finally:
            con.close()

    def _fields_for(scope: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Map the tool's arguments onto the columns of the chosen level.

        The same word means different things at different levels: `artist` at
        artist scope is a **rename**, while at album or track scope it is a
        **move** to a (possibly new) artist. `album` at album scope renames the
        record. Both land on the entity's own `name`, which is why the mapping
        lives here rather than in the schema.
        """
        allowed = {
            "track": music_db.TRACK_CURATABLE,
            "album": music_db.ALBUM_CURATABLE,
            "artist": music_db.ARTIST_CURATABLE,
        }[scope]
        rename_arg = {"artist": "artist", "album": "album"}.get(scope)
        out, rejected = {}, []
        for arg, value in args.items():
            if value is None or arg in ("query", "scope"):
                continue
            field = "name" if arg == rename_arg else arg
            if field in allowed:
                out[field] = value
            elif arg in set(music_db.TRACK_CURATABLE) | {"album", "artist"}:
                rejected.append(arg)
        return out, rejected

    async def _curate(args: dict[str, Any]) -> str:
        query = (args.get("query") or "").strip()
        if not query:
            return "error: query is required — name the track, album or artist to annotate"
        scope = (args.get("scope") or "").strip().lower() or None
        if scope and scope not in music_db.SCOPES:
            return f"error: scope must be one of: {', '.join(music_db.SCOPES)}"

        root = cfg.library_root
        tracks, kind, label = player.library.resolve(root, query)
        if not tracks and is_handle(query):
            return _BAD_HANDLE.format(h=query)
        if not tracks:
            return f"nothing in the library matches {query!r}"
        # Default to the level the query itself named. Someone who says an
        # artist means the artist; someone who names a record means the record.
        if scope is None:
            scope = {"album": "album", "artist": "artist"}.get(kind, "track")

        fields, rejected = _fields_for(scope, args)
        if not fields:
            hint = (f" ({', '.join(rejected)} cannot be set at {scope} level)"
                    if rejected else "")
            return (
                f"error: nothing to set at {scope} level{hint}. Curatable there: "
                + ", ".join(_SCOPE_FIELDS[scope])
                + ". Loudness and duration are measured from the file and are "
                  "never curatable — if one is wrong, the file is wrong."
            )
        if isinstance(fields.get("mood"), str):
            fields["mood"] = [w.strip() for w in fields["mood"].split(",") if w.strip()]
        if "energy" in fields and not 1 <= int(fields["energy"]) <= 5:
            return "error: energy runs 1 (still) to 5 (relentless)"

        head = tracks[0]
        try:
            con = music_db.connect(cfg.db_path)
        except Exception:
            return "error: the catalogue is unreachable; nothing was changed"
        try:
            if scope == "track":
                key = str(head.path.relative_to(root))
            elif scope == "album":
                key = music_db.find_album(con, head.artist, head.album)
            else:
                key = music_db.find_artist(con, head.artist)
            if key is None:
                return f"error: no {scope} row for {head.artist} — try ingesting first"
            changed = music_db.curate(con, scope, key, fields, by=agent_id)
        except KeyError:
            return f"error: {key} is not in the catalogue"
        except music_db.NotCuratable as exc:
            return f"error: {exc}"
        finally:
            con.close()
        player.library.reload(root)      # so the next query sees the change

        subject = {"track": head.full_label(),
                   "album": f"{head.album} — {head.artist}",
                   "artist": head.artist}[scope]
        what = ", ".join(f"{k}={v}" for k, v in fields.items())
        if not changed:
            return f"no change — {subject} already had {what}"
        reach = len([t for t in player.library.tracks(root)
                     if (scope == "artist" and t.artist in (head.artist, fields.get("name")))
                     or (scope == "album" and t.album == head.album
                         and t.artist in (head.artist, fields.get("artist", head.artist)))
                     or (scope == "track" and t.path == head.path)])
        return (
            f"set {what} on {subject} ({scope}) — one row, inherited by "
            f"{reach} track{'s' if reach != 1 else ''}"
        )

    def _last_queued() -> dict[str, str]:
        try:
            con = music_db.connect(cfg.db_path)
        except Exception:
            return {}
        try:
            return music_db.last_queued(con)
        except Exception:
            return {}
        finally:
            con.close()

    async def _search(args: dict[str, Any]) -> str:
        query = (args.get("query") or "").strip()
        if not query:
            return "error: query is required — an artist, album, song, genre or word from a note"
        scope = (args.get("scope") or "").strip().lower() or None
        if scope and scope not in ("artist", "album", "track"):
            return "error: scope must be one of: artist, album, track"
        lo, hi = args.get("year_min"), args.get("year_max")
        years = (int(lo or 0), int(hi or 9999)) if (lo or hi) else None
        genre = (args.get("genre") or "").strip() or None
        root = cfg.library_root
        if is_handle(query):
            return _detail(query)
        res = player.library.search(root, query, scope=scope, genre=genre, years=years)
        return _format_search(res, root)

    def _detail(handle: str) -> str:
        """Everything about exactly one thing, in full.

        Lists (search rows, crates) cut notes short to stay readable at 30 rows;
        this is the other half — every level's own curation, untruncated and
        labelled, including notes a more specific one hides elsewhere. For an
        album, its tracks with handles; for an artist, their records.
        """
        root = cfg.library_root
        lib = player.library
        tracks, kind, label = lib.by_handle(root, handle)
        if not tracks:
            return _BAD_HANDLE.format(h=handle)
        queued = _last_queued()
        means = lib.album_means(root)
        head = tracks[0]
        artist_id = lib.artist_handle(root, head.artist).removeprefix("ar:")
        try:
            con = music_db.connect(cfg.db_path)
        except Exception:
            return "error: the catalogue is unreachable"
        try:
            levels: list[tuple[str, dict]] = []
            if kind == "track":
                levels.append(("track", music_db.own_curation(
                    con, "track", str(head.path.relative_to(root)))))
            if kind in ("track", "album"):
                levels.append(("album", music_db.own_curation(con, "album", head.album_id)))
            if artist_id:
                levels.append(("artist", music_db.own_curation(con, "artist", int(artist_id))))
            per_album = ({a: music_db.own_curation(con, "album", a)
                          for a in {t.album_id for t in tracks}} if kind == "artist" else {})
            per_track = ({str(t.path.relative_to(root)): music_db.own_curation(
                              con, "track", str(t.path.relative_to(root))) for t in tracks}
                         if kind == "album" else {})
            subjects, _ = _log_scope(tracks, kind, label)
            _, n_edits = music_db.edits_for(con, subjects, 1)
        finally:
            con.close()

        def said(c: dict) -> str:
            bits = []
            if c.get("mood"):
                bits.append("mood: " + ", ".join(c["mood"]))
            if c.get("energy") is not None:
                bits.append(f"energy {c['energy']}")
            if c.get("never_shuffle") is not None:
                bits.append("never shuffle" if c["never_shuffle"] else "shuffle allowed")
            if c.get("notes"):
                bits.append(f"notes: {c['notes']}")
            return " · ".join(bits)

        def when(ts: Sequence[Track]) -> str:
            last = max((queued.get(str(t.path.relative_to(root)), "") for t in ts), default="")
            return f"last queued {_ago(last)}" if last else "never queued"

        secs = sum(t.duration_s or 0 for t in tracks)
        meta = ", ".join(str(x) for x in (head.year, head.genre) if x)
        if kind == "track":
            lines = [f"{head.handle}  {head.artist} — {head.title}",
                     f"  track {head.number or '?'} of al:{head.album_id} {head.album}"
                     f"{f' ({meta})' if meta else ''} · by ar:{artist_id} {head.artist} · "
                     f"{_hms(head.duration_s)} · {when(tracks)}"
                     + (" · interlude" if is_furniture(head, means.get((head.artist, head.album)),
                                                       cfg.loudness) else "")]
        elif kind == "album":
            lines = [f"al:{head.album_id}  {head.artist} — {head.album}{f' ({meta})' if meta else ''}",
                     f"  by ar:{artist_id} {head.artist} · {len(tracks)} tracks, {_hms(secs)} · "
                     f"{when(tracks)}"]
        else:
            n_albums = len({t.album_id for t in tracks})
            lines = [f"ar:{artist_id}  {label}",
                     f"  {n_albums} record{'s' if n_albums != 1 else ''}, {len(tracks)} tracks, "
                     f"{_hms(secs)} · {when(tracks)}"]

        lines.append("curation — each level's own. Notes add up, lowest level first; "
                     "mood and energy take the most specific:")
        if any(c for _, c in levels):
            lines.extend(f"  {lvl:<6} {said(c)}" for lvl, c in levels if c)
        else:
            lines.append("  (nothing curated at any level)")

        if kind == "album":
            lines.append("tracks:")
            for t in tracks:
                own = said(per_track.get(str(t.path.relative_to(root)), {}))
                flag = (" · interlude" if is_furniture(t, means.get((t.artist, t.album)),
                                                       cfg.loudness) else "")
                lines.append(f"  {t.number or '?':>2} {t.handle}  {t.title} {_hms(t.duration_s)}"
                             f"{flag}{f' · {own}' if own else ''}")
        elif kind == "artist":
            lines.append("records:")
            albums: dict[int, list[Track]] = {}
            for t in tracks:
                albums.setdefault(t.album_id, []).append(t)
            for aid, ts in sorted(albums.items(), key=lambda kv: (kv[1][0].year or 0, kv[1][0].album)):
                t0 = ts[0]
                m = ", ".join(str(x) for x in (t0.year, t0.genre) if x)
                own = said(per_album.get(aid, {}))
                lines.append(f"  al:{aid}  {t0.album}{f' ({m})' if m else ''} · {len(ts)} tracks, "
                             f"{_hms(sum(x.duration_s or 0 for x in ts))}{f' · {own}' if own else ''}")
        lines.append(f"history: {n_edits} edit{'s' if n_edits != 1 else ''} — music_history {handle}")
        return "\n".join(lines)

    def _format_search(res: SearchResult, root: Path) -> str:
        # Genre and years narrow what is searched. Scope does not — it is only
        # which kind the hits are reported as, so it is said separately.
        narrowed = []
        if res.genre:
            narrowed.append(f"genre {res.genre!r}")
        if res.years:
            narrowed.append(f"years {res.years[0]}-{res.years[1]}")
        within = f" within {', '.join(narrowed)}" if narrowed else ""
        if res.searched == 0:
            return f"the narrowing ({', '.join(narrowed)}) leaves nothing to search"
        if not (res.artists or res.albums or res.tracks):
            if res.unscoped and any(res.unscoped):
                a, al, t = res.unscoped
                return (f'nothing matching "{res.query}"{within} can be shown as '
                        f"{'a' if res.scope == 'track' else 'an'} {res.scope} — it matched "
                        f"{a} artist(s), {al} album(s), {t} track(s). Search without scope "
                        "to see them.")
            out = f'nothing matches "{res.query}"{within} in {res.searched} tracks.'
            if res.near:
                out += " Closest names — NOT matches: " + "; ".join(res.near) + "."
            return out

        queued = _last_queued()
        means = player.library.album_means(root)

        def rel(t: Track) -> str:
            return str(t.path.relative_to(root))

        def when(ts: Sequence[Track]) -> str:
            last = max((queued.get(rel(t), "") for t in ts), default="")
            return f" · last queued {_ago(last)}" if last else ""

        counts = {"artist": f"{len(res.artists)} artist(s)",
                  "album": f"{len(res.albums)} album(s)",
                  "track": f"{len(res.tracks)} track(s)"}
        lines = [
            f'search "{res.query}"{within}{f" as {res.scope}s" if res.scope else ""} — '
            f"{res.searched} tracks searched: "
            + (counts[res.scope] if res.scope else ", ".join(counts.values()))
        ]

        def section(title: str, key: str, hits: list[Hit], row) -> None:
            if not hits:
                return
            cap = SEARCH_SHOW[key]
            shown = f" — showing {cap} of {len(hits)}; narrow to see the rest" if len(hits) > cap else ""
            lines.append(f"{title}{shown}:")
            lines.extend("  " + row(h) for h in hits[:cap])

        def artist_row(h: Hit) -> str:
            t0 = h.tracks[0]
            n_albums = len({t.album_id for t in h.tracks})
            note = next((n for t in h.tracks if (n := _note(t, ("artist",)))), "")
            return (f"{player.library.artist_handle(root, t0.artist)}  {t0.artist} · "
                    f"{n_albums} album{'s' if n_albums != 1 else ''}, {len(h.tracks)} tracks"
                    f"{note}{when(h.tracks)} · matched: {', '.join(h.why)}")

        def album_row(h: Hit) -> str:
            ts = h.tracks
            t0 = ts[0]
            who = t0.artist if len({t.artist for t in ts}) == 1 else "Various"
            meta = ", ".join(str(x) for x in (t0.year, t0.genre) if x)
            secs = sum(t.duration_s or 0 for t in ts)
            flags = " · never shuffle" if any(t.never_shuffle for t in ts) else ""
            note = _note(t0, ("album", "artist"))
            return (f"al:{t0.album_id}  {who} — {t0.album}{f' ({meta})' if meta else ''} · "
                    f"{len(ts)} tracks, {_hms(secs)}{flags}{note}{when(ts)}"
                    f" · matched: {', '.join(h.why)}")

        def track_row(h: Hit) -> str:
            t = h.tracks[0]
            where = ", ".join(str(x) for x in (t.album, t.year) if x)
            flags = (" · interlude" if is_furniture(t, means.get((t.artist, t.album)), cfg.loudness)
                     else "")
            return (f"{t.handle}  {t.artist} — {t.title}{f' ({where})' if where else ''} "
                    f"{_hms(t.duration_s)}{flags}{_note(t)}{when([t])}"
                    f" · matched: {', '.join(h.why)}")

        section("artists", "artists", res.artists, artist_row)
        section("albums", "albums", res.albums, album_row)
        section("tracks", "tracks", res.tracks, track_row)
        return "\n".join(lines)

    async def _history(args: dict[str, Any]) -> str:
        """The curation log, read-only: for one thing (and what is inside it, and
        the levels above it), or the most recent edits across the library."""
        query = (args.get("query") or "").strip()
        try:
            limit = max(1, min(int(args.get("limit") or HISTORY_DEFAULT), HISTORY_MAX))
        except (TypeError, ValueError):
            return "error: limit must be a number"
        root = cfg.library_root
        if args.get("added_since_hours") is not None:
            try:
                hours = float(args["added_since_hours"])
            except (TypeError, ValueError):
                return "error: added_since_hours must be a number"
            if query:
                return "error: added_since_hours lists arrivals everywhere; omit query"
            return _arrivals(hours)
        subjects: list[tuple[str, str]] = []
        head = "the most recent edits across the library"
        if query:
            tracks, kind, label = player.library.resolve(root, query)
            if not tracks and is_handle(query):
                return _BAD_HANDLE.format(h=query)
            if not tracks:
                return (f"nothing in the library matches {query!r} — music_search shows "
                        "what is there")
            subjects, head = _log_scope(tracks, kind, label)
        try:
            con = music_db.connect(cfg.db_path)
        except Exception:
            return "error: the catalogue is unreachable"
        try:
            rows, total = (music_db.edits_for(con, subjects, limit) if query
                           else music_db.recent_edits(con, limit))
            artists, albums = music_db.entity_names(con)
        finally:
            con.close()
        if not rows:
            return f"no edits recorded for {head}"
        zone = _zone(tz)
        lines = [f"history of {head} — {total} edit{'s' if total != 1 else ''}, newest first"
                 + (f" (showing {len(rows)}; raise limit for more)" if total > len(rows) else "")
                 + ":"]
        for r in rows:
            lines.append("  " + _edit_line(r, zone, root, artists, albums))
        return "\n".join(lines)

    def _arrivals(hours: float) -> str:
        """Records added to the library (music_add) in the last ``hours``, one
        line per record, with where they came from."""
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")
        try:
            con = music_db.connect(cfg.db_path)
        except Exception:
            return "error: the catalogue is unreachable"
        try:
            rows = music_db.added_since(con, since)
        finally:
            con.close()
        if not rows:
            return f"nothing was added in the last {hours:g} hours"
        root = cfg.library_root
        zone = _zone(tz)
        records: dict[tuple, dict[str, Any]] = {}
        for r in rows:
            t = player.library.by_path(root, str(root / r["subject"]))
            key = (t.artist, t.album, t.album_id) if t else ("?", r["subject"].split("/")[1]
                                                            if "/" in r["subject"] else "?", None)
            rec = records.setdefault(key, {"n": 0, "at": r["at"], "prov": r["new"], "by": r["by"]})
            rec["n"] += 1
        lines = [f"added in the last {hours:g} hours — {len(records)} record"
                 f"{'s' if len(records) != 1 else ''}, oldest first:"]
        for (artist, album, album_id), rec in records.items():
            when = datetime.fromisoformat(rec["at"]).astimezone(zone)
            prov = json.loads(rec["prov"]) if rec["prov"] else {}
            src = prov.get("source", "staging")
            frm = f" from {prov['peer']}" if prov.get("peer") else ""
            handle = f" (al:{album_id})" if album_id else ""
            lines.append(f"  {when:%Y-%m-%d %H:%M}  {artist} — {album}{handle}: "
                         f"{rec['n']} track{'s' if rec['n'] != 1 else ''}, via {src}{frm}, "
                         f"by {rec['by']}")
        return "\n".join(lines)

    def _log_scope(tracks: list[Track], kind: str, label: str) -> tuple[list[tuple[str, str]], str]:
        """Which edit-log subjects belong to a thing: a track with its record and
        artist; an album with its tracks and artist; an artist with their records
        and tracks. Shared by music_history and the search detail view, so the
        count one shows is the log the other lists."""
        root = cfg.library_root
        lib = player.library

        def track_key(t: Track) -> tuple[str, str]:
            return ("track", str(t.path.relative_to(root)))

        def artist_key(name: str) -> tuple[str, str]:
            return ("artist", lib.artist_handle(root, name).removeprefix("ar:"))

        if kind == "track":
            t = tracks[0]
            return ([track_key(t), ("album", str(t.album_id)), artist_key(t.artist)],
                    f"the track {t.full_label()} ({t.handle}), with its record and artist")
        if kind == "album":
            t = tracks[0]
            return ([("album", str(t.album_id))] + [track_key(x) for x in tracks]
                    + [artist_key(n) for n in {x.artist for x in tracks}],
                    f"the album {label} (al:{t.album_id}), its tracks and its artist")
        return ([artist_key(label)] + [("album", str(a)) for a in {x.album_id for x in tracks}]
                + [track_key(x) for x in tracks],
                f"the artist {label} ({lib.artist_handle(root, label)}), their records and tracks")

    def _edit_line(r: Any, zone, root: Path, artists: dict, albums: dict) -> str:
        when = datetime.fromisoformat(r["at"]).astimezone(zone)
        subject = r["subject"]
        if r["scope"] == "track":
            t = player.library.by_path(root, str(root / subject))
            what = t.full_label() if t else f"{subject} (no longer in the library)"
        elif subject.isdigit() and r["scope"] == "album":
            name, who = albums.get(int(subject), (f"album {subject}", ""))
            what = f"{name} — {who}" if who else name
        elif subject.isdigit():
            what = artists.get(int(subject), f"artist {subject}")
        else:
            what = f"{subject} (an early entry keyed by name)"

        def val(v: Any, field: str) -> str:
            if v is None:
                return "(none)"
            if field == "artist" and str(v).isdigit():
                return artists.get(int(v), f"artist #{v} (since merged or removed)")
            if field == "mood":
                try:
                    return ", ".join(json.loads(v))
                except (ValueError, TypeError):
                    pass
            text = str(v)
            return text if len(text) <= 80 else text[:77] + "..."

        field = r["field"]
        if field == "added":
            prov = json.loads(r["new"]) if r["new"] else {}
            src = prov.get("source", "staging")
            bits = [f"from {prov['peer']}" if prov.get("peer") else "",
                    f"({prov['folder']})" if prov.get("folder") else "",
                    prov.get("st", "")]
            change = f"added via {src} " + " ".join(b for b in bits if b)
        elif field in music_db.SYSTEM_EVENTS:
            lost = json.loads(r["old"]) if r["old"] else {}
            detail = (f"{field} — its curation went with it: "
                      + "; ".join(f"{k}={val(v, k)}" for k, v in lost.items())
                      if lost else f"{field}")
            change = detail
        else:
            change = f"{field}: {val(r['old'], field)} → {val(r['new'], field)}"
        return (f"{when:%Y-%m-%d %H:%M %Z} ({_ago(r['at'])})  {r['by']:<8} "
                f"{r['scope']:<6} {what} — {change}")

    def _track_fields(e: Any) -> dict[str, Any] | None:
        if isinstance(e, Track):
            return {"title": e.title, "artist": e.artist, "album": e.album}
        if e == "a DJ link":
            return {"link": True}
        return None

    async def _do_control(args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Perform ONE transport action; return (text for the model, fields
        for code). Both faces of music_control come from this single call —
        an action must never run twice to be described twice."""
        action = str(args.get("action", "")).strip().lower()
        if action not in ACTIONS:
            return (f"error: action must be one of: {', '.join(ACTIONS)}",
                    {"result": "error"})
        if action == "volume":
            return await _set_level(args)
        try:
            if action == "next":
                res = await player.skip()
                return (render_skip(res),
                        {"result": res["result"], "next": _track_fields(res.get("next"))})
            text = await player.control(action)
            return text, {"result": text}
        except MpvUnavailable:
            return _DOWN, {"result": "down"}

    async def _set_level(args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Set a speaker's volume and nothing else — what is playing carries on.

        The speaker is the named one, else wherever music is routed, else the
        default: the same choice music_play makes, so "turn it down" reaches
        the room that is actually playing.

        ``"+N"`` / ``"-N"`` is a change from the current level and saturates at
        0 and 100 — "louder" at 95 means 100, and says so. An absolute value
        outside 0-100 is refused instead: asking for 133 is a misunderstanding,
        not an intent with a ceiling."""
        unchanged = "Nothing was changed."
        err: dict[str, Any] = {"result": "error"}
        v = args.get("volume")
        if v is None:
            return f"error: the volume action needs volume: 0-100, or \"+N\" / \"-N\". {unchanged}", err
        if (parsed := _level_arg(v)) is None:
            return (f"error: volume is a whole number 0-100, or \"+N\" / \"-N\" for a change "
                    f"(got {v!r}). {unchanged}"), err
        relative, n = parsed
        if not relative and not 0 <= n <= 100:
            # One reply for every out-of-range absolute — -10 and 133 alike.
            return (f"error: volume is a whole number 0-100 (got {v!r}). For a change "
                    f"from the current level, write a signed string: \"+N\" or \"-N\". "
                    f"{unchanged}"), err
        chosen = await _resolve_speaker(args.get("output"))
        if isinstance(chosen, str):
            return chosen, err
        was = await player.volume_of(chosen)
        if relative and was is None:
            return (f"error: {chosen.name}'s current volume cannot be read, so there is "
                    f"nothing to change by {n:+d}. Give an absolute level. {unchanged}"), err
        volume = min(100, max(0, was + n)) if relative else n
        try:
            await player.set_volume(chosen, volume)
        except CoreAudioError as exc:
            return f"error: could not set {chosen.name} to volume {volume}: {exc}. {unchanged}", err
        how = ""
        if relative:
            capped = volume != was + n
            how = f" ({n:+d}{f', capped at {volume}' if capped else ''})"
        moved = f"{was} → {volume}" if was is not None else f"set to {volume}"
        back = (f" The next new queue play without a volume restores {chosen.device_volume}."
                if chosen.device_volume is not None and chosen.device_volume != volume else "")
        return (f"{chosen.name} volume {moved}{how}; playback untouched.{back}",
                {"result": "volume", "output": chosen.id, "volume": volume, "was": was,
                 "change": n if relative else None})

    async def _control(args: dict[str, Any]) -> str:
        return (await _do_control(args))[0]

    async def _control_data(args: dict[str, Any]) -> dict[str, Any]:
        """``result``: paused | resumed | stopped | skipped | end_of_queue |
        idle | down | volume | error; after volume, ``output``, ``volume``,
        ``was`` (None if it could not be read) and ``change`` (the signed
        amount, or None for an absolute level); after a skip, ``next`` is the entry now starting
        ({title, artist, album}, {link: True}, or None if uncatalogued)."""
        return (await _do_control(args))[1]

    def _recently() -> str:
        """A compact tail of what has been queued, for building a set on.

        Queue time, not play time — the caveat lives in the schema, and the
        wording here says "queued" rather than "played" so the tool does not
        claim more than it knows.
        """
        try:
            con = music_db.connect(cfg.db_path)
        except Exception:
            return ""
        try:
            rows = music_db.recent_records(con, limit=8)
        except Exception:
            return ""
        finally:
            con.close()
        if not rows:
            return ""
        return "recently queued: " + "; ".join(
            f"{r['album'] or 'loose tracks'} — {r['artist']}" for r in rows
        )

    async def _status_data(_args: dict[str, Any]) -> dict[str, Any]:
        """What is on now, as fields: ``state`` is playing | paused | idle |
        loading | link (a spoken DJ link between songs) | down; ``title``/``artist``/
        ``album`` are set only for a catalogued track; ``volume`` is the routed
        device's own volume (0-100), None when it cannot be read."""
        try:
            st = await player.status()
        except MpvUnavailable:
            return {"state": "down"}
        output: MusicOutput | None = st.get("output")
        volume = await player.volume_of(output) if output else None
        if not st.get("path"):
            # idle-active explicitly False with no path: an entry is current
            # but its file is still opening — the few milliseconds after a
            # skip. Not "nothing is playing". Anything else is idle.
            return {"state": "loading" if st.get("idle-active") is False else "idle",
                    "volume": volume}
        if st.get("clip"):
            return {"state": "link", "volume": volume}
        track: Track | None = st.get("track")
        return {
            "volume": volume,
            "state": "paused" if st.get("pause") else "playing",
            "title": track.title if track else (st.get("media-title") or None),
            "artist": track.artist if track else None,
            "album": track.album if track else None,
        }

    async def _volume_line(output: MusicOutput | None) -> str:
        """Where playback is routed and that device's volume — in every state,
        idle included, so a device left low is visible before anything plays."""
        if output is None:
            return "routed to a device that is not a configured output"
        got = await player.volume_of(output)
        if got is None:
            return f"{output.name} volume unknown (the device is not present)"
        configured = output.device_volume
        note = (f" (a new queue play without a volume restores {configured})"
                if configured is not None and got != configured else "")
        return f"{output.name} at volume {got}{note}"

    def _hls_status() -> str:
        """The web stream's half of music_status, or "" when no set is live there.

        Everything about where the listener is comes from the page's beacon,
        so it is stated as approximate and says how old it is when it is old."""
        if hls_sets is None or hls_out is None or (s := hls_sets.live()) is None:
            return ""
        import time as _time
        now = _time.time()
        name = hls_out.name
        if s.beacon is None:
            head = (f"on {name}: a set is ready but has not been started — "
                    f"{_hms(s.left_s(now))} of it")
        else:
            e = s.entry_at(s.playhead(now) or 0.0)
            what = ("a DJ link" if e and e.get("kind") == "link"
                    else f"{e.get('title')} by {e.get('artist')}" if e else "the set")
            age = now - s.beacon.at
            if s.beacon.paused:
                state = f"paused at {what}"
            elif s.listening(now):
                state = f"playing {what}"
            else:
                state = (f"last heard {_hms(age)} ago, playing {what} — the player has "
                         "stopped reporting (screen off for long, out of signal, or the "
                         "page closed), so this may be out of date")
            left = s.left_s(now)
            head = (f"on {name}: {state}, about {max(1, round(left / 60))} min left in "
                    "the set (approximate)")
        bits = [head]
        if s.pending_links:
            bits.append(f"{s.pending_links} DJ link{'s' if s.pending_links != 1 else ''} "
                        "still rendering")
        if s.dropped:
            bits.append("left out: " + "; ".join(s.dropped))
        if s.failed:
            bits.append(f"the set stopped early at {_hms(s.fed_s)}: {s.failed}")
        bits.append(f"link {s.url()}")
        return ", ".join(bits)

    async def _status(args: dict[str, Any]) -> str:
        here = await _mpv_status(args)
        phone = _hls_status()
        return f"{here}\n{phone[0].upper()}{phone[1:]}." if phone else here

    async def _mpv_status(_args: dict[str, Any]) -> str:
        try:
            st = await player.status()
        except MpvUnavailable:
            return _DOWN
        recent = _recently()
        output: MusicOutput | None = st.get("output")
        level = await _volume_line(output)
        if not st.get("path"):
            if st.get("idle-active") is False:
                return f"the next entry is loading — ask again in a moment. {level}"
            return f"nothing is playing. {level}" + (f". {recent}" if recent else "")
        track: Track | None = st.get("track")
        if st.get("clip"):
            title = "a DJ link (the agent talking between songs)"
        else:
            title = track.full_label() if track else (st.get("media-title") or st["path"])
        where = level if output else (st.get("audio-device") or "an unconfigured device")
        pos, count = st.get("playlist-pos-1"), st.get("playlist-count")
        bits = [
            f"{'paused at' if st.get('pause') else 'playing'} {title}",
            f"on {where}",
            f"{_hms(st.get('time-pos'))} of {_hms(st.get('duration'))}",
        ]
        if pos and count:
            bits.append(f"entry {pos} of {count} in the queue")

        def label(e: Any) -> str:
            return e.full_label() if isinstance(e, Track) else str(e)

        if st.get("next") is not None:
            bits.append(f"next: {label(st['next'])}")
        prog = _DJ_SETS.get(str(cfg.mpv_socket))
        live = prog is not None and not prog.stopped
        if st.get("tail") is not None:
            # What a link appended after this set would follow — the seam.
            so_far = " so far" if live and prog.pending else ""
            bits.append(f"the queue{so_far} ends with {label(st['tail'])}")
        if live and prog.pending:
            bits.append(f"{prog.pending} DJ link{'s' if prog.pending != 1 else ''} of the "
                        "set still rendering, each joining the queue ahead of its music")
        if live and prog.dropped:
            bits.append("left out of the DJ set because it could not be rendered: "
                        + "; ".join(prog.dropped))
        line = ", ".join(bits)
        return f"{line}. {recent}" if recent else line

    def _hls_output_state() -> str:
        if hls_sets is None:
            return "rendered by the gateway — only the agent can start a set there"
        s = hls_sets.live()
        if s is None:
            return "ready — a play here renders a set and replies with a link to open in a browser"
        where = ("listening" if s.listening() else "paused" if s.beacon and s.beacon.paused
                 else "not reporting" if s.beacon else "not started yet")
        return f"a set is {'open' if not s.closed else 'finished rendering'}, the player {where}"

    async def _outputs(_args: dict[str, Any]) -> str:
        lines = []
        for out in cfg.outputs:
            if out.kind == "hls":
                lines.append(f"{out.id} — {out.name}: {_hls_output_state()}")
                continue
            try:
                state = await player.state_of(out)
                if state.connected is False:
                    how = "paired but not connected — will be woken on play"
                elif state.present:
                    how = "ready"
                else:
                    how = "not currently visible as an audio device"
            except MpvUnavailable:
                how = "unknown (the player is not running)"
            lines.append(
                f"{out.id} — {out.name}{' [default]' if out.default else ''}: {how}"
            )
        return "\n".join(lines) or "no outputs are configured"

    tools = {
        "music_play": Tool(
            name="music_play",
            description=(
                "Play music from the local library on a named speaker. The query "
                "is an artist, an album, or a song title — matched inside the "
                "tool, so approximate spelling and missing accents are fine. "
                "A matched album plays in its own order; an artist or a loose "
                "match is shuffled. Use append to add to what is already "
                "playing instead of replacing it, which is how a set is built "
                f"without a gap. Outputs: {output_list}. Leave output unset to "
                "stay wherever music is already playing."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Artist, album, or song title — or a handle (t:…, al:…, "
                            "ar:…) from music_search, which plays exactly that thing."
                        ),
                    },
                    "output": {
                        "type": "string",
                        "description": f"Which speaker. One of: {', '.join(o.id for o in cfg.outputs)}.",
                    },
                    "album": {
                        "type": "boolean",
                        "description": (
                            "Treat the query as an album name only. Use when the "
                            "request clearly names a record, so a song of the same "
                            "name cannot win instead."
                        ),
                    },
                    "shuffle": {
                        "type": "boolean",
                        "description": (
                            "Override the ordering. Omit unless the request asks "
                            "for it — the default already plays albums in order "
                            "and everything else shuffled."
                        ),
                    },
                    "append": {
                        "type": "boolean",
                        "description": "Add to the end of the queue instead of replacing it.",
                    },
                    "handles": {
                        "type": "array", "items": {"type": "string"},
                        "description": (
                            "A set you chose: track (t:…) or album (al:…) handles from "
                            "music_candidates or music_search, played exactly and in "
                            "this order. All or nothing — one unknown handle queues "
                            "nothing. Replaces query and filters."
                        ),
                    },
                    "genre": {
                        "type": "string",
                        "description": (
                            "Narrow by genre, matched loosely — 'prog' finds "
                            "'Progressive Rock'. Usable on its own, without a query."
                        ),
                    },
                    "mood": {
                        "type": "string",
                        "description": (
                            "Narrow by a curated mood word. Only tracks somebody "
                            "has annotated will match, so this finds less than the "
                            "library holds. Usable on its own."
                        ),
                    },
                    "energy_min": {"type": "integer", "description": "1 (still) to 5 (relentless)."},
                    "energy_max": {"type": "integer", "description": "1 (still) to 5 (relentless)."},
                    "volume": {
                        "type": "integer", "minimum": 0, "maximum": 100,
                        "description": (
                            "The speaker's own volume for this playback, 0-100. Omit "
                            "it and the speaker's configured level is used — pass it "
                            "only when asked for a level. It lasts until the next "
                            "new queue play (music_play or music_dj without append) "
                            "that has no volume. With append it changes what is "
                            "playing now, and an append never restores the level."
                        ),
                    },
                },
            },
            run=_play,
        ),
        "music_curate": Tool(
            name="music_curate",
            description=(
                "Record what you know about music in the library that the files "
                "do not say: mood, energy, a corrected genre or title, a note, or "
                "that a record must never be shuffled. Annotations attach to a "
                "track, an album or an artist and are inherited downwards, so one "
                "row about an artist covers everything by them including records "
                "not in the library yet. They persist across re-scans, and are "
                "what makes mood requests work later — so annotate as you go "
                "rather than in a batch. Loudness and duration are measured from "
                "the file and cannot be set here."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Which track, album or artist — a name, or a handle from music_search.",
                    },
                    "scope": {
                        "type": "string", "enum": ["track", "album", "artist"],
                        "description": (
                            "Which level the fact belongs to. Defaults to whatever "
                            "the query named. Put it as high as it is true: an "
                            "artist-level note reaches records not bought yet, "
                            "where the same words on an album reach only that one."
                        ),
                    },
                    "mood": {
                        "type": "string",
                        "description": "Comma-separated words, e.g. 'mellow, warm'. Replaces any existing mood.",
                    },
                    "energy": {"type": "integer", "description": "1 (still) to 5 (relentless)."},
                    "genre": {"type": "string"},
                    "title": {"type": "string"},
                    "artist": {"type": "string"},
                    "album": {"type": "string"},
                    "year": {"type": "integer"},
                    "notes": {"type": "string"},
                    "never_shuffle": {
                        "type": "boolean",
                        "description": "Mark a record that must always play in its own order.",
                    },
                },
                "required": ["query"],
            },
            run=_curate,
        ),
        "music_search": Tool(
            name="music_search",
            description=(
                "Look up what the library holds. Read-only, and complete: nothing "
                "is sampled, skipped or quietly filtered — interludes, spoken-word "
                "tracks, recently played records and annotated ones all appear, "
                "labelled. Matches artist, album, song title, genre, and words in "
                "notes or moods. Results come back as artists, albums and tracks, "
                "each with a handle (ar:…, al:…, t:…) that music_play and "
                "music_curate accept to act on exactly that thing. Use it to check "
                "whether something is here before promising it, and to see what "
                "an artist's records are. Pass a handle as the query for the full "
                "detail of exactly that thing: every level's notes, untruncated, and "
                "for an album its tracks, for an artist their records. It is one person's collection: a miss "
                "here means it is not in the library. The only narrowing is what "
                "you pass, and the reply restates it; when a display cap is hit the "
                "reply gives the true total."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Words to look for — an artist, album, song, genre, or note.",
                    },
                    "scope": {
                        "type": "string", "enum": ["artist", "album", "track"],
                        "description": "Return only this kind of result. Omit to see all three.",
                    },
                    "genre": {"type": "string", "description": "Only search tracks whose genre contains this."},
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
                },
                "required": ["query"],
            },
            run=_search,
        ),
        "music_candidates": Tool(
            name="music_candidates",
            description=(
                "Offer a pool of tracks to build a set from — about "
                f"{cfg.candidates.pool_factor:g}x the time asked for (default "
                f"{cfg.candidates.default_minutes:g} min), drawn at random from "
                "everything the request matches, so each artist appears in about its "
                "share of the collection. Each track comes with its duration, a "
                "handle, and when it, its record and its artist were last queued. It FILTERS, on purpose, and counts what it left out: "
                f"tracks queued in the last {cfg.candidates.fresh_hours:g}h, album "
                "interludes"
                + (f", and the genres {', '.join(cfg.candidates.exclude_genres)}"
                   if cfg.candidates.exclude_genres else "")
                + ". Choose from the pool by taste — about the length asked for, in "
                "your order — then play it with music_play(handles=[...]). It is not "
                "a search: to find out whether something is in the library, use "
                "music_search, which hides nothing. Mood and energy only match what "
                "has been curated, which is little so far; genre, artist and years "
                "are reliable."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "genre": {"type": "string", "description": "One or more, comma-separated; matched loosely ('prog' finds 'Progressive Rock')."},
                    "artist": {"type": "string", "description": "One or more names or ar:… handles, comma-separated."},
                    "year_min": {"type": "integer"},
                    "year_max": {"type": "integer"},
                    "mood": {"type": "string", "description": "A curated mood word."},
                    "energy_min": {"type": "integer", "description": "1 (still) to 5 (relentless)."},
                    "energy_max": {"type": "integer", "description": "1 (still) to 5 (relentless)."},
                    "minutes": {"type": "number", "description": "How long the set will be. The pool is larger, to choose from."},
                    "limit": {"type": "integer", "description": "A track count instead of minutes."},
                },
            },
            run=_candidates,
        ),
        "music_history": Tool(
            name="music_history",
            description=(
                "Read the curation log: every annotation, correction, rename and "
                "merge — who made it, when, and what it replaced — plus files whose "
                "curation was lost to a rename or a reset. Given an artist, album or "
                "track (a name or a handle), shows that thing, what is inside it, and "
                "the levels above it; with no query, the most recent edits across the "
                "library. Read-only. Useful before annotating (has someone already "
                "described this record?), for seeing what was curated lately, and "
                "for putting back curation a rename dropped."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "An artist, album or track — a name or a handle. Omit for recent edits everywhere."},
                    "limit": {"type": "integer", "description": f"How many entries, newest first (default {HISTORY_DEFAULT}, at most {HISTORY_MAX})."},
                    "added_since_hours": {"type": "number", "description": "Instead: the records added to the library (music_add) in the last N hours, one line each, with where they came from."},
                },
            },
            run=_history,
        ),
        "music_control": Tool(
            name="music_control",
            description=(
                "Control what is already playing: pause, resume, skip to the "
                "next track, stop and clear the queue, or set the volume. Stop "
                "is not a pause — the queue is gone afterwards. volume changes "
                "a speaker's level and nothing else; it lasts until the next "
                "new queue play (music_play or music_dj without append) that "
                "has no volume, which restores the configured level. Appending "
                "keeps it."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "volume": {
                        "type": ["integer", "string"],
                        "description": (
                            "For the volume action: the speaker's own volume — 0-100, "
                            "or a change from where it is now as a signed string, "
                            "\"+10\" or \"-10\" (stops at 0 and 100)."
                        ),
                    },
                    "output": {
                        "type": "string",
                        "description": (
                            "For the volume action: which speaker. Omit for the one "
                            f"music is on. One of: {', '.join(o.id for o in cfg.speakers)}."
                        ),
                    },
                },
                "required": ["action"],
            },
            run=_control,
            data=_control_data,
        ),
        "music_status": Tool(
            name="music_status",
            description=(
                "What is playing right now, where and at what volume, how far "
                "in, how much of the queue is left, and which records were "
                "queued recently. Worth "
                "checking before acting on a vague request — so a session "
                "already under way is not restarted, and so a set does not "
                "repeat what was just on."
            ),
            input_schema={"type": "object", "properties": {}},
            run=_status,
            data=_status_data,
        ),
        "music_outputs": Tool(
            name="music_outputs",
            description=(
                "List the speakers and whether each can be reached right now. "
                "A Bluetooth speaker that is merely disconnected is woken "
                "automatically on play; one that stays unreachable is switched "
                "off or out of range."
            ),
            input_schema={"type": "object", "properties": {}},
            run=_outputs,
        ),
    }
    async def _add(args: dict[str, Any]) -> str:
        from claw import music_add, music_ingest

        root = cfg.library_root
        try:
            plan = await music_add.plan(
                root, cfg.staging_dir, (args.get("handle") or "").strip(),
                artist=(args.get("artist") or "").strip(),
                album=(args.get("album") or "").strip() or None,
                title=(args.get("title") or "").strip() or None,
                merge=bool(args.get("merge")), new_artist=bool(args.get("new_artist")))
        except music_add.AddRefused as e:
            return f"refused: {e}"
        except OSError as e:
            return f"error: {e}"

        copied: list[str] = []
        failure = None
        for src, rel in plan.files:
            try:
                await music_add.copy_one(root, src, rel, cfg.add_command)
            except music_add.AddRefused as e:
                failure = str(e)
                break
            copied.append(rel)

        def _catalogue() -> list[str]:
            con = music_db.connect(cfg.db_path)
            try:
                results = []
                for rel in copied:
                    results.append(music_ingest.ingest_file(con, root, root / rel, by=agent_id))
                    music_db.log_added(con, rel, plan.provenance, agent_id)
                return results
            finally:
                con.close()

        if copied:
            try:
                await asyncio.to_thread(_catalogue)
            except Exception as e:
                log.exception("music_add: cataloguing failed")
                failure = (failure + "; " if failure else "") + f"cataloguing failed: {e}"
            await asyncio.to_thread(player.library.reload, root)

        where = f"{plan.artist_dir}/{plan.album_dir}"
        lines = [f"Added {len(copied)} of {len(plan.files)} file(s) to {where}"
                 + (f" ({'; '.join(plan.notes)})" if plan.notes else "") + ":"]
        lines += [f"- {rel.rsplit('/', 1)[-1]}" for rel in copied]
        if failure:
            lines.append(f"error: stopped: {failure}")
        if copied and not failure and len(copied) == len(plan.files):
            # Everything is in the library and catalogued: the staged copy is
            # now a duplicate. Removing it keeps staging meaning "not added yet".
            try:
                music_add.clear_staged(cfg.staging_dir, plan.staged)
                lines.append(f"{handle_for_album(root, plan)}; the staged copy is cleared.")
            except OSError as e:
                lines.append(f"{handle_for_album(root, plan)}; clearing the staged copy "
                             f"failed ({e}) — it is reaped later.")
        elif copied:
            lines.append(f"{handle_for_album(root, plan)}; the staged copy is kept, since "
                         "not everything went in.")
        return "\n".join(lines)

    def handle_for_album(root: Path, plan: Any) -> str:
        try:
            first = player.library.by_path(root, root / plan.files[0][1])
        except Exception:
            first = None
        return (f"record {first.album} by {first.artist}" if first else "catalogued")

    if cfg.staging_dir is not None:
        tools["music_add"] = Tool(
            name="music_add",
            description=(
                "Add a finished download (an st: handle) to the library and catalogue it. "
                "You choose where it is filed: the artist and album directories ARE "
                "catalogue data. Never overwrites; refuses an album name that already "
                "exists unless merge=true (filling in a record's missing tracks); refuses "
                "an artist that nearly matches an existing one and names it — pass that "
                "name to file under it, or new_artist=true if it is someone else. Track "
                "files are named from their tags (number and title); title= overrides "
                "the title of a single file. Several files need an album; a single file "
                "with no album goes to Singles. Records where it came from in "
                "music_history."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "handle": {"type": "string", "description": "st: handle"},
                    "artist": {"type": "string"},
                    "album": {"type": "string"},
                    "title": {"type": "string"},
                    "merge": {"type": "boolean"},
                    "new_artist": {"type": "boolean"},
                },
                "required": ["handle", "artist"],
            },
            run=_add,
        )

    if cfg.dj.enabled:
        tools["music_dj"] = Tool(
            name="music_dj",
            description=(
                "Play a set you have chosen, speaking between the songs. The set is "
                "a run sheet — a list of entries, each with `say` (a short spoken "
                "link), `play` (a handle from music_candidates or music_search), or "
                "both; `say` is spoken before what it plays. `play` is one track "
                "(t:…) or one whole record (al:…), which plays complete and in its "
                "own order at one gain, exactly as music_play plays an album — so "
                "`say` on it introduces the record. A `say` with no `play` at the "
                "start is an opening, at the end a sign-off. A link is its own "
                "entry in the queue, never spoken over the music. The sheet is "
                "checked whole first — one bad handle and nothing is queued; pass "
                "`minutes` and its length is checked too. Then it starts as soon "
                "as its opening is spoken, and later links join the queue ahead "
                "of their music as they render; one that cannot be rendered is "
                "left out and its music plays anyway. Talk sparingly; the music "
                "skill says how."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "set": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "say": {"type": "string", "description": "Spoken before what this entry plays — one or two sentences, plain words, no stage directions. Years and other numbers as digits (1979)."},
                                "play": {"type": "string", "description": "A track handle (t:…), or a record handle (al:…) to play that whole album in order."},
                            },
                        },
                    },
                    "output": {
                        "type": "string",
                        "description": f"Which speaker. One of: {', '.join(o.id for o in cfg.outputs)}.",
                    },
                    "append": {
                        "type": "boolean",
                        "description": (
                            "Add to the end of what is playing. The last thing "
                            "queued is unknown to you unless music_status said so, "
                            "so open with an intro rather than a back-announce."
                        ),
                    },
                    "minutes": {"type": "number", "description": "The length you intend; checked before rendering."},
                    "voice": {
                        "type": "string",
                        "enum": list(cfg.dj.voices),
                        "description": (
                            f"Who speaks the links. Omit it for the house voice ({cfg.dj.voice}). "
                            + " ".join(f"{name}: {desc}." if desc else f"{name}."
                                       for name, desc in cfg.dj.voices.items())
                        ),
                    },
                    "volume": {
                        "type": "integer", "minimum": 0, "maximum": 100,
                        "description": (
                            "The speaker's own volume for this playback, 0-100. Omit "
                            "it and the speaker's configured level is used — pass it "
                            "only when asked for a level. It lasts until the next "
                            "new queue play (music_play or music_dj without append) "
                            "that has no volume. With append it changes what is "
                            "playing now, and an append never restores the level."
                        ),
                    },
                },
                "required": ["set"],
            },
            run=_dj,
        )
    return tools
