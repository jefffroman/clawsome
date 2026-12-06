"""soulseek_* — find and fetch music on the Soulseek network.

A thin client of a separate Soulseek daemon (see the ``soulseek:`` block): the
daemon owns the network session, so strangers' traffic never reaches the
gateway. These tools only ever talk to the daemon's localhost API.

The prefix says *where* a tool acts: ``soulseek_*`` touches the network,
``music_*`` the library we already own. A finished download lands in staging
as an ``st:`` handle; ``music_add`` takes it from there.
"""

from __future__ import annotations

import functools
import logging
import time
from datetime import datetime
from urllib.parse import quote
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from claw.config import SoulseekConfig
from claw.screening import Screening, fence_screened
from claw.tools.base import Tool
from claw.tools.spool import bound_result

log = logging.getLogger("claw.tools.soulseek")

LibraryLookup = Callable[[str], Awaitable[str]]
# Returns the calling conversation's return address (claw.ingress.make_reply_to),
# or None outside a conversation. Sent with requests whose events should come
# back here; never shown to the agent.
ReplyTo = Callable[[], "str | None"]
_LIBRARY_CHARS = 1500
# Files printed per result. Every file stays addressable as #n whether or not
# it is printed: numbers are positions in the result's listing.
_FILES_SHOWN = 20


async def _call(cfg: SoulseekConfig, method: str, path: str, *, timeout_s: float,
                body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    async with httpx.AsyncClient(base_url=cfg.base_url, timeout=timeout_s) as client:
        r = await client.request(method, path, json=body)
    try:
        payload = r.json()
    except ValueError:
        payload = {"error": r.text[:300]}
    return r.status_code, payload if isinstance(payload, dict) else {"error": str(payload)}


def _label(d: dict[str, Any]) -> str:
    """What a download is (the peer's folder), then its handle."""
    return f"{d['folder']} ({d['handle']})" if d.get("folder") else d["handle"]


def _n(count: int, one: str, many: str | None = None) -> str:
    return f"{count} {one if count == 1 else (many or one + 's')}"


def _when(ts: float | None) -> str:
    """A daemon timestamp as local wall time plus how long ago."""
    if not ts:
        return "time unknown"
    secs = max(0.0, time.time() - ts)
    if secs < 3600:
        ago = f"{max(1, int(secs // 60))}m ago"
    elif secs < 86400:
        ago = f"{int(secs // 3600)}h ago"
    else:
        ago = f"{int(secs // 86400)}d ago"
    return datetime.fromtimestamp(ts).astimezone().strftime("%Y-%m-%d %H:%M %Z") + f" ({ago})"


def _mb(n: int | None) -> str:
    return "?" if n is None else f"{n / 1e6:.1f} MB"


def _failure(status: int, payload: dict[str, Any]) -> str:
    msg = payload.get("error") or f"HTTP {status}"
    if status == 503:
        return f"error: Soulseek is not connected ({msg})"
    if status == 409:
        return f"refused: {msg}"
    return f"error: {msg}"


def _unreachable(e: Exception) -> str:
    return f"error: the Soulseek daemon is not reachable ({type(e).__name__})"


def _result_line(r: dict[str, Any]) -> str:
    if r["lossless"]:
        fmt = "lossless " + "/".join(r["formats"])
    else:
        fmt = "/".join(r["formats"])
        if r.get("bitrate_kbps"):
            lo, hi = r["bitrate_kbps"]
            fmt += f" {lo}k" if lo == hi else f" {lo}-{hi}k"
    if r.get("bit_depth") and r.get("sample_rate"):
        fmt += f" {r['bit_depth'][1]}-bit/{r['sample_rate'][1] / 1000:g}kHz"
    mins = f", {r['minutes']} min" if r.get("minutes") else ""
    if r["peer_free_slots"]:
        peer = "free slot"
    elif r.get("peer_slots"):
        peer = f"{r['peer_queue']} queued over {_n(r['peer_slots'], 'slot')}"
    else:
        peer = f"{r['peer_queue']} queued"
    busy = (f"; {_n(r['active_with_peer'], 'download')} already with this peer"
            if r.get("active_with_peer") else "")
    lines = [f"{r['handle']}  {r['folder'] or '(top level)'}",
             f"    {_n(r['tracks'], 'file')}, {fmt}, {r['size_mb']} MB{mins} — "
             f"peer {r['peer']} ({peer}, {r['peer_speed_kbs']} KB/s){busy}"]
    files = r.get("files") or []
    for f in files[:_FILES_SHOWN]:
        extra = ", ".join(x for x in (
            f"{f['minutes']} min" if f.get("minutes") else "",
            f"{f['bitrate_kbps']}k" if f.get("bitrate_kbps") and not r["lossless"] else "",
            f"{f['size_mb']} MB") if x)
        lines.append(f"    {r['handle']}#{f['n']}  {f['name']} ({extra})")
    hidden = r["tracks"] - min(len(files), _FILES_SHOWN)
    if hidden > 0:
        first = min(len(files), _FILES_SHOWN) + 1
        lines.append(f"    … {hidden} more: {r['handle']}#{first} to {r['handle']}#{r['tracks']}")
    return "\n".join(lines)


async def _search(cfg: SoulseekConfig, workspace_dir: Path,
                  library: LibraryLookup | None, screening: Screening | None,
                  args: dict[str, Any]) -> str:
    query = (args.get("query") or "").strip()
    if not query:
        return "error: query is required"
    try:
        status, payload = await _call(cfg, "POST", "/search", body={"query": query},
                                      timeout_s=cfg.search_timeout_s)
    except httpx.HTTPError as e:
        return _unreachable(e)
    if status != 200:
        return _failure(status, payload)
    found = payload.get("results") or []
    below = int(payload.get("below_bar") or 0)
    parts = []
    if found:
        parts.append(f"{_n(len(found), 'result')} for {query!r} — one peer's folder (or file) each. "
                     "Pass a result's handle to soulseek_download for the whole result, or a "
                     "file's handle (dl:…#n, listed under it) for that file alone:")
        # Peers name their own folders and files: stranger-written text, and
        # nothing makes a name short just because a valid one would be.
        parts.append(await fence_screened(
            screening, "soulseek", "\n".join(_result_line(r) for r in found), query=query))
    else:
        parts.append(f"No results on the network for {query!r}.")
    if below:
        parts.append(f"({_n(below, 'more result')} below the quality bar not shown — the "
                     f"peer advertises a lossy bitrate under the floor.)")
    if library is not None:
        # Information, never a gate: a different edition of a record we own is
        # a legitimate fetch.
        try:
            held = (await library(query)).strip()
        except Exception:
            log.debug("library lookup failed", exc_info=True)
            held = ""
        if held:
            if len(held) > _LIBRARY_CHARS:
                held = held[:_LIBRARY_CHARS] + " …"
            parts.append("\nAlready in the library (music_search):\n" + held)
    return bound_result("\n".join(parts), workspace_dir=workspace_dir, tool="soulseek_search")


async def _download(cfg: SoulseekConfig, reply_to: ReplyTo | None,
                    args: dict[str, Any]) -> str:
    handles = args.get("handles")
    if isinstance(handles, str):
        handles = [handles]
    cancel = bool(args.get("cancel"))
    ok = ("dl:", "st:") if cancel else ("dl:",)
    if not handles or not all(isinstance(h, str) and h.startswith(ok) for h in handles):
        return ("error: to cancel, handles must be dl: or st: handles" if cancel else
                "error: handles must be dl: handles (or dl:…#n) from soulseek_search")
    try:
        if cancel:
            lines = []
            for h in handles:
                status, payload = await _call(cfg, "DELETE",
                                              f"/downloads/{quote(h, safe='')}",
                                              timeout_s=cfg.call_timeout_s)
                if status != 200:
                    lines.append(f"{h}: {_failure(status, payload)}")
                elif payload.get("state") == "discarded":
                    lines.append(f"{payload['handle']}: staged copy {payload['st']} discarded")
                else:
                    lines.append(f"{payload.get('handle', h)}: cancelled, partial files deleted")
            return "\n".join(lines)
        body: dict[str, Any] = {"handles": handles}
        if reply_to is not None and (addr := reply_to()):
            body["reply_to"] = addr
        status, payload = await _call(cfg, "POST", "/downloads", body=body,
                                      timeout_s=cfg.call_timeout_s)
    except httpx.HTTPError as e:
        return _unreachable(e)
    if status != 200:
        return _failure(status, payload)
    lines = [f"{s['handle']}: started — {_n(s['files'], 'file')}, {s['size_mb']} MB from {s['peer']}"
             for s in payload.get("started", [])]
    lines += [f"{r['handle']}: refused — {r['reason']}" for r in payload.get("refused", [])]
    if payload.get("started"):
        lines.append("Running in the background. A notification comes back to this "
                     "conversation automatically when each download finishes or fails.")
    return "\n".join(lines)


def _attention_line(a: dict[str, Any]) -> str:
    kind = a["kind"]
    if kind == "staged-waiting":
        missing = f", {a['missing']} missing" if a.get("missing") else ""
        reported = {True: "its report was delivered, but it was never added or discarded",
                    False: "its report has NOT been delivered yet",
                    None: "no report was ever sent for it"}[a.get("reported")]
        return (f"- {a['folder'] or a['st']} ({a['st']}) from {a['peer']}: "
                f"{_n(a['files'], 'file')}{missing}, in staging for {a['hours']:g} hours — "
                f"{reported}. Add it with music_add, or discard it with soulseek_download "
                f"cancel=true.")
    if kind == "undelivered":
        return (f"- A {a['event_kind']} report (event {a['event']}) has not reached the "
                f"gateway after {_n(a['attempts'], 'attempt')} over {a['hours']:g} hours: "
                f"{a.get('last_error') or 'no error recorded'}")
    if kind == "not-connected":
        return f"- NOT connected to Soulseek: {a['detail']}"
    if kind == "kicked":
        return (f"- The server kicked this session at {_when(a.get('at'))} "
                "(the account logged in elsewhere?)")
    if kind == "admin-message":
        return f"- Server admin message ({_when(a.get('at'))}): {a['message']}"
    return f"- {kind}: {a}"


async def _status(cfg: SoulseekConfig, args: dict[str, Any]) -> str:
    try:
        status, s = await _call(cfg, "GET", "/status", timeout_s=cfg.call_timeout_s)
    except httpx.HTTPError as e:
        return _unreachable(e)
    if status != 200:
        return _failure(status, s)
    attention = s.get("attention") or []
    if s.get("logged_in"):
        head = f"Connected as {s['username']}."
    elif any(a["kind"] == "not-connected" for a in attention):
        head = "Not connected (see below)."
    else:
        head = "Not connected yet: logging in."
    shares = s.get("shares") or {}
    if shares:
        head += f" Sharing {shares['files']} files in {shares['folders']} folders."
    up = s.get("uploads") or {}
    done = up.get("last_24h") or {}
    day = ", ".join(f"{n} {k}" for k, n in sorted(done.items())) or "none"
    lines = [head, f"Uploads: {up.get('active', 0)} active, {up.get('queued', 0)} queued "
                   f"({up.get('slots')} slots); ended in the last 24 hours: {day}."]
    downs = s.get("downloads") or []
    if downs:
        lines.append("Downloading:")
        for d in downs:
            states = ", ".join(f"{n} {k}" for k, n in sorted(d["states"].items()))
            pos = f", place {d['queue_position']} in the peer's queue" if d.get("queue_position") else ""
            lines.append(f"- {_label(d)} from {d['peer']}: {states}{pos}")
    else:
        lines.append("No downloads in progress.")
    lines.append(f"Wishlist: {_n(s.get('wishlist', 0), 'entry', 'entries')}.")
    if attention:
        lines += ["", "Needs attention:"] + [_attention_line(a) for a in attention]
    else:
        lines += ["", "Nothing needs attention."]
    return "\n".join(lines)


_WHERE = {
    "waiting": "staged copy {st} still waiting in staging",
    "added": "added to the library",
    "discarded": "staged copy discarded",
    "expired": "staged copy expired unadded",
}


async def _history(cfg: SoulseekConfig, workspace_dir: Path, args: dict[str, Any]) -> str:
    hours = args.get("hours", 24)
    try:
        hours = float(hours)
    except (TypeError, ValueError):
        return "error: hours must be a number"
    try:
        status, h = await _call(cfg, "GET", f"/history?hours={hours:g}",
                                timeout_s=cfg.call_timeout_s)
    except httpx.HTTPError as e:
        return _unreachable(e)
    if status != 200:
        return _failure(status, h)
    lines = [f"Soulseek history, last {hours:g} hours — a record only; anything that still "
             f"needs action is in soulseek_status."]
    downs = h.get("downloads") or []
    lines.append(f"Downloads ({len(downs)}):" if downs else "Downloads: none.")
    for d in downs:
        what = d["state"]
        if d.get("failures"):
            what += f", {_n(len(d['failures']), 'file')} missing"
        where = d.get("staged_where")
        if where:
            what += "; " + _WHERE.get(where, where).format(st=d.get("staged"))
            if where != "waiting" and d.get("staged_end_at"):
                what += f" {_when(d['staged_end_at'])}"
        lines.append(f"- {_label(d)} from {d['peer']}, ended {_when(d.get('finished'))}: {what}")
        for f in (d.get("failures") or [])[:3]:
            lines.append(f"    {f['name']}: {f['reason']}")
    ups = h.get("uploads") or []
    lines.append(f"Uploads ({len(ups)}):" if ups else "Uploads: none.")
    for u in ups:
        reason = f" — {u['reason']}" if u.get("reason") else ""
        lines.append(f"- {u['path'].replace(chr(92), '/')} to {u['peer']}, {u['state']} "
                     f"{_when(u.get('finished'))} ({_mb(u.get('bytes'))} of "
                     f"{_mb(u.get('size'))}){reason}")
    return bound_result("\n".join(lines), workspace_dir=workspace_dir, tool="soulseek_history")


async def _wishlist(cfg: SoulseekConfig, reply_to: ReplyTo | None,
                    args: dict[str, Any]) -> str:
    action = args.get("action") or "list"
    try:
        if action == "list":
            status, p = await _call(cfg, "GET", "/wishlist", timeout_s=cfg.call_timeout_s)
            if status != 200:
                return _failure(status, p)
            wishes = p.get("wishes") or []
            if not wishes:
                return "The wishlist is empty."
            return "\n".join(f"wish {w['id']}: {w['query']!r}" for w in wishes)
        if action == "add":
            query = (args.get("query") or "").strip()
            if not query:
                return "error: query is required to add a wish"
            body: dict[str, Any] = {"query": query}
            if reply_to is not None and (addr := reply_to()):
                body["reply_to"] = addr
            status, p = await _call(cfg, "POST", "/wishlist", body=body,
                                    timeout_s=cfg.call_timeout_s)
            if status != 200:
                return _failure(status, p)
            return (f"wish {p['id']}: {p['query']!r} — searched in turn, one wish per "
                    "server interval; new matches are reported back to this "
                    "conversation as they appear.")
        if action == "remove":
            wish_id = args.get("id")
            if not isinstance(wish_id, int):
                return "error: id (an integer from soulseek_wishlist list) is required"
            status, p = await _call(cfg, "DELETE", f"/wishlist/{wish_id}",
                                    timeout_s=cfg.call_timeout_s)
            return f"wish {wish_id} removed" if status == 200 else _failure(status, p)
    except httpx.HTTPError as e:
        return _unreachable(e)
    return f"error: unknown action {action!r} (add, list, remove)"


def build_soulseek_tools(cfg: SoulseekConfig, workspace_dir: Path,
                         library: LibraryLookup | None = None,
                         reply_to: ReplyTo | None = None,
                         screening: Screening | None = None) -> dict[str, Tool]:
    tools = [
        Tool(
            name="soulseek_search",
            description=(
                "Search the Soulseek network for music the library does not hold. Takes "
                "several seconds. Each result is one peer's folder (an album, as that peer "
                "keeps it) or a single file, with format, bitrate or bit depth, size, and "
                "how busy the peer is. Two kinds of handle: the result's own (dl:…) "
                "stands for EVERY file listed under it, and each file has its own "
                "(dl:…#n) for just that file. Only files that matched the search are in a "
                "result. Also lists what the library already holds that matches — "
                "information, not a reason to skip a different edition."
            ),
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string",
                                         "description": "Words to match, e.g. artist and album."}},
                "required": ["query"],
            },
            run=functools.partial(_search, cfg, workspace_dir, library, screening),
        ),
        Tool(
            name="soulseek_download",
            description=(
                "Start downloads, or cancel them with cancel=true. A result's handle "
                "(dl:…) already includes every file listed under it: for a whole album "
                "pass that one handle, never its file handles as well. A file handle "
                "(dl:…#n) downloads only that file; several file handles of one result "
                "are one download. Different results are separate downloads, never "
                "alternatives. Returns at once: the download runs in the background, and "
                "a notification comes back to this conversation automatically when it "
                "finishes or fails. To cancel, pass the handle exactly as the start "
                "reported it: a download in progress stops and its partial files are "
                "deleted; one that already finished has its staged copy discarded (its "
                "dl: or its st: handle). An added download cannot be cancelled."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "handles": {"type": "array", "items": {"type": "string"}},
                    "cancel": {"type": "boolean", "description": "Cancel these instead."},
                },
                "required": ["handles"],
            },
            run=functools.partial(_download, cfg, reply_to),
        ),
        Tool(
            name="soulseek_status",
            description=(
                "The Soulseek connection now: downloads in progress (with the peer's "
                "queue position), uploads, the wishlist size, and what needs attention — "
                "only things stuck right now: a staged download nobody added or "
                "discarded, a report that never reached its conversation, the session "
                "being down. Each finished download was already reported to the "
                "conversation that asked for it, so finished downloads are not listed "
                "here (see soulseek_history). Read-only."
            ),
            input_schema={"type": "object", "properties": {}},
            run=functools.partial(_status, cfg),
        ),
        Tool(
            name="soulseek_history",
            description=(
                "A record of downloads and uploads that ended in the last N hours "
                "(default 24), newest first: for each download its outcome and where its "
                "staged copy is now (waiting, added to the library, discarded, expired); "
                "for each upload who took what. History only — nothing listed here needs "
                "action unless soulseek_status says so. Read-only."
            ),
            input_schema={"type": "object", "properties": {
                "hours": {"type": "number", "description": "How far back (default 24, max 744)."}}},
            run=functools.partial(_history, cfg, workspace_dir),
        ),
        Tool(
            name="soulseek_wishlist",
            description=(
                "Saved searches the daemon repeats in the background, one per server "
                "interval in turn. New matches are reported back to this conversation "
                "as they appear. Actions: "
                "add (query), list, remove (id)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["add", "list", "remove"]},
                    "query": {"type": "string"},
                    "id": {"type": "integer"},
                },
                "required": ["action"],
            },
            run=functools.partial(_wishlist, cfg, reply_to),
        ),
    ]
    return {t.name: t for t in tools}
