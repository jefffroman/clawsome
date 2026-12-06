"""``/hls/…`` — HLS sets and their player page, mounted on :class:`claw.ingress.Ingress`.

Read-only except for the beacon, which is the player telling the gateway where
it is. Nothing here ever tells the player anything: the listening device's own controls
run the set.

Every path is matched against a strict pattern (:data:`claw.hls.SET_ID`,
:data:`claw.hls.SET_FILE`) before anything touches the filesystem, so no
request can name a file outside a set directory. Set ids are unguessable, so a
set's URL is its only key — the same posture as the rest of the ingress, which
is reachable on the private network only and never forwarded.
"""
from __future__ import annotations

import html
import json
import logging
import math
from importlib import resources

from claw.hls import SET_ID, HlsSets

log = logging.getLogger("claw.hls")

_MAX_BEACON = 1024
_TYPES = {
    ".m3u8": "application/vnd.apple.mpegurl",
    ".mp4": "audio/mp4",
    ".m4s": "audio/mp4",
    ".json": "application/json",
}
# The playlist and manifest change while a set grows; never let a cache hold
# them. Segments and the init segment are written once under a set id nobody
# reuses, so they may be cached for good.
_NO_CACHE = "no-cache"
_IMMUTABLE = "public, max-age=604800, immutable"


def _static(name: str) -> bytes:
    return resources.files("claw").joinpath("hls_static", name).read_bytes()


class HlsInterface:
    def __init__(self, sets: HlsSets) -> None:
        self.sets = sets
        self._page = _static("index.html").decode().replace(
            "{{TITLE}}", html.escape(sets.cfg.title))
        self._js = _static("hls.min.js")
        self._empty = _static("empty.html").decode().replace(
            "{{TITLE}}", html.escape(sets.cfg.title))

    def routes(self) -> list[tuple[str, str, object]]:
        return [
            ("GET", "/hls", self._newest),
            ("GET", "/hls/", self._newest),
            ("GET", "/hls/static/hls.min.js", self._hlsjs),
            ("GET", "/hls/{sid}", self._slash),
            ("GET", "/hls/{sid}/", self._player),
            ("GET", "/hls/{sid}/{name}", self._file),
            ("POST", "/hls/{sid}/beacon", self._beacon),
        ]

    async def _newest(self, request):
        from aiohttp import web
        sid = self.sets.newest_id()
        if sid is None:
            # The bookmarked address: a page, not an error, that reloads itself
            # into the first set once there is one.
            return web.Response(text=self._empty, content_type="text/html",
                                headers={"Cache-Control": _NO_CACHE})
        raise web.HTTPFound(f"/hls/{sid}/")

    async def _slash(self, request):
        from aiohttp import web
        sid = request.match_info["sid"]
        if not SET_ID.fullmatch(sid):
            raise web.HTTPNotFound()
        raise web.HTTPFound(f"/hls/{sid}/")

    async def _player(self, request):
        from aiohttp import web
        sid = request.match_info["sid"]
        if not SET_ID.fullmatch(sid) or not (self.sets.cfg.dir / sid).is_dir():
            raise web.HTTPNotFound()
        return web.Response(text=self._page, content_type="text/html",
                            headers={"Cache-Control": _NO_CACHE})

    async def _hlsjs(self, request):
        from aiohttp import web
        return web.Response(body=self._js, content_type="application/javascript",
                            headers={"Cache-Control": "public, max-age=86400"})

    async def _file(self, request):
        from aiohttp import web
        path = self.sets.file(request.match_info["sid"], request.match_info["name"])
        if path is None:
            raise web.HTTPNotFound()
        cache = _IMMUTABLE if path.suffix in (".m4s", ".mp4") else _NO_CACHE
        return web.FileResponse(path, headers={
            "Content-Type": _TYPES.get(path.suffix, "application/octet-stream"),
            "Cache-Control": cache,
        })

    async def _beacon(self, request):
        from aiohttp import web
        sid = request.match_info["sid"]
        if not SET_ID.fullmatch(sid):
            raise web.HTTPNotFound()
        if (request.content_length or 0) > _MAX_BEACON:
            raise web.HTTPRequestEntityTooLarge(max_size=_MAX_BEACON,
                                                actual_size=request.content_length)
        raw = await request.content.read(_MAX_BEACON + 1)
        if len(raw) > _MAX_BEACON:
            raise web.HTTPRequestEntityTooLarge(max_size=_MAX_BEACON, actual_size=len(raw))
        # sendBeacon posts text/plain, so the body is parsed whatever it is labelled.
        try:
            body = json.loads(raw)
            pos = float(body["position_s"])
            paused = body.get("paused", False)
        except (ValueError, KeyError, TypeError):
            raise web.HTTPBadRequest(text="expected {position_s: number, paused: bool}")
        if not math.isfinite(pos) or pos < 0 or not isinstance(paused, bool):
            raise web.HTTPBadRequest(text="expected {position_s: number >= 0, paused: bool}")
        if not self.sets.beacon(sid, pos, paused):
            raise web.HTTPNotFound()
        return web.Response(status=204)
