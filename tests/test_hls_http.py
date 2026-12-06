"""``/hls/…`` routes: the page, files with their cache headers, the beacon.

PUBLIC MIRROR: neutral placeholders only.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from claw.config import HlsConfig
from claw.hls import HlsSets
from claw.hls_http import HlsInterface

SID = "abcdefgh1234"


@pytest.fixture
def sets(tmp_path):
    cfg = HlsConfig(enabled=True, dir=tmp_path / "hls", base_url="http://h:1",
                    title="Radio <Test>")
    d = cfg.dir / SID
    d.mkdir(parents=True)
    (d / "playlist.m3u8").write_text("#EXTM3U\n")
    (d / "seg00000.m4s").write_bytes(b"\0" * 16)
    (d / "manifest.json").write_text('{"entries": [], "closed": true}')
    (d / "encoder.log").write_text("secret")
    s = HlsSets(cfg)
    s.recover()
    return s


@pytest.fixture
async def client(sets):
    app = web.Application()
    for method, path, handler in HlsInterface(sets).routes():
        app.router.add_route(method, path, handler)
    async with TestClient(TestServer(app)) as c:
        yield c


async def test_the_bare_path_redirects_to_the_newest_set(client):
    r = await client.get("/hls/", allow_redirects=False)
    assert r.status == 302 and r.headers["Location"] == f"/hls/{SID}/"
    r = await client.get(f"/hls/{SID}", allow_redirects=False)
    assert r.status == 302 and r.headers["Location"] == f"/hls/{SID}/"


async def test_the_page_carries_the_configured_title_escaped(client):
    r = await client.get(f"/hls/{SID}/")
    body = await r.text()
    assert r.status == 200 and "<title>Radio &lt;Test&gt;</title>" in body
    assert "{{TITLE}}" not in body and "../static/hls.min.js" in body
    assert (await client.get("/hls/zzzzzzzzzzzz/")).status == 404


async def test_hlsjs_is_served_from_the_package(client):
    r = await client.get("/hls/static/hls.min.js")
    assert r.status == 200 and "javascript" in r.headers["Content-Type"]
    assert len(await r.read()) > 100_000


async def test_files_carry_cache_headers_by_kind(client):
    r = await client.get(f"/hls/{SID}/playlist.m3u8")
    assert r.status == 200 and r.headers["Cache-Control"] == "no-cache"
    assert r.headers["Content-Type"] == "application/vnd.apple.mpegurl"
    r = await client.get(f"/hls/{SID}/manifest.json")
    assert r.headers["Cache-Control"] == "no-cache"
    r = await client.get(f"/hls/{SID}/seg00000.m4s")
    assert r.status == 200 and "immutable" in r.headers["Cache-Control"]


@pytest.mark.parametrize("path", [
    f"/hls/{SID}/encoder.log", f"/hls/{SID}/seg00009.m4s", f"/hls/{SID}/..%2Fx",
    "/hls/../etc/passwd", f"/hls/{SID}/beacon",
])
async def test_anything_else_is_a_404(client, path):
    assert (await client.get(path)).status == 404


async def test_a_beacon_is_recorded(client, sets):
    r = await client.post(f"/hls/{SID}/beacon", data='{"position_s": 12.5, "paused": false}')
    assert r.status == 204
    b = sets.sets[SID].beacon
    assert b.position_s == 12.5 and b.paused is False


@pytest.mark.parametrize("body,status", [
    ("not json", 400), ('{"paused": false}', 400), ('{"position_s": -1}', 400),
    ('{"position_s": 1, "paused": "yes"}', 400), ('{"position_s": "NaN"}', 400),
    ("x" * 2000, 413),
])
async def test_a_bad_beacon_is_refused(client, body, status):
    assert (await client.post(f"/hls/{SID}/beacon", data=body)).status == status


async def test_a_beacon_for_an_unknown_set_is_a_404(client):
    r = await client.post("/hls/zzzzzzzzzzzz/beacon", data='{"position_s": 1}')
    assert r.status == 404


async def test_with_no_set_the_bare_path_is_a_titled_page_that_refreshes(tmp_path):
    cfg = HlsConfig(enabled=True, dir=tmp_path / "none", base_url="http://h:1",
                    title="Radio <Test>")
    app = web.Application()
    for method, path, handler in HlsInterface(HlsSets(cfg)).routes():
        app.router.add_route(method, path, handler)
    async with TestClient(TestServer(app)) as c:
        r = await c.get("/hls/", allow_redirects=False)
        body = await r.text()
    assert r.status == 200 and "text/html" in r.headers["Content-Type"]
    assert "<h1>Radio &lt;Test&gt;</h1>" in body and 'http-equiv="refresh"' in body
