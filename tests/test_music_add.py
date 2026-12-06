"""music_add: staged download → library + catalogue, refusing rather than guessing.

PUBLIC MIRROR: neutral placeholders only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from claw import music_add, music_db, music_ingest
from claw.config import MusicConfig
from claw.music_add import AddRefused, plan, safe_component, staged_dir
from claw.tools.music import build_music_tools

from test_music import BT, WIRED, catalog, ipc_calls, library_root  # noqa: F401 (fixtures)


@pytest.fixture
def staging(tmp_path) -> Path:
    d = tmp_path / "staging"
    d.mkdir()
    return d


def _stage(staging: Path, token: str, files: dict[str, dict], **manifest) -> str:
    d = staging / token
    d.mkdir()
    entries = []
    for name, tags in files.items():
        (d / name).write_bytes(b"not really audio")
        entries.append({"file": name, "tags": tags})
    (d / "manifest.json").write_text(json.dumps({"files": entries, **manifest}))
    return f"st:{token}"


@pytest.fixture(autouse=True)
def no_ffmpeg(monkeypatch):
    """Nothing here decodes audio."""
    monkeypatch.setattr(music_ingest, "measure", lambda p: {
        "lufs": -14.0, "true_peak_dbfs": -1.0, "lra_lu": 6.0})
    monkeypatch.setattr(music_ingest, "probe", lambda p, timeout=60.0: {
        "duration_s": 100.0, "tags": {}})


# --- naming ------------------------------------------------------------------

@pytest.mark.parametrize("raw,safe", [
    ("Song", "Song"),
    ("A/B\\C", "A-B-C"),
    ("Title: Part 2", "Title - Part 2"),
    ("../../etc/passwd", "-..-etc-passwd"),
    ("  .hidden  ", "hidden"),
    ("tab\there\x00", "tab here"),
])
def test_safe_component(raw, safe):
    assert safe_component(raw) == safe


@pytest.mark.parametrize("raw", ["", "  ", "..", "\x00\x01"])
def test_safe_component_refuses_nothing(raw):
    with pytest.raises(AddRefused):
        safe_component(raw)


def test_staged_handle_validation(staging):
    for bad in ("st:../x", "dl:abc", "st:", "x", "st:a/b"):
        with pytest.raises(AddRefused):
            staged_dir(staging, bad)
    with pytest.raises(AddRefused, match="not in staging"):
        staged_dir(staging, "st:missing")


async def test_plan_names_from_tags(library_root, staging):
    h = _stage(staging, "aaaa0001", {
        "001 01.flac": {"track": "1/2", "title": "First Song"},
        "002 02.flac": {"track": "2", "title": "Second: The Return"},
    }, peer="peer-1", folder="music\\X\\Y")
    p = await plan(library_root, staging, h, artist="New Band", album="Debut")
    assert [rel for _, rel in p.files] == [
        "New Band/Debut/01 - First Song.flac",
        "New Band/Debut/02 - Second - The Return.flac"]
    assert p.provenance == {"source": "soulseek", "st": h, "peer": "peer-1",
                            "folder": "music\\X\\Y"}
    assert p.new_artist


async def test_multi_disc_prefix(library_root, staging):
    h = _stage(staging, "aaaa0002", {
        "001 a.flac": {"track": "1", "disc": "1/2", "title": "A"},
        "002 b.flac": {"track": "1", "disc": "2/2", "title": "B"},
    })
    p = await plan(library_root, staging, h, artist="New Band", album="Double")
    assert [rel.rsplit("/", 1)[1] for _, rel in p.files] == ["1-01 - A.flac", "2-01 - B.flac"]


async def test_untagged_falls_back_to_file_name(library_root, staging):
    d = staging / "aaaa0003"
    d.mkdir()
    (d / "001 07 - Untagged Song.mp3").write_bytes(b"x")
    p = await plan(library_root, staging, "st:aaaa0003", artist="Someone", album=None)
    assert p.files[0][1] == "Someone/Singles/01 - Untagged Song.mp3"


async def test_existing_artist_reused_ignoring_case_and_accents(library_root, staging):
    h = _stage(staging, "aaaa0004", {"001 x.mp3": {"title": "New One"}})
    p = await plan(library_root, staging, h, artist="motorhead", album="Later Record")
    assert p.artist_dir == "Motörhead" and not p.new_artist
    assert "existing artist" in p.notes[0]


async def test_near_artist_refused_with_the_existing_name(library_root, staging):
    h = _stage(staging, "aaaa0005", {"001 x.mp3": {"title": "T"}})
    with pytest.raises(AddRefused, match="Guns N' Roses"):
        await plan(library_root, staging, h, artist="Guns N Rose", album="A")
    p = await plan(library_root, staging, h, artist="Guns N Rose", album="A", new_artist=True)
    assert p.artist_dir == "Guns N Rose"


async def test_existing_album_refused_unless_merge(library_root, staging):
    h = _stage(staging, "aaaa0006", {"001 x.mp3": {"track": "5", "title": "Bonus"}})
    with pytest.raises(AddRefused, match="already exists"):
        await plan(library_root, staging, h, artist="Motörhead", album="ace of spades")
    p = await plan(library_root, staging, h, artist="Motörhead", album="ace of spades", merge=True)
    assert p.files[0][1] == "Motörhead/Ace of Spades/05 - Bonus.mp3" and p.merging


async def test_never_overwrites(library_root, staging):
    h = _stage(staging, "aaaa0007", {"001 x.mp3": {"track": "1", "title": "Overkill"}})
    with pytest.raises(AddRefused, match="nothing is ever overwritten"):
        await plan(library_root, staging, h, artist="Motörhead", album="Overkill", merge=True)


async def test_name_collision_inside_one_add(library_root, staging):
    h = _stage(staging, "aaaa0008", {"001 a.mp3": {"track": "1", "title": "Same"},
                                     "002 b.mp3": {"track": "1", "title": "Same"}})
    with pytest.raises(AddRefused, match="both be named"):
        await plan(library_root, staging, h, artist="X", album="Y")


async def test_symlinks_in_staging_are_ignored(library_root, staging, tmp_path):
    d = staging / "aaaa0009"
    d.mkdir()
    secret = tmp_path / "secret.mp3"
    secret.write_bytes(b"x")
    (d / "001 link.mp3").symlink_to(secret)
    with pytest.raises(AddRefused, match="no audio files"):
        await plan(library_root, staging, "st:aaaa0009", artist="X", album="Y")


async def test_copy_one_never_overwrites(tmp_path):
    root = tmp_path / "lib"
    src = tmp_path / "s.mp3"
    src.write_bytes(b"new")
    await music_add.copy_one(root, src, "A/B/01 - x.mp3", ())
    assert (root / "A/B/01 - x.mp3").read_bytes() == b"new"
    with pytest.raises(AddRefused):
        await music_add.copy_one(root, src, "A/B/01 - x.mp3", ())


async def test_copy_one_through_a_command(tmp_path):
    root = tmp_path / "lib"
    helper = tmp_path / "helper.py"
    helper.write_text(
        "import sys, shutil, os\n"
        f"root = {str(root)!r}\n"
        "dest = os.path.join(root, sys.argv[2])\n"
        "if os.path.exists(dest): sys.exit('exists')\n"
        "os.makedirs(os.path.dirname(dest), exist_ok=True); shutil.copy(sys.argv[1], dest)\n")
    src = tmp_path / "s.mp3"
    src.write_bytes(b"x")
    cmd = (sys.executable, str(helper))
    await music_add.copy_one(root, src, "A/B/c.mp3", cmd)
    assert (root / "A/B/c.mp3").exists()
    with pytest.raises(AddRefused, match="exists"):
        await music_add.copy_one(root, src, "A/B/c.mp3", cmd)


# --- the tool ------------------------------------------------------------------

@pytest.fixture
def add_tool(tmp_path, catalog, library_root, staging, ipc_calls):  # noqa: F811
    cfg = MusicConfig(enabled=True, exposed_to=("example",), library_root=library_root,
                      mpv_socket=tmp_path / "mpv.sock", db_path=catalog,
                      outputs=(BT, WIRED), staging_dir=staging)
    tools = build_music_tools(cfg, Path("/nonexistent/blueutil"), "example")
    return tools, cfg


def test_no_staging_no_tool(tmp_path, catalog, library_root, ipc_calls):  # noqa: F811
    cfg = MusicConfig(enabled=True, exposed_to=("example",), library_root=library_root,
                      db_path=catalog, outputs=(BT, WIRED))
    assert "music_add" not in build_music_tools(cfg, Path("/x"), "example")


async def test_add_copies_catalogues_and_logs_provenance(add_tool, staging, library_root):
    tools, cfg = add_tool
    h = _stage(staging, "bbbb0001", {"001 a.flac": {"track": "1", "title": "Opener"},
                                     "002 b.flac": {"track": "2", "title": "Closer"}},
               peer="peer-9", folder="share\\Band\\LP")
    out = await tools["music_add"].run({"handle": h, "artist": "Fresh Band", "album": "LP"})
    assert out.startswith("Added 2 of 2 file(s) to Fresh Band/LP")
    assert (library_root / "Fresh Band/LP/01 - Opener.flac").exists()
    con = music_db.connect(cfg.db_path)
    rows = music_db.added_since(con, "2000-01-01")
    con.close()
    assert [r["subject"] for r in rows] == ["Fresh Band/LP/01 - Opener.flac",
                                            "Fresh Band/LP/02 - Closer.flac"]
    assert json.loads(rows[0]["new"])["peer"] == "peer-9"
    assert rows[0]["by"] == "example"

    assert not (staging / "bbbb0001").exists()          # staged copy cleared
    assert "staged copy is cleared" in out

    hist = await tools["music_history"].run({})
    assert "added via soulseek from peer-9" in hist
    arrivals = await tools["music_history"].run({"added_since_hours": 24})
    assert "1 record" in arrivals and "Fresh Band — LP" in arrivals
    assert "2 tracks, via soulseek from peer-9, by example" in arrivals
    assert (await tools["music_history"].run({"added_since_hours": 24, "query": "x"})
            ).startswith("error:")
    found = await tools["music_search"].run({"query": "Fresh Band"})
    assert "Opener" in found or "LP" in found


async def test_add_refusal_is_a_refusal(add_tool, staging):
    tools, _ = add_tool
    h = _stage(staging, "bbbb0002", {"001 a.mp3": {"title": "x"}})
    out = await tools["music_add"].run({"handle": h, "artist": "Guns N Rose", "album": "Z"})
    assert out.startswith("refused:") and "Guns N' Roses" in out



async def test_partial_add_keeps_the_staged_copy(add_tool, staging, library_root, monkeypatch):
    tools, _ = add_tool
    h = _stage(staging, "bbbb0003", {"001 a.flac": {"track": "1", "title": "One"},
                                     "002 b.flac": {"track": "2", "title": "Two"}})
    real = music_add.copy_one
    calls = []

    async def flaky(root, src, rel, cmd):
        calls.append(rel)
        if len(calls) == 2:
            raise AddRefused("disk full")
        return await real(root, src, rel, cmd)
    monkeypatch.setattr(music_add, "copy_one", flaky)
    out = await tools["music_add"].run({"handle": h, "artist": "Half Band", "album": "Half"})
    assert "Added 1 of 2" in out and "disk full" in out and "kept" in out
    assert (staging / "bbbb0003").exists()


def test_clear_staged_refuses_outside_staging(tmp_path):
    root = tmp_path / "staging"
    root.mkdir()
    other = tmp_path / "elsewhere"
    other.mkdir()
    with pytest.raises(OSError):
        music_add.clear_staged(root, other)
    inside = root / "x1"
    inside.mkdir()
    music_add.clear_staged(root, inside)
    assert not inside.exists()
