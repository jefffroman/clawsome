"""Bring a staged download into the library: name it, copy it, catalogue it.

Staging holds finished downloads (``st:`` handles), one directory each, written
by the Soulseek daemon — or anything else that drops audio there, such as a rip.
``music_add`` decides where each file belongs, copies it into the library, and
ingests it.

**The destination path is catalogue data**: ingest takes artist and album from
the tree, not from tags. That is why naming is the agent's decision, and why
every rule here refuses rather than guesses:

- never overwrite a file;
- never fuse into an existing album unless asked (``merge``): a deluxe edition
  added into ``Exodus/`` would silently become the same record;
- no automatic `` (2)`` suffixes — every name in the library is one somebody chose;
- an artist that *nearly* matches an existing one is refused with the existing
  name offered, so "David Ware" does not become a second artist beside
  "David S. Ware" (``new_artist`` says it really is someone else).

Tags come from strangers' files. They are used only to *propose* file names,
and every name is sanitised into a single safe path component before use.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import os
import re
import shutil
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claw.music import AUDIO_EXTS, _display

_ST = re.compile(r"^st:([A-Za-z0-9_-]{1,64})$")
_STAGED_PREFIX = re.compile(r"^\d{3} ")              # the daemon's ordering prefix
_LEADING_NUMBER = re.compile(r"^\s*(?:\d{1,2}\s*[-_]\s*)?\d{1,3}\s*[-._)]*\s+(?=\S)")
_MAX_NAME_BYTES = 180
_WS = re.compile(r"\s+")


class AddRefused(ValueError):
    """The add will not happen; the message is written for the agent."""


@dataclass
class Plan:
    staged: Path
    artist_dir: str
    album_dir: str
    files: list[tuple[Path, str]] = field(default_factory=list)   # (source, dest relative to root)
    notes: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    merging: bool = False
    new_artist: bool = False


def safe_component(name: str) -> str:
    """One path component: no separators, no control characters, no leading
    dot, bounded length. Raises AddRefused if nothing usable is left."""
    s = unicodedata.normalize("NFC", str(name))
    s = "".join(" " if c.isspace() else c for c in s)          # tabs, newlines → space
    s = "".join(c for c in s if unicodedata.category(c)[0] != "C")
    s = s.replace("/", "-").replace("\\", "-").replace(":", " -")
    s = _WS.sub(" ", s).strip().lstrip(".").strip(" .")
    while len(s.encode()) > _MAX_NAME_BYTES:
        s = s[:-1].rstrip()
    if not s or s in (".", ".."):
        raise AddRefused(f"{name!r} does not make a usable name")
    return s


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", _display(name)).casefold()
    s = "".join(c for c in s if not unicodedata.combining(c))
    return _WS.sub(" ", re.sub(r"[^\w\s]", " ", s)).strip()


def staged_dir(staging_root: Path, handle: str) -> Path:
    m = _ST.match(handle or "")
    if not m:
        raise AddRefused("handle must be an st: handle from a finished download")
    d = (staging_root / m.group(1))
    if d.is_symlink() or not d.is_dir():
        raise AddRefused(f"{handle} is not in staging (already reaped, or never staged)")
    if d.resolve().parent != staging_root.resolve():
        raise AddRefused(f"{handle} resolves outside staging")
    return d


def _staged_files(d: Path) -> list[Path]:
    files = sorted(p for p in d.iterdir()
                   if p.suffix.lower() in AUDIO_EXTS and p.is_file() and not p.is_symlink())
    if not files:
        raise AddRefused("nothing to add: no audio files in that staged download")
    return files


def _manifest(d: Path) -> dict[str, Any]:
    try:
        m = json.loads((d / "manifest.json").read_text())
    except (OSError, ValueError):
        return {}
    return m if isinstance(m, dict) else {}


def _int_prefix(v: Any) -> int | None:
    m = re.match(r"\s*(\d{1,3})", str(v or ""))
    return int(m.group(1)) if m and int(m.group(1)) > 0 else None


def _title_from_name(p: Path) -> str:
    stem = _STAGED_PREFIX.sub("", p.stem)
    return _LEADING_NUMBER.sub("", stem).strip() or stem


def resolve_artist(root: Path, artist: str, new_artist: bool) -> tuple[str, bool, list[str]]:
    """(directory name, is_new, notes). Exact match (ignoring case, accents and
    punctuation) reuses the existing directory; a near match refuses."""
    wanted = safe_component(artist)
    existing = [p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    by_norm = {_norm(n): n for n in existing}
    if _norm(wanted) in by_norm:
        found = by_norm[_norm(wanted)]
        notes = [] if found == wanted else [f"filed under the existing artist {found!r}"]
        return found, False, notes
    if not new_artist:
        target = _norm(wanted)
        words = set(target.split())
        near = difflib.get_close_matches(target, list(by_norm), n=3, cutoff=0.82)
        near += [k for k in by_norm if words and words <= set(k.split()) and k not in near]
        if near:
            names = ", ".join(repr(by_norm[k]) for k in near[:3])
            raise AddRefused(
                f"no artist {wanted!r} in the library, but {names} is close. Pass that "
                f"name as artist to file it there, or new_artist=true if it is "
                f"someone else.")
    return wanted, True, [f"new artist {wanted!r}"]


async def _probe_tags(path: Path) -> dict[str, Any]:
    from claw import music_ingest
    try:
        pr = await asyncio.to_thread(music_ingest.probe, path)
    except Exception:
        return {}
    return {k.lower(): v for k, v in (pr.get("tags") or {}).items()}


async def plan(root: Path, staging_root: Path, handle: str, *, artist: str, album: str | None,
               title: str | None = None, merge: bool = False,
               new_artist: bool = False) -> Plan:
    d = staged_dir(staging_root, handle)
    files = _staged_files(d)
    manifest = _manifest(d)
    tags_by_file = {f.get("file"): (f.get("tags") or {}) for f in manifest.get("files") or []
                    if isinstance(f, dict)}
    if not (artist or "").strip():
        raise AddRefused("artist is required — the directory it is filed under")
    if not album and len(files) > 1:
        raise AddRefused("album is required when adding more than one file")
    if title and len(files) > 1:
        raise AddRefused("title names a single file; this download has several")

    artist_dir, is_new_artist, notes = resolve_artist(root, artist, new_artist)
    album_name = safe_component(album or "Singles")
    album_dir, merging = album_name, False
    artist_path = root / artist_dir
    if artist_path.is_dir():
        for p in artist_path.iterdir():
            if p.is_dir() and _norm(p.name) == _norm(album_name):
                if not merge and album:
                    raise AddRefused(
                        f"{artist_dir}/{p.name} already exists. Pick a distinct album name "
                        f"(e.g. {album_name + ' (Deluxe)'!r}) or pass merge=true to add "
                        f"these tracks to that record.")
                album_dir, merging = p.name, True
                break

    discs = set()
    rows = []
    for i, f in enumerate(files, 1):
        tags = tags_by_file.get(f.name)
        if tags is None:
            tags = await _probe_tags(f)
        disc = _int_prefix(tags.get("disc"))
        if disc:
            discs.add(disc)
        rows.append((f, tags, _int_prefix(tags.get("track")) or i, disc))
    multi_disc = len(discs) > 1

    out: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for f, tags, n, disc in rows:
        name = title if title else (tags.get("title") or _title_from_name(f))
        prefix = f"{disc}-{n:02d}" if multi_disc and disc else f"{n:02d}"
        fname = safe_component(f"{prefix} - {safe_component(name)}") + f.suffix.lower()
        rel = f"{artist_dir}/{album_dir}/{fname}"
        if rel.casefold() in seen:
            raise AddRefused(f"two files would both be named {fname!r}; add them separately "
                             f"with title=")
        seen.add(rel.casefold())
        if (root / rel).exists():
            raise AddRefused(f"{rel} already exists; nothing is ever overwritten")
        out.append((f, rel))

    prov = {"source": "staging", "st": handle}
    for k in ("peer", "folder"):
        if manifest.get(k):
            prov[k] = str(manifest[k])[:300]
    if manifest.get("peer"):
        prov["source"] = "soulseek"
    if merging:
        notes.append(f"merged into the existing record {artist_dir}/{album_dir}")
    return Plan(staged=d, artist_dir=artist_dir, album_dir=album_dir, files=out, notes=notes,
                provenance=prov, merging=merging, new_artist=is_new_artist)


def clear_staged(staging_root: Path, staged: Path) -> None:
    """Remove a staged download once it is fully in the library. Refuses
    anything that is not a direct child of staging."""
    staged = Path(staged)
    if staged.is_symlink() or staged.resolve().parent != Path(staging_root).resolve():
        raise OSError(f"{staged} is not a staged download")
    shutil.rmtree(staged)


async def copy_one(root: Path, src: Path, rel: str, add_command: tuple[str, ...]) -> None:
    """Copy one planned file. With ``add_command`` (a privileged helper, for a
    library the gateway user cannot write) the copy is ``[*cmd, src, dest_rel]``
    and the helper re-checks everything; without it, a direct exclusive-create
    copy. Raises AddRefused with the reason on failure."""
    if add_command:
        proc = await asyncio.create_subprocess_exec(
            *add_command, str(src), rel,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            stdin=asyncio.subprocess.DEVNULL)
        out, err = await proc.communicate()
        if proc.returncode != 0:
            msg = (err or out).decode(errors="replace").strip()[:300]
            raise AddRefused(f"copying {rel} failed: {msg or f'exit {proc.returncode}'}")
        return
    dest = root / rel
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(src, "rb") as fin, open(dest, "xb") as fout:     # "x": never overwrite
            shutil.copyfileobj(fin, fout)
        os.chmod(dest, 0o644)
    except OSError as e:
        raise AddRefused(f"copying {rel} failed: {e}")
