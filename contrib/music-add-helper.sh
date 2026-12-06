#!/bin/bash
#
# music-add-helper.sh — copy ONE staged file into a music library owned by
# another user. A reference implementation of music_add's `add_command`
# contract (docs/configuration.md, "Adding to a library another user owns").
#
#   sudo -n /path/to/music-add-helper.sh <staged-file> <Artist/Album/File.ext>
#
# Install root-owned, mode 0755, and allow the gateway's user to sudo exactly
# this path. Whatever the gateway's user can sudo it can sudo with ANY
# arguments, so every argument here is hostile:
#
#   - the source must be a regular file (not a symlink) exactly one directory
#     below staging: staging/<id>/<file>;
#   - the destination is exactly Artist/Album/File, each component non-empty,
#     no leading dot, no control characters, at most 255 bytes, an audio
#     extension, and nothing may already exist there;
#   - the BYTES are read as the gateway's user, not as root, so swapping the
#     source for a symlink after the checks can never read a file that user
#     could not already read;
#   - the file lands owned by the library's owner, mode 0644, after which the
#     gateway's user can neither alter nor remove it;
#   - it is placed with a hard link, which fails rather than overwrite.
#
# It runs no interpreter and never parses file contents — tags are read by the
# gateway, unprivileged.
#
# Set these six for your machine (GROUP is the library owner's group):
set -euo pipefail
umask 022

STAGING="/path/to/staging"
LIBRARY="/path/to/music"
OWNER="libraryowner"
GROUP="staff"
READER="gatewayuser"
EXTS=" flac alac m4a mp3 ogg oga opus wav aif aiff wv ape aac "

die() { echo "music-add-helper: $*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "must run as root (via sudo)"
[ $# -eq 2 ] || die "usage: music-add-helper.sh <staged-file> <Artist/Album/File>"
src=$1
rel=$2

# --- the source --------------------------------------------------------------
[ -L "$src" ] && die "source is a symlink"
[ -f "$src" ] || die "source is not a regular file"
staging_real=$(cd "$STAGING" && pwd -P) || die "staging is missing"
src_dir_real=$(cd "$(dirname -- "$src")" && pwd -P) || die "source directory is missing"
case "$src_dir_real" in
  "$staging_real"/*) ;;
  *) die "source is not inside staging" ;;
esac
id_part=${src_dir_real#"$staging_real"/}
[[ -z "$id_part" || "$id_part" == */* ]] && die "source must be staging/<id>/<file>"

# --- the destination ---------------------------------------------------------
[[ "$rel" == /* ]] && die "destination must be relative to the library"
IFS=/ read -r -a parts <<< "$rel"
n=0; for _ in "${parts[@]}"; do n=$((n + 1)); done   # counted by hand: the usual array-length form opens a Jinja comment
[ "$n" -eq 3 ] || die "destination must be Artist/Album/File"
for p in "${parts[@]}"; do
  [ -n "$p" ] || die "empty path component"
  [[ "$p" == .* ]] && die "component starts with a dot: $p"
  [[ "$p" =~ [[:cntrl:]] ]] && die "control character in a component"
  [ "$(printf %s "$p" | wc -c)" -le 255 ] || die "component longer than 255 bytes"
done
name=${parts[2]}
ext=$(printf %s "${name##*.}" | tr '[:upper:]' '[:lower:]')
[[ "$name" == *.* && "$EXTS" == *" $ext "* ]] || die "not an audio file: $name"

artist_dir="$LIBRARY/${parts[0]}"
album_dir="$artist_dir/${parts[1]}"
dest="$album_dir/$name"
[ -e "$dest" ] || [ -L "$dest" ] && die "already exists: $rel"

for d in "$artist_dir" "$album_dir"; do
  [ -L "$d" ] && die "refusing a symlinked directory: ${d#"$LIBRARY"/}"
  if [ -e "$d" ]; then
    [ -d "$d" ] || die "not a directory: ${d#"$LIBRARY"/}"
  else
    mkdir -m 0755 -- "$d"
    chown "$OWNER:$GROUP" "$d"
  fi
done

# --- the copy ----------------------------------------------------------------
tmp=$(mktemp "$album_dir/.music-add.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
/usr/bin/sudo -u "$READER" /bin/cat -- "$src" > "$tmp" || die "could not read the source"
chown "$OWNER:$GROUP" "$tmp"
chmod 0644 "$tmp"
ln -- "$tmp" "$dest" || die "already exists: $rel"
echo "added $rel"
