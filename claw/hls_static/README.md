# hls_static — the HLS player page

- `index.html` — the page served at `/hls/<id>/`. `{{TITLE}}` is replaced with
  `music.hls.title` (HTML-escaped) when served.
- `empty.html` — served at `/hls/` while there is no set yet; same `{{TITLE}}`,
  and it reloads every 15 s, so a bookmark opens the first set once it exists.
- `hls.min.js` — **hls.js 1.7.4** (npm `hls.js@1.7.4`, `dist/hls.min.js`,
  released 2026-10-28), vendored unmodified so the page works with no
  outside network. sha256 `cfc70cc9e9fc63d071919e087670abc760c8fd1bc889b88588026e4d22193bbe`.
- `hls.js-LICENSE` — its license (Apache-2.0).

To move hls.js: take a release at least two weeks old, replace the file and its
hash here, and play a set through on a phone (screen off, a growing playlist).
