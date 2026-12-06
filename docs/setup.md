# Setup

Clawsome is an orchestrator. It does **not** ship inference, search, or
messaging — it talks to existing local services. Stand those up first,
then point claw at them via `claw.yaml`.

## Required external services

### Ollama

Used for every model claw runs against — primary inference per agent,
background compaction + memory_flush turns, and subagent personas.
Installed and managed independently.

- Default bind: `http://127.0.0.1:11434`. Pointed at by `ollama.base_url`.
- Every model tag referenced in `claw.yaml` must already be pulled —
  `ollama pull <tag>`. The referenced spots:
  - `agents[*].primary_model`
  - `agents[*].compaction_model` (per-agent override; optional)
  - `ollama.default_compaction_model` (fallback for the above)
  - `subagents.personas[*].model`
  - `subagents.default_model`
- Tune the daemon's `OLLAMA_NUM_PARALLEL`, `OLLAMA_KV_CACHE_TYPE`,
  `OLLAMA_CONTEXT_LENGTH`, `OLLAMA_KEEP_ALIVE`,
  `OLLAMA_MAX_LOADED_MODELS` to match your hardware and the
  context-window math in `docs/operations.md` (the compaction +
  memory_flush thresholds in `claw.yaml` are calibrated against
  `OLLAMA_CONTEXT_LENGTH`).

Quick check:

```bash
curl -s http://127.0.0.1:11434/api/tags | jq '.models[].name'
```

### SearXNG

Backs the `web_search` built-in tool.

- Default bind: `http://127.0.0.1:8080`. Pointed at by `searxng.base_url`.
- The instance **must have JSON output enabled** — `web_search` calls
  `<base_url>/search?q=...&format=json`. In `settings.yml`, ensure
  `search.formats:` includes `json` (upstream default ships HTML-only).

Quick check:

```bash
curl -s "http://127.0.0.1:8080/search?q=hello&format=json" | jq '.results | length'
```

### Matrix homeserver

Used by every agent's Matrix channel. One bot user per agent.

- Tested against Synapse.
- The `agents[*].matrix.homeserver` URL is *where to reach* the server
  (e.g., `http://127.0.0.1:6167` for a same-host Synapse). It is
  independent of the server-name portion of `agents[*].matrix.user_id`,
  which must match the homeserver's `server_name` setting (Synapse:
  `server_name:` in `homeserver.yaml`). The two values rarely look
  alike — the URL is a network address, the server-name is the bot's
  identity domain.
- Each bot needs a unique `device_id` per `user_id` for fresh crypto
  state. Reusing an existing device id binds to that device's existing
  Olm sessions on the homeserver.
- Token minting, cross-signing bootstrap, and allowlist semantics are
  covered in detail in `docs/operations.md` *Matrix bot first-deploy*.

## Optional external services

### A System One decision service

Backs the decision gate (fast, typed answers for simple turns — "pause the
music" without an LLM turn) and, in future, other small internal decisions.
**Entirely optional:** with no `systemone:` block, clawsome behaves exactly as
without these features.

- Must implement `POST <base_url>/v1/systemone` in the System One wire format
  (typed `choice` / `noul` / `score` questions in, per-option probabilities out).
  Clawsome ships none; run any compatible local service.
- Default bind: `http://127.0.0.1:11502`. Pointed at by `systemone.base_url`.
- The client sends no auth header — a local or trusted-network service, like
  the others above.

Quick check:

```bash
curl -s http://127.0.0.1:11502/v1/systemone -H 'Content-Type: application/json' \
  -d '{"state": "hello", "questions": {"q": {"type": "noul", "instructions": "Is this a greeting?"}}}' \
  | jq .answers
```

→ See [`docs/decisions.md`](decisions.md) for the wire format, the gate, and
tuning.

### A voice stack

Lets agents answer spoken turns. **Entirely optional:** with no `devices:`, there
is no voice endpoint. clawsome ships the endpoint, device routing and reply
steering; the audio side is separate:

- **A voice client** that records, transcribes, calls `POST /voice/turn`, and plays
  the reply. You build or choose it; the contract is in [Voice](voice.md).
- **A speech-to-text server** for the client to use.
- **A text-to-speech server** speaking Wyoming (e.g. wyoming-piper). claw sends
  only a voice name, so any Wyoming TTS server works.
- **claw config:** `http_api:` enabled and a `devices:` entry per client.

Quick check, with no audio involved:

```bash
curl -s http://127.0.0.1:11501/voice/turn -H 'Content-Type: application/json' \
  -d '{"device_id": "kitchen-box", "text": "What time is it?"}'   # {"reply": ..., "agent_id": ...}
```

### A text-to-speech server for the DJ

`music_dj` speaks its links through a Wyoming TTS server too: the same one a
voice stack uses, or one run only for this. Set `music.dj.tts_uri` to it, and
`music.dj.voice` / `voices` to voice names it serves (a Wyoming `Describe`
lists them).

### A Soulseek daemon

Backs the `soulseek_*` tools: the agent searches the Soulseek network, downloads,
and keeps a wishlist; finished downloads land in a staging directory, and
`music_add` files them into the library. **Entirely optional:** with no
`soulseek:` block there are no such tools.

clawsome does not speak the Soulseek protocol itself — a separate daemon owns the
network session, so other users' connections never reach the gateway. It must
provide the HTTP API the tools call (search, downloads, status, wishlist, staged
manifests) and POST its events to claw's `/event`, echoing each request's
`reply_to`. No reference daemon is published; the tool code in
`claw/tools/soulseek.py` is the authoritative description of the API it calls.
The `aioslsk` package on PyPI is a workable Python base for one.

What has to be in place:

- **The daemon running**, its API on localhost (default `127.0.0.1:11503`), and its
  peer port (default 60000) **forwarded on your router** — results arrive as
  inbound connections. UPnP cannot open a port through a double NAT.
- **An account name** in its username file. Soulseek registers a new name at its
  first login; the daemon can generate the password.
- **ffmpeg** (`ffprobe`) for the daemon's quality check, and an open-file limit
  well above 256.
- **claw config:** `http_api:` enabled, a `sources:` entry whose `id` matches the
  daemon's source id (with per-kind `instructions`), `soulseek:` with
  `exposed_to`, and `music.staging_dir` set to the daemon's staging directory
  (readable by the gateway's user). If the library belongs to another user, set
  `music.add_command` — see
  [Configuration](configuration.md#adding-to-a-library-another-user-owns).

Quick check:

```bash
curl -s http://127.0.0.1:11503/health    # {"status": "ok", "logged_in": true, ...}
```

### Music and Bluetooth (macOS only)

The `music_*` and `bluetooth_*` tools drive the host's own audio hardware, and
they are macOS-specific: CoreAudio for device volume, launchd for Bluetooth,
Homebrew binaries for the rest. Everything else in clawsome is platform-neutral.
With no `music:` / `bluetooth:` block, none of this is needed.

| Needs | For | Configured by |
|---|---|---|
| **mpv**, running as its own long-lived service | all playback | `music.mpv_socket`, `music.mpv_binary` |
| **ffmpeg** / **ffprobe** | ingest (loudness, duration), DJ links, the `hls` output | `music.hls.ffmpeg_binary` for HLS; ingest expects Homebrew's `/opt/homebrew/bin` |
| **blueutil**, plus a TCC Bluetooth grant | `bluetooth_*`, waking a Bluetooth output | `bluetooth.binary` |
| **SwitchAudioSource** | restoring the system default output after a Bluetooth connect | `music.switchaudio_binary` |
| a logged-in **console session** (auto-login on a headless host) | `bluetooth_*` discovery and pairing | — |

**claw never starts mpv.** It connects to an idle mpv holding a JSON IPC socket
and queues everything there, so the queue and the audio device stay open
between tracks. Run it under your service manager as the gateway's user, e.g.:

```bash
mpv --idle=yes --no-video --no-terminal --no-config --audio-display=no \
    --gapless-audio=yes --volume=100 --volume-max=100 \
    --input-ipc-server=/path/to/run/mpv.sock
```

`--volume-max=100` matters: claw applies loudness as per-entry gain and relies
on mpv never amplifying past unity. The Bluetooth requirements (console session,
the TCC grant and why an upgrade of blueutil silently breaks it) are explained
in [Audio](audio.md).

## Python runtime

- Python ≥ 3.12.
- Install: `pip install -e .` from the clawsome repo root.
- E2E encryption comes from `matrix-nio[e2e]`, pinned `>=0.26,<0.27`.

### The `[e2e]` extra is not optional

`nio/crypto/__init__.py` gates every crypto export on the E2E backend
being importable. Installing plain `matrix-nio` does **not** fail — it
leaves `ENCRYPTION_ENABLED = False`, drops `nio.crypto.Sas`, and claw's
Matrix channel fails to import. **Encryption turns off silently rather
than loudly**, so always install the extra, and check after any upgrade:

```python
import nio.crypto; assert nio.crypto.ENCRYPTION_ENABLED
```

### No source build required

matrix-nio 0.26 replaced the libolm/`python-olm` backend with
**vodozemac**, which publishes native wheels — including macOS arm64.
`pip install -e .` is all that is needed on macOS and Linux alike; the
old dance of installing libolm headers, overriding the cmake policy
version, and patching a const-qualifier in `list.hh` is gone.

If you are upgrading an existing deployment across that boundary, read
the store-migration warning in `docs/operations.md` first — it is
one-way, and merely *opening* a store performs it.

## Workspace prep

For each agent, the path under `agents[*].workspace` must exist and be
writable by the user running claw **before first boot**. Subdirectories
(`memory/`, `transcripts/`, `.memory/`, `.matrix-store/`,
`.tool-results/`) are created on demand. Identity files
(`IDENTITY.md`, `USER.md`, `SOUL.md`, `AGENTS.md`, `TOOLS.md`,
`MEMORY.md`) are authored by you — claw doesn't generate them, just
reads them. The disjointness rule in `docs/architecture.md` (workspace
contract) is the guide for which files go where.

## First-boot checklist

- [ ] Ollama running. Every model tag referenced in `claw.yaml` pulled
      and warm.
- [ ] SearXNG running with JSON output enabled.
- [ ] Matrix homeserver running. Bot users registered (one per agent).
      **Human users registered too** — clawsome ships no HTTP plane
      and no self-service signup; every operator who'll talk to the
      bots needs an account on the homeserver, created out-of-band
      (Synapse: `register_new_matrix_user`). Their MXIDs go in
      `agents[*].matrix.allow_from`. Access tokens for the bots minted
      and saved to `access_token_file` paths (mode 0600). Password
      files saved (mode 0600) for cross-signing.
- [ ] *(Optional)* A System One decision service running, if `systemone:`
      is configured. Nothing requires one.
- [ ] *(Optional)* A Soulseek daemon running and logged in, if `soulseek:` is
      configured, with its peer port forwarded.
- [ ] `claw.yaml` populated. Every `*_file:` and path key resolves to
      an existing path or a writable parent.
- [ ] Each agent's `workspace` directory exists and is writable.
- [ ] `pip install -e .` complete; `claw --help` runs.
- [ ] First boot: run `claw --config <path>` in the foreground. Watch
      for `claw.main INFO ready (N agents)`. On first boot per agent,
      cross-signing bootstrap runs against the homeserver's UIA
      endpoint — expect a brief delay before the agent is interactive.

Once steady-state, wire `claw --config <path>` into systemd / launchd /
your service manager of choice. Operational tuning (compaction
thresholds, retrieval cadence, Matrix allowlists, troubleshooting) is
covered in `docs/operations.md`.
