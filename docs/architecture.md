# Architecture

Mental model and request lifecycle. Read this first — the other docs use the
vocabulary it sets.

## The four abstractions

A clawsome deployment runs **one process** managing **N agents**, each with
**one or more inbound channels**. Agents may transiently fork into
**subagents** drawn from a shared registry of **personas**.

**Agent.** A persistent identity. Owns: a workspace directory, a primary
inference model, a tool registry, a memory index, a transcript per session,
and one or more channel client(s). Configured under `agents:` in `claw.yaml`.

**Workspace.** A directory on disk that holds everything an agent reads and
writes. Identity files (injected per turn), memory files (indexed), skills
(loaded as tools), per-agent state (chromadb persistence, matrix crypto
store, tool-result spool, transcripts). One workspace per agent. Path
declared by `workspace:` under each agent block.

**Channel.** An inbound surface that delivers `InboundMessage`s and accepts
outbound text. Two channels ship: **Matrix** (`matrix-nio[e2e]`, one account
per agent) and **Voice** (an HTTP turn endpoint an external voice stack POSTs
transcripts to — see the Voice section below). The `Channel` protocol lives in
`claw/channel/base.py` — `start`, `send`, `shutdown`, `typing`. New
surfaces (Slack, IRC, HTTP webhook, CLI) implement that protocol and
register on the agent.

**Subagent (persona).** A *persona* is a named subagent template — model,
role label, spawn budget, optional `can_spawn` allowlist — declared once
under `subagents.personas:` in `claw.yaml` and shared across every agent
in the deployment. A *subagent* is a transient `Agent` fork instantiated
from a persona by the `subagent_spawn` tool (`persona` + `prompt` + a
required short `task_name` label), sharing the parent's workspace,
memory index, and tool registry (minus the `subagent_*` family and the
config-gated `cron_*`, `bluetooth_*` and `music_*` families). It runs no compaction and no memory flush, and its transcript
is **scratch**: real, so the subagent's context survives between its own
turns, but written under `transcripts/subagent/` where none of the
participant-session machinery walks it, scoped to the life of its
handle, and purged at boot.

Spawns are **async**: the fork's `run_task(prompt)` runs as a detached
`asyncio.Task` held by the spawner registry, and `subagent_spawn`
returns immediately with a `task_id` — freeing the parent's drainer to
handle other inbound while the child works.

An agent's replies go to a **sink** (`claw/sink.py`), and that is the
only thing distinguishing the two kinds: a participant's `ChannelSink`
writes to a transport, a subagent's `ParentSink` spools the full text
and delivers a compact summary into its spawner's inbox. Because a
subagent has an inbox of its own, a task it spawned reports back to it
the same way — depth is not a special case.

A report is marked `is_subagent_completion`, which lets the spawner pick
it up **mid-turn**, between its own tool calls, rather than only after
its current turn ends. One spawn may therefore report more than once: a
subagent woken by its own child can report again, and an interim report
says so rather than claiming to be finished.
That completion is deliberately compact: the child's full output is
spooled to a workspace file (`<workspace>/.tool-results/<sid>/`, reaped
with the other tool-result scratch) and the message carries the
`task_name`, a bounded preview, and that path — **not** the prompt echo
or the full result inline. Echoing both verbatim was the dominant
transcript-bloat source, since (unlike ordinary tool results) the
completion bypassed the persistence-side truncation; the `task_name`
lets the parent match result→request without it. The
companion tools `subagent_status`, `subagent_list`, and `subagent_stop`
cover polling, roster inspection, and cancellation. Spawn budgets
shrink strictly down each chain (`min(parent_remaining - 1,
persona.max_spawn_depth)`); global `max_concurrent` and per-parent
`max_children_per_agent` cap live fan-out (counts include both pending
and running children, so concurrent spawns can't race past the cap);
`ABSOLUTE_MAX_CHAIN_DEPTH=5` is the runtime safety net. The registry
is in-memory only — gateway restart kills any in-flight subagents and
forgets completed results. The shape — a pool of named (model, role)
pairs any agent can delegate into and discard — is content-neutral;
the example `researcher / coder / grunt` triple is one defaulting,
not a fixed taxonomy.

## Request lifecycle

For every inbound message:

1. **Channel** decodes the inbound and calls `agent.handle_inbound(InboundMessage)`.
2. **Session lookup.** Each peer (Matrix room, etc.) maps to a session id
   `sid`. Per-session lock acquired so concurrent inbounds for the same
   peer serialize.
3. **Transcript load.** JSONL at `<workspace>/transcripts/<sid>.jsonl` is
   read into `rows`.
3a. **Decision gate** (optional; see [`docs/decisions.md`](decisions.md)).
   For a single human message on `matrix` or `voice`, a System One decision
   service may pick a configured direct handler — a fixed tool action — which
   then answers instead of the LLM, writing the exchange to the transcript
   like any turn. Every other outcome (no pick, a pick under the bar or
   vetoed by the message read alone, a service failure, a tool that doesn't report success) continues to step 4
   unchanged. The gate runs before memory retrieval, so a direct answer costs
   none.
4. **System prompt assembly.** Three sources concatenated:
   - **Injected files** — every path in the agent's `extra_paths` is read
     and rendered as a `## <filename>\n\n<contents>` block.
     Conventionally `IDENTITY.md`, `USER.md`, `SOUL.md`, `AGENTS.md`,
     `TOOLS.md`. Missing files are silently skipped.
   - **Skill catalog** — for each loaded skill, a one-line entry with the
     skill name + description. Full SKILL.md contents are not injected.
   - **Retrieved memory** — `MemoryIndex.retrieve_markdown(query=last_user_text)`
     returns top-k matches from MEMORY.md + dated daily notes; result is
     wrapped in `<retrieved_memory>...</retrieved_memory>`.
5. **Ollama tool loop.** `OllamaClient.run_turn` posts to `/api/chat` with
   the system prompt + history. If the response has `tool_calls`, execute
   each, append `role: tool` results, call again. Loop bounded by
   `ollama.max_tool_turns`.
6. **Persist & reply.** Final assistant text goes to the transcript and to
   `channel.send(peer_id, text)`.

**Stateless cron turns + mirroring.** A scheduled (cron) turn is *stateless*:
each fire is an independent event, so it loads no prior history and writes no
transcript of its own. (Otherwise every job delivering to a target shared one
rolling `cron_<deliver_to>` session and each fire answered against the previous
job's turn — cross-event bleed. Continuity for cron comes from retrieved memory
instead, which is relevance-ranked.) The sid still exists as a lock/drainer
handle, so cron turns run concurrently with — and never interleave into — the
human's conversation.

Because a cron turn persists nothing, the reply it *delivers* would vanish from
the record — so after step 6 the trigger prompt + delivered reply are mirrored
into the peer's human-facing session (`channel.primary_session_key(peer_id)`
resolves it, e.g. an MXID → its DM room's `matrix_<room>` sid). This is the only
durable record of the interaction, and the context the human's follow-up needs.
The mirror is a user-slot provenance note carrying the trigger + the pristine
assistant reply, appended under the target session's lock. Ordinary matrix turns
resolve to their own sid and are skipped by an equality guard.

Steps 1–4 happen on the user-reply critical path. Steps 5–6 dominate
latency (Ollama generation). Background tasks (compaction, memory_flush,
reindex) run off this path.

## Control plane (in-band admin commands)

A configured prefix (default `%`) turns a Matrix message into an
operator command instead of a conversational turn. Commands are
intercepted in `handle_inbound` **before** step 2 above — never
enqueued, never written to the transcript, never sent to the model. A
message is a command only if **all** hold: `commands.enabled`, the
channel is `matrix`, the sender's MXID is in `commands.allow`, and the
body parses. Any miss → it flows through as an ordinary turn with no
reply and no hint a command was attempted (an unauthorized sender can't
even probe the command set). The handler runs as a detached task so
`handle_inbound` keeps its fast return; it takes the per-session lock
itself, serializing behind any in-flight turn.

**Scope vocabulary.** A *session* is one conversation (one peer/room,
one `sid`, one transcript) and lives for days. A *turn* is one
`_process_batch` — one (coalesced) inbound → one `run_turn` → one
reply. A session has many turns. Every command *action* is bounded to a
single turn, or one subagent subtree within it; nothing is session-wide
except the read-only `%subagents` listing.

| Command | Action |
|---|---|
| `%context` | Report the next turn's starting token floor (system prompt + recap + transcript rows) vs. the compaction threshold. Read-only. |
| `%compact` | If a forced compaction would actually swap (transcript exceeds the reserve/keep window), run a pre-compact memory_flush then force-compact; else no-op *without* flushing. |
| `%clear` | Final memory_flush, then archive the transcript + reset per-session state (same machinery as the daily rotate). |
| `%stop [<task_id>] [--soft]` | Cancel the in-flight turn + its entire spawned cascade, suppress those subagents' completion delivery, and SIGKILL their bash trees. `<task_id>` instead cancels just that subagent + its descendant subtree (parent/siblings untouched). `--soft` skips only the bash kill. |
| `%subagents` | List this session's running subagents (discovery). Read-only. |
| `%verbose <on\|off>` | Set DEBUG logging process-wide at runtime (no restart). Bare `%verbose` reports current state. |
| `%thinking <on\|off\|full>` | Per-**session**: surface the model's reasoning trace (Ollama `message.thinking`) as a separate blockquoted message before the answer. `on` = the final answer turn's reasoning; `full` = every tool-loop iteration's. Bare `%thinking` reports current state. Ephemeral — never transcribed or logged; default off. |

**Argument handling.** Commands take *explicit* arguments — there is no
bare-prefix toggle. For a state command (`%verbose`, `%thinking`) the
bare form is a status *read*; an explicit value sets it; an unknown or
extra parameter is reported with that command's usage (never silently
applied or ignored — a fat-fingered `%stop --frce` won't no-op
silently).

**Settings persistence.** `%verbose` and `%thinking` set in-memory
runtime state only — nothing is written to `claw.yaml` or otherwise
persisted. A gateway restart resets both: `%verbose` reverts to the
`claw.yaml` `verbose` boot value, `%thinking` to off for every
conversation. Re-issue the command after a restart to restore it.

**Turn / cascade identity.** Each turn gets a `turn_id` that
`_process_batch` publishes via a ContextVar. `asyncio.create_task`
copies the context, so a spawned subagent — and anything *it* spawns,
at any depth — inherits the rooting turn's id. One `turn_id` therefore
identifies an entire cascade with no tree-walking, which is how `%stop`
cancels/kills exactly the stopped turn's subtree and nothing else. Bash
runs in its own process group (`start_new_session=True`) tagged with
`(turn_id, task_id)`, so one `killpg` reaps a whole tree and the kill
scopes to one turn or one subagent. There is no session scope in the
bash registry by construction.

**`%stop` mechanics.** Cancelling the per-session drainer raises
`CancelledError` (a `BaseException`, so `_process_batch`'s
`except Exception` can't swallow it) inside `run_turn`; it unwinds the
session-lock + typing context managers and the drainer ends.
`handle_inbound` lazily recreates the drainer on the next inbound.
Cancellation lands at the next `await` (Ollama HTTP / tool I/O) —
prompt for I/O-bound turns; a turn wedged in a non-`await`ing section
can only be ended by restarting the process. The triggering user
message was persisted before `run_turn`, so a cancelled turn would
otherwise leave an orphaned unanswered instruction the next turn
re-attempts; `%stop` appends a synthetic user-role marker recording the
operator cancellation so the agent treats it as abandoned rather than
looping. Subagent completions normally re-enter the session as a
synthetic inbound; `%stop` suppresses that for the cancelled cascade so
a zombie can't resurrect a stopped conversation.

## Workspace contract

| Path | Role | Read by |
|---|---|---|
| `IDENTITY.md`, `USER.md`, `SOUL.md`, `AGENTS.md`, `TOOLS.md` | Identity / role / operating instructions. Injected verbatim into the system prompt every turn via `extra_paths`. | Per turn |
| `MEMORY.md` | Top-level durable knowledge. Indexed by the memory system. | On reindex |
| `memory/YYYY-MM-DD.md` | Daily memory notes. Indexed (filename matches `^\d{4}-\d{2}-\d{2}\.md$`). | On reindex |
| `memory/YYYY-MM-DD-<slug>.md` | Journal-only daily notes. **Not** indexed (anchored regex requires bare date). | (never) |
| `memory/archive.md` | Curator sink for archived/lapsed ephemera. Preserved with provenance; **not** indexed (filename isn't a bare date). | (never) |
| `skills/<name>/SKILL.md` | Skill description + usage. Catalog entry injected per turn. | Per turn (catalog) |
| `skills/<name>/tool.py` | Optional tool implementation. `TOOL_SPEC` + `async def run(input)`. | At skill load |
| `transcripts/<sid>.jsonl` | OpenAI-flat message log per session. | Per turn (load) |
| `.memory/chroma_db/` | ChromaDB persistence (vector + metadata). | On reindex / retrieve |
| `.memory/bm25_corpus.json` | Lexical index. | On reindex / retrieve |
| `.memory/memory_graph.json` | NetworkX section/concept graph; retrieval expands the candidate pool one hop along it. | On reindex / retrieve |
| `.memory/sync_state.json` | Source files hash + last reindex marker. | On boot / reindex |
| `.memory/curation_state.json` | Curator watermark: section hashes at the last curation pass. Written only by the curator. | On curation |
| `.matrix-store/` | matrix-nio crypto store (Olm sessions, group sessions). | Continuously |
| `.matrix-store/cross_signing.json` | Master / SSK / USK seeds. Mode 0600. | On boot |
| `.tool-results/<sid>/<call_id>.txt` | Spool for tool results > 8 KB. The model sees full results in-loop; transcripts get a truncated preview. | Per turn (when oversized) |
| `.initial_prompt.md` | One-shot opening turn dispatched at boot. Removed on success. | On boot |

The **disjointness rule** for top-level files: a `.md` file is either
*injected* (listed in `extra_paths`) or *indexed* (matches the indexed-set
patterns), never both — otherwise retrieval slots get spent on content the
model already sees verbatim.

## Background tasks

Run off the user-reply critical path so latency stays bounded.

- **Periodic memory_flush.** Maintenance loop fires every 5 min; for each
  active session that has grown by `memory_flush.periodic_growth_threshold`
  tokens since its last flush, spawn a flush turn over *the rows added
  since that last flush*, asking the agent to append durable knowledge
  to today's `memory/YYYY-MM-DD.md`. At most one flush is in flight per
  session; concurrent triggers skip rather than queue.
- **Pre-compact memory_flush + mid-session compaction.** When the
  estimated real prompt — transcript rows **plus** the system-prompt
  overhead (workspace files + skill catalog + retrieved memory) — crosses
  `compaction.mid_session_token_threshold`, a single background task runs
  the flush (incremental, locked the same way as the periodic path) and
  then the mid-session compaction in sequence, both on the compaction
  model. Compaction summarizes the older portion into a single
  `## Pre-compaction Recap` row and atomically swaps it in under the
  per-session lock — preserving rows appended during the work. The task is
  spawned at turn-**end**, after the reply is sent — *not* concurrently
  with the reply's own generation. Overlapping them only starved the reply
  for GPU bandwidth (batch-1, bandwidth-bound box) for no benefit:
  compaction can't shrink a prompt that's already built, and the swap
  serializes behind the turn's session lock either way. Deferring keeps
  the reply's generation uncontended while still shrinking the *next*
  turn. Because it can only ever help the next turn, the counting includes
  the overhead so it fires at the true prompt size rather than
  transcript-only (which undercounted by tens of thousands of tokens).
- **Idle recap.** On agent boot, the prior session's last-turn age
  decides resume vs. recap. *Younger* than
  `compaction.idle_recap_seconds` → the existing transcript stays loaded
  and the agent picks up mid-conversation (no recap, no archive).
  *Older* → the JSONL is archived (`.recap-<ts>`) and a fresh session
  opens prefixed with a `## Last Session Recap` system block summarizing
  the prior turns.
- **Periodic reindex.** Maintenance loop reindexes each agent's memory
  source files if their hash changed since last reindex.
- **Nightly curation ("forgetory").** When `memory_curation.enabled`, a
  once-per-night pass (at `memory_curation.hour`, local tz) grooms each
  agent's markdown memory with a larger model: dedups near-identical
  memories, marks superseded long-term facts with a forward
  `[SUPERSEDED BY -> <id>]` pointer (retrieval auto-follows old→new), and
  archives lapsed ephemera out of the indexed daily notes into
  `memory/archive.md`. One daily-note file per turn; a whole-corpus
  supersession-review turn runs every pass. Markdown stays the source of
  truth (ChromaDB/BM25 are re-derived), so a partial/abandoned run leaves
  memory valid. Coupled to `memory_flush` — skipped for agents that don't
  collect. Heavier counterpart to the collector; see
  `docs/operations.md`.
- **Daily session rotate.** At `lifecycle.daily_session_rotate_hour`
  (local time), every active session gets a final memory_flush, the
  JSONL is archived with a `.reset-<ts>` suffix, and per-session caches
  clear. Next inbound starts fresh.
- **Cron / scheduled.** `triggers/scheduler.py` reads `cron.jobs_file` at
  boot; jobs synthesize `InboundMessage(channel="cron", ...)` and reach
  the same `handle_inbound` path as channel messages.

## Ingress (HTTP): voice turns and service events

claw has one HTTP server (`claw/ingress.py`, stood up when `HttpApiConfig.enabled`
and something is configured to call it). It is a registry of **interfaces**, each
owning its route and its reply path. The caller of either states only who it is
and what happened; which agent answers, in which session, with which modality, is
claw's config, never the request's.

### `POST /voice/turn` — a device's transcript in, the reply out

claw handles voice as a **transport-decoupled turn**, not an audio pipeline
(`claw/voice_http.py`); **claw never touches audio**. Mic capture, wake detection,
STT, and TTS all live in an **external voice stack** that is one client of this
endpoint — a self-contained client doing its own STT/TTS is another.

- **Wire contract**: `{device_id, endpoint_id?, text}` → `{reply, agent_id}`. The
  caller identifies the **device**, not an agent; an unknown device is rejected.
- **Device resolution.** `devices:` maps `device_id` to the bound agent, the
  endpoint, and the **session** (default `"home"`, so a household's devices fold
  into one transcript). The turn's **modality** comes from the endpoint's `type`,
  so the speakable-reply hint is config-driven, not asserted by the caller.
- **Voice-modality steering.** A turn whose modality is `voice` gets a system note
  (`VoiceServiceConfig.modality_hint`) so replies stay brief and speakable. It is
  on with no config; `modality_hint: ""` turns it off.
- **Reply routing.** The reply goes through `channel.send(peer_id, text)` on the
  `HttpReplyChannel`, which resolves the per-request future the handler awaits.

The external voice stack — audio transport, wake, STT/TTS, any hardware wire
contract — is a separate component, out of scope for this repo. What it must do,
and the full contract, are in [Voice](voice.md).

### `POST /event` — a local service reports what happened

`{source, kind, id, text, reply_to?}` → **202 at once**; the turn runs later.

- **`source`** must be configured (`sources:`), and decides the agent and the
  fallback session. **`kind`** labels the event and selects that source's
  **instructions** for it (`sources[].instructions`), which are prepended — the
  gateway's own words ahead of a report that may quote strangers. **`id`** makes
  delivery idempotent: a repeat is acknowledged and not re-run, and an event whose
  enqueue failed is not remembered, so the service's retry still lands.
- **Back to whoever asked.** When a tool asks a service to do something that will
  finish later, it passes an opaque **`reply_to`** — the calling conversation's
  agent, channel, peer and session (`make_reply_to`) — which the service stores and
  echoes in every event about that request. The ingress then delivers the event
  into that conversation, exactly as a subagent's completion returns to its
  spawner; the agent that asked is the one told. None of it is shown to the agent.
  No `reply_to`, a malformed one, or a channel whose peer cannot outlive a request
  (voice) → the source's configured session, whose replies go to a
  **record-only channel** (transcript and log, sent nowhere).
- **Never a person speaking.** The message is marked `is_event` and opens with the
  same system-note marker as cron mirrors, so the decision gate never answers it
  and the agent never mistakes it for the user, even in the user's own channel.
- **Sessions stay single-channel.** A session pins its reply channel to the first
  message it sees, so config validation refuses a source and a device that share a
  session.

## Where state lives

- **Live config:** wherever `--config` points (e.g.,
  `~/.claw/claw.yaml`). Not in this repo.
- **Workspaces:** per-agent dirs declared by `workspace:` in `claw.yaml`.
- **Cron jobs file:** `cron.jobs_file` path in `claw.yaml`.
- **Credentials:** files referenced by `*_file:` keys in the agent's
  `matrix:` block (mode 0600). Tokens and bot passwords. Not in any repo.

The clawsome source (`claw/`) is stateless — no read/write of paths
outside what `claw.yaml` declares.

## Further reading

- `docs/setup.md` — prerequisites (Ollama, SearXNG, Matrix homeserver),
  Python install, first-boot checklist.
- `docs/configuration.md` — full key-by-key `claw.yaml` reference.
- `docs/memory.md` — how memory works: sources, the three indexes,
  per-turn retrieval, in plain terms.
- `docs/operations.md` — runbook (compaction tuning, matrix bot setup,
  troubleshooting).
- `docs/decisions.md` — the optional System One client and the decision
  gate: external service, config, handlers, logs, tuning.
- `docs/extending.md` — adding a tool, skill, or channel.
