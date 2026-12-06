# Memory

How an agent remembers things between conversations: where memories come
from, how they are stored, and how the right few reach the model on each
turn. This is the overview. The tuning detail and measurements are in
`docs/operations.md` ("Memory retrieval"), and every key is listed in
`docs/configuration.md` (`memory_retrieval:`).

Code: `claw/memory.py` (the index and retrieval), `claw/memory_flush.py`
(writing memories), `claw/memory_curate.py` (nightly curation).

## The short version

Memories are plain markdown files in the agent's workspace. claw indexes
them three ways: by meaning (vectors), by words (keywords), and by how
sections relate to each other (a graph). On every turn it searches with the
user's message, combines the results, keeps only the ones that clear a
relevance bar, and hands those to the model just before the message.

Everything runs inside the gateway process. There is no separate memory
service, and no model call is needed to search.

## Where memories come from

Memories are ordinary files that you or the agent can read and edit:

- **`MEMORY.md`**: long-lived knowledge.
- **`memory/YYYY-MM-DD.md`**: daily notes.
- **`memory/YYYY-MM-DD-<slug>.md`**: a journal, deliberately **not**
  indexed. Use it for scratch reasoning that shouldn't come back later.

The agent writes most of these itself. As a conversation grows, and before
older turns are compacted away, a background **memory flush** asks the
compaction model what is worth keeping and appends it to today's note. Every
night, an optional **curator** pass tidies up: it merges duplicates, marks
outdated facts as superseded by newer ones, and moves expired items to an
archive.

## How they are stored

Each agent has its own index under `<workspace>/.memory/`. The index is
rebuilt from the markdown, so you can always delete it and rebuild:

| Index | Library | What it is good at |
|---|---|---|
| **Vectors** | [ChromaDB](https://www.trychroma.com/), with its bundled `all-MiniLM-L6-v2` embedder (ONNX, 384 dimensions) | Finding memories that *mean* the same thing in different words |
| **Keywords** | [`rank_bm25`](https://github.com/dorianbrown/rank_bm25) (`BM25Okapi`) | Finding memories that share the *distinctive words*: names, places, jargon |
| **Graph** | [NetworkX](https://networkx.org/) | Knowing which sections are connected, so related context can come along |

Files are split into sections at their headings. Each section, heading
included, is one memory.

The index refreshes every 5 minutes if any source file changed, and at
startup if the sources or the indexing code (`INDEX_VERSION`) changed.

## What happens on each turn

1. **Search two ways.** The message is embedded and compared against the
   vectors. Separately, its words are scored with BM25. Words that are common
   across the agent's own memories (in more than 10% of them) are ignored on
   the keyword side, because they say nothing about which memory is meant.
   The list comes from the store itself, not from a fixed stopword list.

2. **Combine the two rankings.** The two ranked lists are merged with
   **Reciprocal Rank Fusion**: a memory near the top of either list, or
   fairly high in both, ends up near the top. The best 20 go on.

3. **Widen the net with the graph.** From the sections of the best 10
   candidates, the graph walks one step to directly connected sections and
   adds up to 20 of them as extra candidates. The graph never searches by
   itself. It only adds neighbors of what the two searches already found.

4. **Apply a relevance bar.** Each candidate gets a score between 0 and 1
   from a small, pre-fitted formula. The formula combines how close its
   vector is, how strong its keyword match is, and whether the graph reached
   it. Candidates above the threshold are kept, best first, up to 5. If
   nothing clears the bar, **nothing is injected**: an unrelated chat turn
   costs no memory tokens at all.

5. **Ask for a second opinion (optional).** With `smart_retrieval` enabled
   and a decision service configured (see `docs/decisions.md`), candidates
   *close* to the bar go to the scorer: is this memory relevant to this
   conversation? It can pull a near-miss in or drop a weak keeper. It is
   always asked about graph-reached candidates, since the formula can't
   judge those well. If the scorer is slow or down, retrieval falls back to
   step 4, so you may get a less precise set but you never lose memories.

6. **Follow supersessions.** If a chosen memory has been replaced by a newer
   one, the newer one comes along.

7. **Place it in the prompt.** The result goes in a `<retrieved_memory>`
   block placed **just before the user's message**, not in the system
   prompt. It is never saved to the transcript. That placement matters: the
   inference server caches the prompt prefix, and a block that changes every
   turn would otherwise invalidate the whole cached conversation behind it.

The agent can also search on purpose with the **`memory_search`** tool. That
returns what the two searches found, with no relevance bar and no graph step,
because someone explicitly asked.

## Tuning, briefly

The relevance formula's weights were fitted against real messages whose
candidate memories were graded by a model. The harness that does this is
`python -m claw.evaluate {collect,grade,fit,score}` (plus `smart` for the
second-opinion step). Two rules from experience:

- **Compare at matched volume.** A setting that injects fewer memories will
  look more precise almost for free. A change only counts as better if it
  wins at a similar number of memories per turn.
- **Measure the way it runs.** Use the shipped timeouts and the same amount
  of conversation context the live system sees. Otherwise you are measuring
  a system nobody runs.

Details, measurements and the reasoning behind each default are in
`docs/operations.md`.
