# Voice

clawsome can answer spoken turns, but **it never touches audio**. It takes a
transcript in and gives reply text back, over HTTP. Everything that hears and
speaks lives in a *voice stack* next to it.

| Ships with clawsome | You run beside it |
|---|---|
| `POST /voice/turn`: a device's transcript in, the agent's reply out | A **voice client**: the microphone and speaker, push-to-talk or a wake word, and the calls below |
| Device routing: which agent answers each device, in which session | A **speech-to-text** server |
| Reply steering: spoken turns get short, speakable replies | A **text-to-speech** server (any Wyoming TTS) |

## How a spoken turn flows

```
 microphone ─► voice client ─► speech-to-text ─► POST /voice/turn ─► agent
                                                                       │
 speaker ◄── voice client ◄── text-to-speech ◄──── {"reply": "…"} ◄────┘
```

The client owns the whole loop. clawsome sees one HTTP request per turn and
answers it.

## Step 1 — turn on the endpoint

In `claw.yaml`:

```yaml
http_api:
  enabled: true
  bind_host: 127.0.0.1        # 0.0.0.0 only if the client is on another machine
  bind_port: 11501

devices:
  - device_id: kitchen-box      # whatever your client will send
    name: Kitchen
    agent: example              # the agent that answers this device
    session: home               # optional; devices sharing a session share a transcript
    endpoints:
      - { id: voice, type: voice, name: Kitchen }
```

Restart claw. The endpoint is mounted only when `http_api` is enabled **and** at
least one device is configured.

**Check it before any audio exists.** The endpoint is plain JSON, so `curl` can
stand in for the whole voice stack:

```bash
curl -s http://127.0.0.1:11501/voice/turn -H 'Content-Type: application/json' \
  -d '{"device_id": "kitchen-box", "text": "What time is it?"}'
# {"reply": "It's a quarter past nine.", "agent_id": "example"}
```

A reply here means everything on clawsome's side works, and what remains is the
audio side. An unknown `device_id` gets a 404, which is also a quick way to
confirm the endpoint is up without starting a turn.

## Step 2 — a text-to-speech server

Any server speaking the **Wyoming** protocol works. That's the plain JSON-lines
protocol most local speech servers use. Send `synthesize` with the text and a
voice name, then read back `audio-start`, `audio-chunk`s and `audio-stop`.

No TTS server ships with clawsome; wyoming-piper is a ready-made one. A server
that serves voices *by name* fits best, since that name is all clawsome sends.

How a voice sounds (who is speaking, pace, respellings of names) is the server's
configuration. Clients and clawsome only ever send a voice name.

## Step 3 — a voice client

Nothing in clawsome plays or records sound, so the client is yours to build or
choose. No reference gateway is published: the contract below is the whole
interface, and a client can be a small script.

What a client does, per turn:

1. **Capture** an utterance: push-to-talk, or a wake word and end-of-speech
   detection.
2. **Transcribe** it with a speech-to-text server.
3. **Ask:** `POST /voice/turn` with the device's id and the transcript, then wait
   for the reply. A reasoning model can take tens of seconds, so allow up to
   300 s.
4. **Speak** the reply through the TTS server in the device's voice, and play
   the audio **as it arrives**. A streaming server sends the first audio within
   a fraction of a second, so don't wait for the whole reply to render.
5. **Interrupt** cleanly: if the user presses the button mid-reply, stop playback
   and close the TTS connection. A well-behaved server stops rendering when you
   hang up.

### The contract: `POST /voice/turn`

Request (JSON):

| Field | Type | Meaning |
|---|---|---|
| `device_id` | string, required | A `device_id` from `devices:`. It is the only thing that says who is speaking. |
| `text` | string, required | The transcript. Must be non-empty. |
| `endpoint_id` | string or null | Which of the device's endpoints. Omit it for the device's `voice` endpoint. |

Responses:

| Status | Body | When |
|---|---|---|
| 200 | `{"reply": str, "agent_id": str}` | The agent answered. |
| 400 | `{"error": str}` | Missing or empty `device_id` or `text`, or a device with no voice endpoint. |
| 404 | `{"error": str}` | Unknown `device_id`, or unknown `endpoint_id` on that device. |
| 503 | `{"error": str}` | The device's agent is not running. |
| 504 | `{"error": "agent reply timeout"}` | No reply within 300 s. |

The request names a device, never an agent. Which agent answers, in which
session, and with which reply style is decided by clawsome's config.

## Reply steering

A turn arriving through a `type: voice` endpoint gets a short system note asking
for replies that suit being read aloud: one or two sentences, no markdown,
lists, tables or code, and URLs and symbols spelled out. The note also tells the
agent that the input is a transcript and may contain mishearings. This is **on by
default**, with no `voice:` block needed. To change the wording, or turn it off:

```yaml
voice:
  modality_hint: "Speak briefly and plainly."   # your own wording
# voice:
#   modality_hint: ""                           # off: voice turns get no note
```

`modality_hint` is the only key in `voice:`. Anything else fails the load,
because every other audio setting belongs to the voice stack.

## Sessions

Each device folds its turns into a session, `home` unless set. Devices that share
a session share one transcript, so a household talking to several devices is one
running conversation. Give a device its own `session` to keep it apart. A device
and an event source (`sources:`) may not share a session; the config load
refuses it.

## Security

**`/voice/turn` has no authentication.** Anything that can reach the port can
speak as any configured device, and its words go straight into an agent's
session. Bind to `127.0.0.1` unless the client is on another machine, and in that
case keep the port off untrusted networks. Treat `device_id`s as labels, not
secrets.

## The DJ's voice

`music_dj` speaks its links through the same kind of server, one Wyoming request
per link. Point it at your TTS server and name the voices it may use:

```yaml
music:
  dj:
    enabled: true
    tts_uri: tcp://127.0.0.1:10201
    voice: dj-male                       # used when the agent does not pick
    voices:                              # offered to the agent: name -> description
      dj-male: "Male radio DJ, forties: friendly, familiar, confident"
```

Every name must be a voice the server has. An unknown one is refused by the
server, and that link is left out of the set. How links are leveled and queued is
in [Audio](audio.md).

## Troubleshooting

| Symptom | Look at |
|---|---|
| `404 unknown device` | `device_id` sent by the client vs `devices:`; restart claw after editing |
| `curl` connection refused | `http_api.enabled`, and that at least one device is configured |
| `504` after five minutes | The agent's own log: a stuck tool call, or a model that never answered |
| Replies come back with markdown or lists | `voice.modality_hint` set to `""`, or the device's endpoint not `type: voice` |
| No sound, but a reply arrived | The client's TTS call: server running, voice name known (the server's `describe` lists them) |
| A DJ set plays without some links | claw's log: `left out` lines name the reason, often an unknown voice or an unreachable server |
