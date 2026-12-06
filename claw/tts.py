"""A Wyoming TTS client: text in, a WAV file out.

Wyoming is the plain JSON-lines protocol most local speech servers speak
(clawsome-tts, among others). One request is one connection: send
``synthesize`` with the text and a voice name, then read ``audio-start``
(the format), ``audio-chunk``s and ``audio-stop``. A server that refuses —
an unknown voice, say — answers with an ``error`` event, whose text is the
reason this module raises with.
"""

from __future__ import annotations

import asyncio
import wave
from pathlib import Path

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncClient
from wyoming.error import Error
from wyoming.tts import Synthesize, SynthesizeVoice


class TtsError(RuntimeError):
    """The server refused, failed, or could not be reached. Safe to show a human."""


async def _render(uri: str, text: str, voice: str | None, path: Path) -> float:
    fmt: AudioStart | None = None
    frames = 0
    out: wave.Wave_write | None = None
    try:
        async with AsyncClient.from_uri(uri) as client:
            await client.write_event(Synthesize(
                text=text, voice=SynthesizeVoice(name=voice) if voice else None).event())
            while True:
                event = await client.read_event()
                if event is None:
                    raise TtsError("the TTS server closed the connection mid-render")
                if Error.is_type(event.type):
                    raise TtsError(Error.from_event(event).text)
                if AudioStart.is_type(event.type):
                    fmt = AudioStart.from_event(event)
                    out = wave.open(str(path), "wb")
                    out.setnchannels(fmt.channels)
                    out.setsampwidth(fmt.width)
                    out.setframerate(fmt.rate)
                elif AudioChunk.is_type(event.type):
                    if out is None or fmt is None:
                        raise TtsError("the TTS server sent audio before announcing its format")
                    chunk = AudioChunk.from_event(event).audio
                    out.writeframes(chunk)
                    frames += len(chunk) // (fmt.width * fmt.channels)
                elif AudioStop.is_type(event.type):
                    break
    finally:
        if out is not None:
            out.close()
    if fmt is None or frames == 0:
        raise TtsError("the TTS server returned no audio")
    return frames / fmt.rate


async def synthesize_to_wav(uri: str, text: str, voice: str | None, path: Path,
                            timeout: float) -> float:
    """Render *text* in *voice* to *path*. Returns the audio's length in seconds."""
    try:
        return await asyncio.wait_for(_render(uri, text, voice, path), timeout)
    except TtsError:
        raise
    except asyncio.TimeoutError:
        raise TtsError(f"the TTS server at {uri} did not finish within {timeout:g} s") from None
    except (OSError, ConnectionError) as exc:
        raise TtsError(f"cannot reach the TTS server at {uri}: {exc}") from exc
