"""End-to-end Wyoming TCP tests through AsyncTcpServer + AsyncTcpClient."""
import asyncio
import socket
import sys
from pathlib import Path

import pytest
from wyoming.audio import AudioChunk, AudioStart
from wyoming.client import AsyncTcpClient
from wyoming.info import Describe, Info
from wyoming.server import AsyncTcpServer
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
import kokoro_tts as k  # noqa: E402


class FakeEngine:
    status = "ready"
    progress = "Redo"
    error = None
    _manifest = {}
    settings = {**k.DEFAULT_SETTINGS, "chime": False, "sentence_silence": 0.0}
    voices = k.FALLBACK_VOICES

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, float | None]] = []

    def voice_description(self, name: str) -> str:
        return name

    def synthesize_pcm(self, text, voice=None, speed=None):
        self.calls.append((text, voice, speed))
        return b"\x01\x00" * 20


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def _run_wyoming(engine: FakeEngine, streaming: bool) -> list:
    port = _free_port()
    server = AsyncTcpServer("127.0.0.1", port)
    await server.start(lambda reader, writer: k.KokoroHandler(engine, reader, writer))
    client = AsyncTcpClient("127.0.0.1", port)
    try:
        await client.connect()
        await client.write_event(Describe().event())
        info = Info.from_event(await client.read_event())
        assert info.tts[0].name == "Kokoro SV"
        assert info.tts[0].supports_synthesize_streaming is True
        assert [v.name for v in info.tts[0].voices] == sorted(k.FALLBACK_VOICES)

        if streaming:
            await client.write_event(SynthesizeStart().event())
            await client.write_event(
                SynthesizeChunk(text="Första meningen. Andra ").event()
            )
            await client.write_event(SynthesizeChunk(text="meningen.").event())
            await client.write_event(SynthesizeStop().event())
            final = "synthesize-stopped"
        else:
            await client.write_event(
                Synthesize(text="Första meningen. Andra meningen.").event()
            )
            final = "audio-stop"

        events = []
        while True:
            event = await client.read_event()
            events.append(event)
            if event.type == final:
                break
        return events
    finally:
        await client.disconnect()
        await server.stop()
        server._server.close()
        await server._server.wait_closed()


@pytest.mark.parametrize("streaming", [False, True])
def test_wyoming_tts_over_tcp(streaming):
    engine = FakeEngine()
    events = asyncio.run(_run_wyoming(engine, streaming))
    types = [e.type for e in events]

    assert types[0] == "audio-start"
    assert types[-1] == ("synthesize-stopped" if streaming else "audio-stop")
    assert types.count("audio-start") == (2 if streaming else 1)
    assert types.count("audio-stop") == (2 if streaming else 1)
    assert [e.type for e in events if e.type == "audio-chunk"]

    audio = b"".join(
        AudioChunk.from_event(e).audio for e in events if e.type == "audio-chunk"
    )
    assert len(audio) == 2 * 40  # två syntetiserade meningar
    assert all(
        (c.rate, c.width, c.channels) == (k.SAMPLE_RATE, k.SAMPLE_WIDTH, k.CHANNELS)
        for c in (AudioChunk.from_event(e) for e in events if e.type == "audio-chunk")
    )
    assert [call[0] for call in engine.calls] == [
        "Första meningen.",
        "Andra meningen.",
    ]
    assert AudioStart.from_event(events[0]).rate == k.SAMPLE_RATE
