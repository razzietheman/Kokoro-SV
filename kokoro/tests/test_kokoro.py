from types import SimpleNamespace
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from wyoming.tts import Synthesize, SynthesizeChunk, SynthesizeStart, SynthesizeStop

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
import kokoro_tts as k  # noqa: E402
from textnorm import SENTENCE_END, normalize, parse_pronunciations  # noqa: E402


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(k, "OPTIONS_FILE", tmp_path / "options.json")
    monkeypatch.setattr(k, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(k, "STATS_FILE", tmp_path / "tts-stats.json")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("den 24 december", "den tjugofjärde december"),
        ("den 1:a maj", "den första maj"),
        ("klockan 08:53", "klockan 8 53"),
        ("kl. 09:05 och 15:00", "klockan 9 noll 5 och 15"),
        ("-0,1 grader, sidan 3-5", "minus 0,1 grader, sidan 3-5"),
        ("95% och 2 m/s", "95 procent och 2 meter per sekund"),
    ],
)
def test_normalize(text, expected):
    assert normalize(text) == expected


def test_pronunciation_and_abbreviations():
    pairs = parse_pronunciations(["Skövde=Sjövde", "trasig"])
    assert normalize("I Skövde.", pairs) == "I Sjövde."
    assert SENTENCE_END.split("Frukt, t.ex. äpplen. Klart.") == [
        "Frukt, t.ex. äpplen.",
        "Klart.",
    ]


def test_config_change_wins_over_panel():
    k.OPTIONS_FILE.write_text(json.dumps({"sentence_silence": 0.5}))
    engine = k.KokoroEngine(k.load_settings())
    engine.update_settings({**engine.settings, "chime": False})
    assert k.load_settings()["chime"] is False
    k.OPTIONS_FILE.write_text(json.dumps({"sentence_silence": 0.2}))
    assert k.load_settings()["sentence_silence"] == 0.2
    assert k.load_settings()["chime"] is False


def test_legacy_settings_file_is_migrated():
    k.SETTINGS_FILE.write_text(json.dumps({**k.DEFAULT_SETTINGS, "speed": 1.2}))
    assert set(k.load_overrides(k.load_options())) == {"speed"}


def test_night_over_midnight():
    settings = {**k.DEFAULT_SETTINGS, "night_mode": True}
    assert k.is_night(settings, "23:00") and k.is_night(settings, "06:59")
    assert not k.is_night(settings, "12:00")


def test_trim_silence():
    data = np.zeros(72000, dtype="<i2")
    data[24000:48000] = 5000
    assert len(k.trim_silence(data.tobytes())) / 48000 == pytest.approx(1.16, abs=0.01)


def test_call_tag():
    assert k.split_call_tag("[röst=klara tempo=0,9] Hej") == ("Hej", "Klara", 0.9)
    assert k.split_call_tag("[sic] Hej") == ("[sic] Hej", None, None)


def test_no_pause_at_comma_cut_and_tag_applies_to_all():
    calls, audio = [], []

    class Engine:
        status = "ready"
        settings = {**k.DEFAULT_SETTINGS, "sentence_silence": 1.0, "chime": False}

        def synthesize_pcm(self, text, voice, speed):
            calls.append((text, voice, speed))
            return b"\1\0" * 10

    handler = object.__new__(k.KokoroHandler)
    handler.engine = Engine()
    handler._streaming, handler._sent, handler._buffer = False, 0, ""

    async def write_event(event):
        pass

    async def write_audio(pcm):
        audio.append(len(pcm))

    handler.write_event, handler._write_audio = write_event, write_audio
    text = "[röst=Klara] Det här är en lång första mening, som delas i två delar. Slut."
    asyncio.run(handler.handle_event(Synthesize(text=text).event()))
    assert [c[1] for c in calls] == ["Klara"] * 3
    assert audio == [0, 20, 20, 48020]


def test_rtf_uses_trimmed_audio_length(caplog, tmp_path):
    import logging

    engine = k.KokoroEngine({**k.DEFAULT_SETTINGS, "sentence_silence": 0})
    engine.cache_dir = tmp_path / "tts-cache"
    # 4 s of audio where only the last 0.5 s is audible; trim_silence keeps ~0.66 s.
    audio = np.zeros(k.SAMPLE_RATE * 4, dtype=np.float32)
    audio[-k.SAMPLE_RATE // 2 :] = 0.5
    engine._tts = type("TTS", (), {"synthesize": lambda self, *a, **kw: audio})()

    with caplog.at_level(logging.INFO, logger="kokoro-addon"):
        pcm = engine.synthesize_pcm("Hej")

    logged = [r.message for r in caplog.records if "Syntes:" in r.message and "RTF" in r.message]
    assert logged and "0.6 s ljud" in logged[0], logged
    assert len(pcm) / (k.SAMPLE_RATE * k.SAMPLE_WIDTH) == pytest.approx(0.58, abs=0.05)


def test_container_memory_prefers_cgroup_and_rejects_host_cgroup(monkeypatch, tmp_path):
    status = tmp_path / "status"
    status.write_text("VmRSS:\t 1000000 kB\n")
    proc_cgroup = tmp_path / "cgroup"
    proc_cgroup.write_text("0::/\n")
    mem = tmp_path / "memory.current"
    mem.write_text(str(2 * 1024**3))

    stat = tmp_path / "memory.stat"
    stat.write_text("anon 1\ninactive_file 0\n")

    orig_read = k.Path.read_text

    def fake_read(self, *args, **kwargs):
        paths = {
            "/proc/self/status": status,
            "/proc/self/cgroup": proc_cgroup,
            "/sys/fs/cgroup/memory.current": mem,
            "/sys/fs/cgroup/memory.stat": stat,
        }
        # Läs aldrig testmaskinens riktiga cgroup-filer
        if str(self).startswith(("/sys/", "\\sys\\")) and str(self) not in paths:
            raise FileNotFoundError(self)
        target = paths.get(str(self), self)
        return orig_read(target, *args, **kwargs)

    monkeypatch.setattr(k.Path, "read_text", fake_read)
    assert k.container_memory_mb() == (2048, "cgroup")

    # Inaktiv filcache räknas bort
    stat.write_text(f"inactive_file {512 * 1024**2}\n")
    assert k.container_memory_mb() == (1536, "cgroup")

    # Hostens cgroup (12 GiB) ska inte visas som add-onets minne.
    mem.write_text(str(12 * 1024**3))
    assert k.container_memory_mb() == (977, "rss")


def test_clear_cache(tmp_path):
    engine = k.KokoroEngine(k.DEFAULT_SETTINGS)
    engine.cache_dir = tmp_path / "tts-cache"
    engine.cache_dir.mkdir()
    (engine.cache_dir / "a.pcm").write_bytes(b"\1\0")
    (engine.cache_dir / "b.pcm").write_bytes(b"\2\0")
    (engine.cache_dir / "c.tmp").write_bytes(b"\3\0")
    engine.hits, engine.misses = 3, 2
    assert engine.clear_cache() == {"removed": 2}
    assert list(engine.cache_dir.iterdir()) == []
    assert (engine.hits, engine.misses) == (0, 0)


def test_model_update_reloads_only_on_change(tmp_path, monkeypatch):
    engine = k.KokoroEngine(k.load_settings())
    engine.status, engine._tts = "ready", "gammal"
    content = {"kokoro_sv.pth": "a"}
    built = []

    def download(repo, name, online):
        if name == "voices_manifest.json":
            path = tmp_path / "manifest.json"
            path.write_text('{"Stina": {}}')
            return str(path)
        return str(tmp_path / f"{name.replace('/', '_')}-{content.get(name, 'x')}")

    monkeypatch.setattr(engine, "_download", download)
    monkeypatch.setattr(engine, "_repo_online", lambda repo: True)
    monkeypatch.setattr(engine, "_build_tts", lambda repo, voice, revision, online: built.append(voice) or SimpleNamespace(root=None, name="ny"))
    monkeypatch.setattr(engine, "start_prewarm", lambda: None)

    engine.revision = engine._sync_files("r", True)[1]
    before = engine._cache_path("Hej", "Stina", 1.0)
    engine.update_model()
    assert not built and engine._tts == "gammal"

    content["kokoro_sv.pth"] = "b"
    engine.update_model()
    assert built == ["Stina"] and engine._tts.name == "ny"
    assert engine._cache_path("Hej", "Stina", 1.0) != before
    assert engine.update_state["running"] is False

    monkeypatch.setattr(engine, "_repo_online", lambda repo: False)
    engine.update_model()
    assert "Hugging Face" in engine.update_state["message"]


def test_process_memory_detail(monkeypatch, tmp_path):
    status = tmp_path / "status"
    status.write_text(
        "VmRSS:\t 204800 kB\n"
        "VmHWM:\t 409600 kB\n"
        "RssAnon:\t 153600 kB\n"
        "RssFile:\t  51200 kB\n"
        "RssShmem:\t      0 kB\n"
    )
    rollup = tmp_path / "smaps_rollup"
    rollup.write_text("Pss:\t 180000 kB\n")
    monkeypatch.setattr(k, "_read_kb", lambda path, key: (
        int(re.search(rf"^{key}:\s+(\d+)", (status if path.endswith("status") else rollup).read_text(), re.M)[1])
        if key in (status if path.endswith("status") else rollup).read_text() else None
    ))
    assert k.process_memory_detail() == {
        "rss_mb": 200,
        "rss_peak_mb": 400,
        "rss_anon_mb": 150,
        "rss_file_mb": 50,
        "rss_shmem_mb": 0,
        "pss_mb": 176,
    }


def test_sqlite_lexicon_custom_overrides(tmp_path):
    import lexicon

    base, custom = tmp_path / "a.tsv", tmp_path / "b.tsv"
    base.write_text("hej\th ɛ j\nå\toː\n", encoding="utf-8")
    custom.write_text("# kommentar\nHej\th eː\n", encoding="utf-8")
    lexicon.build([(base, False), (custom, True)], tmp_path / "l.db")
    lex = lexicon.Lexicon(tmp_path / "l.db")
    assert (lex.get("hej"), lex.get("å"), lex.get("nej")) == ("h eː", "oː", None)


def make_handler(monkeypatch, synth, write_delay=0.0, fail_chime=False):
    chime = b"\xaa\xaa" * 40
    monkeypatch.setattr(k, "chime_pcm", lambda settings: chime)
    events, audio, trace = [], [], []

    class Engine:
        status = "ready"
        settings = {**k.DEFAULT_SETTINGS, "chime": True, "sentence_silence": 0.1}

        def synthesize_pcm(self, text, voice, speed):
            trace.append(("synth-start", text))
            result = synth(text)
            trace.append(("synth-end", text))
            return result

    handler = k.KokoroHandler.__new__(k.KokoroHandler)
    handler.engine = Engine()
    handler._streaming, handler._sent, handler._buffer = False, 0, ""
    handler._queue, handler._worker, handler._queued = asyncio.Queue(), None, 0
    handler._stream_voice = handler._tag_voice = handler._tag_speed = None

    async def write_event(event):
        events.append(event)
        trace.append(("event", event.type))

    async def write_audio(pcm):
        label = "chime" if pcm.startswith(b"\xaa\xaa") else "speech"
        trace.append(("audio-start", label))
        await asyncio.sleep(write_delay)
        if fail_chime and label == "chime":
            raise OSError("socket stängd")
        audio.append(pcm)
        trace.append(("audio-end", label))

    handler.write_event, handler._write_audio = write_event, write_audio
    return handler, events, audio, trace


def test_chime_overlaps_first_synthesis(monkeypatch):
    def synth(text):
        time.sleep(0.05)
        return b"\x01\x00" * 20

    handler, events, audio, trace = make_handler(monkeypatch, synth, write_delay=0.03)
    asyncio.run(handler.handle_event(Synthesize(text="Hej världen.").event()))
    # Syntesen startar medan plinget fortfarande skrivs ut
    assert trace.index(("synth-start", "Hej världen.")) < trace.index(("audio-end", "chime"))
    assert [a[:2] for a in audio] == [b"\xaa\xaa", b"\x01\x00"]
    assert events[0].type == "audio-start" and events[-1].type == "audio-stop"


def test_streaming_lookahead_preserves_audio_order(monkeypatch):
    def synth(text):
        time.sleep(0.01)
        return text[0].encode() * 2

    handler, events, audio, trace = make_handler(monkeypatch, synth, write_delay=0.05)

    async def stream():
        await handler.handle_event(SynthesizeStart().event())
        await handler.handle_event(SynthesizeChunk(text="Första meningen. Sista ").event())
        await handler.handle_event(SynthesizeChunk(text="meningen.").event())
        await handler.handle_event(SynthesizeStop().event())

    asyncio.run(stream())
    # Nästa mening syntetiseras medan föregående skickas
    assert trace.index(("synth-start", "Sista meningen.")) < trace.index(("audio-end", "speech"))
    assert sum(a.startswith(b"\xaa\xaa") for a in audio) == 1
    assert audio[0].startswith(b"\xaa\xaa")
    assert audio[1].startswith(b"F")
    assert audio[2].endswith(b"S")
    types = [e.type for e in events]
    assert types.count("audio-start") == 2 and types.count("audio-stop") == 2
    assert types[-1] == "synthesize-stopped"
    assert types.index("audio-stop") < types.index("audio-start", types.index("audio-stop") + 1)


def test_chime_write_failure_does_not_leak_synth_task(monkeypatch):
    handler, events, _, trace = make_handler(
        monkeypatch, lambda text: b"\x01\x00" * 20, fail_chime=True
    )
    asyncio.run(handler.handle_event(Synthesize(text="Hej.").event()))
    assert ("synth-start", "Hej.") in trace
    assert any(e.type == "error" for e in events)


def test_synth_error_reports_wyoming_error(monkeypatch):
    def synth(text):
        raise RuntimeError("syntesfel")

    handler, events, _, _ = make_handler(monkeypatch, synth)
    asyncio.run(handler.handle_event(Synthesize(text="Hej.").event()))
    errors = [e for e in events if e.type == "error"]
    assert errors and "syntesfel" in errors[0].data.get("text", "")


def test_health_watchdog_status_codes():
    engine = SimpleNamespace(status="loading", progress="Konverterar...", error=None)
    client = k.create_app(engine).test_client()
    resp = client.get("/health")
    assert resp.status_code == 200  # lång första export får inte starta om add-onet
    assert resp.get_json()["status"] == "loading"

    engine.status = "ready"
    assert client.get("/health").status_code == 200

    engine.status, engine.error = "error", "modell saknas"
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.get_json()["error"] == "modell saknas"


def test_pronunciation_can_be_changed_in_panel():
    k.OPTIONS_FILE.write_text(json.dumps({"pronunciation": ["Skövde=Sjövde"]}))
    engine = k.KokoroEngine(k.load_settings())
    engine.update_settings(
        {**engine.settings, "pronunciation": "Skövde=Skevde\nKronoberg=Kronnobärj"}
    )
    assert k.load_settings()["pronunciation"] == [
        "Skövde=Skevde",
        "Kronoberg=Kronnobärj",
    ]
    # Ändringar i panelstyrda fält (PANEL_KEYS) ska inte skrivas över av options.json
    k.OPTIONS_FILE.write_text(json.dumps({"pronunciation": ["Skövde=Annat"]}))
    assert k.load_settings()["pronunciation"] == [
        "Skövde=Skevde",
        "Kronoberg=Kronnobärj",
    ]
    # CONFIG_ONLY-nycklar styrs fortfarande av HA-konfigurationen
    k.OPTIONS_FILE.write_text(json.dumps({"torch_threads": 2}))
    assert k.load_settings()["torch_threads"] == 2


def test_prewarm_rejects_empty_text():
    client = k.create_app(SimpleNamespace(status="ready")).test_client()
    assert client.post("/prewarm", json={"text": "   "}).status_code == 400


def test_cache_stats_survive_restart_and_reset_on_clear(tmp_path):
    engine = k.KokoroEngine(k.load_settings())
    engine.cache_dir = tmp_path / "tts-cache"
    engine.cache_dir.mkdir()
    (engine.cache_dir / "a.pcm").write_bytes(b"\1\0")
    engine.hits, engine.misses = 12, 3
    engine.last = {"seconds": 1.2, "rtf": 0.45}
    engine._save_stats(force=True)

    restored = k.KokoroEngine(k.load_settings())
    assert (restored.hits, restored.misses, restored.last) == (
        12, 3, {"seconds": 1.2, "rtf": 0.45}
    )

    restored.cache_dir = engine.cache_dir
    assert restored.clear_cache() == {"removed": 1}
    after_clear = k.KokoroEngine(k.load_settings())
    assert (after_clear.hits, after_clear.misses, after_clear.last) == (0, 0, {})


def test_settings_write_is_atomic(monkeypatch):
    k.SETTINGS_FILE.write_text('{"overrides": {}}')
    before = k.SETTINGS_FILE.read_text()
    engine = k.KokoroEngine(k.load_settings())
    orig_write = k.Path.write_text

    def fail_tmp_write(self, *args, **kwargs):
        if self.name == "settings.tmp":
            self.write_bytes(b'{"overrides":')
            raise OSError("disk full")
        return orig_write(self, *args, **kwargs)

    monkeypatch.setattr(k.Path, "write_text", fail_tmp_write)
    engine.update_settings({"speed": 1.3})
    assert k.SETTINGS_FILE.read_text() == before
    assert not k.SETTINGS_FILE.with_suffix(".tmp").exists()


def test_ui_javascript_is_valid():
    import re

    import esprima

    html = k.UI_HTML.replace("__API_BASE__", '"/api"')
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(scripts) == 2
    for js in scripts:
        esprima.parseScript(js)
    assert '.actions { display: grid;' in html
    assert 'class="actions"' in html


def test_prewarm_work_fills_cache(tmp_path):
    engine = k.KokoroEngine({**k.DEFAULT_SETTINGS, "speed": 1.0})
    engine.cache_dir = tmp_path / "tts-cache"
    engine.status = "ready"
    calls = []
    audio = np.zeros(k.SAMPLE_RATE // 2, dtype=np.float32) + 0.1
    engine._tts = SimpleNamespace(
        synthesize=lambda text, voice="Stina", speed=1.0: (
            calls.append((text, voice, speed)) or audio
        )
    )
    engine._prewarm_work("God morgon! God natt!", "Stina", 1.0)
    assert calls == [("God morgon!", "Stina", 1.0), ("God natt!", "Stina", 1.0)]
    assert len(list(engine.cache_dir.glob("*.pcm"))) == 2
    # Förvärmningen räknas inte som användarens cacheträffar/missar
    assert (engine.hits, engine.misses) == (0, 0)
    assert k.STATS_FILE.exists() is False


def test_prewarm_skips_while_synthesis_is_busy(tmp_path):
    engine = k.KokoroEngine(k.DEFAULT_SETTINGS)
    engine.cache_dir = tmp_path / "tts-cache"
    engine.status = "ready"
    engine._tts = SimpleNamespace(
        synthesize=lambda *a, **kw: np.zeros(10, dtype=np.float32)
    )
    with engine._lock:
        engine._prewarm_work("God morgon!", "Stina", 1.0)
    assert list(engine.cache_dir.glob("*.pcm")) == []


def test_load_starts_startup_prewarm(monkeypatch, tmp_path):
    started = []
    engine = k.KokoroEngine(k.load_settings())
    monkeypatch.setattr(engine, "_repo_online", lambda repo: False)
    monkeypatch.setattr(engine, "_sync_files", lambda repo, online: ({}, "rev"))
    monkeypatch.setattr(
        engine,
        "_build_tts",
        lambda *a: SimpleNamespace(root=tmp_path / "onnx", name="ny"),
    )
    monkeypatch.setattr(engine, "_remove_old_exports", lambda root: None)
    monkeypatch.setattr(engine, "start_prewarm", lambda: started.append(True))
    engine._load()
    assert engine.status == "ready"
    assert started == [True]


def test_shutdown_sigterm_flushes_throttled_stats(monkeypatch):
    import signal

    engine = k.KokoroEngine(k.DEFAULT_SETTINGS)
    engine.hits, engine.misses = 4, 2
    engine._save_stats(force=True)
    # Nya träffar inom 1-minutersintervallet hann inte skrivas till disk
    engine.hits = 9
    engine.misses = 3
    assert json.loads(k.STATS_FILE.read_text())["hits"] == 4

    import atexit

    handlers = {}
    monkeypatch.setattr(signal, "signal", lambda sig, fn: handlers.setdefault(sig, fn))
    atexit.unregister(k.install_shutdown_stats_flush(engine))
    with pytest.raises(SystemExit):
        handlers[signal.SIGTERM](signal.SIGTERM, None)

    restored = k.KokoroEngine(k.DEFAULT_SETTINGS)
    assert (restored.hits, restored.misses) == (9, 3)
