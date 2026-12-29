import asyncio
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from wyoming.tts import Synthesize

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
import kokoro_tts as k  # noqa: E402
from textnorm import SENTENCE_END, normalize, parse_pronunciations  # noqa: E402


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(k, "OPTIONS_FILE", tmp_path / "options.json")
    monkeypatch.setattr(k, "SETTINGS_FILE", tmp_path / "settings.json")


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
    monkeypatch.setattr(engine, "_build_tts", lambda repo, voice: built.append(voice) or "ny")

    engine.revision = engine._sync_files("r", True)[1]
    before = engine._cache_path("Hej", "Stina", 1.0)
    engine.update_model()
    assert not built and engine._tts == "gammal"

    content["kokoro_sv.pth"] = "b"
    engine.update_model()
    assert built == ["Stina"] and engine._tts == "ny"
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


def test_compact_g2p_lexicon_keeps_phonemization(monkeypatch):
    import types

    g2p_infer = types.ModuleType("g2p_infer")
    g2p_infer.PUNCT = set(",.!?;:-")
    g2p_infer._SENT = re.compile(r"[^.!?]+[.!?]?")
    g2p_infer._TOK = re.compile(r"[a-zåäöA-ZÅÄÖ]+|[,.!?;:\-]")
    monkeypatch.setitem(sys.modules, "g2p_infer", g2p_infer)

    class FakeInst:
        def __init__(self):
            self.lex = {"hej": "h ˈ ɛ j".split(" "), "jag": "j ɑ ː g".split(" ")}
            self.oov_count = 0

        def _neural(self, words):
            self.oov_count += len(words)
            return {w: ["n", "ˈ", "ɛ", "j"] for w in words}

        def phonemize(self, text):
            sentences = [s.strip() for s in g2p_infer._SENT.findall(text) if s.strip()]
            oov = sorted({t.lower() for s in sentences for t in g2p_infer._TOK.findall(s)
                          if t.isalpha() and t.lower() not in self.lex})
            neural = self._neural(oov)
            out = []
            for sent in sentences:
                phon, prev = [], False
                for t in g2p_infer._TOK.findall(sent):
                    if t.isalpha():
                        ipa = self.lex.get(t.lower()) or neural.get(t.lower(), [])
                        if prev:
                            phon.append(" ")
                        phon.extend(ipa)
                        prev = True
                    elif t in g2p_infer.PUNCT:
                        phon.append(t)
                        prev = False
                if phon:
                    out.append(phon)
            return out

    inst = FakeInst()
    nst_g2p = types.ModuleType("nst_g2p")
    nst_g2p._inst = inst
    monkeypatch.setitem(sys.modules, "nst_g2p", nst_g2p)

    text = "Hej jag heter CandyTron, och du?"
    before = inst.phonemize(text)
    assert k.compact_g2p_lexicon() == 2
    assert inst.lex == {"hej": "h ˈ ɛ j", "jag": "j ɑ ː g"}
    assert inst.phonemize(text) == before
    assert k.compact_g2p_lexicon() == 0  # idempotent


def test_install_compact_g2p_loads_strings_directly(monkeypatch, tmp_path):
    import types

    lex = tmp_path / "lexicon.tsv"
    lex.write_text("hej\th ˈ ɛ j\njag\tj ɑ ː g\n", encoding="utf-8")
    custom = tmp_path / "custom_lexicon.tsv"
    custom.write_text("# comment\nzorro\ts ˈ ɔ r o\n", encoding="utf-8")
    model = tmp_path / "g2p_model.pt"
    model.write_text("ckpt")

    torch_mod = types.ModuleType("torch")
    torch_mod.load = lambda *a, **kw: {
        "vocab": {"char2id": {"a": 1}, "phon2id": {"h": 1}},
        "cfg": {},
        "state_dict": {},
    }
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    g2p_infer = types.ModuleType("g2p_infer")
    g2p_infer.ROOT = tmp_path
    g2p_infer.PUNCT = set(",.!?;:-")
    g2p_infer._SENT = re.compile(r"[^.!?]+[.!?]?")
    g2p_infer._TOK = re.compile(r"[a-zåäöA-ZÅÄÖ]+|[,.!?;:\-]")
    g2p_infer.G2PConfig = lambda **kw: object()
    g2p_infer.G2PTransformer = lambda cfg: types.SimpleNamespace(
        to=lambda dev: types.SimpleNamespace(
            load_state_dict=lambda sd: None, eval=lambda: None
        )
    )

    class SwedishG2P:
        def __init__(self, **kw):
            raise AssertionError("upstream __init__ should be patched")

        def _neural(self, words):
            return {w: ["n", "ˈ", "ɛ", "j"] for w in words}

    g2p_infer.SwedishG2P = SwedishG2P
    monkeypatch.setitem(sys.modules, "g2p_infer", g2p_infer)

    nst_g2p = types.ModuleType("nst_g2p")
    nst_g2p.__file__ = str(tmp_path / "nst_g2p.py")
    monkeypatch.setitem(sys.modules, "nst_g2p", nst_g2p)

    k.install_compact_g2p()
    inst = SwedishG2P(model_path=model, lexicon_path=lex, custom_path=custom)
    assert inst.lex == {"hej": "h ˈ ɛ j", "jag": "j ɑ ː g", "zorro": "s ˈ ɔ r o"}
    assert inst.phonemize("Hej Zorro!") == [[
        "h", "ˈ", "ɛ", "j", " ", "s", "ˈ", "ɔ", "r", "o", "!"
    ]]
    assert k.install_compact_g2p() is None  # idempotent
