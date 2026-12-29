#!/usr/bin/env python3
"""Kokoro SV TTS for Home Assistant.

Serves:
  * Wyoming TTS on tcp://0.0.0.0:10200 (Home Assistant Assist / Wyoming integration)
  * Local web control panel + OpenAI-compatible speech endpoint on :8099 (Ingress)

All inference runs locally on CPU with kokoro-sv (Kokoro-82M + Swedish neural G2P).
"""
from __future__ import annotations

import asyncio
import ctypes
import gc
import hashlib
import importlib.metadata
import io
import json
import logging
import os
import re
import sys
import threading
import time
import warnings
import wave
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, Response, jsonify, request
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error as WyomingErrorEvent
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncTcpServer
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from textnorm import SENTENCE_END, normalize, parse_pronunciations

_LOGGER = logging.getLogger("kokoro-addon")
logging.basicConfig(
    level=os.environ.get("KOKORO_LOG_LEVEL", "info").upper(),
    format="%(asctime)s %(levelname)s [kokoro-addon] %(message)s",
)

# Third-party warnings from torch/kokoro internals that we cannot fix in our code.
warnings.filterwarnings(
    "ignore",
    message=r"dropout option adds dropout after all but last recurrent layer.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"`torch\.nn\.utils\.weight_norm` is deprecated.*",
    category=FutureWarning,
)

DATA_DIR = Path("/data")
OPTIONS_FILE = DATA_DIR / "options.json"
SETTINGS_FILE = DATA_DIR / "settings.json"
SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2
CHANNELS = 1
WYOMING_PORT = int(os.environ.get("WYOMING_PORT", "10200"))
UI_PORT = int(os.environ.get("UI_PORT", "8099"))
ATTRIBUTION = Attribution(
    name="Joakim Eriksson / hexgrad",
    url="https://github.com/joakimeriksson/kokoro-sv",
)

DEFAULT_SETTINGS: dict[str, Any] = {
    "default_voice": "Stina",
    "speed": 1.0,
    "sentence_silence": 0.12,
    "torch_threads": 4,
    "voices_repo": "Joakim/kokoro-sv-voices",
    "addon_controls_voice": True,
    "chime": True,
    "chime_volume": 0.5,
    "night_mode": False,
    "night_start": "22:00",
    "night_end": "07:00",
    "night_volume": 0.4,
    "night_chime": False,
    "pronunciation": [],
}
# Only the add-on configuration can set these.
CONFIG_ONLY = ("torch_threads", "voices_repo", "pronunciation")
MAX_TEXT = 5000
# Optional per-call override: "[röst=Klara tempo=0.9] God natt."
CALL_TAG = re.compile(r"^\s*\[((?:\s*(?:röst|tempo)=[^\s\]]+)+)\s*\]\s*", re.I)


def split_call_tag(text: str) -> tuple[str, str | None, float | None]:
    match = CALL_TAG.match(text or "")
    if not match:
        return text, None, None
    options = dict(item.split("=", 1) for item in match[1].split())
    options = {key.lower(): value for key, value in options.items()}
    speed = None
    if "tempo" in options:
        speed = _clamp(options["tempo"].replace(",", "."), 0.5, 2.0, 1.0)
    voice = options.get("röst")
    return text[match.end():], voice.capitalize() if voice else None, speed


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        _LOGGER.warning("Kunde inte läsa %s: %s", path, err)
        return {}
    return raw if isinstance(raw, dict) else {}


def load_overrides(options: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Panel changes as {key: {"value": ..., "base": option value at save time}}.

    An override is dropped once the add-on configuration has changed that key.
    """
    raw = _read_json(SETTINGS_FILE)
    if "overrides" not in raw:  # format before 1.0.23: every setting was saved
        raw = {
            "overrides": {
                k: {"value": v, "base": options[k]}
                for k, v in raw.items()
                if k in options and k not in CONFIG_ONLY and v != options[k]
            }
        }
    overrides = raw.get("overrides")
    if not isinstance(overrides, dict):
        return {}
    return {
        key: item
        for key, item in overrides.items()
        if isinstance(item, dict)
        and key in options
        and key not in CONFIG_ONLY
        and item.get("base") == options[key]
        and "value" in item
    }


def load_options() -> dict[str, Any]:
    options = dict(DEFAULT_SETTINGS)
    raw = _read_json(OPTIONS_FILE)
    options.update({k: raw[k] for k in DEFAULT_SETTINGS if raw.get(k) is not None})
    return options
FALLBACK_VOICES = [
    "Alice", "Anton", "Björn", "Ebba", "Elsa", "Greta",
    "Klara", "Lars", "Nils", "Oskar", "Stina", "Viktor",
]


def _clamp(value: float, low: float, high: float, default: float) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value) if value is not None else default


def load_settings() -> dict[str, Any]:
    options = load_options()
    settings = dict(options)
    settings.update({k: v["value"] for k, v in load_overrides(options).items()})
    settings["speed"] = _clamp(settings["speed"], 0.5, 2.0, 1.0)
    settings["sentence_silence"] = _clamp(settings["sentence_silence"], 0.0, 1.0, 0.12)
    settings["addon_controls_voice"] = _as_bool(settings["addon_controls_voice"], True)
    settings["chime"] = _as_bool(settings["chime"], True)
    settings["chime_volume"] = _clamp(settings["chime_volume"], 0.0, 1.0, 0.5)
    sanitize_night(settings)
    try:
        settings["torch_threads"] = max(1, min(16, int(settings["torch_threads"])))
    except (TypeError, ValueError):
        settings["torch_threads"] = 4
    return settings


CHIME_FILE = Path(__file__).with_name("chime.wav")


def sanitize_night(settings: dict[str, Any]) -> None:
    for key in ("night_mode", "night_chime"):
        settings[key] = _as_bool(settings[key], False)
    for key in ("night_start", "night_end"):
        value = str(settings[key])[:5]
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", value):
            value = DEFAULT_SETTINGS[key]
        settings[key] = value
    settings["night_volume"] = _clamp(settings["night_volume"], 0.05, 1.0, 0.4)


def is_night(settings: dict[str, Any], now: str | None = None) -> bool:
    if not settings.get("night_mode"):
        return False
    now = now or datetime.now().strftime("%H:%M")
    start, end = settings["night_start"], settings["night_end"]
    if start <= end:
        return start <= now < end
    return now >= start or now < end  # intervallet går över midnatt


def output_pcm(pcm: bytes, settings: dict[str, Any]) -> bytes:
    """Lower the volume of outgoing audio at night."""
    if not pcm or not is_night(settings):
        return pcm
    data = np.frombuffer(pcm, dtype="<i2") * float(settings["night_volume"])
    return data.astype("<i2").tobytes()


def chime_pcm(settings: dict[str, Any]) -> bytes:
    """Chime plus a short pause, scaled to the chosen volume. Empty if off."""
    if not settings.get("chime") or (is_night(settings) and not settings["night_chime"]):
        return b""
    try:
        with wave.open(str(CHIME_FILE), "rb") as wav:
            fmt = (wav.getframerate(), wav.getsampwidth(), wav.getnchannels())
            if fmt != (SAMPLE_RATE, SAMPLE_WIDTH, CHANNELS):
                raise ValueError("chime.wav måste vara 24000 Hz, 16-bit, mono")
            data = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    except (OSError, ValueError, wave.Error) as err:
        _LOGGER.warning("Kunde inte läsa chime: %s", err)
        return b""
    data = (data * float(settings["chime_volume"])).astype("<i2")
    return data.tobytes() + bytes(int(SAMPLE_RATE * 0.25) * SAMPLE_WIDTH)


def release_memory() -> None:
    """Give freed heap memory back to the OS (glibc keeps it otherwise)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _compact_phonemize(inst: Any, text: str) -> list[list[str]]:
    """Same output as upstream g2p_infer.phonemize, with IPA strings in inst.lex."""
    from g2p_infer import PUNCT, _SENT, _TOK

    sentences = [s.strip() for s in _SENT.findall(text) if s.strip()]
    oov = sorted({
        t.lower() for s in sentences for t in _TOK.findall(s)
        if t.isalpha() and t.lower() not in inst.lex
    })
    neural = inst._neural(oov)
    out: list[list[str]] = []
    for sent in sentences:
        phon: list[str] = []
        prev_word = False
        for t in _TOK.findall(sent):
            if t.isalpha():
                w = t.lower()
                ipa = inst.lex.get(w) or neural.get(w, [])
                if isinstance(ipa, str):
                    ipa = ipa.split(" ") if ipa else []
                if prev_word:
                    phon.append(" ")
                phon.extend(ipa)
                prev_word = True
            elif t in PUNCT:
                phon.append(t)
                prev_word = False
        if phon:
            out.append(phon)
    return out


def install_compact_g2p() -> None:
    """Load the 812k-word Swedish G2P lexicon as IPA strings from the start.

    Upstream g2p_infer.py stores every word as `ipa.split(" ")`, which allocates
    ~550 MB of tiny Python objects (plus a large transient peak if converted
    afterwards). Patching the class before the neural G2P is instantiated avoids
    that peak entirely: ~180 MB for the same lexicon, identical phonemization.
    """
    g2p = sys.modules.get("nst_g2p")
    if g2p is None or getattr(g2p, "_compact_patched", False):
        return
    vend = str(Path(g2p.__file__).resolve().parent / "g2p")
    if vend not in sys.path:
        sys.path.insert(0, vend)
    from g2p_infer import G2PConfig, G2PTransformer, ROOT, SwedishG2P

    def compact_init(
        self: Any,
        model_path: Any = None,
        lexicon_path: Any = None,
        custom_path: Any = None,
        device: str = "cpu",
    ) -> None:
        import torch

        self.device = device
        self.lex = {}
        lex = ROOT / "data/lexicon.tsv" if lexicon_path is None else Path(lexicon_path)
        with open(lex, encoding="utf-8") as handle:
            for line in handle:
                word, _, ipa = line.rstrip("\n").partition("\t")
                self.lex[word] = ipa
        custom = ROOT / "custom_lexicon.tsv" if custom_path is None else Path(custom_path)
        if custom.exists():
            for line in open(custom, encoding="utf-8"):
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                word, _, ipa = line.partition("\t")
                self.lex[word.lower()] = ipa
        model = ROOT / "g2p_model.pt" if model_path is None else Path(model_path)
        ckpt = torch.load(model, map_location=device, weights_only=False)
        self.char2id = ckpt["vocab"]["char2id"]
        self.id2phon = {i: p for p, i in ckpt["vocab"]["phon2id"].items()}
        self.model = G2PTransformer(G2PConfig(**ckpt["cfg"])).to(device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.oov_count = 0
        self._compact_lex = True

    SwedishG2P.__init__ = compact_init
    SwedishG2P.phonemize = lambda self, text: _compact_phonemize(self, text)
    g2p._compact_patched = True


def compact_g2p_lexicon() -> int:
    """Compact a lexicon created before install_compact_g2p() (fallback)."""
    g2p = sys.modules.get("nst_g2p")
    inst = getattr(g2p, "_inst", None) if g2p is not None else None
    lex = getattr(inst, "lex", None)
    if not isinstance(lex, dict) or getattr(inst, "_compact_lex", False):
        return 0
    inst.lex = {
        word: " ".join(ipa) if isinstance(ipa, list) else ipa
        for word, ipa in lex.items()
    }
    inst.phonemize = lambda text: _compact_phonemize(inst, text)
    inst._compact_lex = True
    return len(inst.lex)


def _inactive_file(usage_path: str) -> int:
    """Reclaimable file cache in the same cgroup, 0 if it cannot be read."""
    path = Path(usage_path)
    key = "inactive_file" if path.name == "memory.current" else "total_inactive_file"
    try:
        for line in path.with_name("memory.stat").read_text().splitlines():
            name, _, value = line.partition(" ")
            if name == key:
                return int(value)
    except (OSError, ValueError):
        pass
    return 0


def _read_kb(path: str, key: str) -> int | None:
    try:
        match = re.search(rf"^{re.escape(key)}:\s+(\d+)", Path(path).read_text(), re.M)
        return int(match[1]) if match else None
    except OSError:
        return None


def process_memory_detail() -> dict[str, int | None]:
    """RSS/peak/heap numbers for diagnosing memory use (MiB)."""
    fields = {
        "rss_mb": ("/proc/self/status", "VmRSS"),
        "rss_peak_mb": ("/proc/self/status", "VmHWM"),
        "rss_anon_mb": ("/proc/self/status", "RssAnon"),
        "rss_file_mb": ("/proc/self/status", "RssFile"),
    }
    out: dict[str, int | None] = {}
    for name, (path, key) in fields.items():
        value = _read_kb(path, key)
        out[name] = round(value / 1024) if value is not None else None
    # RssShmem is not present on older kernels; treat as 0 when missing.
    shmem = _read_kb("/proc/self/status", "RssShmem")
    out["rss_shmem_mb"] = round(shmem / 1024) if shmem is not None else 0
    pss = _read_kb("/proc/self/smaps_rollup", "Pss")
    out["pss_mb"] = round(pss / 1024) if pss is not None else None
    return out


def container_memory_mb() -> tuple[int | None, str]:
    """Add-on memory in MiB, from the same cgroup source as HA's add-on stats.

    Falls back to this process's VmRSS when the cgroup file is unavailable.
    """
    rss_kb = _read_kb("/proc/self/status", "VmRSS")

    cgroup_path = ""
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            fields = line.split(":", 2)
            if len(fields) == 3 and (fields[1] == "memory" or fields[0] == "0"):
                cgroup_path = fields[2]
                break
    except OSError:
        pass

    if cgroup_path == "/":  # privat cgroup-namespace = containerns egen rot
        candidates = ["/sys/fs/cgroup/memory.current",
                      "/sys/fs/cgroup/memory/memory.usage_in_bytes"]
    elif cgroup_path:       # delad namespace = sökräkna till containerns cgroup
        candidates = [f"/sys/fs/cgroup{cgroup_path}/memory.current",
                      f"/sys/fs/cgroup/memory{cgroup_path}/memory.usage_in_bytes"]
    else:
        candidates = ["/sys/fs/cgroup/memory.current",
                      "/sys/fs/cgroup/memory/memory.usage_in_bytes"]

    for name in candidates:
        try:
            value = int(Path(name).read_text().strip())
            value = max(value - _inactive_file(name), 0)
        except (OSError, ValueError):
            continue
        # Om vi ändå råkade läsa hostens cgroup, använd processens VmRSS i stället.
        if rss_kb and value > max(rss_kb * 1024 * 4, 512 * 1024 * 1024):
            continue
        return round(value / (1024 * 1024)), "cgroup"
    return (round(rss_kb / 1024), "rss") if rss_kb else (None, "")


def clean_text(text: str) -> str:
    text = (text or "").replace("\r", " ").replace("\n", " ")
    text = re.sub(r"<[^>]+>", " ", text)  # strip simple SSML/HTML tags
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_TEXT:
        _LOGGER.warning("Texten är %d tecken, kapar till %d", len(text), MAX_TEXT)
    return text[:MAX_TEXT]


def split_text(text: str, max_len: int = 220) -> list[str]:
    """Split into short utterances for better prosody and bounded memory."""
    sentences = [s.strip() for s in SENTENCE_END.split(text) if s.strip()]
    chunks: list[str] = []
    for sentence in sentences:
        while len(sentence) > max_len:
            cut = sentence.rfind(" ", 0, max_len)
            if cut <= 0:
                cut = max_len
            chunks.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            chunks.append(sentence)
    return chunks or [text]


def trim_silence(pcm: bytes, threshold: int = 300, keep: float = 0.08) -> bytes:
    """Cut the model's leading and trailing silence, keeping a short margin."""
    data = np.frombuffer(pcm, dtype="<i2")
    loud = np.flatnonzero(np.abs(data.astype(np.int32)) > threshold)
    if not loud.size:
        return pcm
    margin = int(SAMPLE_RATE * keep)
    return data[max(loud[0] - margin, 0) : loud[-1] + margin + 1].tobytes()


def wav_bytes(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(SAMPLE_WIDTH)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)
    return buf.getvalue()


FIRST_CUT = re.compile(r"^(.{15,80}?,)\s+(.{15,})$", re.S)
CACHE_SIZE = 300  # meningar på disk
CACHE_DIR = DATA_DIR / "tts-cache"
try:
    ENGINE_VERSION = importlib.metadata.version("kokoro-sv")
except importlib.metadata.PackageNotFoundError:
    ENGINE_VERSION = "okänd"


def lead_parts(sentence: str, first: bool) -> list[str]:
    """Cut the first sentence at a comma so audio starts sooner."""
    match = FIRST_CUT.match(sentence.strip()) if first else None
    return list(match.groups()) if match else [sentence]


class KokoroEngine:
    """Loads the model in a background thread and serializes synthesis."""

    def __init__(self, settings: dict[str, Any]) -> None:
        self.settings = dict(settings)
        self._lock = threading.Lock()
        self.cache_dir = CACHE_DIR
        self.hits = 0
        self.misses = 0
        self.last: dict[str, float] = {}
        self._tts: Any = None
        self._manifest: dict[str, Any] = {}
        self.revision = ""
        self.update_state: dict[str, Any] = {"running": False, "message": ""}
        self._load_thread: threading.Thread | None = None
        self.status = "loading"  # loading | ready | error
        self.progress = "Startar..."
        self.error: str | None = None

    @property
    def voices(self) -> list[str]:
        names = sorted(self._manifest.keys()) if self._manifest else FALLBACK_VOICES
        return names

    def voice_description(self, name: str) -> str:
        """Human-readable voice name shown in HA Assist's voice selector."""
        info = self._manifest.get(name)
        if not isinstance(info, dict):
            return name
        gender = "kvinnlig" if info.get("gender") == "F" else "manlig"
        role = info.get("role") or ""
        return f"{name} – {gender}" + (f", {role}" if role else "")

    def start_loading(self) -> None:
        self._load_thread = threading.Thread(
            target=self._load, daemon=True, name="kokoro-loader"
        )
        self._load_thread.start()

    def _load(self) -> None:
        try:
            import torch

            threads = max(1, min(16, int(self.settings["torch_threads"])))
            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            torch.set_grad_enabled(False)
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                os.environ.setdefault(name, str(threads))

            repo = str(self.settings["voices_repo"])
            os.environ["KOKORO_SV_VOICES"] = repo

            online = self._repo_online(repo)
            self.progress = "Hämtar modellfiler..."
            manifest, revision = self._sync_files(repo, online)
            if manifest:
                self._manifest = manifest

            self.progress = "Initierar Kokoro-82M och svensk G2P..."
            default_voice = str(self.settings["default_voice"])
            if default_voice not in self.voices:
                default_voice = "Stina" if "Stina" in self.voices else self.voices[0]
                self.settings["default_voice"] = default_voice
            tts = self._build_tts(repo, default_voice)
            self.revision = revision
            self._tts = tts
            self.status = "ready"
            self.error = None
            self.progress = "Redo"
            release_memory()
            mem = process_memory_detail()
            _LOGGER.info(
                "Kokoro SV redo: %d svenska röster, standardröst=%s, Wyoming port=%d, RAM rss=%s MiB peak=%s MiB pss=%s MiB",
                len(self.voices),
                default_voice,
                WYOMING_PORT,
                mem.get("rss_mb"),
                mem.get("rss_peak_mb"),
                mem.get("pss_mb"),
            )
        except Exception as err:  # noqa: BLE001
            self.status = "error"
            self.error = str(err)
            self.progress = f"Fel vid modellladdning: {err}"
            _LOGGER.exception("Kunde inte ladda Kokoro-modellen")

    def _repo_online(self, repo: str) -> bool:
        try:
            from huggingface_hub import HfApi

            HfApi().model_info(repo, timeout=10)
            return True
        except Exception as err:  # noqa: BLE001
            _LOGGER.info("Når inte Hugging Face, använder filerna på disk: %s", err)
            return False

    def _download(self, repo: str, name: str, online: bool) -> str:
        """Online: fetch if changed. Otherwise the file on disk, if there is one."""
        from huggingface_hub import hf_hub_download

        if not online:
            try:
                return hf_hub_download(repo, name, local_files_only=True)
            except (OSError, ValueError):
                _LOGGER.info("%s saknas på disk, laddar ner", name)
        return hf_hub_download(repo, name)

    def _sync_files(self, repo: str, online: bool) -> tuple[dict[str, Any], str]:
        """Fetch all model files. Returns the voice manifest and a revision id."""
        manifest_path = self._download(repo, "voices_manifest.json", online)
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            manifest = {}
        voices = sorted(manifest) or FALLBACK_VOICES
        models = sorted(
            {str(i["model"]) for i in manifest.values()
             if isinstance(i, dict) and i.get("model")}
        )
        g2p_repo = os.environ.get("KOKORO_SV_REPO", "Joakim/kokoro-sv-g2p")
        files = [
            (repo, name)
            for name in ["voices_manifest.json", "config.json", "kokoro_sv.pth",
                         *models, *(f"voices/{v}.pt" for v in voices)]
        ] + [(g2p_repo, "g2p/g2p_model.pt"), (g2p_repo, "g2p/lexicon.tsv")]
        digest = hashlib.sha256()
        for source, name in files:
            path = self._download(source, name, online)
            # In the HF cache the real file name is a hash of the content
            digest.update(f"{name}={Path(path).resolve().name}\n".encode())
        return manifest, digest.hexdigest()[:16]

    def _build_tts(self, repo: str, voice: str) -> Any:
        from kokoro_sv import SwedishKokoro

        g2p = sys.modules.get("nst_g2p")
        if g2p is not None:
            g2p._inst = None  # reload the G2P files too
        tts = SwedishKokoro(voices_repo=repo)
        tts._load_voice(voice)
        # Patcha G2P-lexikonet innan det laddas, så list-versionen aldrig skapas.
        install_compact_g2p()
        # Ladda röstens modell och värm upp G2P nu, inte vid första anropet
        tts.synthesize("Hej, nu värmer jag upp.", voice=voice)
        compact_g2p_lexicon()  # fallback om G2P redan laddats
        release_memory()
        return tts

    def start_model_update(self) -> bool:
        """Start an update in the background. False if not possible right now."""
        if self.status != "ready" or self.update_state["running"]:
            return False
        self.update_state = {"running": True, "message": "Söker uppdatering..."}
        threading.Thread(target=self.update_model, daemon=True).start()
        return True

    def update_model(self) -> None:
        repo = str(self.settings["voices_repo"])
        try:
            if not self._repo_online(repo):
                message = "Kunde inte nå Hugging Face."
            else:
                manifest, revision = self._sync_files(repo, True)
                if revision == self.revision:
                    message = "Modellen är redan uppdaterad."
                else:
                    self.update_state = {"running": True, "message": "Laddar om modellen..."}
                    voice = str(self.settings["default_voice"])
                    if manifest and voice not in manifest:
                        voice = "Stina" if "Stina" in manifest else sorted(manifest)[0]
                    # The old model keeps serving while the new one loads
                    tts = self._build_tts(repo, voice)
                    with self._lock:
                        self._tts = tts
                        self._manifest = manifest or self._manifest
                        self.revision = revision
                        self.settings["default_voice"] = voice
                    release_memory()
                    message = "Ny modell hämtad och inläst."
        except Exception as err:  # noqa: BLE001
            _LOGGER.exception("Modelluppdateringen misslyckades")
            message = f"Uppdateringen misslyckades: {err}"
        _LOGGER.info(message)
        self.update_state = {"running": False, "message": message}

    def update_settings(self, changes: dict[str, Any]) -> dict[str, Any]:
        settings = dict(self.settings)
        for key in (
            "default_voice",
            "speed",
            "sentence_silence",
            "addon_controls_voice",
            "chime",
            "chime_volume",
            "night_mode",
            "night_start",
            "night_end",
            "night_volume",
            "night_chime",
        ):
            if key in changes:
                settings[key] = changes[key]
        settings["speed"] = _clamp(settings["speed"], 0.5, 2.0, 1.0)
        settings["sentence_silence"] = _clamp(settings["sentence_silence"], 0.0, 1.0, 0.12)
        settings["addon_controls_voice"] = _as_bool(settings["addon_controls_voice"], True)
        settings["chime"] = _as_bool(settings["chime"], True)
        settings["chime_volume"] = _clamp(settings["chime_volume"], 0.0, 1.0, 0.5)
        sanitize_night(settings)
        try:
            settings["torch_threads"] = max(1, min(16, int(settings["torch_threads"])))
        except (TypeError, ValueError):
            settings["torch_threads"] = 4
        if settings["default_voice"] not in self.voices:
            settings["default_voice"] = "Stina" if "Stina" in self.voices else self.voices[0]
        options = load_options()
        overrides = load_overrides(options)
        for key, value in settings.items():
            if key in CONFIG_ONLY or value == self.settings.get(key):
                continue
            if value == options[key]:
                overrides.pop(key, None)
            else:
                overrides[key] = {"value": value, "base": options[key]}
        self.settings = settings
        try:
            SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS_FILE.write_text(
                json.dumps({"overrides": overrides}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as err:
            _LOGGER.warning("Kunde inte spara inställningar till disk: %s", err)
        return settings

    def _cache_path(self, text: str, voice: str, speed: float) -> Path:
        repo = str(self.settings.get("voices_repo"))
        key = "\0".join((ENGINE_VERSION, self.revision, repo, voice, str(speed), text))
        return self.cache_dir / (hashlib.sha256(key.encode()).hexdigest() + ".pcm")

    def _cache_read(self, path: Path) -> bytes | None:
        try:
            pcm = path.read_bytes()
            try:
                # Uppdatera mtime sällan för att minska skrivslitage på flash/SD.
                if time.time() - path.stat().st_mtime > 86400:
                    path.touch()
            except OSError:
                pass
            return pcm
        except OSError:
            return None

    def _cache_write(self, path: Path, pcm: bytes) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(pcm)
            tmp.replace(path)
            files = sorted(self.cache_dir.glob("*.pcm"), key=lambda f: f.stat().st_mtime)
            for old in files[:-CACHE_SIZE]:
                old.unlink()
        except OSError as err:
            _LOGGER.warning("Kunde inte spara i cachen: %s", err)

    def clear_cache(self) -> dict[str, int]:
        """Delete cached sentence PCM files and reset cache counters."""
        with self._lock:
            removed = 0
            for pattern in ("*.pcm", "*.tmp"):
                for path in self.cache_dir.glob(pattern):
                    try:
                        path.unlink()
                        if path.suffix == ".pcm":
                            removed += 1
                    except OSError as err:
                        _LOGGER.warning("Kunde inte ta bort cachefil %s: %s", path.name, err)
            self.hits = 0
            self.misses = 0
            self.last = {}
            release_memory()
        _LOGGER.info("TTS-cachen tömd (%d filer)", removed)
        return {"removed": removed}

    def stats(self) -> dict[str, Any]:
        sizes = []
        for f in self.cache_dir.glob("*.pcm"):
            try:
                sizes.append(f.stat().st_size)
            except OSError:
                pass
        ram_mb, ram_source = container_memory_mb()
        mem = process_memory_detail()
        return {
            "last": self.last,
            "hits": self.hits,
            "misses": self.misses,
            "cache_files": len(sizes),
            "cache_mb": round(sum(sizes) / 1024**2, 1),
            "ram_mb": ram_mb,
            "ram_source": ram_source,
            "memory": mem,
            "time": datetime.now().strftime("%H:%M"),
            "night": is_night(self.settings),
        }

    def synthesize_pcm(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
        *,
        blocking: bool = True,
    ) -> bytes | None:
        text, tag_voice, tag_speed = split_call_tag(text)
        voice, speed = tag_voice or voice, tag_speed or speed
        clean = clean_text(
            normalize(text or "", parse_pronunciations(self.settings["pronunciation"]))
        )
        if not clean:
            return b""
        if self._tts is None:
            raise RuntimeError(self.progress)
        chosen = voice or str(self.settings["default_voice"])
        if chosen not in self.voices:
            chosen = str(self.settings["default_voice"])
        spd = _clamp(
            speed if speed is not None else self.settings["speed"], 0.5, 2.0, 1.0
        )
        silence_samples = int(SAMPLE_RATE * float(self.settings["sentence_silence"]))
        silence = b"\x00\x00" * silence_samples

        parts: list[bytes] = []
        for idx, chunk in enumerate(split_text(clean)):
            if idx:
                parts.append(silence)
            path = self._cache_path(chunk, chosen, spd)
            pcm = self._cache_read(path)
            if pcm is not None:
                self.hits += 1
                _LOGGER.info("Syntes: %d tecken från cache", len(chunk))
                parts.append(trim_silence(pcm))
                continue

            acquired = self._lock.acquire(blocking=blocking)
            if not acquired:
                return None
            try:
                # Re-check cache: another thread may have synthesized this chunk.
                pcm = self._cache_read(path)
                if pcm is not None:
                    self.hits += 1
                    _LOGGER.info("Syntes: %d tecken från cache", len(chunk))
                    parts.append(trim_silence(pcm))
                    continue
                started = time.monotonic()
                torch = sys.modules.get("torch")
                ctx = torch.inference_mode() if torch is not None else None
                if ctx is not None:
                    ctx.__enter__()
                try:
                    audio = self._tts.synthesize(chunk, voice=chosen, speed=spd)
                finally:
                    if ctx is not None:
                        ctx.__exit__(None, None, None)
                took = time.monotonic() - started
                pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                del audio
                release_memory()
                self._cache_write(path, pcm)
                trimmed = trim_silence(pcm)
                length = len(trimmed) / (SAMPLE_RATE * SAMPLE_WIDTH)
                rtf = took / max(length, 0.01)
                _LOGGER.info(
                    "Syntes: %d tecken, %.1f s ljud på %.1f s (RTF %.2f)",
                    len(chunk), length, took, rtf,
                )
                self.misses += 1
                self.last = {"seconds": round(took, 1), "rtf": round(rtf, 2)}
                parts.append(trimmed)
            finally:
                self._lock.release()
        return b"".join(parts)


def build_info(engine: KokoroEngine) -> Info:
    installed = engine.status == "ready"
    # When addon_controls_voice is enabled, advertise only the chosen voice as
    # installed. Home Assistant's Wyoming integration refreshes Describe every
    # 30 s and rebuilds its voice list, so changing default_voice in the add-on
    # panel automatically switches the voice shown/used by Assist.
    controlled = bool(engine.settings.get("addon_controls_voice", True))
    active_voice = str(engine.settings["default_voice"])
    voices = [
        TtsVoice(
            name=name,
            attribution=ATTRIBUTION,
            installed=installed and (not controlled or name == active_voice),
            description=engine.voice_description(name),
            version="kokoro-sv",
            languages=["sv"],
        )
        for name in engine.voices
    ]
    return Info(
        tts=[
            TtsProgram(
                name="Kokoro SV",
                attribution=ATTRIBUTION,
                installed=installed,
                description="Lokal svensk text-till-tal (Kokoro-82M)",
                version="0.1.3",
                voices=voices,
                supports_synthesize_streaming=True,
            )
        ]
    )


class KokoroHandler(AsyncEventHandler):
    def __init__(self, engine: KokoroEngine, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.engine = engine
        self._streaming = False
        self._buffer = ""
        self._sent = 0
        self._stream_voice: str | None = None
        self._tag_voice: str | None = None
        self._tag_speed: float | None = None

    async def handle_event(self, event: Event) -> bool:
        try:
            if Describe.is_type(event.type):
                await self.write_event(build_info(self.engine).event())
                return True

            if SynthesizeStart.is_type(event.type):
                start = SynthesizeStart.from_event(event)
                self._streaming = True
                self._buffer = ""
                self._sent = 0
                self._tag_voice = self._tag_speed = None
                self._stream_voice = start.voice.name if start.voice else None
                return True

            if SynthesizeChunk.is_type(event.type):
                self._buffer += SynthesizeChunk.from_event(event).text
                # Läs upp varje färdig mening direkt, spara den påbörjade
                *done, self._buffer = SENTENCE_END.split(self._buffer)
                for sentence in done:
                    await self._speak_sentence(sentence)
                return True

            if SynthesizeStop.is_type(event.type):
                await self._speak_sentence(self._buffer)
                self._streaming = False
                self._buffer = ""
                await self.write_event(SynthesizeStopped().event())
                return True

            if Synthesize.is_type(event.type):
                # Under strömning är detta bara en kopia av hela texten
                if self._streaming:
                    return True
                synthesize = Synthesize.from_event(event)
                self._stream_voice = synthesize.voice.name if synthesize.voice else None
                self._sent = 0
                self._tag_voice = self._tag_speed = None
                for sentence in SENTENCE_END.split(synthesize.text):
                    await self._speak_sentence(sentence, wrap=False)
                if self._sent:
                    await self.write_event(AudioStop().event())
                return True

            return True
        except Exception as err:  # noqa: BLE001
            _LOGGER.exception("Wyoming-fel: %s", err)
            self._streaming = False
            self._buffer = ""
            self._sent = 0
            try:
                await self.write_event(
                    WyomingErrorEvent(text=str(err), code=err.__class__.__name__).event()
                )
            except Exception:  # noqa: BLE001
                pass
            return True

    async def _speak_sentence(self, sentence: str, wrap: bool = True) -> None:
        if not self._sent:
            sentence, self._tag_voice, self._tag_speed = split_call_tag(sentence)
        for index, part in enumerate(lead_parts(sentence, not self._sent)):
            # No sentence pause at the comma where the first sentence was cut
            await self._speak(part, wrap, pause_before=index == 0)

    async def _speak(
        self, text: str, wrap: bool = True, pause_before: bool = True
    ) -> None:
        """Synthesize one sentence and send it at once."""
        if not clean_text(text):
            return
        if self.engine.status != "ready":
            raise RuntimeError(self.engine.progress)
        voice = self._stream_voice
        if self.engine.settings.get("addon_controls_voice", True):
            # The add-on setting is authoritative for Wyoming/Assist requests.
            voice = None
        voice = self._tag_voice or voice
        fmt = {"rate": SAMPLE_RATE, "width": SAMPLE_WIDTH, "channels": CHANNELS}
        first = not self._sent
        if wrap or first:
            await self.write_event(AudioStart(**fmt).event())
        if first:
            # Plinget skickas innan syntesen, så det hörs medan Kokoro räknar
            await self._write_audio(
                output_pcm(chime_pcm(self.engine.settings), self.engine.settings)
            )
        pcm = await asyncio.to_thread(
            self.engine.synthesize_pcm, text, voice, self._tag_speed
        )
        if not first and pause_before:
            pause = float(self.engine.settings["sentence_silence"])
            pcm = b"\x00\x00" * int(SAMPLE_RATE * pause) + pcm
        self._sent += 1
        await self._write_audio(output_pcm(pcm, self.engine.settings))
        if wrap:
            await self.write_event(AudioStop().event())

    async def _write_audio(self, pcm: bytes) -> None:
        step = SAMPLE_RATE * SAMPLE_WIDTH // 10  # 100 ms
        for offset in range(0, len(pcm), step):
            await self.write_event(
                AudioChunk(
                    audio=pcm[offset : offset + step],
                    rate=SAMPLE_RATE,
                    width=SAMPLE_WIDTH,
                    channels=CHANNELS,
                ).event()
            )


def ingress_prefix() -> str:
    """Prefix under which Home Assistant Ingress serves this add-on."""
    prefix = (
        request.headers.get("X-Forwarded-Prefix")
        or request.headers.get("X-Ingress-Path")
        or ""
    ).strip()
    prefix = prefix.rstrip("/")
    if not re.fullmatch(r"/[A-Za-z0-9_/-]*", prefix) or ".." in prefix:
        return ""
    return prefix


def create_app(engine: KokoroEngine) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index() -> Response:
        html = UI_HTML.replace("__API_BASE__", json.dumps(ingress_prefix() + "/api"))
        return Response(html, mimetype="text/html; charset=utf-8")

    @app.get("/health")
    def health() -> Any:
        if engine.status != "ready":
            return jsonify({"ok": False, "status": engine.status, "progress": engine.progress}), 503
        return jsonify({"ok": True, "status": "ready"})

    @app.get("/api/status")
    def api_status() -> Any:
        return jsonify(
            {
                "ok": True,
                "status": engine.status,
                "progress": engine.progress,
                "error": engine.error,
                "voices": [
                    {"name": v, "description": engine.voice_description(v)}
                    for v in engine.voices
                ],
                "settings": engine.settings,
                "stats": engine.stats(),
                "sample_rate": SAMPLE_RATE,
                "wyoming_port": WYOMING_PORT,
            }
        )

    @app.post("/api/settings")
    def api_settings() -> Any:
        body = request.get_json(silent=True) or {}
        if not isinstance(body, dict):
            return jsonify({"ok": False, "error": "Ogiltig begäran"}), 400
        settings = engine.update_settings(body)
        return jsonify({"ok": True, "settings": settings})

    @app.post("/api/model/update")
    def api_model_update() -> Any:
        started = engine.start_model_update()
        body = {"ok": started, "update": engine.update_state}
        if not started:
            body["error"] = "Modellen laddas eller uppdateras redan."
        return jsonify(body), (
            202 if started else 409
        )

    @app.get("/api/model/update")
    def api_model_update_state() -> Any:
        return jsonify({"ok": True, "update": engine.update_state})

    @app.post("/api/cache/clear")
    def api_cache_clear() -> Any:
        result = engine.clear_cache()
        return jsonify({"ok": True, **result, "stats": engine.stats()})

    @app.get("/api/speak")
    def api_speak() -> Any:
        if engine.status != "ready":
            return jsonify({"ok": False, "error": engine.progress}), 503
        text = request.args.get("text", "")
        voice = request.args.get("voice") or None
        speed = request.args.get("speed", type=float)
        try:
            pcm = engine.synthesize_pcm(text, voice, speed) or b""
        except Exception as err:  # noqa: BLE001
            return jsonify({"ok": False, "error": str(err)}), 500
        return Response(
            wav_bytes(output_pcm(chime_pcm(engine.settings) + pcm, engine.settings)),
            mimetype="audio/wav",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/prewarm")
    def prewarm() -> Any:
        """Synthesize into the cache in advance, without playing anything."""
        if engine.status != "ready":
            return jsonify({"ok": False, "error": engine.progress}), 503
        body = request.get_json(silent=True) or {}
        text = str(body.get("text") or "")

        def work() -> None:
            rest, voice, speed = split_call_tag(text)
            first = True
            for sentence in SENTENCE_END.split(rest):
                for part in lead_parts(sentence, first):
                    if clean_text(part):
                        result = engine.synthesize_pcm(
                            part, voice, speed, blocking=False
                        )
                        if result is None:
                            _LOGGER.info("Förvärmning hoppades över: syntes pågår")
                            return
                        first = False

        threading.Thread(target=work, daemon=True).start()
        return jsonify({"ok": True}), 202

    @app.post("/v1/audio/speech")
    def openai_speech() -> Any:
        """OpenAI-compatible speech endpoint (WAV output)."""
        if engine.status != "ready":
            return jsonify({"ok": False, "error": engine.progress}), 503
        body = request.get_json(silent=True) or {}
        text = body.get("input") or body.get("text") or ""
        voice = body.get("voice") or None
        speed = body.get("speed")
        try:
            pcm = engine.synthesize_pcm(str(text), voice, speed) or b""
        except Exception as err:  # noqa: BLE001
            return jsonify({"ok": False, "error": str(err)}), 500
        return Response(wav_bytes(output_pcm(pcm, engine.settings)), mimetype="audio/wav")

    return app


UI_HTML = """<!doctype html>
<html lang="sv">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Kokoro SV TTS</title>
<style>
  /* Blått (tidigare standard) och mörkt neutralt följer samma struktur. */
  :root, :root[data-theme="blue"] {
    color-scheme: dark;
    --bg: #0f172a;
    --card: #1e293b;
    --border: #334155;
    --input-bg: #0f172a;
    --input-border: #475569;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-text: #0f172a;
    --secondary: #334155;
    --secondary-text: #e2e8f0;
    --tile: #0f172a;
    --ready-bg: #14532d; --ready-fg: #86efac;
    --loading-bg: #854d0e; --loading-fg: #fde68a;
    --error-bg: #7f1d1d; --error-fg: #fca5a5;
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --bg: #121212;
    --card: #1c1c1c;
    --border: #333333;
    --input-bg: #121212;
    --input-border: #555555;
    --text: #e8e8e8;
    --muted: #a8a8a8;
    --accent: #03a9f4;
    --accent-text: #ffffff;
    --secondary: #2c2c2c;
    --secondary-text: #e8e8e8;
    --tile: #181818;
    --ready-bg: #14532d; --ready-fg: #86efac;
    --loading-bg: #854d0e; --loading-fg: #fde68a;
    --error-bg: #7f1d1d; --error-fg: #fca5a5;
  }
  :root[data-theme="light"] {
    color-scheme: light;
    --bg: #f1f5f9;
    --card: #ffffff;
    --border: #cbd5e1;
    --input-bg: #ffffff;
    --input-border: #94a3b8;
    --text: #0f172a;
    --muted: #475569;
    --accent: #0284c7;
    --accent-text: #ffffff;
    --secondary: #e2e8f0;
    --secondary-text: #0f172a;
    --tile: #f8fafc;
    --ready-bg: #dcfce7; --ready-fg: #166534;
    --loading-bg: #fef3c7; --loading-fg: #92400e;
    --error-bg: #fee2e2; --error-fg: #991b1b;
  }
  body { font-family: system-ui, -apple-system, sans-serif; margin: 0; padding: 24px;
         background: var(--bg); color: var(--text); }
  main { max-width: 620px; margin: 0 auto; }
  h1 { font-size: 1.5rem; margin: 0 0 4px; }
  h2 { font-size: 1.05rem; margin: 0 0 12px; }
  .muted { color: var(--muted); }
  .small { font-size: .85rem; }
  .mt { margin-top: 10px; }
  .card { box-sizing: border-box; width: 100%; background: var(--card);
          border: 1px solid var(--border); border-radius: 12px;
          padding: 18px 20px; margin: 16px 0; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .col { display: flex; flex-direction: column; gap: 6px; }
  button { background: var(--accent); color: var(--accent-text); border: 0; border-radius: 8px;
           padding: 9px 16px; font-weight: 600; cursor: pointer; }
  button.secondary { background: var(--secondary); color: var(--secondary-text); }
  button.small { padding: 5px 10px; font-size: .85rem; font-weight: 500; }
  button:disabled, input:disabled, select:disabled { opacity: .5; cursor: not-allowed; }
  input, select, textarea { box-sizing: border-box; background: var(--input-bg);
           color: var(--text); border: 1px solid var(--input-border);
           border-radius: 8px; padding: 9px; font: inherit; }
  textarea { width: 100%; min-height: 76px; resize: vertical; }
  .badge { display: inline-block; padding: 3px 10px; border-radius: 999px;
           font-size: .8rem; font-weight: 700; }
  .badge.ready { background: var(--ready-bg); color: var(--ready-fg); }
  .badge.loading { background: var(--loading-bg); color: var(--loading-fg); }
  .badge.error { background: var(--error-bg); color: var(--error-fg); }
  code { background: var(--tile); padding: 2px 6px; border-radius: 6px; }
  audio { width: 100%; margin-top: 12px; }
  .progress { background: var(--tile); border-radius: 8px; padding: 10px 12px;
              font-size: .9rem; color: var(--text); }
  .group { border-top: 1px solid var(--border); padding: 16px 0; display: flex;
           flex-direction: column; gap: 14px; }
  .subfields { display: flex; flex-direction: column; gap: 12px; }
  h3 { font-size: .95rem; margin: 0; color: var(--accent); }
  .fields { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }
  .fields > * { min-width: 0; }
  .check { display: flex; gap: 10px; align-items: flex-start; cursor: pointer; }
  .check input { width: 18px; height: 18px; margin: 2px 0 0; flex: none; }
  .check small { display: block; }
  input[type=range] { padding: 0; max-width: 360px; }
  #stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
  @media (max-width: 560px) { #stats { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  #stats div { background: var(--tile); border-radius: 8px; padding: 10px 12px;
               display: flex; flex-direction: column; gap: 4px; }
  #stats small { color: var(--muted); }
  .fields.voice { display: flex; gap: 16px; align-items: flex-end; flex-wrap: wrap; }
  .fields.voice > label { flex: none; width: fit-content; }
  #defaultVoice { width: 150px; }
  #pause, #defaultSpeed { width: 100%; }
  .nowrap { white-space: nowrap; }
  .fields.times { grid-template-columns: repeat(2, 140px); }
  details summary { cursor: pointer; font-size: 1.05rem; font-weight: 600; }
  details[open] summary { margin-bottom: 12px; }
</style>
<script>
// Tema: "Följ HA" läser Home Assistants aktiva tema/accentsfärg via samma ursprung.
const THEME_MODES = [
  { id: 'auto', label: 'Följ HA' },
  { id: 'blue', label: 'Blått' },
  { id: 'dark', label: 'Mörkt' },
  { id: 'light', label: 'Ljust' }
];
const DEFAULT_THEME = 'auto';  // ändra till 'blue' för att alltid starta i blått tema
function storedTheme() {
  try {
    const v = localStorage.getItem('kokoro-theme');
    if (THEME_MODES.some(t => t.id === v)) return v;
  } catch (_) {}
  return DEFAULT_THEME;
}
let themeMode = storedTheme();
function parentVar(name) {
  try {
    if (window.parent === window) return '';
    const doc = window.parent.document;
    let val = getComputedStyle(doc.documentElement).getPropertyValue(name).trim();
    if (!val) {
      const ha = doc.querySelector('home-assistant');
      if (ha) val = getComputedStyle(ha).getPropertyValue(name).trim();
    }
    return val;
  } catch (_) { return ''; }
}
function parseColor(value) {
  value = (value || '').trim();
  let m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(value);
  if (m) {
    let h = m[1];
    if (h.length === 3) h = h.split('').map(c => c + c).join('');
    return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16));
  }
  m = /^rgba?\\(\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*(\\d+)/i.exec(value);
  return m ? [+m[1], +m[2], +m[3]] : null;
}
function brightness(rgb) { return (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255; }
function resolveTheme(mode) {
  if (mode !== 'auto') return mode;
  const bg = parseColor(parentVar('--primary-background-color')) ||
             parseColor(parentVar('--card-background-color'));
  if (bg) return brightness(bg) > 0.5 ? 'light' : 'dark';
  return matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
}
function applyTheme() {
  document.documentElement.dataset.theme = resolveTheme(themeMode);
  const rootStyle = document.documentElement.style;
  const haPrimary = themeMode === 'auto' ? parseColor(parentVar('--primary-color')) : null;
  if (haPrimary) {
    rootStyle.setProperty('--accent', 'rgb(' + haPrimary.join(',') + ')');
    rootStyle.setProperty('--accent-text', brightness(haPrimary) > 0.55 ? '#0f172a' : '#ffffff');
  } else {
    rootStyle.removeProperty('--accent');
    rootStyle.removeProperty('--accent-text');
  }
  const btn = document.getElementById('themeBtn');
  if (btn) btn.textContent = 'Tema: ' + (THEME_MODES.find(t => t.id === themeMode) || {}).label;
}
function cycleTheme() {
  const i = THEME_MODES.findIndex(t => t.id === themeMode);
  themeMode = THEME_MODES[(i + 1) % THEME_MODES.length].id;
  try { localStorage.setItem('kokoro-theme', themeMode); } catch (_) {}
  applyTheme();
}
applyTheme();
</script>
</head>
<body>
<main>
  <div class="row" style="justify-content:space-between;">
    <div>
      <h1>Kokoro SV TTS</h1>
      <div class="small muted">Lokal svensk text-till-tal för Home Assistant Assist</div>
    </div>
  </div>

  <section class="card">
    <div class="row" style="justify-content:space-between;">
      <h2 style="margin:0;">Status</h2>
      <button id="themeBtn" class="secondary small" onclick="cycleTheme()"
              title="Byt tema: Följ HA / Blått / Mörkt / Ljust">Tema: Följ HA</button>
    </div>
    <div class="row mt">
      <span id="badge" class="badge loading">Laddar</span>
      <span class="small muted" id="progress">Startar...</span>
    </div>
    <div class="small muted mt" id="endpoint"></div>
    <div class="small muted mt" id="activeVoice"></div>
  </section>

  <section class="card">
    <h2>Testa en svensk röst</h2>
    <div class="col">
      <label class="small muted" for="text">Text att läsa upp</label>
      <textarea id="text">Hej! Jag är din lokala röstassistent och pratar svenska.</textarea>
    </div>
    <div class="row mt">
      <div class="col" style="min-width:200px;flex:1;">
        <label class="small muted" for="voice">Röst</label>
        <select id="voice"></select>
      </div>
      <div class="col" style="width:140px;">
        <label class="small muted" for="speed">Testhastighet (<span id="speedVal">1.0</span>)</label>
        <input id="speed" type="range" min="0.6" max="1.6" step="0.05" value="1.0"
               oninput="document.getElementById('speedVal').textContent=this.value" />
      </div>
      <button id="speakBtn" onclick="speak()">Lyssna</button>
    </div>
    <div class="small muted mt" id="voiceDesc"></div>
    <audio id="player" controls></audio>
  </section>

  <section class="card">
    <h2>Standardinställningar för Home Assistant</h2>

    <div class="group">
      <h3>Röst</h3>
      <div class="fields voice">
        <label class="col">Standardröst <select id="defaultVoice"></select></label>
        <label class="col nowrap">Paus mellan meningar (s)
          <input id="pause" type="number" min="0" max="1" step="0.02" value="0.12" />
        </label>
        <label class="col nowrap">Standardtempo
          <input id="defaultSpeed" type="number" min="0.5" max="2" step="0.05" value="1.0" />
        </label>
      </div>
      <label class="check"><input id="controlVoice" type="checkbox" checked />
        <span>Låt standardrösten styra rösten i Assist
          <small class="muted">Ändringar slår igenom inom ca 30 sekunder.</small></span></label>
    </div>

    <div class="group">
      <h3>Pling</h3>
      <label class="check"><input id="chime" type="checkbox" /> <span>Pling före uppläsning</span></label>
      <div class="subfields" id="chimeFields">
        <label class="col">Volym
          <input id="chimeVolume" type="range" min="0" max="1" step="0.05" value="0.5" />
        </label>
      </div>
    </div>

    <div class="group">
      <h3>Nattläge</h3>
      <label class="check"><input id="nightMode" type="checkbox" /> <span>Aktivera nattläge</span></label>
      <div class="subfields" id="nightFields">
        <div class="fields times">
          <label class="col">Från <input id="nightStart" type="time" /></label>
          <label class="col">Till <input id="nightEnd" type="time" /></label>
        </div>
        <label class="col">Volym på natten
          <input id="nightVolume" type="range" min="0.05" max="1" step="0.05" value="0.4" />
        </label>
        <label class="check"><input id="nightChime" type="checkbox" /> <span>Pling även på natten</span></label>
      </div>
    </div>

    <div class="row">
      <button onclick="saveSettings()">Spara inställningar</button>
      <button id="clearCacheBtn" class="secondary" onclick="clearCache()">Töm TTS-cache</button>
      <button id="updateModelBtn" class="secondary" onclick="updateModel()">Sök modelluppdatering</button>
    </div>
    <div class="small muted mt" id="saveMsg"></div>
  </section>

  <section class="card">
    <h2>Prestanda</h2>
    <div id="stats"></div>
    <div class="small muted mt" id="memDetail"></div>
  </section>

  <section class="card">
    <details>
      <summary>Koppla till Home Assistant Assist</summary>
      <div class="small muted">
        1. Inställningar → Enheter &amp; tjänster → <b>Lägg till integration</b> → <b>Wyoming Protocol</b><br/>
        2. Ange <code>homeassistant.local</code> och port <code id="haPort">10200</code><br/>
        3. Inställningar → Röstassistenter → välj <b>Kokoro SV</b> som <b>Text-till-tal</b><br/>
        4. Modellen laddas ner lokalt från Hugging Face vid första starten och cacheas i add-onets data.
      </div>
    </details>
  </section>
</main>
<script>
const API_BASE = __API_BASE__;
applyTheme();
try {
  if (window.parent !== window) {
    new MutationObserver(() => { if (themeMode === 'auto') applyTheme(); })
      .observe(window.parent.document.documentElement,
               { attributes: true, attributeFilter: ['style', 'class', 'data-theme'] });
  }
} catch (_) {}
matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => {
  if (themeMode === 'auto') applyTheme();
});
async function api(path, opts) {
  const r = await fetch(API_BASE + path, opts);
  const ct = r.headers.get('content-type') || '';
  if (ct.includes('application/json')) {
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText || 'Fel');
    return data;
  }
  if (!r.ok) throw new Error(r.statusText || 'Fel');
  return r;
}

function setOptions(sel, voices, selected) {
  sel.innerHTML = '';
  for (const v of voices) {
    const opt = document.createElement('option');
    opt.value = typeof v === 'string' ? v : v.name;
    opt.textContent = typeof v === 'string' ? v : v.name;
    if (opt.value === selected) opt.selected = true;
    sel.appendChild(opt);
  }
}

let currentVoices = [];
let formLoaded = false;

function loadForm(s) {
  document.getElementById('speed').value = s.speed;
  document.getElementById('speedVal').textContent = s.speed;
  document.getElementById('defaultSpeed').value = s.speed;
  document.getElementById('pause').value = s.sentence_silence;
  document.getElementById('controlVoice').checked = !!s.addon_controls_voice;
  document.getElementById('chime').checked = !!s.chime;
  document.getElementById('chimeVolume').value = s.chime_volume;
  document.getElementById('nightMode').checked = !!s.night_mode;
  document.getElementById('nightStart').value = s.night_start;
  document.getElementById('nightEnd').value = s.night_end;
  document.getElementById('nightVolume').value = s.night_volume;
  document.getElementById('nightChime').checked = !!s.night_chime;
}

function syncDisabled() {
  const chimeOn = document.getElementById('chime').checked;
  document.getElementById('chimeFields').querySelectorAll('input, select')
    .forEach(el => { el.disabled = !chimeOn; });
  const nightOn = document.getElementById('nightMode').checked;
  document.getElementById('nightFields').querySelectorAll('input, select')
    .forEach(el => { el.disabled = !nightOn; });
}

function updateActiveVoice(data) {
  const s = data.settings;
  const found = (data.voices || []).find(v => v.name === s.default_voice);
  const desc = found ? found.description : s.default_voice;
  document.getElementById('activeVoice').textContent = s.addon_controls_voice
    ? 'Assist-röst: ' + desc + ' (styrs av add-onet)'
    : 'Assist-röst: väljs i Assist-pipelinen (standardröst ' + s.default_voice + ')';
}

// Samma binära enheter som Home Assistant: 1 GB = 1024 MB
function formatGB(mb) {
  if (mb == null) return '–';
  return (mb / 1024).toLocaleString('sv-SE', { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + ' GB';
}

function formatCache(mb) {
  if (mb == null) return '–';
  return mb >= 1024 ? formatGB(mb) : mb.toLocaleString('sv-SE', { maximumFractionDigits: 1 }) + ' MB';
}

function updateStats(s) {
  const rows = [
    ['Senaste syntes', s.last.rtf ? s.last.seconds + ' s (RTF ' + s.last.rtf + ')' : '–'],
    ['Cacheträffar', s.hits + ' av ' + (s.hits + s.misses)],
    ['Cache på disk', s.cache_files + ' st, ' + formatCache(s.cache_mb)],
    [s.ram_source === 'rss' ? 'RAM (Kokoro, process)' : 'RAM (add-on)',
     formatGB(s.ram_mb)],
    ['Servertid', s.time],
    ['Nattläge just nu', s.night ? 'Aktivt' : 'Av']
  ];
  document.getElementById('stats').replaceChildren(...rows.map(([name, value]) => {
    const tile = document.createElement('div');
    const label = document.createElement('small');
    const strong = document.createElement('strong');
    label.textContent = name;
    strong.textContent = value;
    tile.append(label, strong);
    return tile;
  }));
  const m = s.memory || {};
  const bits = [];
  if (m.rss_mb != null) bits.push('RSS ' + formatGB(m.rss_mb));
  if (m.rss_peak_mb != null) bits.push('topp ' + formatGB(m.rss_peak_mb));
  if (m.pss_mb != null) bits.push('PSS ' + formatGB(m.pss_mb));
  if (m.rss_anon_mb != null) bits.push('anon ' + formatGB(m.rss_anon_mb));
  if (m.rss_file_mb != null) bits.push('filcache ' + formatGB(m.rss_file_mb));
  if (m.rss_shmem_mb != null && m.rss_shmem_mb > 0) bits.push('shmem ' + formatGB(m.rss_shmem_mb));
  document.getElementById('memDetail').textContent = bits.length ? 'Minne (process): ' + bits.join(' · ') : '';
}

async function refresh() {
  try {
    const data = await api('/status');
    const badge = document.getElementById('badge');
    badge.className = 'badge ' + data.status;
    badge.textContent = { ready: 'Redo', loading: 'Laddar', error: 'Fel' }[data.status] || data.status;
    document.getElementById('progress').textContent = data.progress || '';
    document.getElementById('endpoint').textContent =
      `Wyoming TTS: tcp://homeassistant.local:${data.wyoming_port}  |  ${data.sample_rate} Hz, 16-bit mono`;
    document.getElementById('haPort').textContent = data.wyoming_port;

    currentVoices = data.voices || [];
    const names = currentVoices.map(v => v.name);
    const voiceSel = document.getElementById('voice');
    const defSel = document.getElementById('defaultVoice');
    const prevVoice = voiceSel.value;
    const prevDef = defSel.value;
    setOptions(voiceSel, currentVoices, names.includes(prevVoice) ? prevVoice : data.settings.default_voice);
    setOptions(defSel, currentVoices, names.includes(prevDef) ? prevDef : data.settings.default_voice);
    if (!formLoaded) {
      loadForm(data.settings);
      formLoaded = true;
    }
    syncDisabled();
    updateActiveVoice(data);
    updateStats(data.stats);
    updateVoiceDesc();
    document.getElementById('speakBtn').disabled = data.status !== 'ready';
  } catch (e) {
    document.getElementById('progress').textContent = 'Fel vid statuskontroll: ' + e.message;
  }
}

function updateVoiceDesc() {
  const name = document.getElementById('voice').value;
  const found = currentVoices.find(v => v.name === name);
  document.getElementById('voiceDesc').textContent = found ? found.description : '';
}

async function speak() {
  const btn = document.getElementById('speakBtn');
  const text = document.getElementById('text').value.trim();
  if (!text) return;
  btn.disabled = true;
  const params = new URLSearchParams({
    text,
    voice: document.getElementById('voice').value,
    speed: document.getElementById('speed').value
  });
  const player = document.getElementById('player');
  try {
    const resp = await fetch(API_BASE + '/speak?' + params.toString());
    if (!resp.ok) {
      let msg = resp.statusText;
      try { msg = (await resp.json()).error || msg; } catch (_) {}
      throw new Error(msg);
    }
    const blob = await resp.blob();
    player.src = URL.createObjectURL(blob);
    await player.play();
  } catch (e) {
    document.getElementById('progress').textContent = 'Fel vid uppspelning: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function updateModel() {
  const msg = document.getElementById('saveMsg');
  const btn = document.getElementById('updateModelBtn');
  btn.disabled = true;
  try {
    let data = await api('/model/update', { method: 'POST' });
    while (data.update.running) {
      msg.textContent = data.update.message;
      await new Promise((done) => setTimeout(done, 2000));
      data = await api('/model/update');
    }
    msg.textContent = data.update.message;
    await refresh();
  } catch (e) {
    msg.textContent = 'Kunde inte söka uppdatering: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function clearCache() {
  const msg = document.getElementById('saveMsg');
  const btn = document.getElementById('clearCacheBtn');
  if (!confirm('Töm TTS-cachen på disk? (Ljudfilerna skapas igen vid nästa uppläsning.)')) return;
  btn.disabled = true;
  try {
    const data = await api('/cache/clear', { method: 'POST' });
    msg.textContent = 'TTS-cachen tömd (' + data.removed + ' filer).';
    await refresh();
  } catch (e) {
    msg.textContent = 'Kunde inte tömma cachen: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function saveSettings() {
  const msg = document.getElementById('saveMsg');
  try {
    await api('/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        default_voice: document.getElementById('defaultVoice').value,
        speed: parseFloat(document.getElementById('defaultSpeed').value) || 1.0,
        sentence_silence: parseFloat(document.getElementById('pause').value) || 0,
        addon_controls_voice: document.getElementById('controlVoice').checked,
        chime: document.getElementById('chime').checked,
        chime_volume: parseFloat(document.getElementById('chimeVolume').value),
        night_mode: document.getElementById('nightMode').checked,
        night_start: document.getElementById('nightStart').value,
        night_end: document.getElementById('nightEnd').value,
        night_volume: parseFloat(document.getElementById('nightVolume').value),
        night_chime: document.getElementById('nightChime').checked
      })
    });
    msg.textContent = 'Sparat! Gäller direkt (röständring nås av HA inom ca 30 s).';
    await refresh();
  } catch (e) {
    msg.textContent = 'Kunde inte spara: ' + e.message;
  }
}

document.getElementById('voice').addEventListener('change', updateVoiceDesc);
document.getElementById('chime').addEventListener('change', syncDisabled);
document.getElementById('nightMode').addEventListener('change', syncDisabled);

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


class _QuietStatus(logging.Filter):
    """Keep the panel's polling out of the log."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "/api/status" not in record.getMessage()


class _QuietWerkzeug(logging.Filter):
    """Suppress Werkzeug's dev-server banner (this is an internal HA add-on UI)."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if "development server" in msg.lower():
            return False
        if msg.strip() == "Press CTRL+C to quit":
            return False
        return True


_werkzeug = logging.getLogger("werkzeug")
_werkzeug.addFilter(_QuietStatus())
_werkzeug.addFilter(_QuietWerkzeug())
logging.getLogger("waitress").addFilter(_QuietStatus())


async def run() -> None:
    engine = KokoroEngine(load_settings())
    engine.start_loading()

    app = create_app(engine)

    def serve_web() -> None:
        try:
            from waitress import serve

            serve(app, host="0.0.0.0", port=UI_PORT, threads=4)
        except Exception as err:  # noqa: BLE001
            _LOGGER.warning("waitress kunde inte starta (%s), använder Flask-servern", err)
            app.run(host="0.0.0.0", port=UI_PORT, threaded=True, use_reloader=False)

    flask_thread = threading.Thread(target=serve_web, daemon=True, name="kokoro-web")
    flask_thread.start()

    server = AsyncTcpServer("0.0.0.0", WYOMING_PORT)
    _LOGGER.info("Wyoming TTS lyssnar på tcp://0.0.0.0:%d", WYOMING_PORT)
    _LOGGER.info("Webbpanel lyssnar på http://0.0.0.0:%d", UI_PORT)
    await server.run(lambda reader, writer: KokoroHandler(engine, reader, writer))


if __name__ == "__main__":
    asyncio.run(run())
