"""Torch-free runtime for Kokoro-SV. Same interface as kokoro_sv.SwedishKokoro."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from lexicon import Lexicon

PAD, BOS, EOS = 0, 1, 2
# Same tokenization as upstream g2p_infer.py (which imports torch).
_SENT = re.compile(r"[^.!?]+[.!?]?")
_TOK = re.compile(r"[a-zåäöéèüáàâäëïöüA-ZÅÄÖ]+|[,.!?;:\-]")
_PUNCT = set(",.!?;:-")


def _session(path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = False  # give activation memory back after each run
    opts.enable_mem_pattern = False
    opts.log_severity_level = 3
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class OnnxG2P:
    def __init__(self, root: Path, threads: int) -> None:
        meta = json.loads((root / "g2p.json").read_text(encoding="utf-8"))
        self.char2id = meta["char2id"]
        self.id2phon = {int(i): p for i, p in meta["id2phon"].items()}
        self.max_len = meta["max_len"]
        self.lex = Lexicon(root / "lexicon.db")
        self.encoder = _session(root / "g2p_encoder.onnx", threads)
        self.decoder = _session(root / "g2p_decoder.onnx", threads)
        self.oov_count = 0

    def _neural(self, words: list[str]) -> dict[str, list[str]]:
        if not words:
            return {}
        seqs = [[BOS] + [self.char2id[c] for c in w if c in self.char2id] + [EOS]
                for w in words]
        src = np.full((len(seqs), max(map(len, seqs))), PAD, dtype=np.int64)
        for i, seq in enumerate(seqs):
            src[i, : len(seq)] = seq
        memory = self.encoder.run(None, {"src": src})[0]
        ys = np.full((len(words), 1), BOS, dtype=np.int64)
        done = np.zeros(len(words), dtype=bool)
        for _ in range(self.max_len):
            logits = self.decoder.run(None, {"src": src, "memory": memory, "ys": ys})[0]
            nxt = np.where(done, PAD, logits.argmax(-1))
            ys = np.concatenate([ys, nxt[:, None]], axis=1)
            done |= nxt == EOS
            if done.all():
                break
        out = {}
        for word, row in zip(words, ys[:, 1:].tolist()):
            if EOS in row:
                row = row[: row.index(EOS)]
            out[word] = [self.id2phon[t] for t in row if t not in (PAD, BOS)]
        return out

    def phonemize(self, text: str) -> list[list[str]]:
        """Return list-of-sentences of IPA tokens (same shape as upstream g2p_infer)."""
        sentences = [s.strip() for s in _SENT.findall(text) if s.strip()]
        oov = sorted({
            t.lower() for s in sentences for t in _TOK.findall(s)
            if t.isalpha() and self.lex.get(t.lower()) is None
        })
        neural = self._neural(oov)
        self.oov_count += len(oov)
        out: list[list[str]] = []
        for sentence in sentences:
            phon: list[str] = []
            prev_word = False
            for tok in _TOK.findall(sentence):
                if tok.isalpha():
                    word = tok.lower()
                    ipa = self.lex.get(word)
                    tokens = neural.get(word, []) if ipa is None else (ipa.split(" ") if ipa else [])
                    if prev_word:
                        phon.append(" ")
                    phon.extend(tokens)
                    prev_word = True
                elif tok in _PUNCT:
                    phon.append(tok)
                    prev_word = False
            if phon:
                out.append(phon)
        return out


class OnnxSwedishKokoro:
    def __init__(self, root: Path, model_files: dict[str, str], threads: int) -> None:
        import kokoro_sv
        from kokoro_sv.core import _notch

        vend = str(Path(kokoro_sv.__file__).resolve().parent / "_vendor")
        if vend not in sys.path:
            sys.path.insert(0, vend)
        os.environ.setdefault("SV_NEURAL_G2P", "nst_g2p")
        import nst_g2p
        from g2p_sv import SwedishG2P

        self.root, self.threads, self._notch = root, threads, _notch
        # nst_g2p calls _inst.phonemize(); g2p_sv keeps doing numbers/remaps/fixes.
        nst_g2p._inst = OnnxG2P(root, threads)
        self.g2p = SwedishG2P(backend="neural")
        self.vocab = json.loads((root / "config.json").read_text("utf-8"))["vocab"]
        self._own = model_files  # voice -> model file name
        self._voices: dict[str, np.ndarray] = {}
        self._loaded: tuple[str, ort.InferenceSession] | None = None

    def _load_voice(self, name: str) -> np.ndarray:
        if name not in self._voices:
            self._voices[name] = np.load(self.root / "voices" / f"{name}.npy")
        return self._voices[name]

    def _model_for(self, voice: str) -> ort.InferenceSession:
        """Only one Kokoro model is resident at a time."""
        key = Path(self._own.get(voice, "kokoro_sv.pth")).stem
        if self._loaded is None or self._loaded[0] != key:
            self._loaded = None  # free the old one before loading the next
            self._loaded = (key, _session(self.root / f"{key}.onnx", self.threads))
        return self._loaded[1]

    def synthesize(self, text: str, voice: str = "Stina", speed: float = 1.0) -> np.ndarray:
        pack = self._load_voice(voice)
        ipa = self.g2p(text).replace("ʏ", "y")
        ids = [self.vocab[p] for p in ipa if p in self.vocab][:510]  # model limit
        if not ids:
            return np.zeros(1, dtype=np.float32)
        style = pack[min(len(ids) - 1, len(pack) - 1)].astype(np.float32)
        if style.ndim == 1:
            style = style[None, :]
        audio = self._model_for(voice).run(["audio"], {
            "input_ids": np.array([[0, *ids, 0]], dtype=np.int64),
            "style": style,
            "speed": np.array(speed, dtype=np.float32),
        })[0]
        return self._notch(audio)
