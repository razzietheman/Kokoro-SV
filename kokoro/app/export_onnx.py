"""Export Kokoro + G2P to ONNX. Runs as a subprocess, so torch leaves RAM on exit.

usage: export_onnx.py <spec.json>
spec: {out, config, models{name:pth}, voices{name:pt}, g2p_model, g2p_dir,
       lexicon, custom_lexicon}
"""
from __future__ import annotations

import inspect
import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

import lexicon

OPSET = 17
# Newer torch defaults to the dynamo exporter; this code targets the tracing one.
LEGACY = ({"dynamo": False}
          if "dynamo" in inspect.signature(torch.onnx.export).parameters else {})


def exact_istft(stft):
    """torch.istft with conv ops. kokoro's CustomSTFT.inverse is only approximate."""
    n, hop = stft.n_fft, stft.hop_length
    window = torch.hann_window(n)
    k = torch.arange(n // 2 + 1)
    angle = 2 * torch.pi * k[:, None] * torch.arange(n) / n
    scale = torch.full((n // 2 + 1, 1), 2.0 / n)
    scale[0] = scale[-1] = 1.0 / n
    real = (torch.cos(angle) * scale * window).unsqueeze(1)
    imag = (torch.sin(angle) * scale * window).unsqueeze(1)
    power = (window ** 2).reshape(1, 1, n)

    def inverse(magnitude, phase):
        conv = torch.nn.functional.conv_transpose1d
        out = (conv(magnitude * torch.cos(phase), real, stride=hop)
               - conv(magnitude * torch.sin(phase), imag, stride=hop))
        envelope = conv(torch.ones_like(magnitude[:, :1]), power, stride=hop)
        return out[..., n // 2:-(n // 2)] / envelope[..., n // 2:-(n // 2)]

    return inverse


def exact_stft(stft):
    """torch.stft(center=True) with conv ops: reflect padding and the same phases."""
    n, hop = stft.n_fft, stft.hop_length
    half = n // 2
    k = torch.arange(half + 1)
    angle = 2 * torch.pi * k[:, None] * torch.arange(n) / n
    real = (torch.cos(angle) * torch.hann_window(n)).unsqueeze(1)
    imag = (-torch.sin(angle) * torch.hann_window(n)).unsqueeze(1)
    imag[0] = imag[-1] = 0  # DC and Nyquist are purely real

    def transform(wave):
        left = wave[:, 1:half + 1].flip(1)
        right = wave[:, -half - 1:-1].flip(1)
        x = torch.cat([left, wave, right], dim=1).unsqueeze(1)
        re = torch.nn.functional.conv1d(x, real, stride=hop)
        im = torch.nn.functional.conv1d(x, imag, stride=hop) + 0.0  # no -0.0
        phase = torch.atan2(im, re)
        phase = torch.where((im == 0) & (re < 0), torch.full_like(phase, torch.pi), phase)
        return torch.sqrt(re ** 2 + im ** 2), phase

    return transform


def export_kokoro(config: str, weights: str, out: Path) -> None:
    from kokoro.model import KModel, KModelForONNX

    model = KModel(repo_id="hexgrad/Kokoro-82M", config=config, model=weights,
                   disable_complex=True).eval()
    stft = model.decoder.generator.stft
    stft.inverse = exact_istft(stft)
    stft.transform = exact_stft(stft)
    ids = torch.LongTensor([[0, *range(1, 30), 0]])
    torch.onnx.export(
        KModelForONNX(model), (ids, torch.zeros(1, 256), torch.tensor(1.0)), str(out),
        input_names=["input_ids", "style", "speed"], output_names=["audio", "dur"],
        dynamic_axes={"input_ids": {1: "n"}, "audio": {0: "samples"}, "dur": {0: "n"}},
        opset_version=OPSET, **LEGACY,
    )


def attention(mha, query, context, mask):
    """nn.MultiheadAttention written out: the built-in one bakes lengths into ONNX."""
    size, heads = mha.embed_dim, mha.num_heads
    weight, bias = mha.in_proj_weight, mha.in_proj_bias

    def project(x, k):
        part = slice(k * size, (k + 1) * size)
        y = torch.nn.functional.linear(x, weight[part], bias[part])
        return y.reshape(x.shape[0], -1, heads, size // heads).transpose(1, 2)

    q, k, v = project(query, 0), project(context, 1), project(context, 2)
    scores = q @ k.transpose(-1, -2) / (size // heads) ** 0.5 + mask
    out = scores.softmax(-1) @ v
    return mha.out_proj(out.transpose(1, 2).reshape(query.shape[0], -1, size))


def padding_mask(src):
    return torch.zeros_like(src, dtype=torch.float).masked_fill(src == 0, float("-inf"))[:, None, None, :]


class Encoder(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, src):
        m = self.m
        mask = padding_mask(src)
        x = m.pos(m.src_emb(src) * m.scale)
        for layer in m.transformer.encoder.layers:
            x = layer.norm1(x + attention(layer.self_attn, x, x, mask))
            x = layer.norm2(x + layer.linear2(torch.relu(layer.linear1(x))))
        return m.transformer.encoder.norm(x)


class Decoder(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, src, memory, ys):
        m = self.m
        x = m.pos(m.tgt_emb(ys) * m.scale)
        steps = torch.ones_like(ys).cumsum(1)
        causal = torch.zeros_like(steps[:, None, :] - steps[:, :, None], dtype=torch.float)
        causal = causal.masked_fill((steps[:, None, :] - steps[:, :, None]) > 0, float("-inf"))
        mask = padding_mask(src)
        for layer in m.transformer.decoder.layers:
            x = layer.norm1(x + attention(layer.self_attn, x, x, causal[:, None]))
            x = layer.norm2(x + attention(layer.multihead_attn, x, memory, mask))
            x = layer.norm3(x + layer.linear2(torch.relu(layer.linear1(x))))
        return m.out(m.transformer.decoder.norm(x)[:, -1])


def export_g2p(weights: str, g2p_dir: str, out: Path) -> None:
    sys.path.insert(0, g2p_dir)
    from model import G2PConfig, G2PTransformer

    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model = G2PTransformer(G2PConfig(**ckpt["cfg"])).eval()
    model.load_state_dict(ckpt["state_dict"])
    src = torch.LongTensor([[1, 4, 5, 6, 2], [1, 4, 2, 0, 0]])
    with torch.no_grad():
        memory = Encoder(model)(src)
    torch.onnx.export(
        Encoder(model), (src,), str(out / "g2p_encoder.onnx"),
        input_names=["src"], output_names=["memory"],
        dynamic_axes={"src": {0: "b", 1: "s"}, "memory": {0: "b", 1: "s"}},
        opset_version=OPSET, **LEGACY,
    )
    torch.onnx.export(
        Decoder(model), (src, memory, torch.ones(2, 3, dtype=torch.long)),
        str(out / "g2p_decoder.onnx"),
        input_names=["src", "memory", "ys"], output_names=["logits"],
        dynamic_axes={"src": {0: "b", 1: "s"}, "memory": {0: "b", 1: "s"},
                      "ys": {0: "b", 1: "t"}, "logits": {0: "b"}},
        opset_version=OPSET, **LEGACY,
    )
    meta = {
        "char2id": ckpt["vocab"]["char2id"],
        "id2phon": {i: p for p, i in ckpt["vocab"]["phon2id"].items()},
        "max_len": model.cfg.max_len,
    }
    (out / "g2p.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    final = Path(spec["out"])
    out = final.with_name(final.name + ".tmp")
    shutil.rmtree(out, ignore_errors=True)
    (out / "voices").mkdir(parents=True)
    warnings.filterwarnings("ignore")

    from kokoro_sv.core import _stub_misaki

    _stub_misaki()
    for name, weights in spec["models"].items():
        export_kokoro(spec["config"], weights, out / f"{name}.onnx")
    export_g2p(spec["g2p_model"], spec["g2p_dir"], out)
    for name, path in spec["voices"].items():
        voice = torch.load(path, map_location="cpu", weights_only=True)
        np.save(out / "voices" / f"{name}.npy", voice.numpy())

    sources = [(Path(spec["lexicon"]), False)]
    if Path(spec["custom_lexicon"]).exists():
        sources.append((Path(spec["custom_lexicon"]), True))
    lexicon.build(sources, out / "lexicon.db")
    shutil.copy(spec["config"], out / "config.json")

    # Rename last: a finished directory is always complete.
    shutil.rmtree(final, ignore_errors=True)
    out.rename(final)


if __name__ == "__main__":
    main()
