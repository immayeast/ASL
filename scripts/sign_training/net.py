"""The asl-realtime temporal transformer in PyTorch, and loading its weights from the published TFLite file.

Model code adapted from https://github.com/ceydaakin/asl-realtime (MIT License, Copyright (c) Ceyda Akin):
``models.py`` (TransformerClassifier, _AttentionBlock) and ``normalize.py`` (sequence normalization).

The TFLite export folds each block's LayerNorm scale and shift into the linear layer that follows it. A
LayerNorm without its own affine followed by the folded linear computes exactly the same thing, so the
blocks here keep the LayerNorm affine at its identity start (it stays trainable) and take the folded weights.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

INPUT_SIZE, N_COLS, USE_DIMS = 64, 66, 2


def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def sinusoidal_positions(length: int, dim: int, device=None) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    return torch.stack([(pos * freq).sin(), (pos * freq).cos()], dim=-1).reshape(length, dim)


class AttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Linear(ff, dim), nn.Dropout(dropout))

    def forward(self, h: torch.Tensor, m: torch.Tensor, attend: torch.Tensor) -> torch.Tensor:
        b, t, _ = h.shape
        q, k, v = self.qkv(self.norm1(h)).reshape(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attend, dropout_p=self.dropout if self.training else 0.0)
        h = h + self.proj(a.transpose(1, 2).flatten(2))
        return (h + self.mlp(self.norm2(h))) * m


class SignTransformer(nn.Module):
    """Raw landmark window in, logits out: sequence normalization, embedding, attention blocks, masked mean, head."""

    def __init__(self, num_classes: int = 250, hidden: int = 192, layers: int = 4, heads: int = 4, ff: int = 384,
                 dropout: float = 0.2, n_features: int | None = None):
        """Without ``n_features``: the published model's input, raw (64, 66, 2) landmarks normalized inside.
        With it: an already-built feature window (B, T, n_features), e.g. the app's body_window()."""
        super().__init__()
        self.hidden = hidden
        self.raw = n_features is None
        self.embed = nn.Sequential(nn.Linear(n_features or N_COLS * USE_DIMS, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.blocks = nn.ModuleList(AttentionBlock(hidden, heads, ff, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    @staticmethod
    def normalize(xy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """xy (B, T, 66, 2) with exact 0 = not detected; centre on the clip's mean point, divide by its spread."""
        present = ((xy != 0).any(dim=-1, keepdim=True) & mask[:, :, None, None]).to(xy.dtype)
        count = present.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
        center = (xy * present).sum(dim=(1, 2), keepdim=True) / count
        spread = (((xy - center) * present) ** 2).sum(dim=(1, 2, 3), keepdim=True) / (count * USE_DIMS)
        z = (xy - center) / spread.sqrt().clamp(min=1e-6)
        return (z * present).reshape(xy.shape[0], xy.shape[1], N_COLS * USE_DIMS)

    def features(self, xy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.bool()
        x = self.normalize(xy, mask) if self.raw else xy
        m = mask.unsqueeze(-1).to(x.dtype)
        h = self.embed(x * m) * m
        attend = m.transpose(1, 2).bool().unsqueeze(1)
        h = (h + sinusoidal_positions(h.shape[1], self.hidden, h.device)) * m
        for block in self.blocks:
            h = block(h, m, attend)
        return masked_mean(self.norm(h), mask)

    def forward(self, xy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(xy, mask))


class ExportModel(nn.Module):
    """Float mask in, probabilities out: the contract the app's recognizer expects."""

    def __init__(self, model: SignTransformer):
        super().__init__()
        self.model = model

    def forward(self, xy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.model(xy, mask > 0.5).softmax(dim=-1)


# ---------------------------------------------------------------- weights from the TFLite file
def _tflite_weights(path: Path) -> dict[str, np.ndarray]:
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    out = {}
    for d in it.get_tensor_details():
        try:
            out[d["name"]] = it.get_tensor(d["index"]).copy()
        except ValueError:
            continue
    return out


def _find(weights: dict[str, np.ndarray], *parts: str, shape: tuple[int, ...]) -> np.ndarray:
    hits = [v for k, v in weights.items() if all(p in k for p in parts) and v.shape == shape]
    if len(hits) != 1:
        raise ValueError(f"expected one weight {parts} {shape}, found {len(hits)}")
    return hits[0]


def from_tflite(path: Path, check: bool = True) -> SignTransformer:
    """The published model as a trainable PyTorch module. With ``check``, verifies it gives the same
    probabilities as the TFLite file on random windows."""
    w = _tflite_weights(path)
    model = SignTransformer()
    h, ff, nc = 192, 384, 250
    sd = model.state_dict()

    def put(name, value):
        sd[name] = torch.from_numpy(np.asarray(value, np.float32).reshape(sd[name].shape))

    put("embed.0.weight", _find(w, "Sequential_embed", "Linear_0;1", shape=(h, N_COLS * USE_DIMS)))
    put("embed.0.bias", _find(w, "Sequential_embed", "Linear_0;", shape=(h,)))
    put("head.1.weight", _find(w, "Sequential_head", "Linear_1;1", shape=(nc, h)))
    put("head.1.bias", _find(w, "Sequential_head", "Linear_1;", shape=(nc,)))
    for i in range(4):
        b = f"_AttentionBlock_{i}/"
        put(f"blocks.{i}.qkv.weight", _find(w, b, "LayerNorm_norm1", "Linear_qkv", shape=(3 * h, h)))
        put(f"blocks.{i}.qkv.bias", _find(w, b + "torch.nn.modules.linear.Linear_qkv;", shape=(3 * h,)))
        put(f"blocks.{i}.proj.0.weight", _find(w, b, "Sequential_proj", "Linear_0;1", shape=(h, h)))
        put(f"blocks.{i}.proj.0.bias", _find(w, b, "Sequential_proj", shape=(h,)))
        put(f"blocks.{i}.mlp.0.weight", _find(w, b, "LayerNorm_norm2", "Linear_0", shape=(ff, h)))
        put(f"blocks.{i}.mlp.0.bias", _find(w, b, "Sequential_mlp", "Linear_0;", shape=(ff,)))
        put(f"blocks.{i}.mlp.2.weight", _find(w, b, "Sequential_mlp", "Linear_2;1", shape=(h, ff)))
        put(f"blocks.{i}.mlp.2.bias", _find(w, b, "Sequential_mlp", "Linear_2;", shape=(h,)))
    # the two remaining LayerNorms (embedding and final) were exported as plain constants: two scales near 1
    # and two shifts. Try both assignments and keep the one that reproduces the TFLite output.
    consts = [v for k, v in w.items() if k.startswith("arith.constant") and v.shape == (h,)]
    if len(consts) != 4:
        raise ValueError(f"expected 4 LayerNorm constants, found {len(consts)}")
    scales = [c for c in consts if abs(float(c.mean()) - 1.0) < 0.6]
    shifts = [c for c in consts if not any(c is s for s in scales)]
    best, err = None, float("inf")
    for (es, fs) in ((0, 1), (1, 0)):
        for (eb, fb) in ((0, 1), (1, 0)):
            put("embed.1.weight", scales[es]); put("embed.1.bias", shifts[eb])  # noqa: E702
            put("norm.weight", scales[fs]); put("norm.bias", shifts[fb])  # noqa: E702
            model.load_state_dict(sd)
            e = _max_diff(model, path) if check else 0.0
            if e < err:
                best, err = {k: v.clone() for k, v in sd.items()}, e
            if not check:
                break
        if not check:
            break
    model.load_state_dict(best)
    if check and err > 1e-3:
        raise ValueError(f"could not reproduce {path.name}: max probability difference {err:.4f}")
    model.eval()
    return model


def random_windows(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xy = rng.random((n, INPUT_SIZE, N_COLS, USE_DIMS), dtype=np.float32) * 0.5 + 0.25
    mask = np.zeros((n, INPUT_SIZE), np.float32)
    for i in range(n):
        t = int(rng.integers(8, INPUT_SIZE + 1))
        mask[i, :t] = 1.0
        xy[i, t:] = 0.0
        xy[i, :, rng.integers(0, N_COLS, 5)] = 0.0  # some missing points
    return xy, mask


def tflite_probs(path: Path, xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    ins = {len(d["shape"]): d["index"] for d in it.get_input_details()}
    out = it.get_output_details()[0]["index"]
    probs = []
    for a, b in zip(xy, mask):
        it.set_tensor(ins[4], a[None])
        it.set_tensor(ins[2], b[None])
        it.invoke()
        probs.append(it.get_tensor(out)[0].copy())
    return np.stack(probs)


def _max_diff(model: SignTransformer, path: Path) -> float:
    xy, mask = random_windows(6)
    with torch.no_grad():
        mine = ExportModel(model.eval())(torch.from_numpy(xy), torch.from_numpy(mask)).numpy()
    return float(np.abs(mine - tflite_probs(path, xy, mask)).max())
