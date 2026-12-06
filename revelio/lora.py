"""Revelio's two LoRAs (map predictor, sparse editor) on one transformer, switched per call.

On klein-9B and Kontext both target the same Linear layers (attention projections); on EditAnything the sparse editor
also targets the feed-forward layers. Two ways to run them:

``MergedLoRA``            each LoRA merged into its own bf16 copy of the targeted weights, W' = W + (alpha / r) B A
                          computed in fp32; ``use(name)`` points the layers at a set, no copy. The base weights are
                          freed after merging (Revelio never runs the base model), so the cost is one extra copy of the
                          targeted weights (~12.6 GB). About 10% faster DiT (3% end to end); equal up to bf16 rounding,
                          which on some edits grows to a visibly different (equally plausible) result.
``LoRALinear`` (default)  the LoRA branch added at run time, y = W x + (B (A x)) * alpha / r, with A, B in bf16:
                          the same ops as the peft adapters the paper's results were computed with (bitwise equal).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


def load_lora(path: str):
    """A Revelio LoRA file -> ({module path: (A, B)}, {other tensors, e.g. head.*})."""
    sd = load_file(path)
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    rest = {}
    for k, v in sd.items():
        if ".lora_" in k:
            mod, ab = k.rsplit(".lora_", 1)
            pairs.setdefault(mod, {})[ab[0]] = v
        else:
            rest[k] = v
    return {m: (ab["A"], ab["B"]) for m, ab in pairs.items()}, rest


def _linear(tr, path: str) -> nn.Linear:
    m = tr.get_submodule(path)
    m = getattr(m, "base_layer", m)          # under a LoRALinear (EditAnything: the unmerged predictor's layers)
    assert isinstance(m, nn.Linear), (path, type(m))
    return m


class MergedLoRA:
    def __init__(self, tr):
        self.tr = tr
        self.base: dict[str, torch.Tensor] | None = {}
        self.sets: dict[str, dict[str, torch.Tensor]] = {}
        self.cur: str | None = None

    @torch.no_grad()
    def add(self, name: str, lora: dict, scale: float):
        assert self.base is not None, "base weights already freed"
        assert self.cur is None
        ws = {}
        for path, (A, B) in lora.items():
            W = self.base.setdefault(path, _linear(self.tr, path).weight.data)
            A, B = A.to(W.device, torch.float32), B.to(W.device, torch.float32)
            ws[path] = (W.float() + scale * (B @ A)).to(W.dtype)
        self.sets[name] = ws

    def free_base(self):
        """Drop the base weights of the targeted layers (every set must cover the same layers)."""
        paths = set(self.base)
        assert all(set(s) == paths for s in self.sets.values()), "the LoRAs target different layers"
        self.use(next(iter(self.sets)))
        self.base = None

    def use(self, name: str | None):
        """Point the targeted layers at a merged set; None: the base weights (unless freed)."""
        if name == self.cur:
            return
        if name is None:
            assert self.base is not None, "base weights freed"
            for path, W in self.base.items():
                _linear(self.tr, path).weight.data = W
        else:
            for path, W in self.sets[name].items():
                _linear(self.tr, path).weight.data = W
        self.cur = name


class LoRALinear(nn.Module):
    """A Linear with named LoRA branches, one active at a time (``active``; None = the base layer alone)."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base_layer = base
        self.loras: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
        self.active: str | None = None

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, x):
        result = self.base_layer(x)
        if self.active is None:
            return result
        dtype = result.dtype
        A, B, scale = self.loras[self.active]
        return (result + F.linear(F.linear(x.to(A.dtype), A), B) * scale).to(dtype)


class UnmergedLoRA:
    """dtype of A, B: bf16 (klein, Kontext: the paper's adapters) or fp32 (EditAnything's adapters, x up-cast)."""

    def __init__(self, tr, dtype=torch.bfloat16):
        self.tr, self.dtype = tr, dtype
        self.layers: dict[str, LoRALinear] = {}
        self.cur: str | None = None

    @torch.no_grad()
    def add(self, name: str, lora: dict, scale: float):
        for path, (A, B) in lora.items():
            if path not in self.layers:
                parent, _, attr = path.rpartition(".")
                pm = self.tr.get_submodule(parent)
                base = pm._modules[attr]
                assert isinstance(base, nn.Linear), (path, type(base))
                pm._modules[attr] = self.layers[path] = LoRALinear(base)
            dev = self.layers[path].weight.device
            self.layers[path].loras[name] = (A.to(dev, self.dtype), B.to(dev, self.dtype), scale)

    def use(self, name: str | None):
        if name == self.cur:
            return
        for layer in self.layers.values():
            layer.active = name if name in layer.loras else None
        self.cur = name
