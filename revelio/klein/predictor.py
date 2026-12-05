"""Edit-map predictor: one forward of klein-9B (with the predictor's LoRA) on the seed's noise at step 0, against the
half-resolution reference, then a binary head.

The output tokens are 2 x 2 blocks of the noise eps, summed and divided by sqrt(count) (unit variance, the seed's
low-frequency layout kept), at the blocks' mean positions. The head predicts 2 * 2 logits per block, put back on the
full token grid. Logit l = P(token is edited); k = 4 (edit) where sigmoid(l) > thr, else 0 (keep the source).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from revelio.klein.dit import joint_forward

K_EDIT = 4      # the map's value on edited tokens (the top level of the effort map: the full edit)


class EditMapHead(nn.Module):
    def __init__(self, dim: int, scale: int, levels: int = 1):
        super().__init__()
        self.scale, self.levels = scale, levels
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, scale * scale * levels)

    def forward(self, h):                                    # (B, n, D) -> (B, n, s*s, L)
        raw = self.proj(self.norm(h.float()))
        return raw.view(*raw.shape[:2], self.scale * self.scale, self.levels)


def pool_tokens(x: torch.Tensor, ids: torch.Tensor, h: int, w: int, s: int):
    """(1, N, C) tokens on an (h, w) grid -> (1, hl*wl, C) block sums / sqrt(count), block-mean ids."""
    if s == 1:
        return x, ids.float()
    hl, wl = math.ceil(h / s), math.ceil(w / s)
    C = x.shape[-1]
    xg = x.reshape(1, h, w, C).permute(0, 3, 1, 2).float()
    pad = (0, wl * s - w, 0, hl * s - h)
    ones = F.pad(torch.ones(1, 1, h, w, device=x.device), pad)
    cnt = F.avg_pool2d(ones, s, s, divisor_override=1)
    xs = F.avg_pool2d(F.pad(xg, pad), s, s, divisor_override=1) / cnt.sqrt()
    idg = ids.reshape(1, h, w, -1).permute(0, 3, 1, 2).float()
    im = F.avg_pool2d(F.pad(idg, pad), s, s, divisor_override=1) / cnt
    return (xs.permute(0, 2, 3, 1).reshape(1, hl * wl, C).to(x.dtype),
            im.permute(0, 2, 3, 1).reshape(1, hl * wl, -1))


def unshuffle(logits: torch.Tensor, h: int, w: int, s: int):
    """(1, hl*wl, s*s, L) -> (1, h*w, L) on the full token grid (padding cropped)."""
    L = logits.shape[-1]
    if s == 1:
        return logits[:, :, 0]
    hl, wl = math.ceil(h / s), math.ceil(w / s)
    g = logits.reshape(1, hl, wl, s, s, L).permute(0, 1, 3, 2, 4, 5).reshape(1, hl * s, wl * s, L)
    return g[:, :h, :w].reshape(1, h * w, L)


def predict_logits(tr, head: EditMapHead, src, prompt, eps) -> torch.Tensor:
    """Full-grid logits (1, N, 1) fp32 for one (source, prompt, eps); the source holds the half-resolution reference."""
    s = head.scale
    x, ids = pool_tokens(eps, src.latent_ids[0], src.h, src.w, s)
    _, hid = joint_forward(tr, x.to(tr.dtype), ids, src.t(0, tr.dtype), prompt.pe, prompt.txt_ids,
                           src.ref_tok, src.ref_tok_ids, return_hidden=True)
    with torch.autocast("cuda", enabled=False):      # the head in fp32
        return unshuffle(head(hid.float()), src.h, src.w, s)


def decode_map(logits: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    """(1, N, 1) logits -> (1, N) uint8 map in {0, 4}."""
    return ((torch.sigmoid(logits[..., 0]) > thr) * K_EDIT).to(torch.uint8)
