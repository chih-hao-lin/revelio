"""Mixed-resolution reference (mix 2x2).

Two reference token sets beside the full-resolution source tokens ``x_src`` (N = h * w):
    half   the VAE latents of the 2x-downsampled source (``vae_half``): one token per 2 x 2 block of the token grid,
           ceil(h/2) x ceil(w/2) in row-major block order, at the block's mean position (``half_ids``). The map
           predictor reads it.
    mix    the full-resolution tokens in D = (k > 0 dilated by ``DIL`` tokens), plus the half token of every block with
           a cell outside D (``mix_ref``): the sparse editor's reference.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DIL = 2      # dilation (tokens) of the edit region kept at full resolution in the sparse editor's reference


def block_of(h: int, w: int, p: int, dev) -> torch.Tensor:
    """(h*w,) index of each token's p x p block, row-major over the ceil(h/p) x ceil(w/p) block grid."""
    r = torch.arange(h * w, device=dev)
    return (r // w // p) * math.ceil(w / p) + (r % w) // p


def pooled(x, ids, sel, h, w, p):
    """Mean of the tokens / ids of each p x p block over the cells in sel -> (1, B, C), (1, B, 4) float, block idx."""
    b = block_of(h, w, p, x.device)[sel]
    uniq, inv = torch.unique(b, return_inverse=True)
    cnt = torch.zeros(len(uniq), device=x.device).index_add_(0, inv, torch.ones_like(inv, dtype=torch.float32))
    xs = torch.zeros(len(uniq), x.shape[-1], device=x.device).index_add_(0, inv, x[0, sel].float()) / cnt[:, None]
    ii = torch.zeros(len(uniq), ids.shape[-1], device=x.device).index_add_(0, inv, ids[0, sel].float()) / cnt[:, None]
    return xs[None], ii[None], uniq


def dilate(k: torch.Tensor, h: int, w: int, r: int = DIL) -> torch.Tensor:
    """(N,) bool: k > 0 dilated by r tokens (square)."""
    m = (k > 0).float().view(1, 1, h, w)
    if r:
        m = F.max_pool2d(m, 2 * r + 1, stride=1, padding=r)
    return m.view(-1) > 0


def half_ids(ref_ids: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """(1, B, 4) float: the mean position of each 2 x 2 block of the reference grid (B = ceil(h/2) * ceil(w/2))."""
    ids = ref_ids.float() if ref_ids.ndim == 3 else ref_ids.float()[None]
    sel = torch.ones(h * w, dtype=torch.bool, device=ids.device)
    return pooled(ids.new_zeros(1, h * w, 1), ids, sel, h, w, 2)[1]


@torch.no_grad()
def vae_half(model, src_rgb: np.ndarray, h: int, w: int) -> torch.Tensor:
    """VAE latents of the source resized to a ceil(h/2) x ceil(w/2) token grid: (1, B, C) fp32 in block order."""
    hl, wl = math.ceil(h / 2), math.ceil(w / 2)
    img = Image.fromarray(src_rgb).resize((16 * wl, 16 * hl), Image.LANCZOS)
    cond = model.pipe.image_processor.preprocess(img, height=16 * hl, width=16 * wl, resize_mode="crop")
    z, _ = model.encode_image(cond)
    return z


def mix_ref(x_src, ref_ids, x_half, k, h, w, r: int = DIL):
    """Mixed reference: (tokens (1, R, C) fp32, ids (1, R, 4) float). Full-res tokens in D = dilate(k), then the half
    token of each 2 x 2 block with at least one cell outside D, at the block's mean position."""
    ids = ref_ids.float() if ref_ids.ndim == 3 else ref_ids.float()[None]
    D = dilate(torch.as_tensor(k, device=x_src.device), h, w, r)
    blocks = torch.unique(block_of(h, w, 2, x_src.device)[~D])
    hi = half_ids(ids, h, w)
    return (torch.cat([x_src[:, D].float(), x_half[:, blocks].float()], 1),
            torch.cat([ids[:, D], hi[:, blocks]], 1))
