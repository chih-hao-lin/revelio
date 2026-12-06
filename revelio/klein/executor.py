"""Sparse editor: the 4-step edit run only on the tokens the map selects.

A token with effort k in 0..4 joins the denoising at step 4 - k, started from the source renoised to that step; tokens
not yet joined are absent from the forward, and k = 0 tokens are the source latents. The map predictor outputs binary
maps (k in {0, 4}): edited tokens run all 4 steps, the rest is copied from the source.
"""

from __future__ import annotations

import torch

NUM_STEPS = 4


@torch.no_grad()
def sparse_execute(src, prompt, eps: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """src: a ``Source`` (or ``RefKVSource``) with the sparse editor's reference set; k (N,) effort levels -> latents
    x."""
    k = k.to(eps.device).long().reshape(-1)
    x = src.x_src.to(eps.dtype).clone()
    jt = NUM_STEPS - k                       # join step of each token
    for s in range(NUM_STEPS):
        join = jt == s
        if join.any():
            x[:, join] = src.renoise(eps, s)[:, join]
        act = (jt <= s).nonzero().squeeze(1)
        if act.numel() == 0:
            continue
        xa = x[:, act]
        x[:, act] = src.step(xa, src.fwd(xa, s, prompt, ids=src.latent_ids[:, act]), s)
    zero = k == 0
    x[:, zero] = src.x_src.to(x.dtype)[:, zero]
    return x
