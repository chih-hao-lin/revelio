"""Sparse execution on LTX-2.5 (EditAnything IC-LoRA, 8 steps): only the output tokens of the edit map are forwarded.

The video state of an IC-LoRA edit is [N output tokens, N clean reference tokens] (N = 2,640 for 704 x 384 x 73), plus
76 audio tokens that EditAnything denoises jointly. With a binary map A (the active output tokens):

    step 0     forward [x[A], the N reference tokens] + audio; every block records the reference tokens' K/V (after
               q/k-norm and RoPE) of its video self-attention (attn1) and of the video->audio attention;
    steps 1-7  forward [x[A]] + audio; attn1 and video->audio read [own K/V, recorded reference K/V].

The other output tokens are never forwarded and end as the source latent. The text cross-attention and the audio stream
run as usual. Sparse forwards use PyTorch SDPA's flash / memory-efficient kernels (``_SparseSDPA``).

``_attn_forward`` is adapted from ``ltx_core.model.transformer.attention.Attention.forward`` (LTX-2, Copyright
Lightricks, Apache-2.0): the same ops plus the cache. Without an active ``use_ctx`` everything runs LTX's own code.
"""

from __future__ import annotations

import functools
import threading
import types
from dataclasses import replace

import torch

_TL = threading.local()


class KVCtx:
    """One forward's cache mode: "record" (reference tokens in the sequence after the ``n_out`` output tokens) or
    "reuse" (reference tokens absent; their recorded K/V appended)."""

    def __init__(self, kv: dict, mode: str, n_out: int):
        assert mode in ("record", "reuse"), mode
        self.kv, self.mode, self.n_out = kv, mode, n_out


class use_ctx:
    def __init__(self, ctx: KVCtx | None):
        self.ctx = ctx

    def __enter__(self):
        self.prev, _TL.ctx = getattr(_TL, "ctx", None), self.ctx

    def __exit__(self, *exc):
        _TL.ctx = self.prev


def _run_block(block, bi: int, ctx: KVCtx, video, audio):
    prev = getattr(_TL, "blk", None)
    _TL.blk = (ctx, bi)
    try:
        return block(video=video, audio=audio)
    finally:
        _TL.blk = prev


def _attn_forward(self, x, context=None, mask=None, pe=None, k_pe=None, perturbation_mask=None, all_perturbed=False):
    """Attention.forward with the reference K/V cache of the current block (else LTX's own forward)."""
    from ltx_core.model.transformer.attention import Attention
    from ltx_core.model.transformer.rope import apply_rotary_emb

    blk = getattr(_TL, "blk", None)
    if blk is None:
        return Attention.forward(self, x, context, mask, pe, k_pe, perturbation_mask, all_perturbed)
    assert mask is None and not all_perturbed, "cached attention: no masks or perturbations"
    ctx, bi = blk
    key = (bi, self._revelio_name)
    context = x if context is None else context
    v = self.to_v(context)
    q, k = self.q_norm(self.to_q(x)), self.k_norm(self.to_k(context))
    if pe is not None:
        q = apply_rotary_emb(q, pe, self.rope_type)
        k = apply_rotary_emb(k, pe if k_pe is None else k_pe, self.rope_type)
    v_own = v
    if ctx.mode == "record":
        ctx.kv[key] = (k[:, ctx.n_out:], v[:, ctx.n_out:])
    else:
        kr, vr = ctx.kv[key]
        k, v = torch.cat([k, kr], 1), torch.cat([v, vr], 1)
    out = self.attention_function(q, k, v, self.heads)
    if self.to_gate_logits is not None:
        b, t, _ = out.shape
        gates = 2.0 * torch.sigmoid(self.to_gate_logits(x))
        out = (out.view(b, t, self.heads, self.dim_head) * gates.unsqueeze(-1)).view(b, t, self.heads * self.dim_head)
    if perturbation_mask is not None:
        out = out * perturbation_mask + v_own * (1 - perturbation_mask)
    return self.to_out(out)


class _SparseSDPA:
    """An Attention module's attention function: LTX's own, or inside a sparse forward PyTorch SDPA restricted to the
    flash / memory-efficient kernels (the default choice, cuDNN, builds an execution plan per sequence length, and the
    active-token count changes with every map)."""

    def __init__(self, stock):
        from ltx_core.model.transformer.attention import PytorchAttention
        from torch.nn.attention import SDPBackend
        self.stock = stock
        self.flash = PytorchAttention(priority=[SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])

    def __call__(self, q, k, v, heads, mask=None):
        fn = self.flash if getattr(_TL, "blk", None) is not None else self.stock
        return fn(q, k, v, heads, mask) if mask is not None else fn(q, k, v, heads)


def install(model) -> None:
    """Route ``model`` (LTXModel) through the cache-aware block loop and attention (idempotent)."""
    if getattr(model, "_revelio_sparse", False):
        return
    from ltx_core.guidance.perturbations import PerturbationType
    from ltx_core.model.transformer.attention import Attention

    orig = model._process_transformer_blocks

    def proc(video, audio, perturbations):
        ctx = getattr(_TL, "ctx", None)
        if ctx is None:
            return orig(video=video, audio=audio, perturbations=perturbations)
        for bi, block in enumerate(model.transformer_blocks):
            if video is not None:
                video = model.block_input_processor(video, perturbations, bi,
                                                    self_attn_type=PerturbationType.SKIP_VIDEO_SELF_ATTN,
                                                    cross_attn_type=PerturbationType.SKIP_A2V_CROSS_ATTN)
            if audio is not None:
                audio = model.block_input_processor(audio, perturbations, bi,
                                                    self_attn_type=PerturbationType.SKIP_AUDIO_SELF_ATTN,
                                                    cross_attn_type=PerturbationType.SKIP_V2A_CROSS_ATTN)
            video, audio = functools.partial(_run_block, block, bi, ctx)(video, audio)
        return video, audio

    model._process_transformer_blocks = proc
    for block in model.transformer_blocks:
        for name in ("attn1", "video_to_audio_attn"):
            att = getattr(block, name)
            att._revelio_name = name
            att.forward = types.MethodType(_attn_forward, att)
    for mod in model.modules():
        if isinstance(mod, Attention):
            mod.attention_function = _SparseSDPA(mod.attention_function)
    model._revelio_sparse = True


def sub_state(state, idx: torch.Tensor):
    """LatentState restricted to tokens ``idx`` (positions, masks and clean latent follow)."""
    dm = state.denoise_mask
    return replace(state, latent=state.latent[:, idx], denoise_mask=replace(dm, tensor=dm.tensor[:, idx]),
                   positions=state.positions[:, :, idx], clean_latent=state.clean_latent[:, idx],
                   keyframes_mask=None if state.keyframes_mask is None else state.keyframes_mask[:, idx])
