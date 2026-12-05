"""Reference K/V cache with periodic refresh for the FLUX.1-Kontext sparse executor.

A Kontext forward runs [txt | x | ref] jointly; the reference rows cost as much as the output tokens. A forward at a
*refresh* step (and the first forward of an edit) runs the reference and records its post-RoPE K/V in every block; the
forwards of the following steps drop the reference from the sequence and attend to the recorded K/V. The text runs in
every forward.

    record  hidden [x[act], ref]   queries / keys [txt, x[act], ref]   keeps keys / values [:, n_txt + n_out:]
    use     hidden [x[act]]        queries [txt, x[act]], keys [txt, x[act], recorded ref]

``RefKVProcessor`` replaces diffusers' ``FluxAttnProcessor`` on every attention module (adapted from it, Copyright The
HuggingFace Team, Apache-2.0); without a cache argument it runs the same ops (bitwise). The cache travels with each
forward as ``joint_attention_kwargs={"kvc": KVCall}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from diffusers.models.transformers.transformer_flux import (FluxAttnProcessor, _get_qkv_projections,
                                                            apply_rotary_emb, dispatch_attention_fn)

REFRESH = (0, 7, 14, 21)


@dataclass
class RefKV:
    """Recorded reference K/V per attention module (index = processor.layer), and the step they were recorded at."""
    step: int = -1
    k: dict = field(default_factory=dict)
    v: dict = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class KVCall:
    """One forward: record into the cache (ref in the sequence) or use it (ref absent); n_txt / n_out token counts."""
    cache: RefKV
    record: bool
    n_txt: int
    n_out: int


class RefKVProcessor(FluxAttnProcessor):
    """``FluxAttnProcessor`` with an optional per-forward reference K/V cache (``kvc``)."""

    def __init__(self, layer: int):
        super().__init__()
        self.layer = layer

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None,
                 kvc: KVCall | None = None):
        if kvc is None:
            return super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)
        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states)
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        if attn.added_kv_proj_dim is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))
            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)
            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        c, i = kvc.cache, self.layer
        if kvc.record:                       # [txt, x, ref]: keep the reference rows, attend natively
            r0 = kvc.n_txt + kvc.n_out
            # copies, not views: a view would keep the whole [txt, x, ref] K/V alive
            c.k[i], c.v[i] = key[:, r0:].detach().clone(), value[:, r0:].detach().clone()
        else:                                # [txt, x]: + the recorded reference
            key, value = torch.cat([key, c.k[i]], dim=1), torch.cat([value, c.v[i]], dim=1)
        hidden_states = dispatch_attention_fn(query, key, value, attn_mask=attention_mask,
                                              backend=self._attention_backend, parallel_config=self._parallel_config)
        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)
        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1)
            hidden_states = attn.to_out[0](hidden_states.contiguous())
            hidden_states = attn.to_out[1](hidden_states)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states.contiguous())
            return hidden_states, encoder_hidden_states
        return hidden_states


def install(tr) -> int:
    """Idempotent: a ``RefKVProcessor`` on every attention module (double, then single blocks). Returns the count."""
    blocks = list(tr.transformer_blocks) + list(tr.single_transformer_blocks)
    for i, blk in enumerate(blocks):
        if not isinstance(blk.attn.processor, RefKVProcessor):
            blk.attn.set_processor(RefKVProcessor(i))
    return len(blocks)


class RefreshSource:
    """Wraps an edit's ``Source``: its ``fwd`` records the reference K/V on its first call and at the refresh steps,
    and reuses the latest record otherwise. One per edit, made after the source's last ``set_ref``."""

    def __init__(self, src, refresh=REFRESH):
        install(src.tr)
        self.src, self.refresh = src, tuple(int(r) for r in refresh)
        self.cache: RefKV | None = None

    def __getattr__(self, name):
        return getattr(self.src, name)

    def fwd(self, x, s: int, prompt, ids=None):
        src = self.src
        ids = src.latent_ids if ids is None else ids
        n_txt = prompt.pe.shape[1]
        if self.cache is None or s in self.refresh:
            self.cache = None                # free the old record before the new one
            cache = RefKV(step=s)
            v = src.run(x, s, ids, prompt, ref=True, attn_kwargs={"kvc": KVCall(cache, True, n_txt, x.shape[1])})
            self.cache = cache
            return v[:, : x.shape[1]]
        return src.run(x, s, ids, prompt, ref=False, attn_kwargs={"kvc": KVCall(self.cache, False, n_txt, x.shape[1])})
