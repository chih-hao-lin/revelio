"""FLUX.2-klein-9B transformer forwards used by Revelio.

``dit_forward`` is the transformer's own forward, block by block, so a block can run inside a wrapper (adapted from
``Flux2Transformer2DModel.forward`` in diffusers, Copyright The HuggingFace Team, Apache-2.0).
``joint_forward`` runs the output tokens jointly with a reference token set, as klein-9B's editing pipeline does.
``RefKVSource`` records the reference tokens' K/V in the first forward of an edit and reuses them in the later ones.

Token layout: x (B, N, 128) packed latents, ids (N, 4) = (t, h, w, l). A subset of the output tokens is
``x[:, idx]`` with ``ids[idx]``: RoPE puts each token at its own position, and ids may be fractional
(the pooled half-resolution reference).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def dit_forward(tr, x, img_ids, timestep, pe, txt_ids, return_hidden: bool = False, block_wrap=None):
    """The transformer's forward, block by block. timestep: (1,) sigma in [0, 1]. Returns v (B, n, C), or (v, hidden)
    with hidden the norm_out output before proj_out. block_wrap(i, block) -> callable is called in place of block i
    (the double blocks, then the single blocks)."""
    nd = len(tr.transformer_blocks)
    wrap = block_wrap or (lambda i, block: block)
    num_txt = pe.shape[1]
    t = timestep.reshape(1).to(x.dtype) * 1000
    temb = tr.time_guidance_embed(t, None)
    mod_img = tr.double_stream_modulation_img(temb)
    mod_txt = tr.double_stream_modulation_txt(temb)
    mod_single = tr.single_stream_modulation(temb)

    h = tr.x_embedder(x)
    e = tr.context_embedder(pe)
    if img_ids.ndim == 3:
        img_ids = img_ids[0]
    if txt_ids.ndim == 3:
        txt_ids = txt_ids[0]
    ri = tr.pos_embed(img_ids)
    rt = tr.pos_embed(txt_ids)
    rot = (torch.cat([rt[0], ri[0]], dim=0), torch.cat([rt[1], ri[1]], dim=0))

    for i, block in enumerate(tr.transformer_blocks):
        e, h = wrap(i, block)(hidden_states=h, encoder_hidden_states=e, temb_mod_img=mod_img, temb_mod_txt=mod_txt,
                              image_rotary_emb=rot, joint_attention_kwargs=None)
    hs = torch.cat([e, h], dim=1)
    for i, block in enumerate(tr.single_transformer_blocks):
        hs = wrap(nd + i, block)(hidden_states=hs, encoder_hidden_states=None, temb_mod=mod_single,
                                 image_rotary_emb=rot, joint_attention_kwargs=None)

    hs = hs[:, num_txt:]
    hn = tr.norm_out(hs, temb)
    v = tr.proj_out(hn)
    return (v, hn) if return_hidden else v


def joint_forward(tr, x, img_ids, timestep, pe, txt_ids, ref, ref_ids, return_hidden: bool = False, block_wrap=None):
    """[x, ref] jointly with the text, ids [img_ids, ref_ids]. Returns v (or (v, hidden)) of the x.shape[1] output
    tokens only."""
    n = x.shape[1]
    if img_ids.ndim == 3:
        img_ids = img_ids[0]
    if ref_ids.ndim == 3:
        ref_ids = ref_ids[0]
    out = dit_forward(tr, torch.cat([x, ref.to(x.dtype).expand(x.shape[0], -1, -1)], dim=1),
                      torch.cat([img_ids, ref_ids], dim=0), timestep, pe, txt_ids, return_hidden, block_wrap)
    return tuple(o[:, :n] for o in out) if return_hidden else out[:, :n]


# ----------------------------------------------------------------------------------------------------------------------
# reference K/V cache
# ----------------------------------------------------------------------------------------------------------------------
# The default Flux2 attention processors call the module-level ``transformer_flux2.dispatch_attention_fn`` once per block
# with post-RoPE q / k / v in [txt, img] order. ``install()`` wraps it once; the wrapper is active only inside a block of
# a ``RefKVSource`` forward (``_ACTIVE``) and passes every other call through.
_ORIG = None
_ACTIVE = None          # (layer, spec) of the running block of a cached forward, else None


class _Layer:
    __slots__ = ("k_ref", "v_ref")

    def __init__(self):
        self.k_ref = self.v_ref = None


@dataclass(frozen=True)
class _Spec:
    record: bool        # the first forward [txt, x, ref]: keep the reference K/V
    n_txt: int
    n_out: int


def _ref_kv_attention(query, key, value, *args, **kwargs):
    if _ACTIVE is None:
        return _ORIG(query, key, value, *args, **kwargs)
    L, c = _ACTIVE
    if c.record:                             # [txt, x, ref]: record, attend natively
        L.k_ref = key[:, c.n_txt + c.n_out:].detach().clone()
        L.v_ref = value[:, c.n_txt + c.n_out:].detach().clone()
    else:                                    # [txt, x] + the recorded reference
        key, value = torch.cat([key, L.k_ref], dim=1), torch.cat([value, L.v_ref], dim=1)
    return _ORIG(query, key, value, *args, **kwargs)


def install():
    """Idempotent: route the default Flux2 processors' attention through ``_ref_kv_attention``."""
    global _ORIG
    from diffusers.models.transformers import transformer_flux2 as tf
    if _ORIG is None:
        _ORIG = tf.dispatch_attention_fn
        tf.dispatch_attention_fn = _ref_kv_attention


class RefKVSource:
    """Wraps an edit's ``Source``: its first ``fwd`` runs [x, ref] jointly and records the reference K/V of every block;
    every later ``fwd`` runs only the text and output tokens and attends to the recorded reference K/V. Make one per
    edit, after the source's last ``set_ref``."""

    def __init__(self, src):
        install()
        tr = src.tr
        self.src = src
        self.layers = [_Layer() for _ in range(len(tr.transformer_blocks) + len(tr.single_transformer_blocks))]

    def __getattr__(self, name):
        return getattr(self.src, name)

    def _wrap(self, spec: _Spec):
        def wrap(i, block):
            def fn(*a, **kw):
                global _ACTIVE
                assert _ACTIVE is None, "nested cached blocks"
                _ACTIVE = (self.layers[i], spec)
                try:
                    return block(*a, **kw)
                finally:
                    _ACTIVE = None
            return fn
        return wrap

    def fwd(self, x, s: int, prompt, ids=None):
        src, tr = self.src, self.src.tr
        ids = src.latent_ids if ids is None else ids
        x, t = x.to(tr.dtype), src.t(s, x.dtype)
        if self.layers[0].k_ref is None:
            wrap = self._wrap(_Spec(True, prompt.pe.shape[1], x.shape[1]))
            return joint_forward(tr, x, ids, t, prompt.pe, prompt.txt_ids, src.ref_tok, src.ref_tok_ids,
                                 block_wrap=wrap)
        wrap = self._wrap(_Spec(False, prompt.pe.shape[1], x.shape[1]))
        return dit_forward(tr, x, ids, t, prompt.pe, prompt.txt_ids, block_wrap=wrap)
