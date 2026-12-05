"""Revelio on FLUX.1-Kontext-dev: (image, instruction, seed) -> edit map -> sparse edit (28 steps, guidance 2.5).

    pipe = RevelioPipeline.from_pretrained("<weights dir or HF repo>")
    out = pipe(Image.open("in.jpg"), "make the car red", seed=0)      # out.k: the edit map, out.edit: the result

The same steps as on klein-9B (``revelio.klein``), each also callable on its own:

    prepare(image)                resize to the preferred Kontext resolution closest to the input's aspect ratio, VAE-
                                  encode it and its half-resolution copy (cached)
    predict(prep, text, seed)     -> k (h*w,) uint8 in {0, 4}: one forward of the predictor LoRA at the first step, on
                                  the seed's noise, against the half-resolution reference
    execute(prep, text, seed, k)  -> edit RGB: the sparse executor LoRA, 28 steps on the tokens with k > 0, against the
                                  mixed reference (full resolution near the edit, half resolution elsewhere); the
                                  reference K/V recorded at the first step and refreshed at steps 7, 14 and 21

LoRAs unmerged by default (~41 GB of GPU memory); ``merge=True`` reproduces the paper's Kontext results bitwise on the
same GPU type (they ran merged; ~52 GB, ~14% faster). Seeds: torch's CUDA ``randn`` depends on the GPU type; at the
preferred Kontext resolutions the RTX PRO 6000 and GH200 draw the same noise, other GPUs may differ (``noise_gpu``
draws a listed GPU type's noise on any GPU). Not thread
safe: run one call at a time.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from revelio.kontext.kv import RefreshSource
from revelio.klein.mixref import half_ids, mix_ref, vae_half
from revelio.klein.pipeline import EditResult, _weights_dir, image_key
from revelio.klein.predictor import EditMapHead, decode_map, pool_tokens, unshuffle
from revelio.lora import MergedLoRA, UnmergedLoRA, load_lora

NUM_STEPS = 28
GUIDANCE = 2.5
JOIN_STEP = (NUM_STEPS, 26, 26, 26, 0)   # step at which a token of effort k = 0..4 joins (k = 0: never, copied)


@dataclass
class Prompt:
    text: str
    pe: torch.Tensor           # (1, 512, 4096) T5
    pooled: torch.Tensor       # (1, 768) CLIP


@dataclass
class Prepared:
    key: str
    cond: torch.Tensor         # (1, 3, H, W) in [-1, 1]
    src_rgb: np.ndarray        # (H, W, 3) uint8: the input as the model sees it
    H: int
    W: int
    x_src: torch.Tensor        # (1, N, 64) fp32 latents
    ref_ids: torch.Tensor      # (N, 3) bf16 ids of the reference image
    x_half: torch.Tensor       # (1, B, 64) fp32 latents of the half-resolution source

    @property
    def h(self):
        return self.H // 16

    @property
    def w(self):
        return self.W // 16


class Source:
    """One edit's state: the source latents, ids, schedule and the reference token set of every forward."""

    def __init__(self, model: "RevelioPipeline", p: Prepared, ref_tok, ref_ids):
        self.model = model
        self.tr = model.transformer
        self.H, self.W, self.h, self.w = p.H, p.W, p.h, p.w
        self.x_src_bf = p.x_src.to(self.tr.dtype)
        self.x_src = self.x_src_bf.float()
        self.latent_ids = model.ids(self.h, self.w)[0]
        self.timesteps, self.sigmas = model.schedule(self.h * self.w)
        self.sig = [float(s) for s in self.sigmas]
        self.guidance = torch.full([1], GUIDANCE, device=model.device, dtype=torch.float32)
        self.txt_ids = torch.zeros(512, 3, device=model.device, dtype=self.tr.dtype)
        self.set_ref(ref_tok, ref_ids)

    def set_ref(self, tok, ids) -> int:
        self.ref_tok = tok.to(self.tr.dtype)
        self.ref_tok_ids = ids.reshape(-1, 3).float()
        return int(tok.shape[1])

    def t(self, s: int, dtype=torch.bfloat16) -> torch.Tensor:
        return self.timesteps[s].expand(1).to(dtype) / 1000

    def run(self, x, s: int, ids, prompt: Prompt, ref: bool = True, attn_kwargs: dict | None = None):
        """Transformer forward of the tokens x at ids, with the reference in the sequence (ref=False: without, e.g.
        with recorded reference K/V in attn_kwargs); returns every output token."""
        tr = self.tr
        ids = ids.reshape(-1, 3)
        hs, img_ids = x.to(tr.dtype), ids
        if ref:
            hs, img_ids = torch.cat([hs, self.ref_tok], dim=1), torch.cat([ids, self.ref_tok_ids], dim=0)
        return tr(hidden_states=hs, timestep=self.t(s, tr.dtype), guidance=self.guidance,
                  pooled_projections=prompt.pooled, encoder_hidden_states=prompt.pe, txt_ids=self.txt_ids,
                  img_ids=img_ids, joint_attention_kwargs=attn_kwargs, return_dict=False)[0]

    def fwd(self, x, s: int, prompt: Prompt, ids=None):
        ids = self.latent_ids if ids is None else ids
        return self.run(x, s, ids, prompt)[:, : x.shape[1]]

    def hidden(self, x, ids, prompt: Prompt, s: int = 0):
        """norm_out output (1, n, D) of the n tokens in x at ids (n, 3), before proj_out."""
        got = {}
        hook = self.tr.norm_out.register_forward_hook(lambda m, i, o: got.__setitem__("h", o))
        try:
            self.run(x, s, ids, prompt)
        finally:
            hook.remove()
        return got["h"][:, : x.shape[1]]

    def step(self, x, v, s: int):
        """FlowMatchEulerDiscreteScheduler.step: fp32 sample, cast to v's dtype."""
        return (x.to(torch.float32) + (self.sigmas[s + 1] - self.sigmas[s]) * v).to(v.dtype)

    def renoise(self, eps, s: int):
        return ((1 - self.sig[s]) * self.x_src + self.sig[s] * eps.float()).to(eps.dtype)


@torch.no_grad()
def sparse_execute(src, prompt: Prompt, eps: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """A token of effort k joins at step JOIN_STEP[k], started from the source renoised to that step; tokens not yet
    joined are absent from the forward, k = 0 tokens are the source latents. Binary maps: k = 4 tokens run all 28
    steps, the rest is copied from the source."""
    k = k.to(eps.device).long().reshape(-1)
    x = src.x_src.to(eps.dtype).clone()
    jt = torch.tensor(JOIN_STEP, device=k.device)[k]
    for s in range(NUM_STEPS):
        join = jt == s
        if join.any():
            x[:, join] = src.renoise(eps, s)[:, join]
        act = (jt <= s).nonzero().squeeze(1)
        if act.numel() == 0:
            continue
        xa = x[:, act]
        x[:, act] = src.step(xa, src.fwd(xa, s, prompt, ids=src.latent_ids[act]), s)
    zero = k == 0
    x[:, zero] = src.x_src.to(x.dtype)[:, zero]
    return x


def _sync() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


class RevelioPipeline:
    def __init__(self, pipe, weights_dir: str, merge: bool = False, max_images: int = 12, max_prompts: int = 64,
                 noise_gpu: str | None = None):
        """pipe: a diffusers ``FluxKontextPipeline`` of FLUX.1-Kontext-dev (on its device). weights_dir: config.json,
        predictor.safetensors, executor.safetensors. merge: see ``revelio.lora`` (default False: the LoRA branches at
        run time, ~41 GB of GPU memory, equal to the paper's results up to bf16 rounding; True: merged, as the paper's
        Kontext results ran: bitwise equal to them, ~52 GB, ~57 GB while loading, ~14% faster). noise_gpu: as
        ``revelio.klein``."""
        if noise_gpu is not None:
            from revelio.cuda_randn import GPUS
            assert noise_gpu in GPUS, f"noise_gpu {noise_gpu!r}: not in revelio.cuda_randn.GPUS"
        self.noise_gpu = noise_gpu
        with open(os.path.join(weights_dir, "config.json")) as f:
            self.config = cfg = json.load(f)
        assert cfg["model"] == "kontext" and cfg["num_steps"] == NUM_STEPS and cfg["guidance"] == GUIDANCE
        assert tuple(cfg["join_step"]) == JOIN_STEP
        self.pipe = pipe
        self.transformer = tr = pipe.transformer
        self.device = tr.device
        self.merge = merge
        pc, ec = cfg["predictor"], cfg["executor"]
        assert pc["head"] == "binary" and pc["ref"] == "pool2vae"
        assert ec["kv_cache"] == "refresh" and ec["ref"] == "mix2"
        self.refresh = tuple(ec["refresh_steps"])
        pred_lora, head_sd = load_lora(os.path.join(weights_dir, "predictor.safetensors"))
        exec_lora, _ = load_lora(os.path.join(weights_dir, "executor.safetensors"))
        self.loras = MergedLoRA(tr) if merge else UnmergedLoRA(tr)
        self.loras.add("predictor", pred_lora, pc["lora_alpha"] / pc["lora_rank"])
        self.loras.add("executor", exec_lora, ec["lora_alpha"] / ec["lora_rank"])
        if merge:
            self.loras.free_base()
            torch.cuda.empty_cache()
        dim = tr.config.num_attention_heads * tr.config.attention_head_dim
        self.head = EditMapHead(dim, int(pc["pred_scale"])).to(self.device)
        self.head.load_state_dict({k[len("head."):]: v for k, v in head_sd.items()})
        self.head.eval()
        self.thr = float(pc["thr"])
        self.autocast = {n: cfg[n]["autocast"] for n in ("predictor", "executor")}
        assert all(a in ("bf16", "none") for a in self.autocast.values()), self.autocast
        self.images: OrderedDict[str, Prepared] = OrderedDict()
        self.prompts: OrderedDict[str, Prompt] = OrderedDict()
        self.max_images, self.max_prompts = max_images, max_prompts

    @classmethod
    def from_pretrained(cls, weights: str, base: str | None = None, device: str = "cuda", merge: bool = False, **kw):
        """weights: a local directory or a Hugging Face repo id holding Revelio's Kontext weights. base: the
        FLUX.1-Kontext-dev repo (default: the one in config.json); it is gated, so log in to Hugging Face first."""
        from diffusers import FluxKontextPipeline
        wd = _weights_dir(weights)
        with open(os.path.join(wd, "config.json")) as f:
            base = base or json.load(f)["base_model"]
        pipe = FluxKontextPipeline.from_pretrained(base, torch_dtype=torch.bfloat16).to(device)
        pipe.set_progress_bar_config(disable=True)
        for m in (pipe.transformer, pipe.vae, pipe.text_encoder, pipe.text_encoder_2):
            m.requires_grad_(False)
            m.eval()
        return cls(pipe, wd, merge=merge, **kw)

    def _active(self, name: str):
        self.loras.use(name)
        if self.autocast[name] == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # ---- inputs -----------------------------------------------------------------------------------------------------
    def fit(self, img: Image.Image):
        """Resize (not crop) to the preferred Kontext resolution closest to the input's aspect ratio. Returns
        ((1,3,H,W) in [-1,1], src_rgb (H,W,3) uint8, H, W). Idempotent."""
        from diffusers.pipelines.flux.pipeline_flux_kontext import PREFERRED_KONTEXT_RESOLUTIONS
        pipe = self.pipe
        img = img.convert("RGB")
        ar = img.size[0] / img.size[1]
        _, w, h = min((abs(ar - w / h), w, h) for w, h in PREFERRED_KONTEXT_RESOLUTIONS)
        m = pipe.vae_scale_factor * 2
        W, H = w // m * m, h // m * m
        cond = pipe.image_processor.preprocess(pipe.image_processor.resize(img, H, W), H, W)
        src_rgb = ((cond[0].permute(1, 2, 0).float().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
        return cond, src_rgb, H, W

    def ids(self, h: int, w: int):
        """(latent_ids, image_ids) (h*w, 3) bf16, as FluxKontextPipeline.prepare_latents (reference: axis 0 = 1)."""
        lat = self.pipe._prepare_latent_image_ids(1, h, w, self.device, self.transformer.dtype)
        img = lat.clone()
        img[..., 0] = 1
        return lat, img

    @torch.no_grad()
    def encode_image(self, cond):
        """The pipeline's reference latents (VAE mode, shift / scale, packed): (1, N, 64) fp32 and the image ids."""
        pipe = self.pipe
        z = pipe._encode_vae_image(cond.to(self.device, self.transformer.dtype), None)
        c, lh, lw = z.shape[1:]
        return pipe._pack_latents(z, 1, c, lh, lw).float(), self.ids(lh // 2, lw // 2)[1]

    @torch.no_grad()
    def encode_text(self, text: str) -> Prompt:
        if text in self.prompts:
            self.prompts.move_to_end(text)
            return self.prompts[text]
        pe, pooled, _ = self.pipe.encode_prompt(prompt=text, prompt_2=None, device=self.device,
                                                max_sequence_length=512)
        self.prompts[text] = pr = Prompt(text, pe, pooled)
        while len(self.prompts) > self.max_prompts:
            self.prompts.popitem(last=False)
        return pr

    def noise(self, seed: int, H: int, W: int) -> torch.Tensor:
        """eps (1, N, 64) bf16 of the seed, as the Kontext pipeline draws it (on ``noise_gpu``'s type)."""
        from diffusers.utils.torch_utils import randn_tensor
        dtype = self.transformer.dtype
        c = self.transformer.config.in_channels // 4
        shape = (1, c, 2 * (H // 16), 2 * (W // 16))
        if self.noise_gpu is not None and self.noise_gpu != torch.cuda.get_device_name(self.device):
            from revelio.cuda_randn import randn_as
            lat = randn_as(self.noise_gpu, seed, shape, device=self.device).to(dtype)
        else:
            g = torch.Generator(device=self.device).manual_seed(int(seed))
            lat = randn_tensor(shape, generator=g, device=torch.device(self.device), dtype=dtype)
        return self.pipe._pack_latents(lat, 1, c, shape[2], shape[3])

    def schedule(self, image_seq_len: int):
        from diffusers.pipelines.flux.pipeline_flux_kontext import calculate_shift, retrieve_timesteps
        cfg = self.pipe.scheduler.config
        mu = calculate_shift(image_seq_len, cfg.get("base_image_seq_len", 256), cfg.get("max_image_seq_len", 4096),
                             cfg.get("base_shift", 0.5), cfg.get("max_shift", 1.15))
        timesteps, _ = retrieve_timesteps(self.pipe.scheduler, NUM_STEPS, self.device,
                                          sigmas=np.linspace(1.0, 1 / NUM_STEPS, NUM_STEPS), mu=mu)
        return timesteps.clone(), self.pipe.scheduler.sigmas.clone()

    @torch.no_grad()
    def prepare(self, img: Image.Image, key: str | None = None) -> Prepared:
        key = key or image_key(img)
        if key in self.images:
            self.images.move_to_end(key)
            return self.images[key]
        cond, src_rgb, H, W = self.fit(img)
        x_src, ref_ids = self.encode_image(cond)
        x_half = vae_half(self, src_rgb, H // 16, W // 16)
        self.images[key] = p = Prepared(key, cond, src_rgb, H, W, x_src, ref_ids, x_half)
        while len(self.images) > self.max_images:
            self.images.popitem(last=False)
        return p

    # ---- stages -----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, p: Prepared, text: str, seed: int) -> np.ndarray:
        """The edit map (h*w,) uint8 in {0, 4} for this instruction and seed."""
        prompt = self.encode_text(text)
        src = Source(self, p, p.x_half, half_ids(p.ref_ids, p.h, p.w))
        eps = self.noise(seed, p.H, p.W)
        s = self.head.scale
        with self._active("predictor"):
            x, ids = pool_tokens(eps, src.latent_ids, p.h, p.w, s)
            hid = src.hidden(x.to(self.transformer.dtype), ids[0], prompt)
            with torch.autocast("cuda", enabled=False):      # the head in fp32
                logits = unshuffle(self.head(hid.float()), p.h, p.w, s)
        return decode_map(logits, self.thr)[0].cpu().numpy().astype(np.uint8)

    @torch.no_grad()
    def execute(self, p: Prepared, text: str, seed: int, k: np.ndarray) -> np.ndarray:
        """The edit (H, W, 3) uint8 of the tokens with k > 0 (any map in 0..4, e.g. one drawn by the user; levels 1..3
        join late, at step 26)."""
        prompt = self.encode_text(text)
        src = Source(self, p, p.x_half, half_ids(p.ref_ids, p.h, p.w))
        eps = self.noise(seed, p.H, p.W)
        kt = torch.as_tensor(np.asarray(k, np.uint8).reshape(-1), device=eps.device)
        assert kt.numel() == p.h * p.w, f"map has {kt.numel()} tokens, the image {p.h} x {p.w}"
        assert int(kt.max()) <= 4, "map values must be in 0..4"
        src.set_ref(*mix_ref(p.x_src, p.ref_ids, p.x_half, kt, p.h, p.w))
        with self._active("executor"):
            x = sparse_execute(RefreshSource(src, self.refresh), prompt, eps, kt)
        return self.decode(x, p.H, p.W)

    @torch.no_grad()
    def decode(self, x, H: int, W: int) -> np.ndarray:
        pipe = self.pipe
        z = pipe._unpack_latents(x.to(pipe.vae.dtype), H, W, pipe.vae_scale_factor)
        z = z / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
        img = pipe.vae.decode(z, return_dict=False)[0]
        return np.array(pipe.image_processor.postprocess(img, output_type="pil")[0])

    def __call__(self, image: Image.Image, text: str, seed: int = 0, k: np.ndarray | None = None) -> EditResult:
        """Predict the map (unless k is given) and run the edit."""
        t0 = _sync()
        p = self.prepare(image)
        t1 = _sync()
        if k is None:
            k = self.predict(p, text, seed)
        t2 = _sync()
        edit = self.execute(p, text, seed, k)
        t3 = _sync()
        return EditResult(np.asarray(k, np.uint8).reshape(-1), edit, p.src_rgb, p.h, p.w,
                          {"prepare": t1 - t0, "predict": t2 - t1, "execute": t3 - t2})
