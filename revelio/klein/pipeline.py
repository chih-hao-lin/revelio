"""Revelio on FLUX.2-klein-9B: (image, instruction, seed) -> edit map -> sparse edit.

    pipe = RevelioPipeline.from_pretrained("<weights dir or HF repo>")
    out = pipe(Image.open("in.jpg"), "make the car red", seed=0)      # out.k: the edit map, out.edit: the result

Steps, each also callable on its own (the interactive demo shows the map before the edit and lets users redraw it):

    prepare(image)                fit to <= 1 MP (crop to 16 px), VAE-encode it and its half-resolution copy  (cached)
    predict(prep, text, seed)     -> k (h*w,) uint8 in {0, 4}: one forward of the predictor LoRA on the seed's noise,
                                  against the half-resolution reference
    execute(prep, text, seed, k)  -> edit RGB: the sparse editor LoRA, 4 steps on the tokens with k > 0, against the
                                  mixed reference (full resolution near the edit, half resolution elsewhere), the
                                  reference K/V recorded at the first step and reused

Multi-turn (as the paper's multi-turn results): pass the previous result's output latents with its decoded frame,
``pipe(Image.fromarray(r.edit), text, seed, latents=r.latents)``. The latents are the next turn's source as they are (no
VAE round trip, which drifts the colours over many turns); only the half-resolution reference is re-encoded from the
decoded frame.

Any map works in ``execute``, e.g. one the user drew. Not thread safe (shared caches, one LoRA active at a time):
run one call at a time. Seeds: torch's CUDA ``randn`` differs between GPU types, so a
seed gives a different noise (and edit) on another GPU type; on the same type the results are deterministic.
``noise_gpu="NVIDIA RTX PRO 6000 Blackwell Server Edition"`` draws that GPU's noise on any GPU (``revelio.cuda_randn``):
the paper's seeds then start from the paper's noise.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from revelio.klein.dit import RefKVSource
from revelio.klein.executor import NUM_STEPS, sparse_execute
from revelio.klein.mixref import half_ids, mix_ref, vae_half
from revelio.klein.predictor import EditMapHead, decode_map, predict_logits
from revelio.lora import MergedLoRA, UnmergedLoRA, load_lora

MAX_AREA = 1024 * 1024


@dataclass
class Prompt:
    text: str
    pe: torch.Tensor           # (1, 512, 12288)
    txt_ids: torch.Tensor


@dataclass
class Prepared:
    key: str
    cond: torch.Tensor         # (1, 3, H, W) in [-1, 1]
    src_rgb: np.ndarray        # (H, W, 3) uint8: the input as the model sees it
    H: int
    W: int
    x_src: torch.Tensor        # (1, N, 128) fp32 latents
    ref_ids: torch.Tensor      # (1, N, 4)
    x_half: torch.Tensor       # (1, B, 128) fp32 latents of the half-resolution source

    @property
    def h(self):
        return self.H // 16

    @property
    def w(self):
        return self.W // 16


@dataclass
class EditResult:
    k: np.ndarray              # (h*w,) uint8 edit map on the 16 px token grid
    edit: np.ndarray           # (H, W, 3) uint8
    src_rgb: np.ndarray        # (H, W, 3) uint8
    h: int
    w: int
    times: dict = field(default_factory=dict)
    latents: torch.Tensor | None = None   # (1, N, 128) bf16 output latents: the next turn's source (multi-turn)


class Source:
    """One edit's state: the source latents, the noise grid, the schedule and the reference token set."""

    def __init__(self, model: "RevelioPipeline", p: Prepared, ref_tok, ref_ids):
        self.tr = model.transformer
        self.model = model
        self.x_src = p.x_src.float()
        self.H, self.W, self.h, self.w = p.H, p.W, p.h, p.w
        eps0, self.latent_ids = model.noise(0, p.H, p.W)
        self.timesteps, self.sigmas = model.schedule(eps0.shape[1])
        self.sig = [float(s) for s in self.sigmas]
        self.set_ref(ref_tok, ref_ids)

    def set_ref(self, tok, ids) -> int:
        self.ref_tok = tok.to(self.tr.dtype)
        self.ref_tok_ids = ids
        return int(tok.shape[1])

    def noise(self, seed: int):
        return self.model.noise(seed, self.H, self.W)[0]

    def t(self, s: int, dtype=torch.bfloat16) -> torch.Tensor:
        """Model timestep for step s, rounded like the pipeline: bf16 first, then / 1000."""
        return self.timesteps[s].expand(1).to(dtype) / 1000

    def step(self, x, v, s: int):
        """FlowMatchEulerDiscreteScheduler.step: fp32 sample, cast to v's dtype."""
        return (x.to(torch.float32) + (self.sigmas[s + 1] - self.sigmas[s]) * v).to(v.dtype)

    def renoise(self, eps, s: int):
        return ((1 - self.sig[s]) * self.x_src + self.sig[s] * eps.float()).to(eps.dtype)


def _sync() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def image_key(img: Image.Image) -> str:
    a = np.asarray(img.convert("RGB"))
    return hashlib.sha1(a.tobytes() + str(a.shape).encode()).hexdigest()[:16]


def _weights_dir(weights: str) -> str:
    if os.path.isdir(weights):
        return weights
    from huggingface_hub import snapshot_download
    return snapshot_download(weights, allow_patterns=["*.json", "*.safetensors"])


class RevelioPipeline:
    def __init__(self, pipe, weights_dir: str, merge: bool = False, max_images: int = 12, max_prompts: int = 64,
                 noise_gpu: str | None = None):
        """pipe: a diffusers ``Flux2KleinPipeline`` of FLUX.2-klein-9B (on its device). weights_dir: config.json,
        predictor.safetensors, executor.safetensors. merge: see ``revelio.lora`` (default False: bitwise equal to the
        paper's results, ~42 GB of GPU memory at 1 MP; True: ~3% faster end to end, ~54 GB, ~60 GB while loading).
        noise_gpu: the name (torch.cuda.get_device_name) of the GPU type whose seed noise to draw, a key of
        ``revelio.cuda_randn.GPUS``; None = this GPU's own."""
        if noise_gpu is not None:
            from revelio.cuda_randn import GPUS
            assert noise_gpu in GPUS, f"noise_gpu {noise_gpu!r}: not in revelio.cuda_randn.GPUS"
        self.noise_gpu = noise_gpu
        with open(os.path.join(weights_dir, "config.json")) as f:
            self.config = cfg = json.load(f)
        assert cfg["num_steps"] == NUM_STEPS
        self.pipe = pipe
        self.transformer = tr = pipe.transformer
        self.device = tr.device
        self.merge = merge
        pc, ec = cfg["predictor"], cfg["executor"]
        assert pc["head"] == "binary" and pc["ref"] == "pool2vae" and ec["kv_cache"] == "ref" and ec["ref"] == "mix2"
        pred_lora, head_sd = load_lora(os.path.join(weights_dir, "predictor.safetensors"))
        exec_lora, _ = load_lora(os.path.join(weights_dir, "executor.safetensors"))
        self.loras = MergedLoRA(tr) if merge else UnmergedLoRA(tr)
        self.loras.add("predictor", pred_lora, pc["lora_alpha"] / pc["lora_rank"])
        self.loras.add("executor", exec_lora, ec["lora_alpha"] / ec["lora_rank"])
        if merge:
            self.loras.free_base()
            torch.cuda.empty_cache()     # the base weights and the merge's fp32 temporaries
        dim = tr.config.num_attention_heads * tr.config.attention_head_dim
        self.head = EditMapHead(dim, int(pc["pred_scale"])).to(self.device)
        self.head.load_state_dict({k[len("head."):]: v for k, v in head_sd.items()})
        self.head.eval()
        self.thr = float(pc["thr"])
        # each LoRA's forward precision, as in its training: the predictor under bf16 autocast, the sparse editor in plain
        # bf16
        self.autocast = {n: cfg[n]["autocast"] for n in ("predictor", "executor")}
        assert all(a in ("bf16", "none") for a in self.autocast.values()), self.autocast
        self.images: OrderedDict[str, Prepared] = OrderedDict()
        self.prompts: OrderedDict[str, Prompt] = OrderedDict()
        self.max_images, self.max_prompts = max_images, max_prompts

    @classmethod
    def from_pretrained(cls, weights: str, base: str | None = None, device: str = "cuda", merge: bool = False, **kw):
        """weights: a local directory or a Hugging Face repo id holding Revelio's weights. base: the FLUX.2-klein-9B
        repo (default: the one in config.json); it is gated, so log in to Hugging Face first. Weights of another base
        model (config.json "model": "kontext", "editanything") load that model's pipeline (``revelio.kontext``,
        ``revelio.video``). merge: see ``__init__``."""
        wd = _weights_dir(weights)
        with open(os.path.join(wd, "config.json")) as f:
            cfg = json.load(f)
        if cfg.get("model", "klein") == "kontext":
            from revelio.kontext import RevelioPipeline as KontextPipeline
            return KontextPipeline.from_pretrained(wd, base, device, merge, **kw)
        if cfg.get("model") == "editanything":
            from revelio.video import RevelioVideoPipeline
            return RevelioVideoPipeline.from_pretrained(wd, device, merge, **kw)
        from diffusers import Flux2KleinPipeline
        base = base or cfg["base_model"]
        pipe = Flux2KleinPipeline.from_pretrained(base, torch_dtype=torch.bfloat16).to(device)
        assert pipe.config.is_distilled, f"{base}: expected the distilled (4-step) klein-9B"
        pipe.set_progress_bar_config(disable=True)
        for m in (pipe.transformer, pipe.vae, pipe.text_encoder):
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
        """Resize to <= 1 MP and crop to a multiple of 16 px. Returns ((1,3,H,W) in [-1,1], src_rgb (H,W,3) uint8, H,
        W). Idempotent: fitting the returned src_rgb again gives the same image."""
        pipe = self.pipe
        img = img.convert("RGB")
        w0, h0 = img.size
        if w0 * h0 > MAX_AREA:
            img = pipe.image_processor._resize_to_target_area(img, MAX_AREA)
        w, h = img.size
        m = pipe.vae_scale_factor * 2
        w, h = (w // m) * m, (h // m) * m
        cond = pipe.image_processor.preprocess(img, height=h, width=w, resize_mode="crop")
        src_rgb = ((cond[0].permute(1, 2, 0).float().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
        return cond, src_rgb, h, w

    @torch.no_grad()
    def encode_image(self, cond):
        x, ids = self.pipe.prepare_image_latents([cond], 1, None, self.device, self.pipe.vae.dtype)
        return x.float(), ids

    @torch.no_grad()
    def encode_text(self, text: str) -> Prompt:
        if text in self.prompts:
            self.prompts.move_to_end(text)
            return self.prompts[text]
        pe, tid = self.pipe.encode_prompt(prompt=text, device=self.device)
        self.prompts[text] = pr = Prompt(text, pe, tid)
        while len(self.prompts) > self.max_prompts:
            self.prompts.popitem(last=False)
        return pr

    def noise(self, seed: int, H: int, W: int):
        """(eps (1, N, 128) bf16, latent ids) of the seed, as the klein pipeline draws it (on ``noise_gpu``'s type)."""
        latents = None
        if self.noise_gpu is not None and self.noise_gpu != torch.cuda.get_device_name(self.device):
            from revelio.cuda_randn import randn_as
            shape = (1, self.transformer.config.in_channels, int(H) // 16, int(W) // 16)   # prepare_latents' randn
            latents = randn_as(self.noise_gpu, seed, shape, device=self.device)
        return self.pipe.prepare_latents(   # given latents: cast to bf16, ids, pack (as after its own randn)
            batch_size=1, num_latents_channels=self.transformer.config.in_channels // 4, height=H, width=W,
            dtype=torch.bfloat16, device=self.device,
            generator=torch.Generator(device=self.device).manual_seed(int(seed)), latents=latents)

    def schedule(self, image_seq_len: int):
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
        mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=NUM_STEPS)
        timesteps, _ = retrieve_timesteps(self.pipe.scheduler, NUM_STEPS, self.device,
                                          sigmas=np.linspace(1.0, 1 / NUM_STEPS, NUM_STEPS), mu=mu)
        return timesteps.clone(), self.pipe.scheduler.sigmas.clone()

    @torch.no_grad()
    def prepare(self, img: Image.Image, key: str | None = None, latents: torch.Tensor | None = None) -> Prepared:
        """latents: the source latents (1, N, 128) to use instead of the image's VAE encoding: multi-turn, the previous
        result's ``EditResult.latents``, with img its decoded frame (the half-resolution reference is encoded from it)."""
        key = key or image_key(img)
        if latents is not None:   # the decoded frame is a function of the latents: its key names them
            key += ":latents"
        if key in self.images:
            self.images.move_to_end(key)
            return self.images[key]
        cond, src_rgb, H, W = self.fit(img)
        if latents is None:
            x_src, ref_ids = self.encode_image(cond)
        else:
            h, w = H // 16, W // 16
            x_src = torch.as_tensor(latents).to(self.device).float().reshape(1, h * w, -1)
            ref_ids = self.pipe._prepare_image_ids([torch.empty(1, x_src.shape[-1], h, w)]).to(self.device)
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
        eps = src.noise(seed)
        with self._active("predictor"):
            logits = predict_logits(self.transformer, self.head, src, prompt, eps)
        return decode_map(logits, self.thr)[0].cpu().numpy().astype(np.uint8)

    @torch.no_grad()
    def execute(self, p: Prepared, text: str, seed: int, k: np.ndarray, return_latents: bool = False):
        """The edit (H, W, 3) uint8 of the tokens with k > 0 (any map in 0..4, e.g. one drawn by the user);
        return_latents: (edit, output latents (1, N, 128) bf16), the next turn's source (``prepare(latents=)``)."""
        prompt = self.encode_text(text)
        src = Source(self, p, p.x_half, half_ids(p.ref_ids, p.h, p.w))
        eps = src.noise(seed)
        kt = torch.as_tensor(np.asarray(k, np.uint8).reshape(-1), device=eps.device)
        assert kt.numel() == p.h * p.w, f"map has {kt.numel()} tokens, the image {p.h} x {p.w}"
        assert int(kt.max()) <= NUM_STEPS, "map values must be in 0..4"
        src.set_ref(*mix_ref(p.x_src, p.ref_ids, p.x_half, kt, p.h, p.w))
        with self._active("executor"):
            x = sparse_execute(RefKVSource(src), prompt, eps, kt)
        edit = self.decode(x, src.latent_ids)
        return (edit, x) if return_latents else edit

    @torch.no_grad()
    def decode(self, x, latent_ids) -> np.ndarray:
        pipe = self.pipe
        z = pipe._unpack_latents_with_ids(x.to(pipe.vae.dtype), latent_ids)
        mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(z.device, z.dtype)
        std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(z.device,
                                                                                                         z.dtype)
        z = pipe._unpatchify_latents(z * std + mean)
        img = pipe.vae.decode(z, return_dict=False)[0]
        return np.array(pipe.image_processor.postprocess(img, output_type="pil")[0])

    def __call__(self, image: Image.Image, text: str, seed: int = 0, k: np.ndarray | None = None,
                 latents: torch.Tensor | None = None) -> EditResult:
        """Predict the map (unless k is given) and run the edit. latents: multi-turn, the previous result's latents
        (image = its decoded frame, ``Image.fromarray(r.edit)``)."""
        t0 = _sync()
        p = self.prepare(image, latents=latents)
        t1 = _sync()
        if k is None:
            k = self.predict(p, text, seed)
        t2 = _sync()
        edit, x = self.execute(p, text, seed, k, return_latents=True)
        t3 = _sync()
        return EditResult(np.asarray(k, np.uint8).reshape(-1), edit, p.src_rgb, p.h, p.w,
                          {"prepare": t1 - t0, "predict": t2 - t1, "execute": t3 - t2}, x)


def map_overlay(src_rgb: np.ndarray, k: np.ndarray, color=(255, 140, 0), alpha: float = 0.65, dim: float = 0.45):
    """The edit map as in the paper: the image in grey (x dim), tinted orange where k > 0."""
    src = np.asarray(src_rgb, np.float32)
    H, W = src.shape[:2]
    on = np.kron(np.asarray(k).reshape(H // 16, W // 16) > 0, np.ones((16, 16), bool))[..., None]
    v = src.mean(-1, keepdims=True).repeat(3, -1) * dim
    v = np.where(on, v * (1 - alpha) + np.float32(color) * alpha, v)
    return v.round().clip(0, 255).astype(np.uint8)
