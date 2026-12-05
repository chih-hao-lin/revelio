"""The EditAnything v2 editor on LTX-2.5 (the official ``ltx-pipelines`` ICLoraPipeline), set up as the paper's runs.

One IC-LoRA stage at the clip's own size (704 x 384 x 73, 24 fps): the distilled transformer's 8-step schedule, CFG 1,
the EditAnything LoRA at strength 1, the source clip as the reference video at strength 1. The recipe:

- the transformer is cast to fp8 on load and the EditAnything LoRA is fused into it with round-to-nearest
  (``set_lora_fuse("nearest")``; LTX's default on sm_89+ GPUs is stochastic rounding, which moves edits);
- the seed's noise is drawn by a CPU generator (``install_cpu_noise``), so a (prompt, seed) is the same edit on any
  GPU, up to GPU arithmetic;
- one transformer stays resident (``Editor.resident``): the pipeline's own runs use it instead of building theirs,
  with a denoising loop of ours (``Editor.loop``) in place of LTX's Euler loop.

These patch LTX classes process-wide (``GaussianNoiser._sample_noise``, ``ltx_pipelines.ic_lora.denoise_chunks``, the
fp8 rounding choice): do not run other LTX pipelines in the same process.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

_LOOP: list = [None]       # the denoising loop of the current run (None: LTX's own)
_NO_PROMPT = "<revelio: no prompt>"


def _zero_contexts():
    return torch.zeros(1, 1024, 4096, dtype=torch.bfloat16), torch.zeros(1, 1024, 2048, dtype=torch.bfloat16)


class _Abort(Exception):
    """Raised by a capture loop once it has the step-0 state: skips denoising and decoding."""


def set_lora_fuse(mode: str = "nearest") -> None:
    """Rounding of the fp8-cast LoRA merge (bf16 delta + fp8 weight -> fp8): "nearest" (the paper's runs, any GPU) or
    LTX's "auto" (stochastic rounding on sm_89+)."""
    import ltx_core.quantization.fp8_cast as fc
    if not hasattr(fc, "_use_triton_fp8_kernel_auto"):
        fc._use_triton_fp8_kernel_auto = fc._use_triton_fp8_kernel
    fc._use_triton_fp8_kernel = {"nearest": lambda device: False, "auto": fc._use_triton_fp8_kernel_auto}[mode]


def install_cpu_noise() -> None:
    """GaussianNoiser draws from a CPU generator seeded with the run's seed: one stream per run, the video state
    (output + reference tokens) first, then the audio state."""
    from ltx_core.components.noisers import GaussianNoiser

    def sample_noise(self, latent_state):
        if not hasattr(self, "_cpu"):
            self._cpu = torch.Generator("cpu").manual_seed(self.generator.initial_seed())
        x = latent_state.latent
        return torch.randn(*x.shape, generator=self._cpu, dtype=torch.float32).to(x.device, x.dtype)

    GaussianNoiser._sample_noise = sample_noise


def _install_loop() -> None:
    import ltx_pipelines.ic_lora as icl
    if getattr(icl.denoise_chunks, "_revelio", False):
        return
    orig = icl.denoise_chunks

    def denoise_chunks(*a, **k):
        if _LOOP[0] is not None:
            k["loop"] = _LOOP[0]
        return orig(*a, **k)

    denoise_chunks._revelio = True
    icl.denoise_chunks = denoise_chunks


def build_pipeline(files: dict[str, str], lora_path: str, device: str = "cuda"):
    """ICLoraPipeline of the recipe. files: local paths of the LTX-2.5 checkpoints (transformer, text_encoder,
    video_vae, audio_vae)."""
    from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
    from ltx_pipelines.ic_lora import ICLoraPipeline, ICLoraStageConfig
    from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.quantization_factory import QuantizationKind
    from ltx_pipelines.utils.types import OffloadMode

    set_lora_fuse("nearest")
    install_cpu_noise()
    _install_loop()
    paths = ModelPaths.from_split(transformer_path=files["transformer"], text_encoder_path=files["text_encoder"],
                                  video_vae_path=files["video_vae"], audio_vae_path=files["audio_vae"])
    pipe = ICLoraPipeline(
        model_paths=paths,
        spatial_upsampler_path="unused",      # one stage at full size: the 2x upsampler is never built
        loras=[LoraPathStrengthAndSDOps(lora_path, 1.0, LTXV_LORA_COMFY_RENAMING_MAP)],
        device=torch.device(device),
        quantization=QuantizationKind("fp8-cast").to_policy(checkpoint_path=files["transformer"]),
        offload_mode=OffloadMode.NONE,
        stages=(ICLoraStageConfig(resolution_divisor=1, apply_ic_lora=True, sigmas=tuple(DISTILLED_SIGMA_VALUES)),))
    pipe.revelio_model_paths = paths
    return pipe


class Editor:
    """The pipeline with one resident transformer (``x0``: LTX's X0Model, ``model``: its LTXModel) and cached prompt
    contexts. ``capture`` returns a run's step-0 state without denoising; ``decode`` runs the pipeline with its
    denoising replaced by a given final latent (VAE encode of the clip, VAE decode)."""

    W, H, T, FPS = 704, 384, 73, 24.0

    def __init__(self, pipe, max_prompts: int = 64, text_encoder: str = "auto"):
        """text_encoder: where the 12B Gemma text encoder runs for a new prompt: "gpu" (built on the GPU for the call,
        ~26 GB more GPU memory while it runs), "cpu" (streamed layer by layer from pinned CPU memory: ~2 GB of GPU
        memory, ~7 s per new prompt, the same contexts bitwise) or "auto" ("cpu" on GPUs with less than 60 GB)."""
        from ltx_pipelines.utils.blocks.diffusion_stage import DiffusionStage
        from ltx_pipelines.utils.blocks.prompt_encoder import PromptEncoder
        from ltx_pipelines.utils.types import OffloadMode

        self.pipe, self.device = pipe, pipe.device
        stage = pipe._diffusion_stage.with_loras(pipe._loras)
        self.x0 = stage._build_transformer()
        self.x0.requires_grad_(False).eval()
        self.model = self.x0.velocity_model
        self._stage_cls, self._orig_ctx = DiffusionStage, DiffusionStage._transformer_ctx
        if text_encoder == "auto":
            text_encoder = "cpu" if torch.cuda.get_device_properties(self.device).total_memory < 60e9 else "gpu"
        assert text_encoder in ("gpu", "cpu"), text_encoder
        self.text_encoder = text_encoder
        self._encoder = pipe.prompt_encoder if text_encoder == "gpu" else PromptEncoder(
            pipe.revelio_model_paths, torch.bfloat16, self.device, offload_mode=OffloadMode.CPU)
        self.ctx: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}     # prompt -> (video, audio) contexts, on CPU
        self.max_prompts = max_prompts
        pipe.prompt_encoder = _CachedPrompts(self)

    @contextlib.contextmanager
    def resident(self, loop=None):
        """Pipeline calls inside use the resident transformer and ``loop`` as the denoising loop."""
        x0 = self.x0
        self._stage_cls._transformer_ctx = lambda _self, **_kw: contextlib.nullcontext(x0)
        prev, _LOOP[0] = _LOOP[0], loop
        try:
            yield
        finally:
            self._stage_cls._transformer_ctx = self._orig_ctx
            _LOOP[0] = prev

    @torch.no_grad()
    def bf16_weights(self) -> int:
        """Keep the fp8-cast Linears' weights resident in bf16 (+~22 GB of GPU memory): their forward upcasts with
        ``weight.to(bf16)``, which is exact, so results are bitwise unchanged; it saves the per-call upcast (~40% of a
        small sparse forward). Returns the number of layers."""
        from ltx_core.quantization.fp8_cast import Fp8CastLinear
        n = 0
        for m in self.model.modules():
            if isinstance(m, Fp8CastLinear):
                m.weight = torch.nn.Parameter(m.weight.data.to(torch.bfloat16), requires_grad=False)
                if m.bias is not None:
                    m.bias = torch.nn.Parameter(m.bias.data.to(torch.bfloat16), requires_grad=False)
                m.__class__ = torch.nn.Linear
                n += 1
        torch.cuda.empty_cache()
        return n

    # ---- prompts ------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Gemma -> embeddings processor (the pipeline's PromptEncoder, which builds the text encoder for the call
        and frees it after): (video (1, 1024, 4096), audio (1, 1024, 2048)) bf16 on the CPU, cached per prompt."""
        if prompt in self.ctx:
            self.ctx[prompt] = self.ctx.pop(prompt)                       # most recently used last
            return self.ctx[prompt]
        (out,) = self._encoder([prompt])
        v, a = out.video_encoding.cpu(), out.audio_encoding.cpu()
        del out
        torch.cuda.empty_cache()
        self.ctx[prompt] = (v, a)
        while len(self.ctx) > self.max_prompts:
            self.ctx.pop(next(iter(self.ctx)))
        return v, a

    # ---- pipeline runs ------------------------------------------------------------------------------------------
    def _stream(self, clip: str, seed: int):
        """A pipeline run on ``clip`` without a prompt: the loops here never read the contexts (zeros)."""
        chunks, _, _ = self.pipe.stream_chunks(prompt=_NO_PROMPT, seed=seed, height=self.H, width=self.W,
                                               num_frames=self.T, frame_rate=self.FPS, images=[],
                                               video_conditioning=[(clip, 1.0)])
        return chunks

    @torch.no_grad()
    def capture(self, clip: str, seed: int = 0) -> dict:
        """The step-0 state of a run: video / audio LatentState (with the seed's noise) and sigmas."""
        job = {}

        def loop(sigmas, video_state, audio_state, transformer, denoiser, v_context=None, a_context=None):
            job.update(video=video_state, audio=audio_state, sigmas=sigmas)
            raise _Abort

        try:
            with self.resident(loop):
                for _ in self._stream(clip, seed):
                    pass
        except _Abort:
            pass
        return job

    @torch.no_grad()
    def decode(self, clip: str, seed: int, zout: torch.Tensor) -> np.ndarray:
        """uint8 frames (T, H, W, 3) of a final output latent zout (N, C). The seed seeds the pipeline's generator,
        as in the edit's own run."""
        from ltx_pipelines.utils.types import VideoAudio

        def loop(sigmas, video_state, audio_state, transformer, denoiser, v_context=None, a_context=None):
            lat = video_state.latent.clone()
            n = lat.shape[1] // 2
            lat[0, :n] = zout.to(lat.device, lat.dtype)
            return VideoAudio(replace(video_state, latent=lat), audio_state)

        with self.resident(loop):
            fr = torch.cat([s.video.detach().cpu() for s in self._stream(clip, seed)])
        fr = fr if fr.dtype == torch.uint8 else (fr.float() * 255).round().clamp(0, 255).to(torch.uint8)
        return fr.numpy()


class _CachedPrompts:
    """Stands in for the pipeline's PromptEncoder: contexts from ``Editor.encode`` (cached)."""

    def __init__(self, ed: Editor):
        self.ed = ed

    def __call__(self, prompts, **_kw):
        out = []
        for p in prompts:
            v, a = _zero_contexts() if p == _NO_PROMPT else self.ed.encode(p)
            out.append(SimpleNamespace(video_encoding=v.to(self.ed.device), audio_encoding=a.to(self.ed.device),
                                       attention_mask=None))
        return out
