"""Revelio on EditAnything v2 (LTX-2.5 22B distilled + the EditAnything IC-LoRA, 8 steps): video editing.

    from revelio import RevelioPipeline
    pipe = RevelioPipeline.from_pretrained("chih-hao-lin/revelio-ltx2-editanything")
    out = pipe("input.mp4", "Add an elephant walking along the road.", seed=0)
    out.save("edit.mp4"); out.save_map("map.mp4")

Clips are edited at 704 x 384, 73 frames (24 fps), as the LoRAs were trained: ``prepare`` takes the clip's first 3 s
at 24 fps (another frame rate: the nearest frame in time), resizes them to cover 704 x 384 and crops the centre (a
portrait clip: its middle band). The edit map is a binary grid of latent tokens,
(10, 12, 22) = (latent frames, rows, columns): a token covers 32 x 32 px; latent frame 0 covers frame 0 and latent
frame t > 0 covers frames 8t - 7 .. 8t.

Two LoRAs on the one resident transformer, switched per stage:
    predict   one step-0 forward (sigma 1) with the predictor's LoRA (bf16 autocast), its head on the output tokens'
              final hidden states -> P(k > 0) per token; the map is P > thr (0.5);
    execute   the sparse editor (its LoRA, plain bf16) on the map's tokens for 8 steps, reference K/V recorded at
              step 0 (``revelio.video.sparse``); every other token keeps the source latent. An empty map returns the
              source.
Audio: EditAnything denoises a 76-token audio latent jointly (no source audio); the result is video only.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from revelio.klein.predictor import EditMapHead
from revelio.lora import MergedLoRA, UnmergedLoRA, load_lora
from revelio.video.ltx import Editor, build_pipeline
from revelio.video.sparse import KVCtx, install, sub_state, use_ctx

GRID = (10, 12, 22)        # latent frames x rows x columns of a 704 x 384 x 73 clip
W, H, T, FPS = Editor.W, Editor.H, Editor.T, Editor.FPS


def token_frames(n_frames: int = T) -> np.ndarray:
    """Latent frame of each pixel frame: the causal VAE's first latent frame is frame 0, then 8 frames each."""
    f = np.arange(n_frames)
    return np.where(f == 0, 0, (f - 1) // 8 + 1)


def mask_to_tokens(mask: np.ndarray) -> np.ndarray:
    """A pixel mask (T, 384, 704) or (384, 704) (all frames) -> the token grid GRID, True where any pixel is set."""
    m = np.asarray(mask).astype(bool)
    if m.ndim == 2:
        m = np.broadcast_to(m, (T, *m.shape))
    assert m.shape == (T, H, W), f"mask shape {m.shape}, expected ({T}, {H}, {W}) or ({H}, {W})"
    g = m.reshape(T, GRID[1], 32, GRID[2], 32).any((2, 4))
    out = np.zeros(GRID, bool)
    for f, t in enumerate(token_frames()):
        out[t] |= g[f]
    return out


def map_video(src: np.ndarray, mask: np.ndarray, color=(255, 140, 0), alpha: float = 0.65, dim: float = 0.45):
    """The edit map as in the paper: the clip in grey (x dim), tinted orange on the map's tokens. src (T, H, W, 3),
    mask GRID bool -> uint8 (T, H, W, 3)."""
    on = np.asarray(mask, bool).reshape(GRID)[token_frames(len(src))].repeat(32, 1).repeat(32, 2)[..., None]
    v = src.astype(np.float32).mean(-1, keepdims=True).repeat(3, -1) * dim
    v = np.where(on, v * (1 - alpha) + np.float32(color) * alpha, v)
    return v.round().clip(0, 255).astype(np.uint8)


def frame_indices(n: int, fps: float | None = None) -> np.ndarray:
    """The frames of an n-frame clip at ``fps`` that make the 73 edited frames at 24 fps: the nearest in time (the first
    73 at 24 fps or fps None). Raises ValueError for a clip shorter than that (3 s)."""
    r = 1.0 if fps is None or abs(fps - FPS) < 1e-3 else fps / FPS
    idx = np.floor(np.arange(T) * r + 0.5).astype(int)
    if idx[-1] >= n:
        at = f" ({n / fps:.1f} s at {fps:g} fps)" if fps else ""
        raise ValueError(f"Revelio's video model edits {T} frames at {FPS:g} fps ({(T - 1) / FPS:g} s); this clip has "
                         f"{n} frames{at}")
    return idx


def video_fps(path: str) -> float:
    import av
    with av.open(str(path)) as c:
        return float(c.streams.video[0].average_rate)


def read_video(path: str, n: int | None = None) -> tuple[np.ndarray, float]:
    """-> uint8 (T, H, W, 3), fps."""
    import av
    with av.open(str(path)) as c:
        fps = float(c.streams.video[0].average_rate)
        frames = []
        for f in c.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24"))
            if n is not None and len(frames) >= n:
                break
    return np.stack(frames), fps


def write_video(path: str, frames: np.ndarray, fps: float = FPS, crf: int = 12, lossless: bool = False):
    """frames uint8 (T, H, W, 3) -> H.264 yuv420p; lossless: RGB H.264 (libx264rgb, qp 0), which decodes back to these
    exact frames (``read_video``, and LTX's own reader: PyAV's RGB conversion of an RGB stream is the identity)."""
    import av
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264rgb" if lossless else "libx264", rate=round(fps))
        s.width, s.height, s.pix_fmt = frames.shape[2], frames.shape[1], "rgb24" if lossless else "yuv420p"
        s.options = ({"qp": "0", "preset": "veryfast", "threads": "8"} if lossless else
                     {"crf": str(crf), "preset": "medium", "threads": "8"})
        for fr in frames:
            c.mux(s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")))
        c.mux(s.encode())


def _fit_box(h: int, w: int) -> tuple[int, int, int, int]:
    """The resize (rw, rh) that covers 704 x 384 and the centre crop's corner (x0, y0) for an h x w clip."""
    s = max(W / w, H / h)
    rw, rh = max(W, round(w * s)), max(H, round(h * s))
    return rw, rh, (rw - W) // 2, (rh - H) // 2


def fit_frames(frames: np.ndarray) -> np.ndarray:
    """Resize (Lanczos) to cover 704 x 384, crop the centre, keep the first 73 frames."""
    from PIL import Image
    frame_indices(len(frames))          # ValueError for fewer than 73 frames
    rw, rh, x0, y0 = _fit_box(*frames.shape[1:3])
    return np.stack([np.asarray(Image.fromarray(f).resize((rw, rh), Image.LANCZOS))[y0:y0 + H, x0:x0 + W]
                     for f in frames[:T]])


def fit_mask(mask: np.ndarray) -> np.ndarray:
    """A pixel mask of the input clip, (h, w) for every frame or (n, h, w) per frame (n >= 73), through the same resize
    and crop as ``fit_frames`` -> bool (T, 384, 704) or (384, 704); a pixel is set where the resized mask is >= 0.5."""
    from PIL import Image
    m = np.asarray(mask, np.float32)
    frames = m[None] if m.ndim == 2 else m[:T]
    assert len(frames) in (1, T), f"mask of {len(m)} frames: give one, or one per frame (>= {T})"
    rw, rh, x0, y0 = _fit_box(*frames.shape[1:3])
    out = np.stack([np.asarray(Image.fromarray(f, mode="F").resize((rw, rh), Image.BILINEAR))[y0:y0 + H, x0:x0 + W]
                    for f in frames]) >= 0.5
    return out[0] if m.ndim == 2 else out


@dataclass
class PreparedClip:
    """A clip ready to edit: the file the pipeline reads (704 x 384), its frames, and its VAE latent z_src (N, C)."""
    path: str
    src: np.ndarray
    zsrc: torch.Tensor
    _tmp: object = field(default=None, repr=False)      # keeps a fitted clip's temporary directory alive


@dataclass
class VideoEditResult:
    frames: np.ndarray          # (73, 384, 704, 3) uint8, the edit
    src: np.ndarray             # (73, 384, 704, 3) uint8, the input as edited
    mask: np.ndarray            # GRID bool, the edit map
    p: np.ndarray | None        # GRID float, the predictor's P(k > 0) (None for a given map)
    fps: float = FPS

    def save(self, path: str):
        write_video(path, self.frames, self.fps)

    def save_map(self, path: str):
        write_video(path, map_video(self.src, self.mask), self.fps)


class RevelioVideoPipeline:
    def __init__(self, ed: Editor, weights_dir: str, merge: bool = False, bf16_weights: bool = False):
        """ed: the EditAnything editor (``revelio.video.ltx.Editor``). weights_dir: config.json, predictor.safetensors,
        executor.safetensors.

        GPU memory: the transformer is held in fp8 (~22 GB; edits peak at ~30 GB, plus the text encoder for a new
        prompt, see ``Editor``). bf16_weights: hold it in bf16 instead (+22 GB; bitwise the same results, sparse steps
        ~20% faster). merge: the sparse editor's LoRA merged into a bf16 copy of its layers (+26 GB, needs bf16_weights;
        sparse steps ~20% faster still), as the paper's runs: bitwise equal to them on the same GPU type. The predictor
        always runs unmerged, as in the paper."""
        with open(os.path.join(weights_dir, "config.json")) as f:
            self.cfg = cfg = json.load(f)
        assert cfg["model"] == "editanything", cfg.get("model")
        assert (cfg["width"], cfg["height"], cfg["num_frames"], cfg["num_steps"]) == (W, H, T, 8), cfg
        assert not merge or bf16_weights, "merge=True merges into bf16 weights: needs bf16_weights=True"
        self.ed, self.device = ed, ed.device
        if bf16_weights:
            ed.bf16_weights()
        model = ed.model
        pc, ec = cfg["predictor"], cfg["executor"]
        assert pc["head"] == "binary" and pc["pred_scale"] == 1 and ec["kv_cache"] == "ref_step0", (pc, ec)
        pred_lora, head_sd = load_lora(os.path.join(weights_dir, "predictor.safetensors"))
        exec_lora, _ = load_lora(os.path.join(weights_dir, "executor.safetensors"))
        self.merged = None
        if merge:                   # before the predictor wraps the shared layers (MergedLoRA reads base_layer)
            self.merged = MergedLoRA(model)
            self.merged.add("executor", exec_lora, ec["lora_alpha"] / ec["lora_rank"])
        self.unmerged = UnmergedLoRA(model, dtype=torch.float32)
        self.unmerged.add("predictor", pred_lora, pc["lora_alpha"] / pc["lora_rank"])
        if not merge:
            self.unmerged.add("executor", exec_lora, ec["lora_alpha"] / ec["lora_rank"])
        del pred_lora, exec_lora
        self.autocast = {"predictor": pc["autocast"], "executor": ec["autocast"]}
        self.head = EditMapHead(model.norm_out.normalized_shape[0], 1).to(self.device)
        self.head.load_state_dict({k[5:]: v for k, v in head_sd.items()})
        self.head.requires_grad_(False).eval()
        self.thr = float(pc["thr"])
        self.prefix = cfg["prompt_prefix"]
        install(model)
        self._hid, self._grab = None, False
        model.norm_out.register_forward_pre_hook(self._hook)
        self.tpl = None
        torch.cuda.empty_cache()

    @classmethod
    def from_pretrained(cls, weights: str, device: str = "cuda", merge: bool = False, bf16_weights: bool = False,
                        text_encoder: str = "auto", ltx_dir: str | None = None, editanything_lora: str | None = None,
                        **kw):
        """weights: a local directory or a Hugging Face repo id holding Revelio's EditAnything weights. Downloads the
        LTX-2.5 checkpoints and the EditAnything LoRA named in its config.json (LTX-2.5 is gated: accept its license on
        Hugging Face and log in first), unless given locally: ltx_dir, a directory with the LTX-2.5 repo's layout
        (diffusion_models/, text_encoders/, vae/); editanything_lora, the path of edit_anything_v2_ltx2.5.safetensors.
        merge, bf16_weights: see ``__init__``; text_encoder: see ``revelio.video.ltx.Editor``."""
        from huggingface_hub import hf_hub_download

        from revelio.klein.pipeline import _weights_dir
        wd = _weights_dir(weights)
        with open(os.path.join(wd, "config.json")) as f:
            cfg = json.load(f)
        fs, el = cfg["files"], cfg["editanything_lora"]
        files = {k: os.path.join(ltx_dir, fs[k]) if ltx_dir else hf_hub_download(fs["repo"], fs[k])
                 for k in ("transformer", "text_encoder", "video_vae", "audio_vae")}
        lora = editanything_lora or hf_hub_download(el["repo"], el["file"])
        ed = Editor(build_pipeline(files, lora, device), text_encoder=text_encoder, **kw)
        return cls(ed, wd, merge=merge, bf16_weights=bf16_weights)

    # ---- LoRA switching -----------------------------------------------------------------------------------------
    def _active(self, name: str):
        merged = self.merged is not None and name == "executor"
        if self.merged is not None:
            self.merged.use("executor" if merged else None)
        self.unmerged.use(None if merged else name)
        if self.autocast[name] == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _hook(self, _mod, args):
        if self._grab:
            self._hid = args[0]

    # ---- inputs -------------------------------------------------------------------------------------------------
    def prompt(self, text: str) -> str:
        return text if text.startswith(self.prefix) else self.prefix + text

    @torch.no_grad()
    def prepare(self, video, fps: float | None = None) -> PreparedClip:
        """video: a file path or uint8 frames (T, H, W, 3); fps: its frame rate (default: a file's own, 24 for frames).
        The edit takes its first 3 s at 24 fps (``frame_indices``; ValueError for a shorter clip). A 704 x 384 file at
        24 fps is read as is (its first 73 frames); anything else is fitted (``fit_frames``, a no-op at 704 x 384) and
        written to a temporary lossless file, so the edit sees exactly those frames."""
        tmp = None
        if isinstance(video, (str, os.PathLike)):
            path = str(video)
            fps = video_fps(path) if fps is None else fps
            src, _ = read_video(path, int(frame_indices(10 ** 9, fps)[-1]) + 1)
        else:
            src, path = np.asarray(video), None
        resample = fps is not None and abs(fps - FPS) >= 1e-3
        src = src[frame_indices(len(src), fps)]
        if path is None or resample or src.shape[1:3] != (H, W):
            src = fit_frames(src)
            tmp = tempfile.TemporaryDirectory(prefix="revelio_")
            path = os.path.join(tmp.name, "clip.mp4")
            write_video(path, src, lossless=True)
            src, _ = read_video(path, T)         # the frames the pipeline will read (the same: lossless)
        s = self.ed.capture(path, seed=0)
        v, n = s["video"], s["video"].latent.shape[1] // 2
        assert n == int(np.prod(GRID)), f"{n} output tokens, expected {int(np.prod(GRID))}"
        if self.tpl is None:
            self.tpl = {"video": v, "audio": s["audio"], "sigmas": s["sigmas"]}
        else:
            tv = self.tpl["video"]
            assert torch.equal(v.positions, tv.positions) and torch.equal(v.denoise_mask.tensor,
                                                                          tv.denoise_mask.tensor)
        return PreparedClip(path, src[:T], v.clean_latent[0, n:].clone(), tmp)

    def noise(self, seed: int):
        """(eps of the output tokens (1, N, C), eps of the audio (1, Ta, C)) bf16: the run's own step-0 noise (a CPU
        generator over the whole video state, then the audio state)."""
        g = torch.Generator("cpu").manual_seed(seed)
        v, a = self.tpl["video"].latent, self.tpl["audio"].latent
        ev = torch.randn(*v.shape, generator=g, dtype=torch.float32).to(self.device, v.dtype)
        ea = torch.randn(*a.shape, generator=g, dtype=torch.float32).to(self.device, a.dtype)
        return ev[:, : v.shape[1] // 2], ea

    def _states(self, zsrc, eps_v, eps_a):
        """Step-0 video / audio LatentState: [eps, z_src] tokens, clean latent [zeros, z_src]."""
        tv, ta = self.tpl["video"], self.tpl["audio"]
        n = tv.latent.shape[1] // 2
        z = zsrc.to(self.device, tv.latent.dtype).reshape(1, n, -1)
        vs = replace(tv, latent=torch.cat([eps_v, z], 1), clean_latent=torch.cat([tv.clean_latent[:, :n], z], 1))
        return vs, replace(ta, latent=eps_a)

    def _inputs(self, p: PreparedClip, prompt: str, seed: int):
        v, a = self.ed.encode(self.prompt(prompt))
        ev, ea = self.noise(seed)
        return p.zsrc.to(self.device), ev, ea, v.to(self.device), a.to(self.device)

    # ---- the two stages -----------------------------------------------------------------------------------------
    @torch.no_grad()
    def predict_p(self, p: PreparedClip, prompt: str, seed: int) -> torch.Tensor:
        """P(k > 0) per output token, (N,) fp32 on the device."""
        from ltx_pipelines.utils.helpers import modality_from_latent_state
        zsrc, ev, ea, vc, ac = self._inputs(p, prompt, seed)
        vs, as_ = self._states(zsrc, ev, ea)
        sig = self.tpl["sigmas"].to(self.device)[0].expand(1)
        n = vs.latent.shape[1] // 2
        with self._active("predictor"):
            video = modality_from_latent_state(vs, vc, sig)
            audio = modality_from_latent_state(as_, ac, sig)
            self._grab = True
            try:
                self.ed.x0(video=video, audio=audio, perturbations=None)
            finally:
                self._grab = False
            hid, self._hid = self._hid[:, :n], None
        with torch.autocast("cuda", enabled=False):
            return torch.sigmoid(self.head(hid.float())[:, :, 0][0, :, 0])

    def predict(self, p: PreparedClip, prompt: str, seed: int) -> np.ndarray:
        """The edit map: GRID bool."""
        return (self.predict_p(p, prompt, seed) > self.thr).cpu().numpy().reshape(GRID)

    @torch.no_grad()
    def execute_latent(self, p: PreparedClip, prompt: str, seed: int, mask) -> torch.Tensor:
        """The sparse editor on ``mask`` (GRID or (N,), > 0 = edit): the final output latent (N, C)."""
        from ltx_core.components.diffusion_steps import EulerDiffusionStep
        from ltx_core.utils import to_denoised
        from ltx_pipelines.utils.helpers import modality_from_latent_state, post_process_latent

        zsrc, ev, ea, vc, ac = self._inputs(p, prompt, seed)
        n = ev.shape[1]
        m = torch.as_tensor(np.asarray(mask).reshape(-1) > 0, device=self.device)
        assert m.numel() == n, f"map of {m.numel()} tokens, expected {n}"
        if not bool(m.any()):
            return zsrc.reshape(n, -1).clone()
        sig = self.tpl["sigmas"].to(self.device)
        host = sig.detach().float().cpu()
        step = EulerDiffusionStep()

        def advance(state, denoised, i):
            d = post_process_latent(denoised, state.denoise_mask.tensor, state.clean_latent)
            return replace(state, latent=step.step(state.latent, d, host, i))

        vs, as_ = self._states(zsrc, ev, ea)
        act = torch.nonzero(m).flatten()
        ref = torch.arange(n, 2 * n, device=self.device)
        x = vs.latent.clone()                      # the full state; only the active output rows change
        kv: dict = {}
        with self._active("executor"):
            for i in range(len(host) - 1):
                sub = sub_state(replace(vs, latent=x), torch.cat([act, ref]) if i == 0 else act)
                sigma = sig[i].expand(1)
                video = modality_from_latent_state(sub, vc, sigma)
                audio = modality_from_latent_state(as_, ac, sigma)
                with use_ctx(KVCtx(kv, "record" if i == 0 else "reuse", len(act))):
                    vx, ax = self.ed.model(video, audio, None)
                dv = to_denoised(video.latent, vx, video.timesteps.per_token())
                da = to_denoised(audio.latent, ax, audio.timesteps.per_token())
                sub = advance(sub, dv, i)
                x = x.clone()
                x[:, act] = sub.latent[:, : len(act)]
                as_ = advance(as_, da, i)
        zout = zsrc.to(self.device, x.dtype).reshape(n, -1).clone()
        zout[act] = x[0, act]
        return zout

    def decode(self, p: PreparedClip, seed: int, zout: torch.Tensor) -> np.ndarray:
        return self.ed.decode(p.path, seed, zout)[:T]

    def execute(self, p: PreparedClip, prompt: str, seed: int, mask) -> np.ndarray:
        """The edit on ``mask``: uint8 frames (73, 384, 704, 3)."""
        return self.decode(p, seed, self.execute_latent(p, prompt, seed, mask))

    def __call__(self, video, prompt: str, seed: int = 0, mask=None, fps: float | None = None) -> VideoEditResult:
        """Edit ``video`` (a path, frames or a ``prepare``d clip; fps: see ``prepare``). mask: an edit map of your own
        (GRID, > 0 = edit; a pixel mask: ``mask_to_tokens``) instead of the predicted one."""
        p = video if isinstance(video, PreparedClip) else self.prepare(video, fps)
        prob = None
        if mask is None:
            prob = self.predict_p(p, prompt, seed)
            mask = (prob > self.thr).cpu().numpy().reshape(GRID)
            prob = prob.float().cpu().numpy().reshape(GRID)
        mask = np.asarray(mask).reshape(GRID) > 0
        return VideoEditResult(self.execute(p, prompt, seed, mask), p.src, mask, prob)
