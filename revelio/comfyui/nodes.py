"""ComfyUI nodes for Revelio: load a model, predict an edit map, edit an image or a video.

ComfyUI's types: IMAGE is float (B, H, W, 3) in [0, 1]; MASK is float (B, H, W) or (H, W), 1 = selected (a mask painted
in ComfyUI's mask editor: the region to edit). The nodes run the ``revelio`` package as it is (the same results as its
Python API and CLI). The model is held here, outside ComfyUI's model management (which is asked to free its own models
before one loads), one at a time.
"""

from __future__ import annotations

import gc
import json
import os

import numpy as np
import torch
from PIL import Image

CATEGORY = "Revelio"
THIS_GPU = "this GPU"
_PIPE: dict = {}            # the loaded pipeline, one at a time: {"key": ..., "pipe": ...}


class RevelioHandle:
    """What the loader outputs: the load arguments, not the pipeline. ComfyUI caches node outputs, so a pipeline output
    would stay referenced (and on the GPU) after another one is loaded; the pipeline lives in ``_PIPE`` only."""

    def __init__(self, weights: str, merge: bool, kw: dict):
        self.weights, self.merge, self.kw = weights, merge, kw
        self.key = (weights, merge, tuple(sorted(kw.items())))

    def get(self):
        """The pipeline, loaded (freeing the previous one first) if another one is loaded now."""
        if _PIPE.get("key") != self.key:
            from revelio import RevelioPipeline
            _PIPE.clear()
            gc.collect()
            torch.cuda.empty_cache()
            _free_comfy_models()
            _PIPE["pipe"] = RevelioPipeline.from_pretrained(self.weights, device=_device(), merge=self.merge, **self.kw)
            _PIPE["key"] = self.key
        return _PIPE["pipe"]


# ---- conversions ------------------------------------------------------------------------------------------------------
def _to_uint8(images: torch.Tensor) -> np.ndarray:
    """IMAGE (B, H, W, C) float in [0, 1] -> uint8 (B, H, W, 3)."""
    a = images.detach().cpu().float().numpy()
    a = a[..., :3] if a.shape[-1] >= 3 else np.repeat(a[..., :1], 3, -1)
    return (a * 255).round().clip(0, 255).astype(np.uint8)


def _to_image(frames: np.ndarray) -> torch.Tensor:
    """uint8 (B, H, W, 3) -> IMAGE (B, H, W, 3) float in [0, 1] (SaveImage's 255 * x gives the bytes back exactly)."""
    return torch.from_numpy(np.ascontiguousarray(frames).astype(np.float32) / 255.0)


def _mask_at(mask: torch.Tensor | None, i: int) -> np.ndarray | None:
    """Image i's mask (H, W) float from a MASK of one or more masks."""
    if mask is None:
        return None
    m = mask.detach().cpu().float().numpy()
    if m.ndim == 2:
        return m
    return m[min(i, len(m) - 1)]


def _tokens_from_mask(m: np.ndarray, h: int, w: int) -> np.ndarray:
    """A pixel mask (any size) -> an image model's edit map on its h x w token grid: 4 (edit) where more than half of a
    token's area is selected, else 0 (as ``revelio-edit --map`` reads a mask image)."""
    g = Image.fromarray((np.asarray(m, np.float32) * 255).round().clip(0, 255).astype(np.uint8))
    t = np.asarray(g.resize((w, h), Image.BOX)) > 127          # revelio.cli.load_map on a mask image
    return (t.reshape(-1) * 4).astype(np.uint8)


def _grid_to_mask(k: np.ndarray, h: int, w: int, H: int, W: int) -> np.ndarray:
    """A token grid (h*w,) -> float mask (H, W), 1 on the map's tokens (nearest)."""
    g = (np.asarray(k).reshape(h, w) > 0).astype(np.float32)
    return np.asarray(Image.fromarray(g, mode="F").resize((W, H), Image.NEAREST))


def _interrupted():
    try:
        import comfy.model_management as mm
        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


def _free_comfy_models():
    try:
        import comfy.model_management as mm
        mm.unload_all_models()
        mm.soft_empty_cache()
    except ImportError:
        pass


def _device() -> str:
    try:
        import comfy.model_management as mm
        return str(mm.get_torch_device())
    except ImportError:
        return "cuda"


def _is_video(pipe) -> bool:
    return type(pipe).__name__ == "RevelioVideoPipeline"


def _need(pipe, video: bool, node: str):
    if _is_video(pipe) != video:
        want = "EditAnything weights (chih-hao-lin/revelio-ltx2-editanything)" if video else \
            "image weights (chih-hao-lin/revelio-klein-9b or revelio-kontext-dev)"
        raise ValueError(f"{node} needs {want}; the loader has {type(pipe).__module__}")


# ---- nodes ------------------------------------------------------------------------------------------------------------
class RevelioLoader:
    """Revelio's weights on their base model (downloaded from Hugging Face on first use; the base models are gated:
    accept their licenses and log in first). One pipeline is kept: loading another frees the previous one."""

    @classmethod
    def INPUT_TYPES(cls):
        try:
            from revelio.cuda_randn import GPUS
            gpus = [THIS_GPU, *GPUS]
        except ImportError:
            gpus = [THIS_GPU]
        return {
            "required": {
                "weights": ("STRING", {"default": "chih-hao-lin/revelio-klein-9b", "tooltip":
                            "A Hugging Face repo id or a local folder: revelio-klein-9b, revelio-kontext-dev or "
                            "revelio-ltx2-editanything (video)."}),
                "merge": ("BOOLEAN", {"default": False, "tooltip":
                          "Merge the LoRAs into the weights: faster, more GPU memory (README: reproducing the paper)."}),
            },
            "optional": {
                "noise_gpu": (gpus, {"default": THIS_GPU, "tooltip":
                              "Image models: draw a seed's noise as this GPU type does (\"NVIDIA RTX PRO 6000 "
                              "Blackwell Server Edition\": the paper's noise). Video draws its noise on the CPU."}),
                "text_encoder": (["auto", "gpu", "cpu"], {"default": "auto", "tooltip":
                                 "Video: where the 12B text encoder runs for a new prompt (auto: CPU on GPUs under "
                                 "60 GB, ~7 s per new prompt)."}),
                "bf16_weights": ("BOOLEAN", {"default": False, "tooltip":
                                 "Video: hold the transformer in bf16 (+22 GB, faster, the same results)."}),
                "ltx_dir": ("STRING", {"default": "", "tooltip":
                            "Video: a local copy of the LTX-2.5 repo (diffusion_models/, text_encoders/, vae/) "
                            "instead of downloading it."}),
                "editanything_lora": ("STRING", {"default": "", "tooltip":
                                      "Video: a local edit_anything_v2_ltx2.5.safetensors instead of downloading it."}),
            },
        }

    RETURN_TYPES = ("REVELIO_PIPE",)
    RETURN_NAMES = ("pipe",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, weights, merge, noise_gpu=THIS_GPU, text_encoder="auto", bf16_weights=False, ltx_dir="",
             editanything_lora=""):
        from revelio.klein.pipeline import _weights_dir
        weights = weights.strip()
        with open(os.path.join(_weights_dir(weights), "config.json")) as f:
            video = json.load(f).get("model") == "editanything"
        if video:
            kw = {"text_encoder": text_encoder, "bf16_weights": bool(bf16_weights or merge),   # merge needs bf16
                  "ltx_dir": ltx_dir.strip() or None, "editanything_lora": editanything_lora.strip() or None}
        else:
            kw = {} if noise_gpu == THIS_GPU else {"noise_gpu": noise_gpu}
        h = RevelioHandle(weights, bool(merge), kw)
        h.get()                     # load now (errors show on the loader)
        return (h,)


_FPS_INPUT = ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001, "tooltip":
               "Video: the input's frame rate (connect Get Video Components' fps). The edit takes its first 3 s at "
               "24 fps; at another rate it picks the frame nearest in time, so the edit keeps the clip's speed."})


class RevelioPredictMap:
    """The edit map alone: the tokens the instruction will change, for this seed. Touch it up (a mask) and pass it to
    Revelio Edit to edit exactly there. Image models: the mask is at the input's size. Video: at 704 x 384, per frame."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pipe": ("REVELIO_PIPE",),
            "image": ("IMAGE", {"tooltip": "An image (batch: one map each), or a video's frames (video weights)."}),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1}),
        }, "optional": {"fps": _FPS_INPUT}}

    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("map", "map_overlay")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, pipe, image, prompt, seed, fps=None):
        from revelio import map_overlay
        pipe = pipe.get()
        if _is_video(pipe):
            from revelio.video.pipeline import map_video
            p = pipe.prepare(_to_uint8(image), fps)
            m = pipe.predict(p, prompt, seed)
            return torch.from_numpy(_grid_frames(m)), _to_image(map_video(p.src, m))
        masks, overlays = [], []
        for i, a in enumerate(_to_uint8(image)):
            _interrupted()
            p = pipe.prepare(Image.fromarray(a))
            k = pipe.predict(p, prompt, seed)
            masks.append(_grid_to_mask(k, p.h, p.w, *a.shape[:2]))
            overlays.append(map_overlay(p.src_rgb, k))
        return torch.from_numpy(np.stack(masks)), _to_image(np.stack(overlays))


class RevelioEdit:
    """Edit an image: Revelio predicts the edit map, then regenerates only its tokens; the rest is the input (resized to
    <= 1 MP, cropped to 16 px). With a mask, it edits there instead of the predicted map."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pipe": ("REVELIO_PIPE",),
            "image": ("IMAGE",),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Edit here instead of the predicted map (1 = edit; any size)."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("edit", "map", "map_overlay")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, pipe, image, prompt, seed, mask=None):
        from revelio import map_overlay
        pipe = pipe.get()
        _need(pipe, False, "Revelio Edit")
        edits, masks, overlays = [], [], []
        for i, a in enumerate(_to_uint8(image)):
            _interrupted()
            img = Image.fromarray(a)
            m, k = _mask_at(mask, i), None
            if m is not None:
                p = pipe.prepare(img)
                k = _tokens_from_mask(m, p.h, p.w)
            r = pipe(img, prompt, seed, k=k)
            edits.append(r.edit)
            masks.append(_grid_to_mask(r.k, r.h, r.w, *r.edit.shape[:2]))
            overlays.append(map_overlay(r.src_rgb, r.k))
        return _to_image(np.stack(edits)), torch.from_numpy(np.stack(masks)), _to_image(np.stack(overlays))


def _grid_frames(grid: np.ndarray) -> np.ndarray:
    """A video edit map (GRID bool) -> float masks (73, 384, 704)."""
    from revelio.video.pipeline import GRID, token_frames
    g = np.asarray(grid, bool).reshape(GRID)[token_frames()]
    return g.repeat(32, 1).repeat(32, 2).astype(np.float32)


class RevelioEditVideo:
    """Edit a video (EditAnything weights): its first 3 s at 24 fps (73 frames), resized to cover 704 x 384 and
    centre-cropped. Revelio predicts the edit map, then regenerates only its tokens. With a mask (one for all frames,
    or one per input frame), it edits there instead."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pipe": ("REVELIO_PIPE",),
            "images": ("IMAGE", {"tooltip": "The video's frames (>= 3 s), e.g. from Load Video -> Get Video Components."}),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Edit here instead of the predicted map (1 = edit), on the input frames."}),
            "fps": _FPS_INPUT,
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "FLOAT")
    RETURN_NAMES = ("edit", "map", "map_overlay", "fps")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, pipe, images, prompt, seed, mask=None, fps=None):
        from revelio.video.pipeline import FPS, fit_mask, frame_indices, map_video, mask_to_tokens
        pipe = pipe.get()
        _need(pipe, True, "Revelio Edit (video)")
        p = pipe.prepare(_to_uint8(images), fps)
        grid = None
        if mask is not None:
            m = mask.detach().cpu().float().numpy()
            if m.ndim == 3 and len(m) == 1:
                m = m[0]
            elif m.ndim == 3 and len(m) == len(images):     # one per input frame: the edited frames' masks
                m = m[frame_indices(len(m), fps)]
            grid = mask_to_tokens(fit_mask(m))
        r = pipe(p, prompt, seed, mask=grid)
        return (_to_image(r.frames), torch.from_numpy(_grid_frames(r.mask)), _to_image(map_video(r.src, r.mask)),
                float(FPS))


NODE_CLASS_MAPPINGS = {"RevelioLoader": RevelioLoader, "RevelioPredictMap": RevelioPredictMap,
                       "RevelioEdit": RevelioEdit, "RevelioEditVideo": RevelioEditVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"RevelioLoader": "Revelio Loader", "RevelioPredictMap": "Revelio Edit Map",
                              "RevelioEdit": "Revelio Edit (image)", "RevelioEditVideo": "Revelio Edit (video)"}
