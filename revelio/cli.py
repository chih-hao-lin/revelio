"""Edit one image or video from the command line.

    revelio-edit --weights <dir or HF repo> --image in.jpg --prompt "make the car red" --seed 0 --out out/
    (klein-9B or FLUX.1-Kontext-dev weights: the model is read from the weights' config.json)
    -> out/edit.png, out/map.png (the predicted edit map over the input), out/map.npy

    revelio-edit --weights chih-hao-lin/revelio-ltx2-editanything --video in.mp4 --prompt "add a red kite" --out out/
    -> out/edit.mp4, out/map.mp4, out/map.npy (the (10, 12, 22) token grid)

--map <file.npy or .png>: run the edit on this map instead of the predicted one (a .png: white = edit, any size;
for a video, the same mask on every frame).
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image

from revelio import RevelioPipeline, map_overlay


def load_map(path: str, h: int, w: int) -> np.ndarray:
    if path.endswith(".npy"):
        k = np.load(path).reshape(-1).astype(np.uint8)
        assert k.size == h * w, f"{path}: {k.size} tokens, the image has {h} x {w}"
        return k
    m = np.asarray(Image.open(path).convert("L").resize((w, h), Image.BOX)) > 127
    return (m.reshape(-1) * 4).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="Revelio weights: a local directory or a Hugging Face repo id")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image")
    src.add_argument("--video", help="a video (EditAnything weights): its first 3 s at 24 fps, edited at 704 x 384 "
                                     "(centre crop)")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--map", default=None, help="edit with this map (.npy on the token grid: 16 px for images, (10, 12, 22) for a video; or a mask image)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--merge", action="store_true",
                    help="merge the LoRAs into the weights: faster, more GPU memory (see the README: "
                         "reproducing the paper's results)")
    ap.add_argument("--noise-gpu", default=None,
                    help='draw the seed noise of this GPU type (a key of revelio.cuda_randn.GPUS), e.g. "NVIDIA RTX '
                         'PRO 6000 Blackwell Server Edition" for the paper\'s noise; default: this GPU\'s own')
    a = ap.parse_args()

    if a.video:
        try:
            check_clip(a.video)         # before loading the model
        except (ValueError, OSError) as e:      # too short, or not a readable video
            ap.error(str(e))
    kw = {"noise_gpu": a.noise_gpu} if a.noise_gpu else {}
    pipe = RevelioPipeline.from_pretrained(a.weights, merge=a.merge, **kw)
    if a.video:
        return edit_video(pipe, a)
    img = Image.open(a.image)
    k = None
    if a.map:
        p = pipe.prepare(img)
        k = load_map(a.map, p.h, p.w)
    r = pipe(img, a.prompt, a.seed, k=k)
    os.makedirs(a.out, exist_ok=True)
    Image.fromarray(r.edit).save(os.path.join(a.out, "edit.png"))
    Image.fromarray(map_overlay(r.src_rgb, r.k)).save(os.path.join(a.out, "map.png"))
    np.save(os.path.join(a.out, "map.npy"), r.k.reshape(r.h, r.w))
    print(json.dumps({"edited_tokens": float((r.k > 0).mean()), "times_s": r.times}))


def check_clip(path: str):
    """ValueError for a clip shorter than the edit (3 s at 24 fps)."""
    from revelio.video.pipeline import frame_indices, read_video, video_fps
    fps = video_fps(path)
    frame_indices(len(read_video(path, int(frame_indices(10 ** 9, fps)[-1]) + 1)[0]), fps)


def edit_video(pipe, a):
    from revelio.video import GRID, RevelioVideoPipeline, mask_to_tokens
    from revelio.video.pipeline import H, W
    assert isinstance(pipe, RevelioVideoPipeline), "--video needs EditAnything weights"
    mask = None
    if a.map:
        if a.map.endswith(".npy"):
            mask = np.load(a.map).reshape(GRID) > 0
        else:
            mask = mask_to_tokens(np.asarray(Image.open(a.map).convert("L").resize((W, H), Image.BOX)) > 127)
    r = pipe(a.video, a.prompt, a.seed, mask=mask)
    os.makedirs(a.out, exist_ok=True)
    r.save(os.path.join(a.out, "edit.mp4"))
    r.save_map(os.path.join(a.out, "map.mp4"))
    np.save(os.path.join(a.out, "map.npy"), r.mask)
    print(json.dumps({"edited_tokens": float(r.mask.mean())}))


if __name__ == "__main__":
    main()
