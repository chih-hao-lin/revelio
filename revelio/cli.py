"""Edit one image from the command line.

    revelio-edit --weights <dir or HF repo> --image in.jpg --prompt "make the car red" --seed 0 --out out/
    (klein-9B or FLUX.1-Kontext-dev weights: the model is read from the weights' config.json)
    -> out/edit.png, out/map.png (the predicted edit map over the input), out/map.npy

--map <file.npy or .png>: run the edit on this map instead of the predicted one (a .png: white = edit, any size).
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
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--map", default=None, help="edit with this map (.npy on the 16 px token grid, or a mask image)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--merge", action="store_true",
                    help="merge the LoRAs into the weights: faster, ~12 GB more GPU memory (see the README: "
                         "reproducing the paper's results)")
    ap.add_argument("--noise-gpu", default=None,
                    help='draw the seed noise of this GPU type (a key of revelio.cuda_randn.GPUS), e.g. "NVIDIA RTX '
                         'PRO 6000 Blackwell Server Edition" for the paper\'s noise; default: this GPU\'s own')
    a = ap.parse_args()

    pipe = RevelioPipeline.from_pretrained(a.weights, merge=a.merge, noise_gpu=a.noise_gpu)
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


if __name__ == "__main__":
    main()
