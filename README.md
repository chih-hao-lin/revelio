<div align="center">

# Revelio: *Fantastic Tokens and Where to Edit Them*

### Fast, Faithful Editing with Sparse Edit Maps

[Chih-Hao Lin](https://chih-hao-lin.github.io/)<sup>1</sup>, [Jin Huang](https://www.jh5442.com/)<sup>2†</sup>, [Haoxiang Li](https://resume.haoxiang.org/)<sup>2*</sup>, [Shenlong Wang](https://shenlong.web.illinois.edu/)<sup>1</sup>

<sup>1</sup>University of Illinois Urbana-Champaign &nbsp; <sup>2</sup>Pixocial &nbsp; <sub>†Now at Zeromatter &nbsp; *Now at Inspiren</sub>

[Project Page](https://chih-hao-lin.github.io/revelio-page/) | Paper (coming soon) | [Demo](https://huggingface.co/spaces/chih-hao-lin/revelio) | [🤗 Hugging Face](https://huggingface.co/chih-hao-lin)

<img src="assets/teaser.jpg" width="100%" alt="Revelio teaser">

</div>

Revelio first predicts an **edit map**: the tokens the instruction will change, in one forward pass. It then
regenerates only those tokens and copies the rest from the input. Unedited content stays exact, and compute follows
the size of the edit.

## Models

| Base model | Task | Weights | Status |
|---|---|---|---|
| Klein-9B ([FLUX.2 [klein] 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)) | image | [revelio-klein-9b](https://huggingface.co/chih-hao-lin/revelio-klein-9b) | available |
| Kontext ([FLUX.1 Kontext [dev]](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)) | image | [revelio-kontext-dev](https://huggingface.co/chih-hao-lin/revelio-kontext-dev) | available |
| EditAnything ([Edit Anything LoRAs](https://huggingface.co/Alissonerdx/EditAnything) on LTX-2) | video | | coming soon |

## Installation

```bash
git clone https://github.com/chih-hao-lin/revelio.git && cd revelio
pip install -e ".[demo]"     # Python >= 3.10, PyTorch >= 2.8 with CUDA
hf auth login                # the base models are gated: accept their licenses on Hugging Face first
```

## Usage

```python
from PIL import Image
from revelio import RevelioPipeline, map_overlay

pipe = RevelioPipeline.from_pretrained("chih-hao-lin/revelio-klein-9b")
out = pipe(Image.open("input.jpg"), "Add a hot air balloon in the sky", seed=0)
Image.fromarray(out.edit).save("edit.png")
Image.fromarray(map_overlay(out.src_rgb, out.k)).save("map.png")    # the predicted edit map, in orange

# your own map: any (h, w) grid of 16 px tokens, 4 = edit, 0 = keep
p = pipe.prepare(Image.open("input.jpg"))
k = pipe.predict(p, "Add a UFO", seed=2).reshape(p.h, p.w)
k[:, : p.w // 2] = 0                                                # keep the left half unchanged
edit = pipe.execute(p, "Add a UFO", seed=2, k=k)

# multi-turn: start the next edit from the output latents (no drift over many turns; Klein-9B)
r2 = pipe(Image.fromarray(out.edit), "Add a small fox", seed=1, latents=out.latents)
```

Kontext works the same way: `RevelioPipeline.from_pretrained("chih-hao-lin/revelio-kontext-dev")` (the model is read
from the weights). Its inputs are resized to the preferred Kontext resolution closest to their aspect ratio.

Command line: `revelio-edit --weights chih-hao-lin/revelio-klein-9b --image input.jpg --prompt "..." --seed 0 --out out/`
(`--map mask.png` edits inside a white mask instead of the predicted map).

## Interactive demo

```bash
revelio-demo            # http://127.0.0.1:7860
revelio-demo --share    # also a public https://*.trycloudflare.com link
```

The demo runs Klein-9B. Pick or upload an image and type an instruction: the page shows the predicted map, then the
edit. You can redraw the map, change the seed, or continue from the result. `--share` needs
[`cloudflared`](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) on the
PATH (no account needed). The server runs one edit at a time in a queue, rate-limits visitors and filters NSFW
images. It stores nothing unless you pass `--save-dir`.

## Notes

- **GPU memory:** about 42 GB with Klein-9B and 41 GB with Kontext (a 48 GB GPU is enough). Inputs are resized to at
  most 1 megapixel.
- **Speed:** on an RTX PRO 6000, about 1 s per edit with Klein-9B and 6-8 s with Kontext (28 steps), depending on
  the size of the edit.
- **Reproducing the paper's results:** the LoRAs run unmerged by default, to fit 48 GB GPUs.
  `merge=True` (CLI: `--merge`) merges them into the weights instead: about 12 GB more GPU memory, faster (Klein-9B
  ~3%, Kontext ~14%), and pixels that differ slightly through bf16 rounding. The paper ran Klein-9B unmerged and
  Kontext merged, so those settings reproduce it bitwise on the same GPU type (an RTX PRO 6000); the other setting
  gives the same maps up to a few tokens and edits that differ only slightly. A seed's noise depends on the GPU type:
  `noise_gpu="NVIDIA RTX PRO 6000 Blackwell Server Edition"` (CLI: `--noise-gpu`) draws the paper's noise on any GPU,
  as the demo does by default.

## License

The code is released under the [Apache License 2.0](LICENSE). The weights are derivatives of their base models and
follow their licenses: Klein-9B is under the
[FLUX Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/blob/main/LICENSE.md) and
Kontext under the
[FLUX.1 [dev] Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/blob/main/LICENSE.md);
both require content filtering of the outputs you distribute. `revelio/klein/dit.py` and `revelio/kontext/kv.py`
adapt the FLUX.2 transformer and the FLUX.1 attention processor of [diffusers](https://github.com/huggingface/diffusers)
(Apache-2.0).

## Citation

```bibtex
@article{lin2026fantastic,
  title   = {Fantastic Tokens and Where to Edit Them: Fast, Faithful Editing with Sparse Edit Maps},
  author  = {Lin, Chih-Hao and Huang, Jin and Li, Haoxiang and Wang, Shenlong},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
