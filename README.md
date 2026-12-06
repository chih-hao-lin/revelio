<div align="center">

# Revelio: *Fantastic Tokens and Where to Edit Them*

### Fast, Faithful Editing with Sparse Edit Maps

[Chih-Hao Lin](https://chih-hao-lin.github.io/)<sup>1</sup>, [Jin Huang](https://www.jh5442.com/)<sup>2†</sup>, [Haoxiang Li](https://resume.haoxiang.org/)<sup>2*</sup>, [Shenlong Wang](https://shenlong.web.illinois.edu/)<sup>1</sup>

<sup>1</sup>University of Illinois Urbana-Champaign &nbsp; <sup>2</sup>Pixocial &nbsp; <sub>†Now at Zeromatter &nbsp; *Now at Inspiren</sub>

[Project Page](https://chih-hao-lin.github.io/revelio-page/) | Paper (coming soon) | [Code](https://github.com/chih-hao-lin/revelio) | [Demo](https://huggingface.co/spaces/chih-hao-lin/revelio) | [🤗 Hugging Face](https://huggingface.co/collections/chih-hao-lin/revelio-6b13c56d081f6c966ba889b6)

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
| EditAnything ([Edit Anything v2](https://huggingface.co/Alissonerdx/EditAnything) on [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)) | video | [revelio-ltx2-editanything](https://huggingface.co/chih-hao-lin/revelio-ltx2-editanything) | available |

## Installation

```bash
git clone https://github.com/chih-hao-lin/revelio.git && cd revelio
pip install -e ".[demo]"     # Python >= 3.10, PyTorch >= 2.8 with CUDA
hf auth login                # the base models are gated: accept their licenses on Hugging Face first
```

Video editing (EditAnything) runs on the official LTX-2 packages: `pip install -e ".[video]"`. They need torchaudio,
so install torch, torchvision and torchaudio together from PyTorch's index for your CUDA version first, e.g.
`pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128` (a torchaudio from PyPI
can be built for another CUDA version and fail to load). They pin `transformers` to 5.8-5.14.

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

### Video

```python
from revelio import RevelioPipeline

pipe = RevelioPipeline.from_pretrained("chih-hao-lin/revelio-ltx2-editanything")
out = pipe("input.mp4", "Add an elephant walking along the road.", seed=0)
out.save("edit.mp4")
out.save_map("map.mp4")                                             # the predicted edit map, in orange
```

Clips are edited at 704 x 384 and 73 frames (24 fps), as the LoRAs were trained: the edit takes a clip's first 3 s at 24
fps (at another frame rate, the frame nearest in time, so the edit keeps the clip's speed), resized to cover 704 x 384
and center-cropped (a portrait clip: its middle band). Shorter clips are refused. The map is a (10, 12, 22) grid of
latent tokens (latent frames x rows x columns, 32 x 32 px each); pass your own as `pipe(video, prompt, seed, mask=...)`.
It downloads LTX-2.5 (gated: accept its license on Hugging Face) and the EditAnything v2 LoRA.

Command line: `revelio-edit --weights chih-hao-lin/revelio-klein-9b --image input.jpg --prompt "..." --seed 0 --out out/`
(`--map mask.png` edits inside a white mask instead of the predicted map; `--video input.mp4` with the EditAnything
weights).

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

## ComfyUI

The repository is also a [ComfyUI](https://github.com/comfyanonymous/ComfyUI) custom node pack, for all three models:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/chih-hao-lin/revelio.git
pip install -e ./revelio      # with ComfyUI's Python; for video ".[video]" (see Installation)
```

Restart ComfyUI and drop a workflow from [`workflows/`](workflows) onto the canvas, then pick your own image or video
in its Load node:

- `revelio_image_edit.json`: edit an image with Klein-9B (Kontext: change the loader's weights);
- `revelio_map_control.json`: edit where you paint, in Load Image's mask editor (right-click the image);
- `revelio_video_edit.json`: Load Video -> Get Video Components -> Revelio Edit (video) -> Create Video -> Save Video;
  Get Video Components' fps goes to the edit node, which takes the clip's first 3 s at 24 fps (see Video above).

The nodes (category Revelio): **Revelio Loader** (weights: a Hugging Face repo or a folder; merge; the paper's seed
noise for image models; the text encoder's device and local LTX-2.5 files for video), **Revelio Edit Map** (the
predicted map as a mask, to touch up), **Revelio Edit (image)** and **Revelio Edit (video)** (the edit, its map as a
mask and the orange overlay; an optional mask replaces the predicted map).

The nodes run this package, so an image edit equals the Python API's and the CLI's. For video, ComfyUI's Load Video
converts colors slightly differently from the CLI's reader, so an edit can differ slightly from
`revelio-edit --video` on the same file. The model is loaded outside ComfyUI's model management, at the GPU memory in
the Notes below, not through ComfyUI's fp8 / GGUF offloading: Klein-9B and Kontext need a 48 GB GPU, EditAnything
32 GB. One model is kept loaded at a time. The video extra pins `transformers` to 5.8-5.14 and `huggingface_hub` below
2 in ComfyUI's environment. Like ComfyUI's own FLUX nodes, the nodes do not filter content: the FLUX licenses require
filtering outputs you distribute (see License).

## Notes

- **GPU memory:** about 42 GB with Klein-9B and 41 GB with Kontext (a 48 GB GPU is enough). Inputs are resized to at
  most 1 megapixel. EditAnything holds the 22B transformer in fp8 and peaks at about 30 GB while editing; a new
  prompt's 12B text encoder adds 26 GB on GPUs with 60 GB or more and is otherwise streamed from CPU memory (about
  7 s per new prompt, 26 GB of CPU RAM). `bf16_weights=True` holds the transformer in bf16 instead: 22 GB more, sparse
  steps ~20% faster, the same results bitwise.
- **Speed:** on an RTX PRO 6000, about 1 s per edit with Klein-9B and 6-8 s with Kontext (28 steps), depending on
  the size of the edit. An EditAnything edit takes about 0.8 s for the map, 1.5-2.5 s for the sparse editor and
  2 s to decode the video (the stock 8-step edit: about 5.3 s before decoding).
- **Reproducing the paper's results:** the LoRAs run unmerged by default, to fit 48 GB GPUs.
  `merge=True` (CLI: `--merge`) merges them into the weights instead: about 12 GB more GPU memory, faster (Klein-9B
  ~3%, Kontext ~14%), and pixels that differ slightly through bf16 rounding. The paper ran Klein-9B unmerged and
  Kontext merged, so those settings reproduce it bitwise on the same GPU type (an RTX PRO 6000) with the software it
  ran on: PyTorch 2.10 with CUDA 12.8 (`pip install torch==2.10.0 torchvision==0.25.0 --index-url
  https://download.pytorch.org/whl/cu128` before installing Revelio) and, for Kontext, transformers 4.56
  (`pip install transformers==4.56.1 sentencepiece protobuf`; transformers 5 changes CLIP's pooled output slightly).
  The other setting, or other versions, give maps that agree on about 99.9% of the tokens and edits that differ only
  slightly. A seed's noise depends on the GPU type:
  `noise_gpu="NVIDIA RTX PRO 6000 Blackwell Server Edition"` (CLI: `--noise-gpu`) draws the paper's noise on any GPU,
  as the demo does by default. EditAnything draws its noise on the CPU (the same on every GPU) and ran the sparse
  editor merged: `merge=True` with `bf16_weights=True` (about 70 GB, 92 GB while a new prompt is encoded on the GPU)
  gives the paper's maps and latents bitwise on an RTX PRO 6000 with PyTorch 2.10. The default (unmerged) gives the
  same maps and edits that differ slightly through bf16 rounding.

## License

The code is released under the [Apache License 2.0](LICENSE). The weights are derivatives of their base models and
follow their licenses: Klein-9B is under the
[FLUX Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/blob/main/LICENSE.md) and
Kontext under the
[FLUX.1 [dev] Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/blob/main/LICENSE.md);
both require content filtering of the outputs you distribute. The EditAnything weights are a derivative of LTX-2.x and
are under the [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x), including its
use restrictions; entities with annual revenues of US$10M or more need a paid license from Lightricks for commercial
use. The [EditAnything v2 LoRA](https://huggingface.co/Alissonerdx/EditAnything) (Apache-2.0) is by Alissonerdx.
`revelio/klein/dit.py` and `revelio/kontext/kv.py` adapt the FLUX.2 transformer and the FLUX.1 attention processor
of [diffusers](https://github.com/huggingface/diffusers), and `revelio/video/sparse.py` the attention of
[LTX-2](https://github.com/Lightricks/LTX-2) (all Apache-2.0).

## Citation

```bibtex
@article{lin2026fantastic,
  title   = {Fantastic Tokens and Where to Edit Them: Fast, Faithful Editing with Sparse Edit Maps},
  author  = {Lin, Chih-Hao and Huang, Jin and Li, Haoxiang and Wang, Shenlong},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
