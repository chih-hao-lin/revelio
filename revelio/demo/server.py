"""Local interactive demo of Revelio on FLUX.2-klein-9B: pick or upload an image, type an instruction, see the predicted
edit map, then the edit. Edit the map (or draw your own), change the seed, continue from a result (multi-turn).

    revelio-demo [--port 7860] [--share] [--save-dir runs/] [--gallery <dir>] [--weights <dir or HF repo>]

--share opens a public link through a Cloudflare quick tunnel (needs ``cloudflared`` on the PATH; no account). The
server is built for that: anonymous responses, one GPU job at a time in a FIFO queue with positions, per-client rate
limits, and the NSFW filter the FLUX Non-Commercial License asks for on distributed outputs (on by default).
Nothing is stored unless --save-dir is given (then: each edit as JPEG, its map and request; uploads as PNG).

API (GPU work in one worker thread):
  GET  /api/info      {"status": "ready" | "busy", "queue", "served"}
  GET  /api/gallery   the gallery (gallery.json)
  POST /api/image     {"gallery": id} | {"result": id} | multipart file=<upload>  -> {"image", "view", "W", "H", "w", "h"}
  POST /api/run       {"image", "prompt", "seed", "map": "0101..." (h*w, optional)}
                      -> NDJSON: {"type": "queue", "position"}, {"type": "map"} (predicted maps), then
                         {"type": "edit"} or {"type": "error"}
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import secrets
import threading
import time
import traceback
import uuid
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

STATIC = Path(__file__).parent / "static"
WEIGHTS = "chih-hao-lin/revelio-klein-9b"
PAPER_GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"   # the GPU of the paper's results (seed noise)
MAX_SEED = 2 ** 31 - 1
MAX_PROMPT = 600                  # characters
MAX_UPLOAD = 15 * 1024 * 1024     # bytes
MAX_PIXELS = 40_000_000           # uploads: checked from the header, before decoding
Image.MAX_IMAGE_PIXELS = MAX_PIXELS   # decompression bombs: PIL warns above this, raises above 2x
MAX_QUEUE = 24                    # jobs waiting or running; more -> "busy, try again"
MAX_PER_CLIENT = 2                # jobs per client in the queue
MAX_WAIT = 80.0                   # s in the queue (Cloudflare drops a response after 100 s without bytes)
LIMITS = {"run": [(30, 60), (600, 86400)], "upload": [(10, 60), (100, 86400)], "image": [(120, 60)]}
NSFW_THRESHOLD = 0.85             # as BFL's FLUX.2 reference code


def png(arr: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG", compress_level=1)
    return b.getvalue()


def image_key(img: Image.Image) -> str:
    a = np.asarray(img.convert("RGB"))
    return hashlib.sha1(a.tobytes() + str(a.shape).encode()).hexdigest()[:16]


class LRU(OrderedDict):
    def __init__(self, n: int):
        super().__init__()
        self.n = n

    def put(self, k, v):
        self[k] = v
        self.move_to_end(k)
        while len(self) > self.n:
            self.popitem(last=False)

    def get_(self, k):
        if k in self:
            self.move_to_end(k)
            return self[k]
        return None


class RateLimit:
    def __init__(self):
        self.hits = defaultdict(deque)       # (kind, client) -> timestamps

    def check(self, kind: str, client: str):
        now = time.time()
        q = self.hits[(kind, client)]
        span = max(s for _, s in LIMITS[kind])
        while q and q[0] < now - span:
            q.popleft()
        for n, s in LIMITS[kind]:
            if sum(1 for t in q if t >= now - s) >= n:
                what = "a minute" if s <= 60 else "a day"
                raise HTTPException(429, f"Too many requests: at most {n} per {what}. Please wait a moment.")
        q.append(now)
        if len(self.hits) > 100_000:         # forget clients with no hit in the longest window
            for key in [key for key, d in self.hits.items() if not d or d[-1] < now - span]:
                del self.hits[key]


class Engine:
    """RevelioPipeline's steps with timings, as the page uses them: fit (CPU), prepare, predict, execute."""

    def __init__(self, weights: str, merge: bool, noise_gpu: str | None):
        import torch

        from revelio import RevelioPipeline
        from revelio.klein import RevelioPipeline as KleinPipeline
        self.torch = torch
        self.pipe = RevelioPipeline.from_pretrained(weights, merge=merge, noise_gpu=noise_gpu)
        if not isinstance(self.pipe, KleinPipeline):      # multi-turn latent carry, the gallery's seeds: klein-9B
            raise SystemExit(f"{weights}: the demo runs the klein-9B weights (chih-hao-lin/revelio-klein-9b)")

    def _t(self) -> float:
        self.torch.cuda.synchronize()
        return time.perf_counter()

    def fit(self, img: Image.Image) -> np.ndarray:
        return self.pipe.fit(img)[1]

    def prepare(self, img: Image.Image, key: str | None = None, latents=None):
        return self.pipe.prepare(img, key=key, latents=latents)

    def predict(self, p, text: str, seed: int):
        t0 = self._t()
        k = self.pipe.predict(p, text, seed)
        return k, {"predict": self._t() - t0}

    def execute(self, p, text: str, seed: int, k: np.ndarray):
        t0 = self._t()
        edit, x = self.pipe.execute(p, text, seed, k, return_latents=True)
        return edit, {"execute": self._t() - t0}, x.detach().cpu()


class FakeEngine:
    """--fake: no GPU, for UI work. The 'map' is a random ellipse, the 'edit' the input tinted inside the map."""

    def fit(self, img):
        w0, h0 = img.size
        s = min(1.0, (1024 * 1024 / (w0 * h0)) ** 0.5)
        W, H = int(w0 * s) // 16 * 16, int(h0 * s) // 16 * 16
        return np.asarray(img.convert("RGB").resize((W, H)))

    def prepare(self, img, key=None, latents=None):
        from types import SimpleNamespace
        rgb = self.fit(img)
        H, W = rgb.shape[:2]
        return SimpleNamespace(src_rgb=rgb, H=H, W=W, h=H // 16, w=W // 16)

    def predict(self, p, text, seed):
        time.sleep(0.4)
        yy, xx = np.mgrid[0:p.h, 0:p.w]
        rng = np.random.default_rng(seed)
        cy, cx = rng.uniform(0.3, 0.7) * p.h, rng.uniform(0.3, 0.7) * p.w
        k = ((((yy - cy) / (p.h / 5)) ** 2 + ((xx - cx) / (p.w / 6)) ** 2) < 1).astype(np.uint8) * 4
        return k.reshape(-1), {"predict": 0.4}

    def execute(self, p, text, seed, k):
        time.sleep(0.8)
        on = np.kron(k.reshape(p.h, p.w) > 0, np.ones((16, 16), bool))[..., None]
        out = np.where(on, (p.src_rgb * 0.5 + np.array([40, 90, 200]) * 0.5), p.src_rgb).astype(np.uint8)
        return out, {"execute": 0.8}, None


class SafetyFilter:
    """The NSFW image classifier of BFL's FLUX.2 reference code (Falconsai/nsfw_image_detection), on the CPU."""

    def __init__(self):
        from transformers import pipeline
        self.clf = pipeline("image-classification", model="Falconsai/nsfw_image_detection", device="cpu")
        self.lock = threading.Lock()

    def __call__(self, rgb: np.ndarray) -> bool:
        with self.lock:
            out = self.clf(Image.fromarray(rgb))
        return next(c["score"] for c in out if c["label"] == "nsfw") > NSFW_THRESHOLD


def load_gallery(gallery: str | None, weights: str) -> tuple[Path | None, dict]:
    """The gallery directory (gallery.json + images): a local directory, or the weights repo's gallery/ folder."""
    if gallery is None and not os.path.isdir(weights):
        try:
            from huggingface_hub import snapshot_download
            gallery = os.path.join(snapshot_download(weights, allow_patterns=["gallery/*"]), "gallery")
        except Exception as e:  # noqa: BLE001
            print(f"[demo] no gallery ({type(e).__name__}); upload your own images", flush=True)
    elif gallery is None:
        gallery = os.path.join(weights, "gallery")
    if gallery is None or not os.path.isfile(os.path.join(gallery, "gallery.json")):
        return None, {}
    items = json.loads(Path(gallery, "gallery.json").read_text())["items"]
    return Path(gallery), {it["id"]: it for it in items}


def client_of(request: Request, behind_tunnel: bool) -> str:
    """The visitor's address: Cloudflare's header for requests through the tunnel (which arrive from loopback and
    carry the header Cloudflare sets), else the socket peer: a direct client could send any header."""
    peer = request.client.host if request.client else "?"
    if behind_tunnel and peer in ("127.0.0.1", "::1"):
        return request.headers.get("cf-connecting-ip") or peer
    return peer


def build_app(engine, gallery_dir: Path | None, gal: dict, save_dir: Path | None, safety: SafetyFilter | None,
              behind_tunnel: bool = False):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    gpu_pool = ThreadPoolExecutor(max_workers=1)  # every CUDA call on one thread
    cpu_pool = ThreadPoolExecutor(max_workers=4)  # image decode / fit / PNG encode / filter
    lock = asyncio.Lock()                         # one job at a time; asyncio.Lock wakes waiters in FIFO order
    queue: list = []                              # tickets of the jobs waiting or running, in order
    images = LRU(800)                             # image id -> fitted input (H, W, 3) uint8
    blobs = LRU(1500)                             # blob id -> (bytes, media type)
    results = LRU(800)                            # result id -> (edit, output latents (1, N, 128) bf16 on the CPU)
    carried = LRU(800)                            # continued image id "r_<result>" -> its output latents
    uploads = LRU(200)                            # upload id -> fitted upload (kept after `images` evicts it)
    limits = RateLimit()
    salt = secrets.token_hex(16)                  # per server run: client hashes in the logs are not reversible
    gallery = {"items": list(gal.values())}
    state = {"served": 0}
    store = save_dir is not None
    page = (STATIC / "index.html").read_text().replace(
        "<body", f'<body data-store="{1 if store else 0}" data-filter="{0 if safety is None else 1}"', 1)

    async def on(pool, fn, *a):
        return await asyncio.get_running_loop().run_in_executor(pool, fn, *a)

    def add_blob(data: bytes, media: str, ext: str) -> str:
        bid = uuid.uuid4().hex[:16] + ext
        blobs.put(bid, (data, media))
        return f"/api/blob/{bid}"

    async def get_image(iid: str) -> np.ndarray | None:
        a = images.get_(iid)
        if a is None:
            if iid.startswith("g_") and iid[2:] in gal:
                a = await on(cpu_pool, lambda: engine.fit(Image.open(gallery_dir / gal[iid[2:]]["src"]).convert("RGB")))
            else:
                a = uploads.get_(iid)
            if a is not None:
                images.put(iid, a)
        return a

    async def register(iid: str, arr: np.ndarray) -> dict:
        images.put(iid, arr)
        H, W = arr.shape[:2]
        view = await on(cpu_pool, png, arr)
        return {"image": iid, "view": add_blob(view, "image/png", ".png"), "W": W, "H": H, "w": W // 16, "h": H // 16}

    @app.get("/")
    async def index():
        return HTMLResponse(page, headers={"Cache-Control": "no-cache"})

    @app.get("/api/info")
    async def info():
        return {"status": "busy" if queue else "ready", "queue": len(queue), "served": state["served"]}

    @app.get("/api/gallery")
    async def get_gallery():
        return gallery

    @app.get("/api/blob/{bid}")
    async def blob(bid: str):
        b = blobs.get_(bid)
        if b is None:
            raise HTTPException(404, "This image expired from the server cache. Please run the edit again.")
        return Response(b[0], media_type=b[1], headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/image")
    async def image(request: Request):
        who = client_of(request, behind_tunnel)
        if request.headers.get("content-type", "").startswith("multipart/"):
            limits.check("upload", who)
            if int(request.headers.get("content-length") or 0) > MAX_UPLOAD + 65536:
                raise HTTPException(413, "Image larger than 15 MB")
            f = (await request.form()).get("file")
            if f is None or not hasattr(f, "read"):
                raise HTTPException(400, "No file")
            data = await f.read(MAX_UPLOAD + 1)   # bounded: a chunked request has no Content-Length
            if len(data) > MAX_UPLOAD:
                raise HTTPException(413, "Image larger than 15 MB")

            def decode():
                img = Image.open(io.BytesIO(data))
                if img.size[0] * img.size[1] > MAX_PIXELS:
                    raise ValueError("image larger than 40 MP")
                img = ImageOps.exif_transpose(img).convert("RGB")
                if min(img.size) < 64:
                    raise ValueError("image smaller than 64 px")
                return img
            try:
                img = await on(cpu_pool, decode)
            except Exception as e:  # noqa: BLE001
                why = str(e) if isinstance(e, ValueError) and str(e).startswith("image ") else type(e).__name__
                raise HTTPException(400, f"Not a usable image ({why})") from None
            arr = await on(cpu_pool, engine.fit, img)
            if safety is not None and await on(cpu_pool, safety, arr):
                raise HTTPException(400, "This image did not pass the content filter.")
            iid = "up_" + image_key(img)
            uploads.put(iid, arr)
            if store:
                d = save_dir / "uploads"
                d.mkdir(parents=True, exist_ok=True)
                if not (d / f"{iid}.png").exists():
                    await on(cpu_pool, Image.Image.save, img, d / f"{iid}.png")
            return await register(iid, arr)
        limits.check("image", who)
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            raise HTTPException(400, "Bad request") from None
        if not isinstance(body, dict):
            raise HTTPException(400, "Bad request")
        if "gallery" in body:
            gid = str(body["gallery"])
            if gid not in gal:
                raise HTTPException(404, "Unknown gallery image")
            return await register("g_" + gid, await get_image("g_" + gid))
        if "result" in body:
            r = results.get_(str(body["result"]))
            if r is None:
                raise HTTPException(404, "This result expired from the server cache. Please run the edit again.")
            carried.put("r_" + str(body["result"]), r[1])
            return await register("r_" + str(body["result"]), r[0])
        raise HTTPException(400, "Bad request")

    def log_run(rid, rec, rgb, k):
        try:
            d = save_dir / "runs" / datetime.now().strftime("%Y%m%d")
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(d / f"{rid}.jpg", quality=95)
            np.save(d / f"{rid}_k.npy", k)
            (d / f"{rid}.json").write_text(json.dumps(rec))
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    @app.post("/api/run")
    async def run(request: Request):
        who = client_of(request, behind_tunnel)
        limits.check("run", who)
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            raise HTTPException(400, "Bad request") from None
        if not isinstance(body, dict):
            raise HTTPException(400, "Bad request")
        iid, text = str(body.get("image")), str(body.get("prompt", "")).strip()
        try:
            seed = int(body.get("seed", 0))
        except (TypeError, ValueError):
            raise HTTPException(400, "The seed must be an integer") from None
        if not 0 <= seed <= MAX_SEED:
            raise HTTPException(400, f"The seed must be in 0..{MAX_SEED}")
        if not text:
            raise HTTPException(400, "Empty instruction")
        if len(text) > MAX_PROMPT:
            raise HTTPException(400, f"The instruction is longer than {MAX_PROMPT} characters")
        arr = await get_image(iid)
        is_carried = iid.startswith("r_")    # a continued edit: always from its latents, never re-encoded
        latents = carried.get_(iid)
        if arr is None or (is_carried and iid not in carried):
            raise HTTPException(404, "This image expired from the server cache. Please pick it again.")
        user_map = body.get("map")
        h, w = arr.shape[0] // 16, arr.shape[1] // 16
        if user_map is not None:
            if not isinstance(user_map, str) or len(user_map) != h * w or set(user_map) - {"0", "1"}:
                raise HTTPException(400, "The map does not match the image")
            if "1" not in user_map:
                raise HTTPException(400, "The map is empty: draw where to edit, or press Predict map")
        if len(queue) >= MAX_QUEUE:
            raise HTTPException(503, "The demo is very busy right now. Please try again in a minute.")
        if sum(1 for t in queue if t[1] == who) >= MAX_PER_CLIENT:
            raise HTTPException(429, "You already have edits waiting. Please wait for them to finish.")
        ticket = (uuid.uuid4().hex, who)
        queue.append(ticket)
        cid = hashlib.sha256((salt + who).encode()).hexdigest()[:12]

        async def stream():
            acq = asyncio.ensure_future(lock.acquire())
            st = "waiting"                 # -> held -> released
            try:
                t0, last = time.time(), None
                while True:
                    done, _ = await asyncio.wait({acq}, timeout=0.4)
                    if done:
                        st = "held"
                        break
                    pos = queue.index(ticket)
                    if pos != last:
                        last = pos
                        yield json.dumps({"type": "queue", "position": pos}) + "\n"
                    if time.time() - t0 > MAX_WAIT:
                        yield json.dumps({"type": "error", "error": "The queue is too long right now. "
                                                                    "Please try again in a minute."}) + "\n"
                        return
                # multi-turn: the previous edit's output latents are the source (no VAE round trip)
                prep = await on(gpu_pool, engine.prepare, Image.fromarray(arr), iid, latents)
                times = {}
                if user_map is None:
                    k, t = await on(gpu_pool, engine.predict, prep, text, seed)
                    times.update(t)
                    yield json.dumps({"type": "map", "map": "".join("1" if v else "0" for v in k),
                                      "support": float((k > 0).mean()), "times": t}) + "\n"
                    if not k.any():
                        yield json.dumps({"type": "error", "error": "The predicted map is empty: the model sees "
                                          "nothing to change. Try another instruction or seed, or draw a map."}) + "\n"
                        return
                else:
                    k = (np.frombuffer(user_map.encode(), np.uint8) == ord("1")).astype(np.uint8) * 4
                edit, t, x_out = await on(gpu_pool, engine.execute, prep, text, seed, k)
                times.update(t)
                lock.release()
                st = "released"
                if safety is not None and await on(cpu_pool, safety, edit):
                    yield json.dumps({"type": "error", "error": "The edit did not pass the content filter."}) + "\n"
                    return
                rid = uuid.uuid4().hex[:16]
                results.put(rid, (edit, x_out))
                state["served"] += 1
                rec = {"result": rid, "image": iid, "carried": is_carried, "prompt": text, "seed": seed,
                       "user_map": user_map is not None, "support": float((k > 0).mean()), "times": times,
                       "h": h, "w": w, "time": datetime.now().isoformat(timespec="seconds")}
                if store:
                    threading.Thread(target=log_run, args=(rid, {**rec, "client": cid}, edit, k), daemon=True).start()
                url = add_blob(await on(cpu_pool, png, edit), "image/png", ".png")
                yield json.dumps({"type": "edit", **rec, "map": "".join("1" if v else "0" for v in k),
                                  "url": url}) + "\n"
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                yield json.dumps({"type": "error", "error": "Something went wrong on the server. "
                                                            "Please try again."}) + "\n"
            finally:
                if st == "held":
                    lock.release()
                elif st == "waiting":
                    if not acq.done():
                        acq.cancel()
                    elif not acq.cancelled() and acq.exception() is None:
                        lock.release()       # acquired just as the client left
                if ticket in queue:
                    queue.remove(ticket)

        return StreamingResponse(stream(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    if gallery_dir is not None:
        app.mount("/gallery", StaticFiles(directory=gallery_dir), name="gallery")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=WEIGHTS, help="Revelio weights: a local directory or a Hugging Face repo id")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public link through a Cloudflare quick tunnel")
    ap.add_argument("--save-dir", default=None, help="keep uploads and edits here (default: nothing is stored)")
    ap.add_argument("--gallery", default=None, help="gallery directory (default: the weights repo's gallery/)")
    ap.add_argument("--merge", action="store_true",
                    help="merge the LoRAs into the weights: ~3%% faster, ~54 GB GPU memory instead of ~42 GB")
    ap.add_argument("--noise-gpu", default=PAPER_GPU,
                    help="draw the seed noise of this GPU type, so the gallery's seeds start from the paper's noise; "
                         "'' = this GPU's own")
    ap.add_argument("--no-safety-filter", action="store_true", help="turn off the NSFW filter (private use only)")
    ap.add_argument("--fake", action="store_true", help="no model, for UI development")
    a = ap.parse_args()

    if a.share:
        from revelio.demo.tunnel import find_cloudflared
        find_cloudflared()                     # fail before loading the model
    gallery_dir, gal = load_gallery(a.gallery, a.weights)
    t0 = time.time()
    engine = FakeEngine() if a.fake else Engine(a.weights, a.merge, a.noise_gpu or None)
    safety = None if (a.no_safety_filter or a.fake) else SafetyFilter()
    print(f"[demo] ready in {time.time() - t0:.0f} s, gallery: {len(gal)} images", flush=True)
    app = build_app(engine, gallery_dir, gal, Path(a.save_dir) if a.save_dir else None, safety, behind_tunnel=a.share)

    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host=a.host, port=a.port, log_level="warning", server_header=False))
    tunnel = None
    if a.share:
        from revelio.demo.tunnel import Tunnel
        host = "127.0.0.1" if a.host in ("0.0.0.0", "::", "") else a.host
        tunnel = Tunnel(f"http://[{host}]:{a.port}" if ":" in host else f"http://{host}:{a.port}")
    print(f"[demo] local: http://{a.host}:{a.port}", flush=True)
    try:
        if tunnel is not None:
            threading.Thread(target=lambda: print(f"[demo] public: {tunnel.wait_url()}", flush=True),
                             daemon=True).start()
        server.run()
    finally:
        if tunnel is not None:
            tunnel.close()


if __name__ == "__main__":
    main()
