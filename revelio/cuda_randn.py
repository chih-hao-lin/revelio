"""Emulate torch.randn on CUDA (Philox4x32-10, curand_normal4) for a given GPU's grid, on any device.

torch's CUDA normal_ (ATen DistributionTemplates.h, distribution_elementwise_grid_stride_kernel) launches
    grid = min(SMs * (maxThreadsPerSM // 256), ceil(numel / 256)) blocks of 256 threads;
thread idx = curand_init(seed, subsequence=idx, offset) and draws curand_normal4 -> 4 values for the elements
idx + j * 256 * grid (j = 0..3), then strides by 4 * 256 * grid. So the same seed gives a different tensor on GPUs
with a different SM count / threads per SM once numel > 256 * SMs * blocks_per_SM. ``randn(seed, numel, grid)``
reproduces any GPU's draw; ``grid_of(numel, sms, threads_per_sm)`` gives the grid.

GPUS holds the known ones, keyed by torch.cuda.get_device_name(); add others under their exact device name before use.
``randn_as(gpu, seed, shape)`` is torch.randn(shape) as that GPU draws it.

A klein-9B latent at 1 MP (128 x 64 x 64 = 524,288 values) exceeds every listed grid, so each GPU type draws its own
noise for a seed. ``RevelioPipeline(noise_gpu=...)`` draws the noise of the given GPU type instead (the paper's results:
the RTX PRO 6000), on any GPU; ~15 ms per 1 MP draw, plus ~0.5 s to compile the Box-Muller kernel once per process.
"""

from __future__ import annotations

import numpy as np
import torch

GPUS = {"NVIDIA A100-SXM4-40GB": (108, 2048), "NVIDIA A40": (84, 1536),
        "NVIDIA RTX PRO 6000 Blackwell Server Edition": (188, 1536), "NVIDIA GH200 120GB": (132, 2048)}
BLOCK = 256
INV = np.float32(2.3283064e-10)                    # curand_normal.h CURAND_2POW32_INV
INV_2PI = np.float32(INV * np.float32(6.2831855))   # CURAND_2POW32_INV_2PI

M0, M1 = 0xD2511F53, 0xCD9E8D57
W0, W1 = 0x9E3779B9, 0xBB67AE85
MASK = 0xFFFFFFFF


_BM = None


def _box_muller_cuda():
    """curand's device _curand_box_muller (logf, sqrtf, __sincosf intrinsic, FMA-contracted affine maps), compiled
    by NVRTC through torch's jiterator: (float(x), float(y)) -> sin / cos half of the pair."""
    global _BM
    if _BM is None:
        from torch.cuda import jiterator
        body = """
        template <typename T> T bm_{w}(T x, T y) {{
            float u = x * 2.3283064e-10f + (2.3283064e-10f / 2.0f);
            float v = y * (2.3283064e-10f * 6.2831855f) + ((2.3283064e-10f * 6.2831855f) / 2.0f);
            float s = sqrtf(-2.0f * logf(u));
            float sn, cs;
            __sincosf(v, &sn, &cs);
            return {w} * s;
        }}"""
        _BM = (jiterator._create_jit_fn(body.format(w="sn")), jiterator._create_jit_fn(body.format(w="cs")))
    return _BM


def grid_of(numel: int, sms: int, threads_per_sm: int) -> int:
    return min(sms * (threads_per_sm // BLOCK), (numel + BLOCK - 1) // BLOCK)


def grid_here(numel: int) -> int:
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return grid_of(numel, p.multi_processor_count, p.max_threads_per_multi_processor)


def _philox(c: list, k0: int, k1: int) -> list:
    """Philox4x32-10 on uint64 arrays holding uint32 values; c = [x, y, z, w]."""
    x, y, z, w = c
    for _ in range(10):   # 10 rounds, the key bumped after each
        p0 = np.uint64(M0) * x
        p1 = np.uint64(M1) * z
        hi0, lo0 = p0 >> np.uint64(32), p0 & np.uint64(MASK)
        hi1, lo1 = p1 >> np.uint64(32), p1 & np.uint64(MASK)
        x, y, z, w = hi1 ^ y ^ np.uint64(k0), lo1, hi0 ^ w ^ np.uint64(k1), lo0
        k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
    return [x, y, z, w]


def randn(seed: int, numel: int, grid: int, offset: int = 0, device=None) -> torch.Tensor:
    """float32 (numel,) = torch.randn(numel, generator=cuda Generator(seed), device=cuda) on a GPU launching
    ``grid`` blocks (offset: the generator's philox offset, 0 after manual_seed). The Philox bits come from numpy;
    Box-Muller runs on ``device``: on CUDA as curand compiles it (bit-exact), else approximately."""
    assert offset % 4 == 0
    nthr = BLOCK * grid
    stride = nthr * 4
    n_iter = (numel - 1) // stride + 1
    idx = np.arange(nthr, dtype=np.uint64)
    k0, k1 = seed & MASK, (seed >> 32) & MASK
    bits = np.empty((n_iter, 4, nthr), np.uint32)
    for it in range(n_iter):
        ctr = offset // 4 + it   # 128-bit counter: low 64 bits = draws so far, high 64 bits = subsequence idx
        c = [np.full(nthr, ctr & MASK, np.uint64), np.full(nthr, (ctr >> 32) & MASK, np.uint64),
             idx & np.uint64(MASK), idx >> np.uint64(32)]
        bits[it] = np.stack(_philox(c, k0, k1)).astype(np.uint32)
    a = torch.from_numpy(bits[:, 0::2].astype(np.float32)).to(device or "cpu")   # (x, z) -> u
    c = torch.from_numpy(bits[:, 1::2].astype(np.float32)).to(device or "cpu")   # (y, w) -> v
    if a.is_cuda:
        sn, cs = _box_muller_cuda()
        r0, r1 = sn(a, c), cs(a, c)
    else:   # approximate: sinf / cosf instead of curand's __sincosf, no FMA (|err| ~ 2e-6)
        u = a * np.float32(INV) + np.float32(INV / 2)
        v = c * np.float32(INV_2PI) + np.float32(INV_2PI / 2)
        s = torch.sqrt(-2.0 * torch.log(u))
        r0, r1 = torch.sin(v) * s, torch.cos(v) * s
    out = torch.stack([r0[:, 0], r1[:, 0], r0[:, 1], r1[:, 1]], 1)   # (n_iter, 4, nthr)
    return out.reshape(-1)[:numel]


def randn_as(gpu: str, seed: int, shape, device=None) -> torch.Tensor:
    """float32 ``shape`` = torch.randn(shape, generator=cuda Generator(seed)) on GPU ``gpu`` (a GPUS key). A bf16 /
    fp16 draw (randn_tensor(dtype=bf16)) is this cast to that dtype: torch draws float and casts."""
    if gpu not in GPUS:
        raise KeyError(f"no (SMs, threads/SM) for {gpu!r}; add it to revelio.cuda_randn.GPUS")
    n = int(np.prod(shape))
    return randn(int(seed), n, grid_of(n, *GPUS[gpu]), device=device).reshape(shape)
