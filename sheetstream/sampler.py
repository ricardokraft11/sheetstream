"""Drop-in replacement for reader_v5.cli.sample_layers that downloads every chunk of the scan once.

The original loads, for each 256 px block of the page, the whole bounding box of that block. A sheet is thin and tilted,
so most chunks in the box are never touched by it, and neighbouring blocks load the same chunks again. Here the chunks each
small tile really touches are worked out first; each one is fetched once, shared by every tile that needs it, and dropped
as soon as the last of them is done. The interpolation is the same call (scipy map_coordinates, order 1) on the same values.
"""
from __future__ import annotations

import os
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
import scipy.ndimage as ndi

LAYERS = 21


def _u8(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.uint16:
        return (a >> 8).astype(np.uint8)
    raise SystemExit(f"the scan holds {a.dtype} values, uint8 or uint16 is needed")


def _fetch(arr, lo, hi) -> np.ndarray:
    for pause in (1, 3, 10, 30, 0):
        try:
            return _u8(np.asarray(arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]))
        except Exception:
            if not pause:
                raise
            time.sleep(pause)


def _coords(p, n, views, limit):
    """All sampling points of a tile, (3, views * LAYERS * points), clipped to the scan like the original."""
    half = LAYERS // 2
    q = np.stack([p + (d - half) * v * n for v in views for d in range(LAYERS)])      # (V*L, N, 3)
    return np.clip(q.reshape(-1, 3).T, 0, limit[:, None] - 1)


def _touched(p, n, views, chunk, limit) -> set[tuple[int, int, int]]:
    """Every chunk the interpolation of a tile can read. Three depths are tried and widened by the distance to the depths in between."""
    half = LAYERS // 2
    view, step = max(views), 7
    q = np.stack([p + d * view * n for d in (-step, 0, step)]).reshape(-1, 3).T
    margin = step / 2 * view * np.abs(n).max(0)[:, None] + 1e-3
    top, grid = limit[:, None] - 1, -(-limit // chunk)
    lo = np.floor(np.clip(q - margin, 0, top)).astype(np.int64)
    hi = np.minimum(np.floor(np.clip(q + margin, 0, top)).astype(np.int64) + 1, top)
    a, b = lo // chunk[:, None], hi // chunk[:, None]
    key = lambda c: (c[0] * grid[1] + c[1]) * grid[2] + c[2]
    keys = [np.unique(key(a))]
    split = (a != b).any(0)
    if split.any():
        a, b = a[:, split], b[:, split]
        keys += [np.unique(key([(b if k >> i & 1 else a)[i] for i in range(3)])) for k in range(1, 8)]
    return {(int(k // (grid[1] * grid[2])), int(k // grid[2] % grid[1]), int(k % grid[2])) for k in np.unique(np.concatenate(keys))}


def sample_layers(arr, zyx: np.ndarray, nrm: np.ndarray, ok: np.ndarray, block: int = 64, views=(1.0,), *,
                  downloads: int = 32, workers: int | None = None, max_live: int = 1024, stats: dict | None = None) -> dict[float, np.ndarray]:
    """21 layers along the normals for every depth view, same result and same signature as reader_v5.cli.sample_layers.

    downloads: parallel requests. max_live: chunks kept in memory before new ones are requested (1024 of 128^3 uint8 = 2 GB).
    stats: a dict that is filled with chunks, bytes, seconds and the peak number of live chunks.
    """
    t0 = time.time()
    views = tuple(views)
    h, w = ok.shape
    out = {v: np.zeros((LAYERS, h, w), np.uint8) for v in views}
    limit = np.array(arr.shape)
    inside = ((zyx[ok] >= 0) & (zyx[ok] < limit)).all(-1)
    if not inside.any():
        raise SystemExit("the mesh lies outside this scan: check that mesh, scan and --level belong together")
    if inside.mean() < 0.9:
        print(f"warning: {1 - inside.mean():.0%} of the mesh lies outside this scan")
    chunk = np.array(getattr(arr, "chunks", None) or (128, 128, 128))
    chunk = np.where(chunk > 512, 128, chunk)
    ys, xs = range(0, h, block), range(0, w, block)
    tiles = [(y, x) for x in xs for y in ys] if w > h else [(y, x) for y in ys for x in xs]     # short side first keeps few chunks alive
    workers = workers or min(16, 2 * (os.cpu_count() or 4))

    def points(at):
        m = ok[at]
        return (m, zyx[at][m].astype(np.float64), nrm[at][m]) if m.any() else None

    def plan(yx):
        at = np.s_[yx[0]:yx[0] + block, yx[1]:yx[1] + block]
        got = points(at)
        return (at, _touched(got[1], got[2], views, chunk, limit)) if got else None

    with ThreadPoolExecutor(workers) as pool:
        jobs = [j for j in pool.map(plan, tiles, chunksize=8) if j]
    left = Counter(c for _, need in jobs for c in need)
    total, live, lock, peak = len(left), {}, threading.Lock(), 0

    def load(c):
        lo = np.array(c) * chunk
        return _fetch(arr, lo, np.minimum(lo + chunk, limit))

    def fill(at, need):
        m, p, n = points(at)
        q = _coords(p, n, views, limit)
        lo = np.floor(q.min(1)).astype(int)
        hi = np.minimum(np.floor(q.max(1)).astype(int) + 2, limit)
        box = np.zeros(hi - lo, np.float32)
        for c in need:
            a = np.array(c) * chunk
            data = live[c].result()
            s, e = np.maximum(a, lo), np.minimum(a + data.shape, hi)
            if (s < e).all():
                box[tuple(map(slice, s - lo, e - lo))] = data[tuple(map(slice, s - a, e - a))]
        r = ndi.map_coordinates(box, q - lo[:, None], order=1, mode="nearest")
        r = np.clip(np.round(r), 0, 255).astype(np.uint8).reshape(len(views), LAYERS, -1)
        for i, v in enumerate(views):
            for d in range(LAYERS):
                out[v][d][at][m] = r[i, d]
        with lock:
            for c in need:
                left[c] -= 1
                if not left[c]:
                    del live[c]

    with ThreadPoolExecutor(downloads) as net, ThreadPoolExecutor(workers) as pool:
        running = set()
        try:
            for at, need in jobs:
                while running and (len(live) >= max_live or len(running) >= 64 * workers):
                    done, running = wait(running, return_when=FIRST_COMPLETED)
                    [f.result() for f in done]
                with lock:
                    for c in need:
                        if c not in live:
                            live[c] = net.submit(load, c)
                    peak = max(peak, len(live))
                running.add(pool.submit(fill, at, need))
            [f.result() for f in running]
        except BaseException:
            net.shutdown(wait=False, cancel_futures=True)
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    if stats is not None:
        stats.update(chunks=total, gigabytes=total * float(np.prod(chunk)) / 1e9, seconds=time.time() - t0, peak_live_chunks=peak)
    return out
