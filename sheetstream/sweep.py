"""Read many tifxyz meshes with Reader V5, straight from the online scans, in one resumable run.

One JSON line per mesh in the jobs file: {"id": "...", "mesh": "folder/", "volume": "PHerc.../volumes/....zarr"}
For each mesh, in OUT: ID_forward.png and ID_reverse.png (ink maps, both layer orders from one download), ID_ct.jpg
(the papyrus surface) and ID.json (numbers and timings, written last, so a mesh with a JSON is finished and is skipped).
The next meshes are downloaded while the current one is read, so a GPU does not wait for the network.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from reader_v5.cli import load_mesh, mesh_normals, open_array, rescale, upsample_mesh
from reader_v5.infer import find_direction, read_slab
from reader_v5.network import load_reader

from .sampler import sample_layers

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def prepare(job: dict, a) -> tuple[np.ndarray, np.ndarray, dict]:
    zyx, ok, meta = load_mesh(Path(a.jobs).parent / job["mesh"])
    nrm = mesh_normals(zyx, ok)
    up = min(max(round(1 / float((meta.get("scale") or [0.05])[0])), 1), 20)
    page, stats = upsample_mesh(zyx, nrm, ok, up), {}
    url = job["volume"] if "://" in job["volume"] or os.path.exists(job["volume"]) else BUCKET + job["volume"]
    return sample_layers(open_array(url, 0), *page, downloads=a.downloads, stats=stats)[1.0], page[2], stats


def write(path: Path, img: np.ndarray, *opt) -> None:
    tmp = path.with_name("tmp_" + path.name)
    if not cv2.imwrite(str(tmp), img, *opt):
        raise OSError(f"could not write {path}")
    os.replace(tmp, path)


def read_one(model, job, st, ok, stats, a, out: Path, device: str) -> dict:
    t = time.time()
    s = rescale(st, None, a.scale)
    _, f, r = find_direction(model, s, device=device)
    rec = dict(job, page=list(ok.shape), valid=round(float(ok.mean()), 4), side_forward=round(f, 3), side_reverse=round(r, 3), sampling=stats)
    small = lambda u: u if a.full else cv2.resize(u, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    for name, rev in (("forward", False), ("reverse", True)):
        m, _ = read_slab(model, s, reverse=rev, passes=a.passes, overlap=a.overlap, batch_size=a.batch_size, device=device)
        m = np.where(ok, cv2.resize(m, ok.shape[::-1]) if m.shape != ok.shape else m, 0)
        rec[name] = {f"above_{q}": round(float((m[ok] > q).mean()), 5) for q in (0.3, 0.5, 0.7)} if ok.any() else {}
        write(out / f"{job['id']}_{name}.png", small(np.clip(np.round(m * 255), 0, 255).astype(np.uint8)))
    write(out / f"{job['id']}_ct.jpg", small(st[9:12].mean(0).astype(np.uint8)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    rec["reading_seconds"] = round(time.time() - t, 1)
    tmp = out / f"{job['id']}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, out / f"{job['id']}.json")
    return rec


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m sheetstream.sweep", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", required=True, help="reader-v5.pt")
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--passes", type=int, default=1, choices=[1, 4, 8])
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--downloads", type=int, default=32, help="parallel requests per mesh")
    p.add_argument("--prefetch", type=int, default=2, help="meshes downloaded ahead of the reader")
    p.add_argument("--full", action="store_true", help="save maps at full size instead of half")
    p.add_argument("--minutes", type=float, default=float("inf"), help="start no new mesh after this time")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    todo = [j for j in map(json.loads, filter(str.strip, open(a.jobs))) if not (out / f"{j['id']}.json").exists()]
    print(f"{device}, {len(todo)} meshes to read", flush=True)
    model, t0 = load_reader(a.ckpt, device), time.time()
    waiting, ready = queue.Queue(), queue.Queue(maxsize=a.prefetch)
    for j in todo:
        waiting.put(j)

    def work():
        while (time.time() - t0) / 60 < a.minutes:
            try:
                j = waiting.get_nowait()
            except queue.Empty:
                break
            try:
                ready.put((j, prepare(j, a)))
            except (Exception, SystemExit) as e:
                ready.put((j, f"{type(e).__name__}: {e}"))
        ready.put(None)

    open_workers = a.prefetch
    for _ in range(a.prefetch):
        threading.Thread(target=work, daemon=True).start()
    n = failed = 0
    while open_workers:
        item = ready.get()
        if item is None:
            open_workers -= 1
            continue
        j, r = item
        if isinstance(r, str):
            failed += 1
            print(f"FAILED {j['id']}: {r}", flush=True)
            continue
        rec = read_one(model, j, *r, a, out, device)
        n += 1
        print(f"{n}/{len(todo)} {j['id']} {rec['page']} side {rec['side_forward']:.2f}/{rec['side_reverse']:.2f} ink>0.5 {rec['forward']['above_0.5']:.4f}/{rec['reverse']['above_0.5']:.4f} "
              f"{r[2]['gigabytes']:.2f} GB in {r[2]['seconds']:.0f} s, read in {rec['reading_seconds']:.0f} s, total {time.time() - t0:.0f} s", flush=True)
    print(f"done: {n} read, {failed} failed", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
