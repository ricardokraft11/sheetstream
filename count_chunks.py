"""How many chunks of the scan a mesh asks for, before and after, without downloading anything.
Usage: python count_chunks.py MESH_FOLDER... (needs reader-v5 installed)"""
import json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from reader_v5.cli import load_mesh, mesh_normals, upsample_mesh
from sheetstream.sampler import _touched, LAYERS

def count(folder, side=128, block=256, tile=64):
    zyx, ok, meta = load_mesh(Path(folder)); z, n, k = upsample_mesh(zyx, mesh_normals(zyx, ok), ok, round(1 / meta["scale"][0]))
    chunk, reach = np.array([side] * 3), LAYERS // 2
    limit = np.array(meta.get("volume_shape_zyx") or [1 << 20] * 3)
    asked, touched = 0, set()
    for y in range(0, k.shape[0], block):
        for x in range(0, k.shape[1], block):
            m = k[y:y + block, x:x + block]
            if m.any():
                p = z[y:y + block, x:x + block][m]
                lo = np.clip(np.floor(p.min(0)).astype(int) - reach - 2, 0, limit - 1); hi = np.clip(np.ceil(p.max(0)).astype(int) + reach + 3, lo + 1, limit)
                asked += int(np.prod((hi - 1) // chunk - lo // chunk + 1))
    for y in range(0, k.shape[0], tile):
        for x in range(0, k.shape[1], tile):
            m = k[y:y + tile, x:x + tile]
            if m.any():
                touched |= _touched(z[y:y + tile, x:x + tile][m].astype(np.float64), n[y:y + tile, x:x + tile][m], (1.0,), chunk, limit)
    gb = side ** 3 / 1e9
    return dict(mesh=Path(folder).name, page=list(k.shape), reader_v5_gb=round(asked * gb, 2), sheetstream_gb=round(len(touched) * gb, 2), ratio=round(asked / max(len(touched), 1), 2))

if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(count, sys.argv[1:]):
            print(json.dumps(r), flush=True)
