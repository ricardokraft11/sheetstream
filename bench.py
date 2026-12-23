"""Before/after on whole real meshes: seconds, chunks and gigabytes downloaded, peak memory, and equality of the output.
Each method runs in its own process so that peak memory is its own. Usage: bench.py READER_V5_SRC MESH VOLUME_KEY OUT.jsonl"""
import json, resource, subprocess, sys, time, hashlib
from pathlib import Path
BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
def one(method, src, mesh, vol):
    sys.path[:0] = [src, str(Path(__file__).resolve().parent)]
    import numpy as np, reader_v5.cli as R
    from sheetstream.sampler import sample_layers
    zyx, ok, meta = R.load_mesh(Path(mesh)); big = R.upsample_mesh(zyx, R.mesh_normals(zyx, ok), ok, round(1 / meta["scale"][0]))
    arr = R.open_array(vol if vol.startswith("http") else BUCKET + vol); C = np.array(arr.chunks); seen = []; load = R.load_box
    def counted(a, lo, hi):
        seen.append(int(np.prod((np.array(hi) - 1) // C - np.array(lo) // C + 1))); return load(a, lo, hi)
    R.load_box = counted; base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; st = {}; t = time.time()
    s = (R.sample_layers(arr, *big) if method == "reader-v5" else sample_layers(arr, *big, stats=st))[1.0]
    n = st.get("chunks", sum(seen))
    print(json.dumps(dict(mesh=Path(mesh).name, method=method, page=list(big[2].shape), cm2=round(float(big[2].sum()) * (float(vol.split('-')[1][:-2]) / 1e4) ** 2, 2), seconds=round(time.time() - t, 1), chunks=n, gigabytes=round(n * float(np.prod(C)) / 1e9, 3),
          peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), start_gb=round(base / 1e6, 2), sha256=hashlib.sha256(s.tobytes()).hexdigest())))
if __name__ == "__main__":
    if sys.argv[1] == "--one": one(*sys.argv[2:])
    else:
        src, mesh, vol, out = sys.argv[1:5]
        for m in ("sheetstream", "reader-v5"):
            r = subprocess.run([sys.executable, __file__, "--one", m, src, mesh, vol], capture_output=True, text=True)
            line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else json.dumps(dict(mesh=mesh, method=m, error=r.stderr[-400:]))
            open(out, "a").write(line + "\n"); print(line, flush=True)
