"""The sampler must return exactly what reader_v5.cli.sample_layers returns, and fetch each chunk at most once."""
import threading

import numpy as np
import pytest
import reader_v5.cli as R
from sheetstream.sampler import sample_layers


class Scan:
    """In-memory scan that records every request."""

    def __init__(self, data, chunks, fail_first=0):
        self.data, self.chunks, self.shape, self.dtype = data, chunks, data.shape, data.dtype
        self.calls, self.lock, self.fail = [], threading.Lock(), fail_first

    def __getitem__(self, box):
        with self.lock:
            self.calls.append(tuple((s.start, s.stop) for s in box))
            if self.fail:
                self.fail -= 1
                raise OSError("dropped connection")
        return self.data[box]


def sheet(shape, tilt, offset, holes, rng):
    h, w = shape
    y, x = np.mgrid[:h, :w].astype(np.float32) * 20
    z = offset + tilt[0] * y + tilt[1] * x + 6 * np.sin(x / 90)
    zyx = np.stack([z, 20 + y, 25 + x], -1).astype(np.float32)
    ok = rng.random((h, w)) > holes
    zyx[~ok] = -1
    return zyx, ok


CASES = {
    "flat": dict(tilt=(0, 0), offset=60, holes=0),
    "tilted": dict(tilt=(0.4, 0.25), offset=20, holes=0),
    "holes": dict(tilt=(0.2, -0.1), offset=70, holes=0.15),
    "leaves the scan": dict(tilt=(-0.3, 0.1), offset=60, holes=0),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("views", [(1.0,), (0.5, 1.5)])
def test_same_output_as_reader_v5(name, dtype, views):
    rng = np.random.default_rng(3)
    data = rng.integers(0, np.iinfo(dtype).max, (190, 300, 420), dtype=dtype, endpoint=True)
    zyx, ok = sheet((13, 18), rng=rng, **CASES[name])
    page = R.upsample_mesh(zyx, R.mesh_normals(zyx, ok), ok, 20)
    scan = Scan(data, (32, 32, 32))
    stats = {}
    new, old = sample_layers(scan, *page, views=views, stats=stats), R.sample_layers(Scan(data, (32, 32, 32)), *page, views=views)
    assert new.keys() == old.keys()
    for v in views:
        assert old[v].any() and np.array_equal(new[v], old[v])
    assert len(scan.calls) == len(set(scan.calls)) == stats["chunks"]


def test_dropped_connection_is_retried(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    rng = np.random.default_rng(1)
    data = rng.integers(1, 255, (190, 300, 420), dtype=np.uint8)
    zyx, ok = sheet((6, 6), rng=rng, **CASES["flat"])
    page = R.upsample_mesh(zyx, R.mesh_normals(zyx, ok), ok, 20)
    assert np.array_equal(sample_layers(Scan(data, (64, 64, 64), fail_first=3), *page)[1.0], sample_layers(Scan(data, (64, 64, 64)), *page)[1.0])


def test_error_reaches_the_caller(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    rng = np.random.default_rng(1)
    zyx, ok = sheet((6, 6), rng=rng, **CASES["flat"])
    page = R.upsample_mesh(zyx, R.mesh_normals(zyx, ok), ok, 20)
    with pytest.raises(OSError):
        sample_layers(Scan(np.ones((190, 300, 420), np.uint8), (64, 64, 64), fail_first=10**6), *page)


def test_few_live_chunks_still_finishes():
    rng = np.random.default_rng(2)
    data = rng.integers(0, 255, (190, 300, 420), dtype=np.uint8)
    zyx, ok = sheet((13, 18), rng=rng, **CASES["tilted"])
    page, stats = R.upsample_mesh(zyx, R.mesh_normals(zyx, ok), ok, 20), {}
    low = sample_layers(Scan(data, (32, 32, 32)), *page, max_live=4, stats=stats)[1.0]
    assert np.array_equal(low, R.sample_layers(Scan(data, (32, 32, 32)), *page)[1.0])


def test_mesh_outside_the_scan():
    zyx, ok = sheet((6, 6), tilt=(0, 0), offset=5000, holes=0, rng=np.random.default_rng(0))
    page = R.upsample_mesh(zyx, R.mesh_normals(zyx, ok), ok, 20)
    with pytest.raises(SystemExit):
        sample_layers(Scan(np.zeros((50, 50, 50), np.uint8), (32, 32, 32)), *page)
