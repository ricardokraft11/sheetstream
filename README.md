# sheetstream: Reader V5 from mesh to ink, with 4 to 6 times less to download

[Reader V5](https://github.com/DomRusso2/reader-v5) reads ink straight from a tifxyz mesh and an online scan. Before the network sees
anything, it has to fetch the scan around the sheet. For every 256 px block of the page it loads the whole bounding box of that
block. A sheet is thin and tilted, so most chunks in the box are never touched by it, and neighbouring blocks load the same chunks
again.

`sheetstream` works out which chunks the sheet needs, fetches each one once, shares it between the blocks that use it and drops it
after the last one. **The 21 layers that reach the network are byte for byte the same.** So are the ink maps.

Measured on whole public meshes over a home connection (about 8 MB/s), same machine, first run of each:

| Mesh | cm² | Download | Time to sample | Peak memory |
|---|---|---|---|---|
| PHerc0483B_t275_s005 | 1.04 | 1.73 → **0.36 GB** | 229 → **41 s** | 1.13 → 0.79 GB |
| PHerc0191_t275_s001 | 2.27 | 3.29 → **0.67 GB** | 395 → **77 s** | 1.47 → 0.92 GB |
| PHerc1545_t269_s000 | 1.08 | 1.01 → **0.31 GB** | 125 → **37 s** | 0.96 → 0.70 GB |
| Sum | 4.4 | 6.03 → **1.34 GB** | 748 → **156 s** (4.8x faster) | |

Left of each arrow, reader-v5 as published; right, the same command with `sheetstream`. The SHA-256 of the layers is the same in all three.

Two of the meshes were run twice more. The speed-up moved with the network, from 2.9x to 8.1x per run; the gigabytes and the hashes
did not change ([logs](results/)). In every pair `sheetstream` ran first, so it had no warm cache to help it.

**On a fast network the time gain is small.** On a Colab CPU machine, three rounds of the same three meshes took 55 s with the original
and 42 s with `sheetstream` (1.3x), and the original was faster in 2 of the 9 pairs. Peak memory fell from 1.2-2.1 GB to 0.7-1.0 GB
([log](results/bench_colab_cpu.jsonl)). Use it for the download and the memory, or on a home connection for the time.

Counted without downloading, on 25 public meshes of six scrolls: **168 GB down to 34 GB**, 3.9 to 6.2 times less per mesh.
The First Letters segments: PHerc0306B from 28.2 GB to 6.4 GB, PHerc0343 from 9.3 GB to 1.9 GB, PHerc0211 from 6.5 GB to 1.4 GB.

It comes in two parts:

- **[A patch for reader-v5](patches/)** that replaces `sample_layers` in `cli.py`. Same command line, same output. The 30 tests of
  reader-v5 pass with it. Offered upstream as [reader-v5 #1](https://github.com/DomRusso2/reader-v5/pull/1).
- **`python -m sheetstream.sweep`**, which reads a list of meshes in one run: both layer orders from one download, the next meshes
  downloaded while the current one is read, and a run that can be stopped and started again.

![PHerc0306B: published Reader V3 and V4 maps, Reader V5 through sheetstream, and the same with the layers in the opposite order](figures/control_0306B.jpg)

PHerc0306B, read by Reader V5 through `sheetstream` straight from the online scan. Same crop in the four panels.

## Install

```bash
git clone https://github.com/DomRusso2/reader-v5
pip install ./reader-v5 "zarr>=3" fsspec aiohttp
pip install ./sheetstream        # the folder you cloned this repository into
curl -L -o reader-v5.pt https://huggingface.co/domenicor046/reader-v5/resolve/main/reader-v5.pt
```

## Use

One mesh, from Python, in place of `reader_v5.cli.sample_layers`:

```python
from sheetstream.sampler import sample_layers
layers = sample_layers(scan, zyx, normals, valid)[1.0]      # (21, H, W) uint8
```

Many meshes. One JSON line per mesh, with paths relative to the jobs file and the volume as its key in the open-data bucket, a URL or
a local path ([example](examples/jobs.jsonl)):

```json
{"id": "PHerc0175A_t275_s000", "mesh": "meshes/PHerc0175A_t275_s000.tifxyz", "volume": "PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr"}
```

```bash
python -m sheetstream.sweep --jobs jobs.jsonl --out out --ckpt reader-v5.pt
```

For every mesh, `out/` gets the ink map in both layer orders, a picture of the papyrus surface, and a JSON file with the share of the
page above 0.3, 0.5 and 0.7, the two layer-order scores and the timings. A mesh whose JSON exists is skipped.

## Check on the First Letters segments

Does the whole chain, from the online scan to the ink map, bring back letters that are already accepted? The lines that won First
Letters on three scrolls were cropped from the public segments and read with `sweep`. The Reader V5 README lists 0211 and 0306B among the scrolls
it was never trained on. The maps are compared with the Reader V3 and V4 maps published with those segments. The opposite layer order
is the negative control.

| Segment | Correlation with Reader V3 map | same, layers reversed | AUC against Reader V3 map | same, layers reversed | Letters visible |
|---|---|---|---|---|---|
| PHerc0306B | **0.87** | -0.04 | 0.97 | 0.47 | yes, clear |
| PHerc0343 | **0.87** | 0.23 | 0.97 | 0.66 | yes, clear |
| PHerc0211 | **0.80** | 0.14 | 0.94 | 0.62 | yes, blurrier |

For scale, the published V3 and V4 maps correlate with each other at 0.84 to 0.89. In all three the letters are gone when the layers
are reversed. This measures agreement between networks on known lines, not an independent reading. Numbers, including V4:
[results/control.json](results/control.json). Figures: [0306B](figures/control_0306B.jpg), [0343](figures/control_0343.jpg),
[0211](figures/control_0211.jpg).

## Reproduce

```bash
pip install pytest && PYTHONPATH=. pytest tests                              # same output as reader-v5, each chunk fetched once
python count_chunks.py MESH_FOLDER...                                         # download size before and after, nothing downloaded
python bench.py reader-v5/src MESH_FOLDER VOLUME_KEY results/bench.jsonl      # seconds, gigabytes, peak memory, SHA-256 of the layers
```

`patches/0001-*.patch` applies to reader-v5 at commit `6b9b3d2` with `git am`.

## Limits

- The gain is in the download. Reading time on the GPU does not change, and in a data centre the time saved is a few seconds per mesh.
- Working out the chunks costs about one second of CPU per cm² of sheet. With the scan on a local disk, the original sampler is
  already fast and can be faster.
- Scans in one huge chunk, or in chunks above 512 voxels, are read in 128 voxel pieces, which gives no gain if the file is compressed.
- Only level 0 of 8 to 9.4 µm scans has been measured. The patch also covers `--level` and `--view`; `--view` is in the tests.
- The ink maps are the output of Reader V5. They are not a reading.

## Licences and credits

Code: MIT. The network, its weights (CC BY-NC 4.0) and the original sampler are by Domenico Russo. Scans: Vesuvius Challenge open data
(CC BY-NC 4.0). Meshes used here: [Ahggggg/first-letters-clean-sheets](https://github.com/Ahggggg/first-letters-clean-sheets),
[Bullo27/first-letters-survey](https://github.com/Bullo27/first-letters-survey), and the First Letters segments of the open-data bucket
(PHerc0343 by Erwin Nieuwlaar, PHerc0211 by Priyank Aranke, PHerc0306B by Liam Warner and Nicola Bodill).
