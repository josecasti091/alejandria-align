# ALIGN V8.1 — overlap-aware streaming ink inference

An experimental contribution by **José Castillejo / Proyecto Alejandría** to the Vesuvius Challenge Progress Prizes (December 2026), developed with AI assistance. It optimizes a **two-window depth ensemble**, not the default one-window reader. The original Vesuvius Challenge model is unchanged. No new writing or ink detection accuracy improvement is claimed.

## Result in brief

On a 1024 × 1024 region of PHerc0841/w00 (220 overlapping 128-pixel tiles), we compared four actual HTTPS-streamed runs. Every completed run produced **bit-identical float32 probability maps and 8-bit TIFFs**.

| Method | Wall time (s) | GETs | CT payload (MB) | Average precision | AUROC |
|---|---:|---:|---:|---:|---:|
| Two separate caches | 123.391 | 128 | 221.446 | 0.635896 | 0.850284 |
| Fused read | 99.769 | 64 | 110.723 | 0.635896 | 0.850284 |
| Split with shared cache | 106.686 | 64 | 110.723 | 0.635896 | 0.850284 |
| Fused with bounded prefetch | 83.699 | 64 | 110.723 | 0.635896 | 0.850284 |

![Measured time comparison](benchmark.svg)

The fused prefetch run was 32.17% faster than the separate-cache comparator and 21.55% faster than the shared-cache comparator, with 50% less CT payload than separate caches. The shared cache alone also halves network requests; that is an essential control. The time figures are **one completed observation per mode**, not repeated medians: attempts to run the default single-window control and confirm prefetch stopped on public service HTTP 503; no incomplete test is counted. Earlier smaller tests found the official default faster and more accurate than the two-window ensemble. We do not claim to beat the default, generalize to a whole roll or GPU, or invent caching or prefetching.

## How it works

* On-demand read-only native Zarr adapter fetches real PHerc0841 level-2 chunks from public S3 and exactly reproduces the official centered 84→21 preparation. Two explicitly confirmed missing keys obey Zarr's declared zero fill; they are not treated as measured CT.
* The union of two overlapping 17-plane windows consists of 19 real planes. The two windows retain independent official normalization and the same model, stride 64, Hann blend and TIFF accumulation.
* Bounded read-ahead schedules the current and next two tile footprints, max 2 HTTP workers and 4 pending futures. No labels or prediction values are used to choose requests; all native source hashes are verified. No new weights or learned stage.

## Reproduction

Use a new Linux Python 3.12 environment. Install torch==2.16.0+cpu from the official CPU index, requirements-official.txt, requests and einops. The original source and weights are not redistributed. The pinned source is [Villa commit 47a9c37](https://github.com/ScrollPrize/villa/tree/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0); model [ink_9um](https://huggingface.co/scrollprize/ink_9um), SHA256 e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab. Restore scripts validate all source hashes. The local test patch adds opt-in ensemble modes and a pinned checkpoint verification harness. A separate scientific-only V8 proposal is included, not an accepted upstream merge.

In a **copy** (never overwrite archived results):

```sh
python restore_official.py
python patch_infer.py
python patch_v8.py
python -m unittest -v test_remote_store.py test_prefetch.py
python reference_remote.py
python worktree/ink-detection/scripts/prepare_9um_isotropic_input.py reference-source.zarr reference-official.zarr --level 2 --workers 2
python prepare_labels_remote.py
```

Compare the official prepared array with reference-prepared.npy and official-reference-equality.json. Select a bounded predeclared trial protocol before inference; the original benchmark order is in remote-plan.json. On a working copy, the following performs the original benchmark and optional prefetch. It can incur substantial bandwidth, so do not run unnecessary repeats, and stop on service errors:

```sh
export ALIGN_CHECKPOINT="$PWD/step-075000.pth"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python benchmark_remote.py
python benchmark_prefetch.py
python score_remote.py
python audit_remote_receipts.py
```

Recorded experiment: four completed modes, one each, as shown above; after interruption, the preserved protocol in resume_after_interruption.py records the order. The single control returned HTTP 503 at first chunk. A confirmation attempt after cooldown stopped at 165/220 blocks on another 503. See remote-service-note.md. Timing excludes common reference/mask acquisition and model load, includes actual remote GET/pooling plus official inference/TIFF writing. Modern public source: [PHerc0841](https://scrollprize.org/data_browser/PHerc0841). The benchmark ROI (Y=2560, X=2944, level2) expands previous crops; it is **not** a new independent scroll. 297,979 matching existing supervised/validation pixels, 33,702 positives. AP/AUC independently recomputed by tied scores. See remote-results.json, remote-receipt-audit.json, remote-reference.json, and the per-run receipts.

This contribution contains code, documentation and numerical results only. CT pixels, labels, predictions, raw images and external weights are excluded. [Vesuvius data terms](https://scrollprize.org/data); [Progress Prizes](https://scrollprize.org/prizes#progress-prizes). Credit to the Vesuvius Challenge team and upstream model/data authors; the public Villa license is MIT (see LICENSE and NOTICE).
