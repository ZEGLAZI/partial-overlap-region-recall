# Exact Bounds on Differences in Region Recall from Partial Overlap Measurements

[Oussama Zeglazi](https://orcid.org/0000-0002-5451-5996) · LRIT URAC 29, Faculty of Sciences, Mohammed V University, Rabat, Morocco

Two detectors may localize the same object with different boxes. If only its area and overlaps with reference boxes are known, several annotated rectangles may be possible. We compute the smallest and largest recall differences attained by using the **same rectangle for both detectors at every threshold**. The code also determines which annotations need another check when a new detector is evaluated.

## Licence and data

The original evaluation software is released under the [MIT licence](LICENSE). The datasets, detector outputs, pretrained models and third-party material remain subject to their own [source terms](docs/DATA_SOURCES.md). The licence for this code does not cover the article or the data. Use [CITATION.cff](CITATION.cff) for the software citation.

## Choose a reproduction route

| Goal | Inputs beyond the checkout | Entry point |
|---|---|---|
| Understand the ambiguity with three lists | Python standard library | [Small example](#1-check-the-geometry) |
| Verify the algorithms against enumeration | C++17 compiler | [Geometry tests](#1-check-the-geometry) |
| Recompute the six-video experiment from public inputs | 18 pinned text files, downloaded on request | [Public-source reconstruction](#2-rebuild-the-six-video-experiment) |
| Reproduce all reported numerical comparisons from the recorded inputs | Separate evaluation archive `ESM_2.zip` | [Full replay](#3-run-the-full-numerical-replay) |
| Recreate all eight main figures locally | Same archive and optional plotting packages | [Figures](#4-regenerate-the-figures) |

The repository contains source code, protocols, source identifiers and checksums. The paper, supplementary files, source images and evaluation records are kept outside Git. The six-video reconstruction runs independently of the evaluation archive. The full replay needs that archive because the raw public datasets alone do not contain the fixed predictions or the original timing records.

## Environment

Run the commands below from the repository root in Bash on Linux or WSL. The tested environment used CPython 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and GNU g++ 14.2.0. Use Python 3.12 with `venv`, a C++17 compiler and a writable temporary directory. No GPU or model download is needed for the numerical checks.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python --version
g++ --version
```

For another C++17 compiler, set `CXX` to its executable, for example `export CXX=clang++`. Leave Python assertions enabled. Do not use `python -O` or set `PYTHONOPTIMIZE`. The two small tests work without NumPy and SciPy.

## 1. Check the geometry

```bash
python -B tools/example.py
python -B tools/smoke.py
```

The example constructs two cases with identical pairwise counts and identical decision triples at each threshold. Given two zero counts, the summaries permit both 1 and 2. A common rectangle fixes the answer to 1 in the first case and 2 in the second.

The smoke test compiles the [pair solver](reuse/pairs.cpp), [joint block search](reuse/triple.cpp) and [independent sweep](reuse/sweep.cpp) in a temporary directory. The expected output is

```text
1005 cases verified, including 100 inconsistent records.
510 projection tests, 90 strict enlargements.
```

These checks use a fixed seed of 2361 for the random small images. The projection checks examine every nonempty subset of two eight-element grids. GitHub Actions uses only these data-free checks.

## 2. Rebuild the six-video experiment

### Inputs

The [input manifest](reuse/sources.json) lists the exact paths, repository revisions, Git blob IDs and SHA-256 digests of the 18 inputs. For each of six MOT15 training sequences, two files supply the image grid and the reference annotations, and one supplies the Faster R-CNN detections. No video frames are downloaded.

The sources are the [archived MOT15 labels and metadata](https://github.com/jiahongljh/OA-MOTAKF/tree/ff2036cf4ddee289aec4d9e5cc03bdd734580b7a/benchmarks/MOT15) and [detections distributed with SORT](https://github.com/abewley/sort/tree/2236dff5019565958b84df7d871d41cc1db58ac7). Review the [original conditions of use](docs/DATA_SOURCES.md) before downloading.

```bash
python -B tools/six_videos.py --raw ../mot15-cache --download --out ../recall-six
```

Only missing inputs are downloaded. Both the Git blob ID and SHA-256 are checked. If the files are already available, omit `--download` and use an unused output path.

```bash
python -B tools/six_videos.py --raw ../mot15-cache --out ../recall-six-offline
```

For manual input preparation, use the directory `../mot15-cache/<sequence>/` and save the exact upstream bytes as `ini`, `gt` and `fr` according to the manifest's `kind` field. Do not add extensions or convert line endings. The cache and results must be separate locations outside the checkout.

### Evaluation protocol

1. The six sequences are ADL-Rundle-6, ADL-Rundle-8, ETH-Bahnhof, ETH-Pedcross2, KITTI-17 and Venice-2. Start at the second frame of each sequence. Retain the 20 highest scoring valid detections per frame, or all detections if fewer are available. An occurrence is one annotated region in one frame.
2. Use integer half-open rectangles after converting one-based coordinates, rounding edges and clipping to the image. Save the area of each target and its IoUs with the preceding frame's detections rounded to hundredths. The query lists are formed after this export.
3. List A contains the current detections. B, named `B1` in the files, uses Kalman filtering and association. C, named `B2`, averages the coordinates of matched detections in consecutive frames and keeps unmatched current detections unchanged. Association maximizes total IoU with a 0.30 cutoff. See [predict.py](reuse/predict.py).
4. Compare A with B, then A with C. Count thresholds reached at 0.50, 0.55, …, 0.95. Each occurrence and each of the ten thresholds receives equal weight within a video. To convert a signed count gap to percentage points of mean recall, multiply by `100 / (10 N)` for that video.
5. The geometric searches read only the measurements and candidate lists. The count responses are computed separately. Visit targets by decreasing initial interval width, skip fixed contributions and stop when the sign is determined or equality is exact. The previous-answer experiment uses the same initial A,C order for each control. Ties follow file order. The sensitivity test uses 1,000 tie permutations per video with PCG64 seeds 17000 through 17005.

The follow-up analysis was developed after the separate comparisons. The [initial design](reuse/design.md), [reuse protocol](reuse/reuse_design.md) and [earlier-record protocol](reuse/archive_design.md) describe the chronology.

### Expected results

The script rebuilds 3,755 frames and 31,261 pedestrian occurrences. It verifies five generated files against the [reference hashes](docs/six-videos.sha256), prints totals and creates `table10.csv`. The other files are `results.csv`, `metric.csv`, `history.csv`, `ties.csv` and `example.json`. The last file gives the example from ADL-Rundle-6, frame 98, fifth occurrence, where the previous answers (4, 4) fix the third count at 5.

| Record | Earlier checks | Fresh A,C | A only | Pair sets D2 | Pair sets and per-threshold triples Dt | Common rectangle D |
|---|---:|---:|---:|---:|---:|---:|
| Six videos, second comparison | 12,016 | 9,344 | 4,879 | 3,517 | 3,385 | 3,117 |

The difference attributable to retaining one rectangle across all three lists and all thresholds is **268 fewer checks out of 3,385**. The difference from a fresh start also includes the information supplied by earlier answers. For the two comparisons combined, the respective totals are 21,360 without reuse and 15,133 with reuse.

For the twelve *separate* comparisons, use the `avg` rows of `results.csv` and the matched-order columns of `metric.csv`. The Jaccard bounds require 49,118 checks, the separate count ranges 31,947, the marginal counts 24,131 and the common rectangle 22,234. This experiment uses decreasing marginal width and has a different order from the previous-answer experiment.

## 3. Run the full numerical replay

Obtain **Online Resource 2** separately from the article's review materials or directly from the corresponding author at [zeglazi.oussama@gmail.com](mailto:zeglazi.oussama@gmail.com). Place the original `ESM_2.zip` beside the checkout. Do not extract and repackage it. The archive paired with software version 3.0.2 has 26,999,629 bytes and SHA-256

```text
7e05fa2b6044c0af936b4c5e13601d510d8a85014fe1b0c51551fbf9e5d2b265
```

```bash
python -B tools/replay.py ../ESM_2.zip
python -B tools/replay.py ../ESM_2.zip --run all --workdir ../recall-full
```

The first command verifies the outer digest, all 452 entries in the inner manifest and the byte identity of 127 files shared with this checkout. The second runs `reproduce.py` and `reuse/run.py` in a new directory. Omitting `--workdir` uses a temporary directory that is removed on exit. Use `--run original` for Tables 1–9 or `--run reuse` for the new comparisons and their controls.

The complete replay checks 46 decision table fragments and 80 files of numerical results, then verifies the geometry, consultation order, historical timings and the new experiments. Expect the messages `PASS. Replayed all additional checks for 31261 targets.` and `PASS. Replayed all additional checks for 9276 targets.`. Commands exit with a nonzero status on a failed check.

### Locate a result

The [guide to Tables S1–S8](docs/REPRODUCTION.md#files-for-the-eight-supporting-tables) lists the inputs, filters and units for the supporting calculations.

The following paths are relative to `../recall-full` after the retained replay. The full replay already runs the listed checks. The corresponding records can be examined separately.

| Paper result | What to inspect | Recompute or verify |
|---|---|---|
| Table 1 | CARD populations, 709 stereo pairs and 849 occurrences, `data/` and `experiment/inputs/` | `python check_tables.py` and `python reproduce.py` |
| Table 2, Fig. 4a | Forced decisions and unique rectangles by anchor count, `experiment/results/anchor_prefix_regions.csv` | `python reproduce.py` |
| Tables 3–4, Figs. 4b–5 | `experiment/results/paired_ranking_bounds.csv` and `paired_ranking_sensitivity.csv` | `python access_example/check.py` for the six- and seven-anchor test on 64 pothole regions |
| Table 5, Fig. 6 | `experiment/precision_inputs/` and `experiment/results/precision_summary.csv` | `python experiment/precision_checks.py` |
| Table 6, Figs. 1 and 3 | `v2/results/coupling.csv` and `curator/inputs/` | `python v2/check.py` |
| Table 7 | `v2/results/policies.csv`, `randomized.csv` and `replicates.csv` | `python curator/verify_new.py` and `python v2/check.py` |
| Table 8 | `v2/profile/`, `v2/profile_mot15/` and `v2/scaling/` | `python v2/check.py` |
| Fig. 7 | Threshold witnesses, `average/results/checks.csv` and `average/results/intervals.csv` | `python average/check.py` |
| Table 9 | `access/observations/` and `access/results/summary.csv` | `python access/check.py` |
| Table 10, Fig. 8 | `reuse/output/results.csv`, `history.csv`, `ties.csv` and `example.json` | `python reuse/run.py` |

For the first MOT17 panel use the 707 occurrences in 35 frames. For the second use the 694 occurrences in 35 different frames, identified as `later` or `Pooled-MOT17` in older files. The two TUD recordings contain 1,502 occurrences. On these two recordings, accounting for the same rectangle at all ten thresholds raises the lower endpoint from −0.29 to +2.56 percentage points.

For the follow-up on the 9,276 earlier occurrences, sum `bridge_fixed` and `joint_fixed` in `reuse/output/old_ties.csv`. The totals are 3,562 and 3,225 checks. TUD-Stadtmitte contributes 288 to each. In `history.csv` the rows with `earlier=1` and `stage=checked` use only answers obtained in the forward comparison. The reverse order and full prior information are separate sensitivity analyses.

## 4. Regenerate the figures

Run from the checkout root. Only plotting requires these additional packages. The command creates a new directory outside Git and regenerates every plot from its inputs.

```bash
python -m pip install -r requirements-figures.txt
python -B tools/figures.py ../ESM_2.zip --out ../recall-figures
```

The outputs are `Fig1.pdf` through `Fig8.pdf`. With Ghostscript installed, add `--embed` to embed the base fonts in Figs. 2 and 4. Font and PDF rendering differences can change the bytes without changing the labels or numerical results.

## Further checks and limitations

- **Timing.** The default replay checks stored observations. To measure the second comparison locally, first populate the 18-file cache, then run `python reuse/run.py --raw ../mot15-cache --timing ../local-times.csv` from `../recall-full`. Use an unused filename. The reported medians over nine runs were 0.233 s for direct evaluation and 1.455 s for the selective procedure. The benefit is fewer consultations when access is limited.
- **Independent geometry.** The new six-video experiment builds two C++17 implementations and compares their attainable triples. To regenerate the earlier ten-threshold witness files, run `python average/check.py --resolve` in the retained directory with a C# toolchain available. The default check verifies the stored witnesses.
- **Raw image processing.** The complete replay starts from stored detections and candidate banks. Original stereo fitting runs and fresh SAM inference require separate model weights, raw recordings and historical experiment archives. See the [reconstruction commands](docs/REPRODUCTION.md), [source terms](docs/DATA_SOURCES.md) and [temporal implementation](reuse/README.md) for source revisions, optional packages, seeds and timing conventions.
- **Troubleshooting.** For a checksum mismatch, check the exact file revision and line endings. Keep the Git checkout unchanged when testing byte identity. If a target directory exists, choose another name. On systems without `g++`, install a C++17 compiler before attempting the geometry tests.

## Citation

Please cite the software and the original dataset providers separately. See the [credits and source notices](docs/SOURCE_CREDITS.txt).

The code in version 3.0.2 performs the same numerical calculations as version 3.0.1. The source notes, table index and archive checksum follow the revised presentation. To replay the previous archive, use the [corresponding revision](https://github.com/ZEGLAZI/partial-overlap-region-recall/tree/cff9b3001fb2c251d41a5161fb3138257c237cd1).
