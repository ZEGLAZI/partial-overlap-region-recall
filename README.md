# Exact Bounds on Differences in Region Recall from Partial Overlap Measurements

[Oussama Zeglazi](https://orcid.org/0000-0002-5451-5996) · LRIT URAC 29, Faculty of Sciences, Mohammed V University, Rabat, Morocco

Two detectors may localize the same object with different boxes. If only its area and overlaps with reference boxes are known, several annotated rectangles may be possible. We compute the smallest and largest recall differences attained by using the **same rectangle for both detectors at every threshold**. The code also determines which annotations need another check when a new detector is evaluated.

## Reproduce the study

Version **3.1.0** provides two ways to reproduce the comparisons. The **video experiments** run from a clean checkout and public benchmark files. They include the comparison of 31,261 pedestrian occurrences and the follow-up on 9,276 earlier occurrences. The **complete study** also needs 88 numerical files for the road measurements, controls and recorded timings. This checkout includes the [exact file list and SHA-256 digests](records/SHA256SUMS). All 88 inputs are available on [Zenodo v1](https://doi.org/10.5281/zenodo.25353189).

The search operates on measurements and prediction lists. The annotations used to verify individual answers are kept separate from the search. No benchmark photographs, video frames, model weights or publication files are included here.

## Quick start

Use Bash on Linux or WSL with Python 3.12 and a C++17 compiler. Read the [source conditions](docs/DATA_SOURCES.md) before retrieving data. To select a specific revision after cloning use `git checkout --detach COMMIT` with its full identifier.

```bash
git clone https://github.com/ZEGLAZI/partial-overlap-region-recall.git
cd partial-overlap-region-recall
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
g++ --version
python -B tools/replay.py --run videos --download --workdir ../recall-video
```

The first run obtains 33 MOT15 text files and the official MOT17 label archive. It verifies the source digests and keeps the inputs in `../recall-cache`. The code only reads labels, geometry and detections. No video image is downloaded. To work offline afterwards, omit `--download`. To specify another cache, add `--cache PATH`. The [manual cache instructions](docs/REPRODUCTION.md#video-inputs) give all the source paths.

The video run verifies **44 rows** across Tables 7, 10, S3 and S6–S8. Check `../recall-video/report/table_10.csv`. With the same prior answers and checking order the two procedures need **3,385 and 3,117 checks**. Retaining one rectangle across thresholds and comparisons saves **268 / 3,385 = 7.92%**. The first six-video experiment also has a [standalone command](#rebuild-the-six-video-experiment-from-public-inputs) using 18 public files and no MOT17 input. The [geometry tests](#check-the-geometry) need no benchmark data.

## Reproduce all 18 tables

Download the 93 files from [Zenodo v1](https://doi.org/10.5281/zenodo.25353189) into `../dataset` (extract first if needed). From the repository root, restore the 88 inputs using the included utility. It checks all files against the frozen manifest before writing to a new directory.

```bash
python -B ../dataset/restore_records.py --out ../records
```

 The [dictionary](records/README.md) lists the contents. Set `--records` to the directory containing `card/`, `potholes/`, `mixed/`, `checks/`, `six/` and `timing/`. The example uses `../records`. Do not select the manifest directory inside the checkout.

```bash
python -B tools/replay.py --run verify --records ../records
python -B tools/replay.py --run all --records ../records --download --workdir ../recall-full
```

The working directory must be new and outside the checkout. To run again, choose another name or omit `--workdir` to use temporary storage. The replay starts with fixed proposal boxes, scores, measurements and reference responses. It rebuilds the video packets and threshold witnesses, recomputes the window selection, decision bounds, rankings and numbers of checks, and summarizes the recorded timings. Python assertions must be enabled. For another C++17 compiler set `CXX` to its executable. The reference environment is CPython 3.12.16 on Linux, NumPy 2.3.5, SciPy 1.17.0 and GNU g++ 14.2.0.

A successful full run reports **37 matching output digests**, **137 verified rows in 18 tables** and **268 / 3385 = 7.92%**. Open `../recall-full/report/` to inspect the CSV files. Table 2 has two panels, exported separately. Use `--run original` for the first group of analyses or `--run reuse` for the video analyses including the timing check. These modes use the same inputs as `--run all`. For the input-to-output mapping, see the [detailed protocol](docs/REPRODUCTION.md). Record the output of `git rev-parse HEAD` with the results.

## Locate the results

The following paths are relative to the generated directory `../recall-full/`. Run any commands in the last column there. The full command already performs these checks. A [guide to Tables S1–S8](docs/REPRODUCTION.md#files-for-the-eight-supporting-tables) lists inputs, filters and units.

| Paper result | What to inspect | Output or check |
|---|---|---|
| Table 1 | CARD populations, 709 stereo pairs and 849 occurrences, `experiment/inputs/pairs.csv` | `report/table_01.csv` |
| Table 2, Fig. 4a | Forced decisions and unique rectangles by anchor count, `experiment/results/anchor_prefix_regions.csv` | `report/table_02b.csv` |
| Tables 3–4, Figs. 4b–5 | `experiment/results/paired_ranking_bounds.csv` and `paired_ranking_sensitivity.csv` | `python access_example/check.py` for the six- and seven-anchor test on 64 pothole regions |
| Table 5, Fig. 6 | `experiment/precision_inputs/` and `experiment/results/precision_summary.csv` | `python experiment/precision_checks.py` |
| Table 6, Figs. 1 and 3 | `v2/results/coupling.csv` and `curator/inputs/` | `v2/tables/` |
| Table 7 | `v2/results/policies.csv`, `randomized.csv` and `replicates.csv` | `report/table_07.csv` |
| Table 8 | `v2/profile/`, `v2/profile_mot15/` and `v2/scaling/` | `v2/tables/` |
| Fig. 7 | Threshold witnesses, `average/results/checks.csv` and `average/results/intervals.csv` | `python average/check.py` |
| Table 9 | `access/observations/` and `access/results/summary.csv` | `python access/check.py` |
| Table 10, Fig. 8 | `reuse/output/results.csv`, `history.csv`, `ties.csv` and `example.json` | `python reuse/run.py` |

For the first MOT17 panel use the 707 occurrences in 35 frames. For the second use the 694 occurrences in 35 different frames, identified as `later` or `Pooled-MOT17` in older files. The two TUD recordings contain 1,502 occurrences. On these two recordings, accounting for the same rectangle at all ten thresholds raises the lower endpoint from −0.29 to +2.56 percentage points.

For the follow-up on the 9,276 earlier occurrences, sum `bridge_fixed` and `joint_fixed` in `reuse/output/old_ties.csv`. The totals are 3,562 and 3,225 checks. TUD-Stadtmitte contributes 288 to each. In `history.csv` the rows with `earlier=1` and `stage=checked` use only answers obtained in the forward comparison. The reverse order and full prior information are separate sensitivity analyses.

## Draw the figures

Run the following from the repository root after the full calculation. The examples use `../records` and `../recall-cache`. For different paths, add `--records PATH` and `--cache PATH` to the plotting command. The first plotting command generates seven figures without accessing any network resource.

```bash
python -m pip install -r requirements-figures.txt
python -B tools/figures.py --workdir ../recall-full --out ../recall-plots
```

Figure 5 alone needs the original three photographs. Choose either of these commands to draw all eight figures. The first retrieves exactly three public images from [Rui Fan and colleagues](https://github.com/ruirangerfan/stereo_pothole_datasets/tree/a6cc8e7354da4503b0ee03d15058df131a645195/dataset2/rgb). The second reads the same files from a local directory containing `05.png`, `27.png` and `29.png`. Both check the SHA-256 digests and Git blob identifiers. The decisions illustrated in the figure are tested during the numerical replay without pixels.

```bash
python -B tools/figures.py --workdir ../recall-full --download --out ../all-figures
python -B tools/figures.py --workdir ../recall-full --photos ../dataset2/rgb --out ../local-figures
```

For embedded base fonts in figures 2 and 4, install Ghostscript and add `--embed`. Font and PDF metadata can vary with platform.

## Check the geometry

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

## Rebuild the six-video experiment from public inputs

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

## Licence and attribution

The [MIT licence](LICENSE) covers the original evaluation software. Data and derived records retain the applicable [terms of their sources](docs/DATA_SOURCES.md), including non-commercial and share-alike conditions where applicable. See the [credits](docs/SOURCE_CREDITS.txt). Cite the software via [CITATION.cff](CITATION.cff) and cite the original data providers separately.
