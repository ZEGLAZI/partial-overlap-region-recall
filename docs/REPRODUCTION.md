# How to reproduce the measurements

Start with the command in the [repository README](../README.md#quick-start). The record checks, conversions, numerical routines, CSV exports and comparisons with the reference digests all run locally. Use a fresh working directory to avoid mixing outputs from different revisions. No reference CSV of the published tables is read by the calculations.

The file [inputs.py](../tools/inputs.py) reads individual arrays and observation files. It groups them in an external working directory for the original numerical kernels. It reconstructs the recorded precision levels by rounding exact intersections using integer arithmetic, with halfway values rounded up. The full replay obtains geometric witnesses for each set of predictions before consulting direct answers. The three-list C++ programs receive only the public geometry and predicted lists.

The table exporter reads the numerical results and the in-memory or locally generated numeric rows. The number of rows across the 19 CSV files is 137. Each CSV has a header. Two separate files correspond to the panels of Table 2. The reference [output hashes](output-sha256.json) cover 37 results, and [row hashes](rows-sha256.json) cover every CSV after formatting. Table rows use a fixed order and decimal convention. Line endings of local typesetting fragments are normalized to LF.

## Video inputs

With `--download`, the [loader](../tools/video_sources.py) obtains the source files and verifies their hashes. The default cache is `../recall-cache` relative to the project root. With an existing cache omit `--download`. To use another location set `--cache PATH`. Keep the code, cache and output directories separate. Reuse this cache for the independent six-video command by passing its path to `--raw`.

If automatic retrieval is unavailable, create the cache with the following files using their original bytes. For a GitHub item use `https://raw.githubusercontent.com/OWNER/REPOSITORY/REF/PATH` with the repository, ref and path from its manifest. Preserve line endings. Each manifest gives a SHA-256 digest. The source conditions are listed [here](DATA_SOURCES.md).

| Sample | Source | Location below the cache |
|---|---|---|
| Two MOT17 panels | [MOT17Labels.zip](https://motchallenge.net/data/MOT17Labels.zip) from [MOTChallenge](https://motchallenge.net/data/MOT17/) | `MOT17Labels.zip` as downloaded, without extracting it |
| Two TUD recordings | [6 entries](../curator/transfer_sources.json), field `repo` | `<seq>/<kind>.txt` |
| Three delay comparisons | [9 entries](../v2/external_sources.json), field `repo` | `<seq>/<kind>` |
| Six further videos | [18 entries](../reuse/sources.json), field `repository_full_name` | `<seq>/<kind>` |

The official MOT17 archive has SHA-256 `0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9`. Its two panels are generated locally. Five canonical JSON checksums identify the observations. The program compares their combined digest with the `checks/mot17.json` entry in the [manifest](../records/SHA256SUMS). A validated `mot17/` directory in the cache can replace the archive for subsequent runs. If a digest differs, restore the pinned source file.

## Files for the eight supporting tables

The paths refer to a completed run. The report directory also contains one CSV per supporting table.

| Table | Files relative to the working directory | Selection |
|---|---|---|
| S1 | `experiment/results/response_counts.csv` | Select `joint` and `direct` at 0.5. Compare the full and reduced lists on each of the five populations. |
| S2 | `experiment/results/precision_sequences.csv`, `precision_leave_one.csv` in the same folder | Select the Fan series at scale 100, at both thresholds. |
| S3 | `v2/results/coupling.csv`, `v2/results/policies.csv` | Use threshold 7/10, with scale 100 for the bounds. |
| S4 | `average/results/intervals.csv`, `average/results/checks.csv` | Multiply the count gaps by 10/N for percentage points. For checks select width order. |
| S5 | `access/results/summary.csv` | Compare full, early and width. Divide local times in milliseconds by 1,000 for seconds. |
| S6 | `reuse/output/results.csv` | Select `avg` for B1 and B2. Retain the common bounds and observed differences in counts. |
| S7 | `reuse/output/archive.csv`, `reuse/output/old_ties.csv` | Use the checked rows for the forward comparison. The bridge and joint columns correspond to Dt and D. |
| S8 | `reuse/output/ties.csv`, `reuse/output/old_ties.csv` | Subtract joint from bridge in file order. The bridge difference quantiles use paired permutations. |


## Working files

All paths below refer to the new working directory unless specified otherwise. For an independent check of the geometric solver, run `python average/check.py --resolve` there with a .NET 8 SDK or a compatible C# compiler and runtime. The full run rebuilds the ten-threshold witnesses with the C++ block search, then checks the original witness digest, count projections, endpoint set, recorded solver times and matched checking orders. The optional switch rebuilds both independent solvers. Each witness contains two threshold counts followed by four pixel coordinates.

The two MOT17 panels contain 707 and 694 occurrences in 35 distinct frames each. In older internal filenames, `later` or `Pooled-MOT17` identifies the second panel. The packet names in `average/witnesses/` are `mixed`, `later`, `tud` and `delay`. They contain 1,090, 694, 1,502 and 7,080 occurrences respectively. For the difference in mean recall in percentage points, multiply integer count differences by 10/N on the ten-threshold grid.

For the comparison on TUD-Stadtmitte in `v2/results/coupling.csv`, choose `threshold=7/10` and `scale=100`. The first and second lists reach 604 and 228 targets. The separate interval is [−29, 649] and the common-target interval is [19, 635]. The camera and acquisition comparisons use the original train and evaluation splits from the [record dictionary](../records/README.md).

## Scope

The recorded candidate banks and detections are the inputs to the evaluation. The numerical replay does not train a segmentation system or repeat SAM inference. The six-video public-source route independently reconstructs the measurements from the pinned input files. For all other collections the data source links and original conditions are listed in [DATA_SOURCES.md](DATA_SOURCES.md). Auxiliary collection and historical analysis scripts document earlier processing. Some require the external data, model weights or historical runs. They are outside the replay.

The stored timing observations describe the original machines and access protocols. The replay verifies the inputs, recomputes timing summaries, and checks when a sign becomes definite. It does not interpret the speed of the local run as a new timing result. For the optional timing experiment see [reuse/README.md](../reuse/README.md).
