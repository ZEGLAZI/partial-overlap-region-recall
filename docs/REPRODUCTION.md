> This guide describes the extracted contents of ESM_2.zip. Run the detailed commands from its root. The [repository guide](../README.md) provides the short checks and the verified replay command.

# Advanced reconstruction notes

The steps below operate on a verified external working copy created by the root README. Input names refer to that working copy. Archive-specific data, document files and plotted figures are excluded from Git. The six-video experiment also has an [independent source-only entry point](../tools/six_videos.py).

See the [source and rights index](DATA_SOURCES.md) and [credits](SOURCE_CREDITS.txt). Check the archive from its root using `sha256sum -c MANIFEST.sha256` on Linux.

## Reproduction guide

There are two offline checks. Run both from the extracted archive root. The first uses Python and NumPy. The second additionally uses SciPy and a C++17 compiler. The original C# solvers are optional for regenerating earlier ten-threshold witness files.

    python reproduce.py
    python reuse/run.py

The second command reproduces Table 10, Fig. 8 data and Tables S6–S8. See reuse/README.md for dependencies, individual steps, the two public repositories, exact input digests, optional source reconstruction and timing. For the six additional MOT15 videos, the reference measurements were saved before generating the two comparisons. Reuse of previous answers was investigated in a separate analysis. Old overlap packets were retained for the follow-up.

### Files for the eight supporting tables

Paths below refer to the extracted numerical archive. For a full replay use the two commands above. Diagnostic outputs retained for regression checks keep their original filenames.

| Table | Files relative to the extracted archive | Selection |
|---|---|---|
| S1 | `experiment/results/response_counts.csv` | Select `joint` and `direct` at 0.5. Compare the full and reduced lists on each of the five populations. |
| S2 | `experiment/results/precision_sequences.csv`, `precision_leave_one.csv` in the same folder | Select the Fan series at scale 100, at both thresholds. |
| S3 | `v2/results/coupling.csv`, `v2/results/policies.csv` | Use threshold 7/10, with scale 100 for the bounds. |
| S4 | `average/results/intervals.csv`, `average/results/checks.csv` | Multiply the count gaps by 10/N for percentage points. For checks select width order. |
| S5 | `access/results/summary.csv` | Compare full, early and width. Divide local times in milliseconds by 1,000 for seconds. |
| S6 | `reuse/output/results.csv` | Select `avg` for B1 and B2. Retain the common bounds and observed differences in counts. |
| S7 | `reuse/output/archive.csv`, `reuse/output/old_ties.csv` | Use the checked rows for the forward comparison. The bridge and joint columns correspond to Dt and D. |
| S8 | `reuse/output/ties.csv`, `reuse/output/old_ties.csv` | Subtract joint from bridge in file order. The bridge difference quantiles use paired permutations. |

## Which MOT17 panel is used?

The first panel contains 707 occurrences (35 frames, Fig. 6). The second contains 694 (35 different frames, Fig. 1b). The names refer to the order in which the panels were constructed. Within each of the five temporal bins of a video, the second panel samples a frame before the one used in the first. The original filenames and internal identifiers are preserved. In particular, the second panel is called `later` in the ten-threshold input filenames and `Pooled-MOT17` in the binary comparisons.

For the comparison in Section 7.4, filter `v2/results/coupling.csv` to `scope=TUD-Stadtmitte`, `threshold=7/10` and `scale=100`. The first and second lists reach 604 and 228 targets, respectively. Separate bounds on the hit difference are [-29, 649]. Enforcing the same rectangle gives [19, 635]. The column `no_shared_query` counts occurrences in frames with no identical box across the two query lists. It is 1149 for this comparison.

## Reproduce Tables 1–9 and the earlier controls

Extract the complete archive. From the directory containing `reproduce.py`, run the following in a Python environment with NumPy installed. The replay was tested with Python 3.12 and NumPy 2.3.5. It runs on CPU and requires no network connection, GPU or model download.

```sh
python -m pip install numpy
python reproduce.py
```

The installation command can be omitted when NumPy is already installed. Use Python 3.10 or later and run with assertions enabled. To reproduce the tested numerical environment on Python 3.12, install `numpy==2.3.5`. The program checks 13 table fragments, then recomputes the window orders, output identities, per-region hits, labelled list optima and paired sequence intervals in a temporary directory. It compares all 80 files under `experiment/results/`, including per-pair window and output identities, against the reference copies. The external replay checks all 100 geometry records (96 evaluation pairs and four anchors), both sets of output lists, and the per-region and per-sequence results in the returned archive. CPU timings recorded for diagnostics vary by machine and are excluded from equality checks. The floating-point comparisons have explicit tolerances. The area-only rectangle control in experiment/area_only_control.py regenerates per-region decisions at both thresholds without access to anchor intersections. The distributed records remain available under `experiment/results/`.

Running `python reproduce.py` also verifies the 46 existing table and text fragments, four additional access tables, the two pedestrian-video panels, the recorded timings and the ten-threshold results. The short verification commands and the optional commands to rerun the independent solvers are given below.

## Verify the reported comparisons

The standard replay extracts no annotation coordinates for use by the geometric evaluator. Its inputs are image dimensions, target areas, anchor measurements and the box lists. Some files elsewhere in this archive contain the original target rectangles solely for reproducing the curator's answers. The initial benchmark records were reconstructed retrospectively. See reuse/ for the study of subsequent queries.

To reproduce the new comparisons separately, run `python v2/check.py`. This command uses only Python and NumPy. It recomputes feasible pairs, the marginal and common-target comparisons, deterministic and randomized orders, all target-specific exchanges and the numeric rows of Tables 6–8, together with the threshold and timing controls. It verifies the recorded timings against their underlying run files. Wall times depend on the machine. To measure them again, use the commands below.

| Result | Input or output in this archive | Command |
| --- | --- | --- |
| Separate and common-target bounds, with the two endpoint gains (Fig. 1, Table 6) | `v2/results/coupling.csv` contains all 64 comparisons, including thresholds, precision, whole-list containment and gains with no identical box between the two query lists. | `python v2/check.py` |
| Example of opposite decisions on one pedestrian (Fig. 3) | `curator/inputs/packet.json` and `witnesses.json`, MOT17-10/33, target index 18, threshold 1/2. | `python v2/witness_figure.py example.pdf` (ReportLab) |
| Decision order and openings (Tables 7 and S3) | `v2/results/policies.csv`, `randomized.csv`, `replicates.csv` and `scopes.csv`. The latter three files share the same directory. | `python v2/check.py` |
| Request a pair of hit bits at a time | `v2/exchange_results.csv` lists the stopping bounds and transcript digest for 36 requester/custodian sessions. | `python v2/exchange.py my_sessions.csv` |
| Verified solver costs (Table 8 and Section S3) | `v2/profile/`, `v2/profile_mot15/`, `v2/scaling/`, `v2/milp_runs.csv`, `v2/milp_witnesses.json`. | `python v2/check.py` |
| Access to original boxes (Tables 9 and S5) | `access/observations/` and `access/results/`. | `python access/check.py` |

### Cost of access (Section 7.8 and Section S5 of Online Resource 1)

The access protocol in the external file `access/README.md` gives the measurement commands, quantities and units. The replay verifies the stopping points, frame openings and bytes, and recomputes the tables and hypothetical costs from separate measurements of geometric search and service time. All timing runs are local. The owner can also return two hit counts in one request. Additional time per annotation, opening or request is varied only in the scenario calculations.

### Why the seventh reference box settles the comparison (Fig. 5)

Run `python access_example/check.py` from this directory. The check is also part of `python reproduce.py`. With the original anchor order and exact intersections at IoU 0.50, it solves the six- and seven-anchor problems for each of the 64 targets. It compares all decision sets with `experiment/results/paired_ranking_witnesses.csv`. The lower and upper bounds are in hits, disparity thresholding minus Selective Search. Only the sets for component 0 in series 2, frames 05, 27 and 29 change. They account for the full increase in the lower bound from −1 to +2. The upper bound stays at 19.

The three original colour images in `access_example/photos/` come from `dataset2/rgb/` at commit `a6cc8e7354da4503b0ee03d15058df131a645195` of the Fan et al. dataset. Their Git blob identifiers are verified before display. The seventh anchor is shown in both rows. The solid rectangles in `access_example/examples.json` are compatible examples on the 1280 by 1282 evaluation grid. The upper examples are excluded by the seventh measurement. The lower examples need not coincide with the original annotations. The numerical search uses the overlap record and query lists. It does not use the photograph or original target coordinates as input.

For the optional plot, install NumPy, Pillow, ReportLab and pypdf and run `python access_example/figure.py Fig5.pdf`. The source credit and permission notice appear in `SOURCE_CREDITS.txt` and `experiment/external/Fan_release_LICENSE.txt`.

### Recall over ten thresholds (Fig. 7 and Table S4)

The following command verifies the witness for each attainable pair of threshold counts and the subset sufficient for arbitrary nonnegative weights. It checks the binary projections against the previously computed decision pairs at 0.50 and 0.70, then replays the annotation requests. It verifies the two sets of supporting records and the bounds used in the figure using Python and NumPy.

```sh
python average/check.py
```

The four geometry packets are `experiment/precision_inputs/overlap_100.json`, `curator/inputs/packet.json`, `curator/transfer/packet.json` and `v2/mot15_full/packet.json`. These contain 1,090, 694, 1,502 and 7,080 target occurrences, respectively. All four store target areas and anchor IoUs rounded to the nearest hundredth. The ten test thresholds are 0.50 to 0.95 in steps of 0.05. The two MOT17 panels use different frames of the same seven recordings. The TUD and three-video pooled results reuse the corresponding individual recordings.

To recompute the complete attainable sets from the geometry, install a C# compiler with its runtime (.NET Framework 4 on Windows, Mono or the .NET 8 SDK). The script builds two integer solvers in a temporary directory. A block search returns a rectangle for each count pair. A separate vertical sweep returns the possible pairs. Both are compared with exhaustive enumeration on 144 small cases and two explicit constructions, then with the archived results on all 10,366 occurrences.

```sh
python average/check.py --resolve
```

The same two solvers can evaluate an individual packet in isolation. For example, the following command supplies only an overlap packet to the programs and writes a new witness file. For such an isolated run, the files required alongside the packet are the Python and C# sources in `average/`, the project file there and `verification/verify_records.py` in its relative location.

```sh
python average/resolve.py curator/transfer/packet.json my_tud_witnesses.json
```

For the TUD packet the program prints `[385, 4288] / 15020` and reports that the first list has higher mean region recall. Each group in a custom packet must use one consistent list order. The printed endpoints assume an equal weight per occurrence and per threshold. A group containing an inconsistent target record has no ranking.

In `average/witnesses/`, each state is `[a,b,x1,y1,x2,y2]`. The numbers of thresholds reached by the two lists are `a` and `b`, and the four remaining entries give a compatible half-open rectangle. The weighted average uses the sum of the first `a` threshold weights minus the sum of the first `b` weights. The code checks that the retained witnesses cover both endpoints componentwise, and exhibits weights for which each retained difference vector is required. The full sets are retained for verifying replies.

The separate answer key `average/mixed_answers.csv` provides the annotation-based counts for the first packet. The other three use the original rectangles in their respective `custodian.json` files. Once the source files for MOT17 and CrackForest have been obtained as described below, the first answer key can be regenerated with `python average/answers.py MOT17Labels.zip crack_frames.json my_mixed_answers.csv`. The two independent solvers receive only the measurements and prediction lists.

In `average/results/intervals.csv` the endpoint and observed columns are integer numerators. Divide by ten times the target count to obtain average recall differences. The threshold comparison optimizes each threshold separately. The monotone comparison also requires a prefix of hits at each list. The marginal comparison further enforces the attainable count of each list. The common comparison requires both counts on the same rectangle. In `checks.csv` both methods use the same public order. A check returns the two counts for one occurrence. In the width order the sorting key is the marginal interval width, with file-order ties. A frame switch counts as an opening. The figures are retrospective consultation counts.

To draw Fig. 7 with ReportLab installed, run `python average/figure.py Fig7.pdf`. The weight dependence for the TUD videos is given as exact fractions in `average/results/totals.json`. To retime the block solver, run `python average/time_blocks.py my_block_times.csv`. The timed region covers process startup, preformatted geometry input and witness output on all four packets. Compilation, input preparation, the independent sweep and forward verification are outside this region.

### Input reconstruction and timing

The three additional MOT15 recordings use Faster R-CNN at the current frame versus its output one frame earlier. The references come from two frames earlier. The design file `v2/external_design.json` describes the planned twelve-frame samples and the extension to full recordings before any decision or checking-order result was computed. The full public packet and all witnesses are in `v2/mot15_full/`. The frame manifest marks the nested samples. Only the curator file in this directory contains the original coordinates and annotation-derived responses. Source revisions and file digests are in `v2/external_sources.json`.

The optional first command below fetches the nine pinned input files needed to rebuild the three recordings. With the same files already available at the expected relative paths, omit `--download`. The next command independently evaluates the rebuilt coordinates-free packet.

```sh
python v2/external.py local_raw rebuilt_mot15 --download
python experiment/precision_evaluate.py rebuilt_mot15/packet.json rebuilt_witnesses.json --workers 2
```

To generate new timing measurements, choose fresh destination directories. The archived results remain the measurements quoted in the article. The mixed-integer recomputation additionally needs SciPy (version 1.16.3 in the reported run). With NumPy alone, `v2/check.py` independently verifies its saved witnesses and exhaustively checks every negative or positive decision.

```sh
python v2/measure_solver.py --out local_packets
python v2/measure_solver.py --mot15 --out local_mot15_times
python v2/scaling.py local_scaling
python v2/milp_control.py local_milp
```

The local requester/custodian demonstration measures annotation requests and frame openings. No human timing session is needed to reproduce any published result.


## First and second MOT17 panels and the two TUD recordings

For the original width, file, random and exhaustive comparisons on the second MOT17 panel and the two TUD recordings, run

```sh
python curator/verify_new.py
```

The program rebuilds the two sets of witnesses with a solver isolated from the answer files, verifies each returned rectangle, reproduces 22,000 random-order runs and the per-frame access counts, and checks the inputs to Table 7 and the per-video checks against their source CSVs. Figure 1(b) uses the pooled MOT17 calculation. The results can also be inspected directly in `curator/results/sequences.csv`, `budgets.csv`, `random_counts.csv` and `frame_access.csv`. The latter analysis was added after the specified query-order comparison. See `curator/README.md` for the raw-source checks, the optional separate block solver and the reader protocol.

## Compare two lists using only the partial record

The public-camera example contains no target coordinates or precomputed hit decisions. From the project root, run either command:

```
python experiment/benchmark_ranking.py experiment/external/fan_overlap_only.json --anchors 7
python experiment/benchmark_ranking.py experiment/external/fan_overlap_only.json --anchors 20 --witnesses ranking20.json
```

Both evaluate disparity components against Selective Search on 64 targets. At IoU 0.50 the attainable extremes are +2 and +19 for seven anchors, and +6 and +18 for twenty. The JSON written by the second command gives one compatible rectangle per target and attainable pair of outcomes. Selecting the minimizing or maximizing witness independently for each target attains the corresponding total. To repeat the calculation in isolation, copy the JSON packet and only `benchmark_ranking.py`, `paired_rectangles.py` and `rectangle_geometry.py` into a new directory and run `python benchmark_ranking.py fan_overlap_only.json --anchors 7` there. Each target has an area and one exact integer intersection per anchor, in the same order. Coordinates are half-open pixel edges. The summation treats region occurrences independently. The independent small example used for Figure 2 can be checked with `python experiment/paired_rectangles.py experiment/examples/shared_rectangle.json`.

## Evaluate a rounded record without annotations

The three independent JSON packets under `experiment/precision_inputs/` have the same 304 frames and 1,090 target occurrences. They cover Fan, CARD panels A and B, CrackForest and MOT17. The CARD panels are part of the 849-occurrence stereo experiment. Each record contains the image dimensions, minimum side length, ordered reference and query boxes, each target's exact area and its measurements at the stated precision. It holds no target coordinates or precomputed target decisions.

```sh
python experiment/precision_evaluate.py experiment/precision_inputs/overlap_100.json witnesses.json --workers 2
python experiment/precision_checks.py
```

The evaluator and three imports (`precision_geometry.py`, `rectangle_geometry.py` and `paired_rectangles.py`) can be copied into an empty folder with only the packet and NumPy. The output supplies one witness for every attainable list-decision pair at each threshold (0.50 and 0.70). Pair keys are `2 * first_hit + second_hit`. The stored scales are 0 for exact counts, 100 for hundredths and 10 for tenths. The reference witness files are under `experiment/results/`. The separate `direct_decisions.json` is used only after evaluation, for Tables 5 and S2 and the retrospective review exercise in Figure 6. To regenerate Figure 6 with ReportLab installed, run `python make_recheck_figure.py`.

At IoU 0.50 the hundredth packet gives disparity-minus-Selective-Search bounds of [6, 19] hits on Fan and Faster-R-CNN-minus-SDP bounds of [−272, 199] hits on MOT17. The signed difference on 418 of 707 pedestrians is already fixed. Recovering the complete gap needs 289 responses, while the observed sign is established after 185 in decreasing-width order or 223 in file order. CrackForest contributes 211 components from all 118 annotated images. The observed black-top-hat-minus-Canny gap is −7. The hundredth record fixes 191 contributions, and 10 or 14 responses establish the order.

## Rebuild precision packets from source annotations

The compact replay above needs only NumPy. To rebuild the new raw inputs, download the [official MOT17 labels and public detections](https://motchallenge.net/data/MOT17Labels.zip) and the [pinned CrackForest repository archive](https://github.com/cuilimeng/CrackForest-dataset/archive/ed57c2d96754e6c7d105805cd29aeeb3a799f267.zip). Name the archives `MOT17Labels.zip` and `CrackForest.zip` in the working directory. MOT17 SHA-256 is `0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9`. CrackForest is for non-commercial research. Every image and run-length annotation is checked against the distributed SHA-256 manifest. The source images are obtained from the dataset authors. The two fixed study protocols are in `experiment/precision_protocol.json` and `experiment/crackforest_protocol.json`.

```sh
python -m pip install numpy==2.2.6 opencv-contrib-python-headless==4.12.0.88 pycocotools==2.0.10
python experiment/crackforest_export.py CrackForest.zip crack_frames.json crack_assets.json
python experiment/precision_export.py MOT17Labels.zip crack_frames.json rebuilt_packets
python experiment/coco_overlap_export.py MOT17Labels.zip crack_frames.json native_coco
```

Use a separate environment for raw image processing. `crack_frames.json` is an intermediate curator file containing the target boxes. Keep it separate from any evaluation using only overlaps. The native exporter rebuilds the two rounded packets directly from COCOeval matrices and checks them against the distributed packets. Across the four sources, it verifies 17,544 reference IoUs, 31,393 query IoUs and 4,360 direct binary decisions. Reference counters are in `experiment/precision_inputs/coco_check.json`.

## Index of additional numerical controls

Programs without a path are in `experiment/`. Output filenames are in `experiment/results/` unless another directory is shown.

| Manuscript or supplement | Data and program | Check |
| --- | --- | --- |
| Table 1 | `data/`, `check_tables.py` | Population counts, historical output ranking, point choices, placement changes and calibration. |
| Table 2 and Figure 4(a) | `overlap_bounds.py`, `joint_cells.py`, `rectangle_bounds.py`, `anchor_prefixes.py`, `record_examples.py` | Single-anchor bounds, enforced joint counts, shape restriction, number of placements and forced decisions by anchor count. `make_results_figure.py` plots `anchor_prefix_regions.csv`. |
| Sections 4.3–4.4, Figure 4(b) and Tables 3–4 | `paired_rectangles.py`, `other_readouts.py`, `paired_ranking.py`, `ranking_sensitivity.py` | Marginal method bounds, paired attainable decision patterns and ranking bounds for each prefix. `paired_ranking_witnesses.csv` stores the corresponding rectangles. Reversed-order and stricter-threshold checks are in `paired_ranking_sensitivity.csv`. `make_results_figure.py` plots the attainable bounds from `paired_ranking_bounds.csv`. |
| Figure 5 | `access_example/check.py`, `access_example/figure.py` | All three changed regions at the first strict ordering on the 64 pothole components. |
| Table 5, Figure 6 and Table S2 | `precision_evaluate.py`, `precision_summary.py`, `precision_inputs/` | All three precision settings, witnesses, known signed contributions and retrospective curator counts. |
| Figure 1(b) and Table 7 | `curator/verify_new.py`, `v2/comparison_figure.py`, `curator/results/` | New MOT17 frames, two TUD recordings, fixed orders, random and exhaustive controls and the hindsight minimum. |
| Table S1 | `ivc_summaries.py`, `response_counts.csv`, `fan_counts.csv` | Direct training boxes, intersecting training windows, stereo order and the full bank on six populations. |
| Window budget controls | `acquisition.py`, `acquisition_tables.py`, `support_ablation.py`, `transfer_tables.py` | Matched query budgets, original control selection, support ablations and direct training-box coverage. `make_main_budget_figure.py` uses `acquisition_counts.csv` and the archived thirty-window direct-box counts. |
| Transfer checks | `transfer.py`, `transfer_tables.py`, `followup_stages.csv`, `followup_sequences.csv`, `followup_sensitivity.csv`, `followup_allocation.csv` | Reachability, paired changes by sequence, temporal thinning and budget allocation. |
| Additional panels | `external_direct.py`, `external_tables.py`, `external_direct_panels.csv`, `external_direct_sequences.csv` | Two panels, both thresholds, fixed-rank benchmarks, removal of the dominant sequence and failure-stage comparison. |
| Selection controls | `window_response.py`, `response_tables.py`, `prefix_schedule.py`, `response_prefix.csv`, `prefix_predictions.csv` | Output IDs, shared prefixes, minimal generating windows and changed region outcomes. |
| Pothole controls | `fan_evaluate.py`, `fan_camera_design.json`, `fan_counts.csv`, `fan_output_regions.csv`, `fan_selective_pools.csv`, `mmr_fan_stages.csv` | Public camera, per-series results, direct readouts, proposal availability and the two MMR weights. `make_fan_figure.py` uses the first frame from each series and the component with the largest enclosing-box area on the evaluation grid. |
| Earlier list comparisons | `historical.py`, `list_oracle.py`, `run_lists.py`, `analyse.py`, `historical_region_hits.csv`, `oracle_witnesses.csv` | Matched 22/31 choice and priority, exact available unions and post-segmentation set selection. |
| Timing checks | `fan_timing_table.py`, `ivc_summaries.py`, `external/fan_timing.json`, `external/fan_repeat_times.json` | Six archived prepared-input runs and eighteen file-to-output runs with output-ID checks. |
| Prompt checks | `prompt_controls.py`, `fan_failure_trace.csv`, `matched_prompt_controls.csv` | Disjoint failures, weight selection on B1, fixed and adaptive prompt controls. |
| Section S3 | `cell_workload.py`, `cell_certificate_workload.csv`, `external/cell_generation_profile.json`, `external/joint_cell_certificates.json` | Frame partitions, 142 integer certificates, integer solver calls and the measured generation and checking times. |

Candidate `15*i+j` is zero-based window `i` and mask `j`. The `*_ids.npz` files preserve the selected indices. Region records contain the frame key and within-frame component index. Sequence-bootstrap intervals use 20,000 draws and seed 12122026. The Fan comparisons describe three series.

## Independent geometry check

The standard Python replay also runs `verification/edge_cases.py`. It checks all rounding bins on a finite range of areas using rational arithmetic, the paired-gap and single-response rules, the fixed-order suppression prefix, integer greedy examples and high-index bit masks.

A separate verifier recomputes all 6,540 decision sets at both thresholds and all three precision levels, and all 849 full-anchor CARD placement counts and statuses. It uses two-dimensional subdivision and forward rounding. The geometry engine does not read the witness files, the direct decisions, or the expected answers. The Python driver compares answers and directly checks each archived witness. This optional check needs a C# compiler and the same NumPy installation as the main replay. For example, on Windows with the Microsoft C# compiler on PATH, use

```sh
csc /nologo /checked+ /optimize+ /out:RectangleReference.exe verification\RectangleReference.cs
python verification/verify_records.py RectangleReference.exe
```

With Mono, compile with `mcs -checked+ -optimize+ -out:RectangleReference.exe verification/RectangleReference.cs` and run `python verification/verify_records.py RectangleReference.exe --runtime mono`. A successful check reports 6,540 decision sets, 849 CARD counts and decisions, and 11,318 individual witness boxes.

To compare all 25,092 attainable sets and independently check the individual witnesses returned by both programs (46,183 per engine), run `python v2/check.py --engine RectangleReference.exe` after compiling the same C# file. With Mono, append `--runtime mono`. `v2/block_results.csv` gives the counts by packet.

## Inputs and experimental roles

`experiment/inputs/candidate_banks.npz` contains raw candidate boxes, frozen 38-descriptor scores, reference annotations, sequence IDs, fold membership and pair keys for 709 stereo pairs and 849 regions. The main 613 annotated pairs contribute 741 regions. The other 96 pairs form two additional panels in the completed-bank comparison. The raw candidate ceiling and the analysis of the 22/31 descriptors use unexpanded coordinates. The window-budget and completed-bank policies share the readout and margin appropriate to their comparisons, as specified in the article. The Italian results from the two families refer to different output rules.

`historical_window_scores.npz` supplies the stored scalar scores and IoU of the chosen mask for each of the 22- and 31-descriptor models. The audit reconstructs hit indicators without asserting that a geometric tie identifies a unique chosen mask. `crossed_per_pair.csv` is the independent original count check. `coarse_windows.npz` holds 36,780 original stereo rectangles for the three main populations. The reduced-budget scheduler sees only the coarse rectangles, their order and the support learned from B1. Test annotations enter evaluation after the candidate identities have been chosen. The labelled list audit uses test annotations to calculate a ceiling.

`experiment/protocol.json` and `experiment/acquisition_protocol.json` describe the retrospective comparisons and the chosen controls. German B1 supplies fitting and calibration. B2–B3 were used during development. The Italian sequences had already been studied. The CARD half-budget record measures numbers of windows, prompts and candidate masks. The separate public-camera CPU experiment times actual reduced and full segmenter calls from prepared RGB and geometry. The compact replay begins with recorded candidate predictions and does not rerun or train SAM.

For investigators with the original experiment archives, the following commands can reconstruct the compact inputs in a working copy of the project. The first requires the complete E7, E8 and E9 ZIPs in one directory. The second requires `CARD_REVIEW_LIGHT.zip`. The third uses the complete E8 archive and the stereo grid and point-sampling convention. These conversions are optional.

```sh
python experiment/prepare_inputs.py /path/to/archives data experiment/inputs
python experiment/historical.py --archives /path/to/archives
python experiment/coarse_geometry.py /path/to/archives/CARD_E8_COMPLET.zip
```

The source CARD recordings and their respective licences are available through the dataset project. The article reports numerical comparisons on CARD. Its road photographs in Figure 5 come from the separate pothole dataset of Fan and colleagues. [CARD datasets](https://huggingface.co/CARD-Data)

## Additional stereo validation

The complete returned archive, `experiment/external/CARD_Validation_96_Resultats.zip`, contains the 96 evaluation pairs and four geometry anchors. Its two panels contain 68 pairs with 81 regions and 28 pairs with 27 regions. The window coordinates, the training sources and the ordered candidate records are sufficient for an offline replay. The model, thresholds, query budget and output readout are fixed in `experiment/transfer_design.json`.

The full `python reproduce.py` command includes these checks. To run just the external comparison from the extracted source tree:

```sh
python experiment/verify_external.py experiment/external/CARD_Validation_96_Resultats.zip
python experiment/external_direct.py --archive experiment/external/CARD_Validation_96_Resultats.zip --out my_results --tables my_tables
python experiment/external_tables.py --archive experiment/external/CARD_Validation_96_Resultats.zip --out my_results --tables my_tables
```

At the primary IoU of 0.50, the intersection rule and its direct-box comparator reach 52 and 54 regions in panel A and 19 and 20 in panel B. One additional sequence favours intersection support, seven tie and three favour direct overlap. At 0.70 the panel counts are 40 against 39 and 10 against 11. `external_direct_sequences.csv` reports all eleven sequences. `external_direct_panels.csv` keeps the panels separate and locates gains and losses before and after the output ranking.

A separate 74-frame German archive also preserves four of the panel A window lists. `python experiment/archive_geometry.py` checks the distributed extract on 3,900 rectangles shared with the original main replay. The external replay compares the four panel A lists with the newly reconstructed windows. The original source archive, if available, can also be checked with `python experiment/archive_geometry.py --source /path/to/E53_BANK74_RECOVERY.zip`.

To regenerate the stereo coordinates from the original images, open `CARD_Validation_96_une_cellule.ipynb` in Kaggle and run its single cell on CPU. Mount the original CARD files (directories or ZIPs), or enable Internet and supply an authorized Hugging Face token when the masked field appears. For a fresh image-based run, mount only the source images and calibration. The notebook verifies their recorded signatures and the sixty windows of one anchor per source. It holds the SAM predictions and scores fixed. A complete run writes `CARD_Validation_96_Resultats.zip`. A partial return can be resumed or checked separately with `experiment/external_direct.py --archive /path/to/CARD_Validation_96_Partiel.zip --out partial_results`.

## Regenerate the quantitative plots

With ReportLab installed, `python v2/comparison_figure.py comparison.pdf` recreates Figure 1 and `python v2/witness_figure.py example.pdf` recreates Figure 3. The commands below rebuild, in order, a diagnostic view of stereo windows, Figure 2 (partial record), Figure 4 (anchor information) and three optional diagnostics for window budgets, output budgets and placements. `python make_recheck_figure.py` recreates Figure 6.

```sh
python make_method_figure.py
python make_record_figure.py
python make_results_figure.py
python make_main_budget_figure.py
python make_budget_figure.py
python make_placement_figure.py
```


## Reconstruct the independent public camera from its input images

The compact replay above already verifies all choices, IDs, direct comparisons and final tables. The following raw reconstruction also runs SAM. Clone `ruirangerfan/stereo_pothole_datasets` and check out commit `a6cc8e7354da4503b0ee03d15058df131a645195`. Use the directory containing `dataset1`, `dataset2` and `dataset3` as `/path/to/stereo_pothole_datasets`. The camera design and window-response fit were frozen before their respective transfers. The output-fusion diagnostic was added after the single-modality public-camera results and is described in `experiment/fan_mixed_outputs.json`. The two JSON manifests contain the 201 original Git blob identifiers for the RGB, transformed grayscale disparity and label PNGs. Each raw input is checked before use. The original data are available at [the authors' repository](https://github.com/ruirangerfan/stereo_pothole_datasets/tree/a6cc8e7354da4503b0ee03d15058df131a645195).

Use the official `sam2.1_hiera_tiny.pt` checkpoint at revision `de431c4043854a71d8101e17995dfe596bf101a5`, SHA-256 `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`. The original B1 decision trees converted to numeric arrays are included in `experiment/external/fan_b1_head.npz`. The generator validates both files. [Official model revision](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5)

Use a working copy of the source tree to rebuild the compact inputs in place. The archived full-precision CPU run used Python 3.14 with PyTorch, Ultralytics, OpenCV, SciPy and NumPy. Its versioned numerical signature is in `experiment/external/fan_environment.json`. Keep OpenCV's ordinary and contrib distributions in separate environments since both supply the same `cv2` module. Model loading is strictly from the specified local checkpoint. The timings run from RGB and precomputed geometry through final candidate selection. They do not measure disparity preparation or disk access.

```sh
python experiment/fan_geometry.py /path/to/stereo_pothole_datasets
python experiment/fan_disparity.py /path/to/stereo_pothole_datasets
python experiment/fan_sam.py --source /path/to/stereo_pothole_datasets --weights /path/to/sam2.1_hiera_tiny.pt --out rebuilt_banks --threads 4 --chunk 8
python experiment/fan_pack.py --banks rebuilt_banks
python experiment/fan_timing.py --source /path/to/stereo_pothole_datasets --weights /path/to/sam2.1_hiera_tiny.pt --out rebuilt_timing.json
```

In the separate comparison environment, install `opencv-contrib-python-headless==4.12.0.88`, SciPy and NumPy. This step uses the stock fast Selective Search implementation on the 67 RGBs, resized to 512 pixels wide with their original aspect ratios. The emitted order and any implementation-dependent variation are represented by the distributed proposal arrays. Using up to 450 or 900 proposals is an availability comparison only; the fixed direct comparator returns at most twenty.

```sh
python experiment/fan_selective.py /path/to/stereo_pothole_datasets
```

Back in the replay environment, an optional view of the three series can be generated with NumPy, Pillow and ReportLab installed, using `python make_fan_figure.py /path/to/stereo_pothole_datasets`. It uses the first frame from each series and the component with the largest enclosing-box area on the evaluation grid in that frame. The source notice for cropped Fan images is in `experiment/external/Fan_release_LICENSE.txt`. Keep the original extracted archive unchanged for verification. Run raw reconstructions and new timings in a separate working copy. A full raw rerun may have numerical differences on a different backend. The checked compact inputs and the commands above specify which measurements are being compared.

## Rebuilding the new controls

The standard replay verifies exact feasibility with only NumPy. To generate a fresh set of integer witnesses and integer infeasibility multipliers, install SciPy (generation tested with 1.18.0) and run the first command below from an extracted working copy. Different solvers may produce different valid witnesses. The independent integer checker verifies each one. The second command remeasures the rectangle routine. The third rebuilds the 142 arbitrary-set certificates and times generation and verification from prepared geometry. It writes the raw timing profile to the specified local file. Run fresh measurements in a working copy.

```sh
python experiment/joint_cells.py --generate
python experiment/anchor_prefixes.py --timing local_anchor_times.json
python experiment/cell_workload.py --measure --profile local_cell_profile.json
python experiment/fan_repeat_timing.py --weights /path/to/sam2.1_hiera_tiny.pt --source /path/to/stereo_pothole_datasets --out local_repeat_timing.json
```

The final timing command uses the public-camera inference environment described above. For the reported repetitions, the process was bound to four logical processors (0-3) on the same host. The full-public-path measurement includes loading and verifying both PNGs and recomputing windows from transformed disparity. The upstream generation of the published disparity is outside this measurement.
