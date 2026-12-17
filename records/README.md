# Evaluation records

This directory contains a [manifest](SHA256SUMS) of the 88 files used for the [full replay](../README.md#reproduce-all-18-tables). Download the numerical inputs from [Zenodo v1](https://doi.org/10.5281/zenodo.25353189). See the [restoration instructions](../README.md#reproduce-all-18-tables). They are unnecessary for the [public video test](../README.md#quick-start). Supply their directory with `--records PATH`. Each NPY file holds one NumPy array without Python objects. Use `numpy.load(path, allow_pickle=False)`. CSV files have headings. Coordinates use half-open pixel rectangles. A repeated region in another frame is another occurrence.

| Directory | Contents | Use |
|---|---|---|
| `card/` | 709 rows in `pairs.csv`, reference regions, stereo windows, proposal boxes, scores, training splits and independent overlap checks | Tables 1, 2 and S1, road comparisons |
| `potholes/` | Proposal, geometry, disparity and Selective Search arrays, independent overlap constraints, RGB identifiers and certificates | Tables 2–5, Fig. 5 and sensitivity analyses |
| `mixed/` | Integer intersections, target areas and reference decisions for still images, plus two measured counts per occurrence in the mixed comparison | The 1,090 mixed occurrences after adding the MOT17 panel |
| `six/` | Reference hashes for two sets of prediction lists, replies and geometric outputs | Six additional MOT15 recordings and the follow-up on the earlier panels |
| `timing/` | Original per-run measurements with the corresponding machine information and controlled solver runs | Recorded timing summaries and access costs |
| `checks/` | Small geometry example, independent integer-program witnesses and MOT17 panel and source photograph digests | Cross-checks and optional illustration |

## Indexing

The CARD rows are grouped by B1, B23, ITALY, E4E68 and STRESS in that order. The last two labels correspond to CARD-A and CARD-B. File suffixes are zero-based, half-open ranges in `pairs.csv`. A row in the boxes array contains 900 proposals with four coordinates. The scores array has the same row and proposal order. The region counts in the CSV give consecutive slices of `reference_regions.npy`. Each row has 60 recorded windows. The split between training and evaluation is reconstructed from the panel, sequence and fold columns. The independent IoU control is used after prediction.

The video packets are generated locally. Join frames by key and occurrences by index. The geometric search reads only measurements and prediction lists. Reference answers are computed separately. In the generated `reuse/inputs/replies.dat`, each line is a triple of counts in A, B1, B2 order. The second comparison uses the replies already obtained for the first. The full replay rebuilds all 10,366 sets of threshold witnesses from the four packets and checks their digest against the original timing record.

## Conditions and integrity

The MIT software licence does not apply to these records. See [source attributions, transformations and usage terms](../docs/DATA_SOURCES.md) before reusing data. In particular, the German and Italian CARD collections have different terms, the CrackForest measurements are for non-commercial research, and MOTChallenge adaptations retain CC BY-NC-SA 3.0. No original benchmark image or model is included.

Verify from the project root using `python -B tools/replay.py --run verify --records ../records`. The program checks for modified, missing and additional files. The working directory is disposable. Some older numerical kernels read a locally assembled NumPy container. The tracked inputs remain separate array files.
