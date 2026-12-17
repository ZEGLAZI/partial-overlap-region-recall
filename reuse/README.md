> For data-free checks, see the [repository guide](../README.md). The commands in this document refer to the full supplement.

# Successive localization comparisons

This directory contains code for the temporal comparisons. The data used in the full replay are supplied separately. To rebuild the six-video comparison directly from public inputs, use tools/six_videos.py from the repository root. File paths in the commands below are relative to the root of Online Resource 2. Run with assertions enabled. Tested on Linux x86-64, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, g++ 14.2.0. The archive replay requires a C++17 compiler (g++ or set CXX to the compiler executable) and the two Python packages. A POSIX environment is recommended. No GPU is required.

    python -m pip install numpy==2.3.5 scipy==1.17.0
    python reuse/run.py

The second command is offline. It compiles temporary executables, checks 1,005 geometric cases and 510 projection cases, computes two sets of pair results independently of the three-list search, checks every three-list result against an interval sweep, checks witnesses, projects counts, and replays schedules. It verifies the old packet projections against average/witnesses, the old schedules against average/results/checks.csv and the generated files against output/. It checks the hashes of the complete pair, triple, schedule history and sweep outputs, which are regenerated in a temporary directory. Temporary outputs are removed on exit. To inspect individual files, use the commands below. The compiled solvers accept only the documented valid input format. Do not feed malformed values to the test executables.

## Inputs and provenance

Six MOT15 training recordings absent from the five-recording comparison in the first part of the article are used. See design.md for the two comparisons, reuse_design.md for the subsequent use of their answers and archive_design.md for its follow-up using earlier records. These documents describe local design choices. No external registration is implied. The new chronological split is between preparation of a measurement file and generation of its queries. None of the data came from a live annotation service.

* inputs/record.json contains the 3,755 frame entries with the image grid, reference rectangles, target areas and rounded IoUs represented by integers from 0 to 100. Edges are integer and half-open. The minimum target side is one pixel.
* inputs/queries.json supplies the lists for each frame. A denotes current detections, B1 denotes Kalman-filtered boxes and B2 denotes coordinate averages. In the paper these are A, B and C. All use the provided Faster R-CNN detections as input. For rounding and assignment conventions see Sections S2 and S6. These lists are evaluation inputs, not claims about the official performance of any tracker.
* inputs/replies.dat is kept apart. Its three integers per target are the observed numbers of thresholds reached by A, B1 and B2, in the order of the frames and then of the targets within each frame. They are used to verify inclusion of the true outcome and to replay the owner's answers. They are never supplied to a geometric search.
* sources.json lists the commit, path, Git blob and SHA-256 for each original file. Detections are from abewley/sort and the MOT15 annotations and sequence metadata are from the benchmark archive in jiahongljh/OA-MOTAKF. The new code uses a local implementation of a SORT-style filter and imports no upstream tracking source. Respect the upstream conditions of use for all third-party datasets. The source annotation files for the six new sequences are not redistributed.

Optional regeneration, in an empty working location with access to the pinned public sources, or with a pre-existing directory of the exact 18 files, arranged as RAW/sequence/{ini,fr,gt}:

    python reuse/run.py --raw RAW --download
    python reuse/run.py --raw RAW --timing new_timing.csv

The first command downloads missing source files only when requested. With a populated directory omit --download. The second command rechecks inputs and measures times on the local machine. Use a new filename. The reported timing.csv contains nine paired runs after one warm-up, without artificial delay. The input text, the file of earlier answers and the owner's memory are prepared before timing. The measured comparison includes launching the block search and planning process, local input/output and actual requested count calculations. Wall time is hardware dependent.

## Step-by-step six-video replay

Use empty work paths. The executable input for one occurrence consists of width, height, area, four list lengths, then one (left, top, right, bottom, quantized IoU) per anchor and one (left, top, right, bottom) per query box in A, B, C order. The independent sweep returns one row of codes 121a + 11b + c per target. The two-list and three-list executables return counts followed by witness edges. Empty lines indicate inconsistent measurements. These programs use the scale 100 and the ten thresholds 10/20 to 19/20.

    mkdir work
    cp reuse/inputs/*.json work/
    python reuse/public.py work > work/in.dat
    g++ -std=c++17 -O3 reuse/pairs.cpp -o work/pairs
    g++ -std=c++17 -O3 reuse/triple.cpp -o work/triple
    g++ -std=c++17 -O3 reuse/sweep.cpp -o work/sweep
    work/pairs < work/in.dat > work/states
    work/triple < work/in.dat > work/triples
    work/sweep < work/in.dat > work/masks
    cp reuse/inputs/replies.dat work/
    python reuse/prepare_log.py work
    python reuse/results.py work
    python reuse/metric.py work
    python reuse/history.py work
    python reuse/sensitivity.py work 17000
    python reuse/plan.py work/triples work/log.json joint work/plan.json
    python reuse/example.py work

The scheduling process plan.py takes only the attainable triples and the first comparison's requested replies. The owner's separate service computes requested counts on the original rectangles when these are present. To regenerate Fig. 8 from the checked example, install matplotlib and run:

    python reuse/figure.py Fig8.pdf

## Map of reported results

* output/results.csv contains the 36 video, method and score combinations. The avg rows give Table S6. Differences are sums of hit differences over the ten thresholds. Divide by 10N for mean recall differences. The 50 and 70 rows concern single thresholds. Matched means descending marginal width with file ties. Own sorts using the method's own widths. Least uses actual replies and is a lower bound with hindsight.
* output/metric.csv adds the Jaccard control for each mean-recall test on the same inputs. Its order for matched comparisons is taken from the marginal baseline. It is an adaptation of similarity inequalities, not a replication of noise-aware AP.
* output/history.csv gives previous list, coverage and second checks. Earlier 1 means B before C, 2 the reverse. Checked keeps only the returned pairs, all simulates availability on every target. Table 10 uses the forward checked rows and output/results.csv, with the additional control from ties.csv. Section S7 discusses the reverse order. Access to all earlier replies is an optional control.
* output/archive.csv contains the six follow-up rows from the pre-existing MOT17 and MOT15 packets. These are new queries on reused data. The number of initial checks is matched to the earlier marginal-width order. The pooled TUD case is not used in this experiment.
* output/ties.csv and old_ties.csv contain the controls for Tables 10, S7 and S8. Pair uses D2, bridge uses Dt, joint uses D. Fixed uses the initial A,C order, native uses the updated order, oracle uses the full set of replies only for evaluating the minimum size of a certificate. Variation across tied permutations is not a measure of variation across new videos.
* output/example.json gives the exact Fig. 8 example. The index j starts at zero. output/digests.json contains the digests for the six-video study, then the follow-up. 

