# Data sources and conditions of use

This index accompanies the numerical records for *Exact Bounds on Differences in Region Recall from Partial Overlap Measurements*. The records include measured overlaps, boxes, responses, numerical witnesses and controls. Source datasets and third-party material remain subject to their own terms. The MIT licence covers the original evaluation software only. It does not change the terms of data, model weights, third-party code or publications.

| Source | Material and provenance | Source terms |
|---|---|---|
| [CARD, Elazab et al.](https://huggingface.co/CARD-Data) | Stereo geometry, road regions, candidate records and derived results. The study uses numerical records for road regions. | [Germany, CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Italy, CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The source page also prohibits military use. |
| [Pothole Detection Datasets, Fan et al.](https://github.com/ruirangerfan/stereo_pothole_datasets) | Derived results and the three examples identified in SOURCE_CREDITS.txt | [MIT notice](../experiment/external/Fan_release_LICENSE.txt) retained in this archive. |
| [CrackForest, Shi et al.](https://github.com/cuilimeng/CrackForest-dataset) | Derived evaluation records | Non-commercial research only. See the dataset README. |
| [MOT15](https://motchallenge.net/data/MOT15/) | Pedestrian records, detector outputs and temporal comparisons. The six additional recordings are identified in reuse/sources.json. | [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) and any additional conditions of the originating sequences. |
| [MOT17](https://motchallenge.net/data/MOT17/) | Two panels of detector comparisons. See curator/protocol.json and v2/external_sources.json. | [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) and any additional conditions of the originating sequences. |

The temporal evaluation also uses [detections distributed with SORT](https://github.com/abewley/sort), [py-motmetrics data](https://github.com/cheind/py-motmetrics) and [archived MOT15 annotations](https://github.com/jiahongljh/OA-MOTAKF). The archive records source revisions and input checksums under `curator/`, `v2/` and `reuse/`. The temporal filters are implemented independently in `reuse/predict.py`. The SORT repository provides detection files. Its own tracker code has a separate GPL-3.0 licence. Detection counts refer to the protocol in this study.

MOTChallenge records are transformed by rounding and clipping boxes, deriving overlaps and constructing comparison lists. Attribution, non-commercial and share-alike terms continue to apply to covered material.

For any further redistribution, retain the original citations and notices and check the terms of each applicable source. A supplementary archive does not grant rights over the original datasets or models. Contact Oussama Zeglazi regarding the original research code and results.
