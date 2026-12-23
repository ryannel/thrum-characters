# Transfer of the clothed shape control

Fit frozen in `bf02b11`. No change to pose, camera, garment allowance, thresholds, or shape controls. First ingestion failed because one terse build description omits the adult frame label. The adapter now falls back to the existing template frame for that metadata only. Record this as a parser change after freeze. No older identity imagery, height or morphs are imported.

| Image | Height only | Frame | Same stance, neutral | Fitted | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Ivar | 46.31 | 43.12 | 51.19 | 39.56 | Arms better aligned, coat volume and boots uncertain |
| Ren | 35.45 | 30.85 | 33.81 | 31.70 | Worse against the frame, skirt prevents tracing legs |
| Orla ¾ | — | — | 24.82 | 13.49 | Better hip and torso, wrist position uncertain |
| Orla rear | — | — | 20.94 | 8.49 | Better width and shoulder fall, some thigh error |

Mean edge gaps use the same height-derived mm scale. On Orla the two extra cameras use fixed nominal azimuths, the mean fitted lens and pitch and a single translation from bilateral pose midpoints shared by the two shapes. No shape or silhouette fit to these cameras. Inspected both unseen projections and both subject comparisons. The clothed fit alone is insufficient evidence of anatomy. Retain the body and skeletal deformation functions for the detailed multi-view study. The input field was generated in the technical work before the signed designs and must stay a separate experiment.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/97-harness/measure.py ivar ren
.venv/bin/python proof/97-harness/outline.py --fit ivar ren
.venv/bin/python proof/97-harness/measure.py orla --audit
.venv/bin/python proof/97-harness/unseen.py orla
```

Warm detection took 0.54–1.12 s per signed subject. The two hidden Orla cameras took 2.33 s to ingest. All local, $0. View `.cache/harness97/orla/unseen.jpg` and the per-subject `proof.jpg` files.
