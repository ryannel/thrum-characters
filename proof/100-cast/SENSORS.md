# Nessa · repeatability of surface measurements

24 December 2026. The test compares two **fully covered** H3 variants (`settle` and `skinfilm`) of the same fictional adult in the same stance, at 3328 × 4992. The first uses flush adhesive material and the second an opaque blue film finish. Each was passed in full to the field estimators. There is no colour-based exclusion, inpainting, or hidden intermediate. The two images have small shape and alignment differences of their own. The numbers below bound sensitivity of the whole downstream process to this change. They cannot isolate the effect of thickness or tell us how a particular fold lies beneath the suit.

## Camera-matched comparison

The torso observation and the measurement rectangle are fixed in the two cameras. Estimate subject scale from the recorded top and bottom margins using an **assumed** height of 1.71 m. At .837 mm per output sample in this crop, compare normalized relative ranges in mm and unit normals in degrees. Values are median / 90th / 99th percentile absolute differences.

| Change | Relative range (mm) | Normal (degrees) |
| --- | --- | --- |
| Finish, local 1B including mirrored average | 1.099 / 2.862 / 4.589 | 1.874 / 5.470 / 11.913 |
| Finish, remote 5B single | .483 / 1.721 / 3.949 | 1.407 / 5.080 / 15.428 |
| Estimation recipe, adhesive | 2.768 / 5.358 / 8.007 | 3.818 / 8.004 / 15.355 |
| Estimation recipe, film | 2.684 / 5.527 / 7.596 | 4.466 / 9.014 / 15.545 |

The two estimation recipes disagree more in the middle of the distribution than either recipe changes across finishes. This comparison varies model size, execution environment and mirroring together. It provides no ground truth ranking. Keep overall curvature, check profiles independently, and leave the finer inferred [contact geometry](CONTACT.md) adjustable. Do not equate front-view pixels with recovered anatomy.

## Offline audit

```sh
export THRUM_OFFLINE=1 THRUM_SCULPT_SET=nessa HF_HUB_OFFLINE=1
export PYTHONPATH=proof/100-cast:proof/83-body:proof/98-sculpt:pipeline
p=.venv/bin/python
s=proof/100-cast
$p $s/replay.py --closed
$p $s/field_review.py --label sensor --since 2026-12-24T05:28
```

`.cache/take100/readings.json` lists 11 whole, 21 portrait and two comparison images. `review/sensor` in the same cache has contact sheets of every field and the machine-readable comparison. Source checksums, regions, dimensions, finite values and expected channel inventory are checked. The first display attempt allowed negative padding into the point-map contrast range and hid the subject. Only the **display** histogram now excludes invalid nonpositive range. This has no effect on measurements.

| Task | Requests | Returned arrays | Worker seconds |
| --- | ---: | ---: | ---: |
| Normal | 34 | 158 | 525.916 |
| Point map | 34 | 158 | 617.126 |
| Pose | 13 | 13 | 24.033 |

The worker sampled 45,031 MiB peak GPU memory from 05:28 UTC. This includes other processes on the worker. The three rows share the second lease. Each cached file is reused without generation.

## Cumulative rental record

Two temporary Canadian A40 workers with 160 GB disk, at the observed $0.590 + $0.022 per hour. This is a wall-clock estimate from the provider records, not an invoice.

| UTC window | Estimated USD | End state |
| --- | ---: | --- |
| 03:23:04–04:02:30 | .40241 | Deleted |
| 04:12:35–05:49:25 | .98805 | Deleted |

Total approximately **$1.39**. The private ledger verifies 70 completed Krea 2 Turbo outputs (2,353.7 worker seconds) and 44 MiniMax H3 outputs (3,278.2 worker seconds). Superseded, cancelled and interrupted runs remain documented separately. There is no retry on offline replay. These inputs are research-only pending the [provider and weight review](../../docs/provider-terms.md). All subsequent local measurement, assembly and render time is excluded from rental estimates.
