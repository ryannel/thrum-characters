# Which teeth move, and which does the lip hide?

24 December 2026. A second check for [the pose seed](SEED.md) on the [experimental fixed lenses](CAMERA.md). Local files only. No rental, inference or spend. Use [the same offline environment](README.md#reproduce-the-first-comparison) and fresh output names. This is development work on Nessa. Sanaa and Lev remain untouched.

```sh
$p -m unittest tests/test_incisor_gap.py tests/test_pose_seed.py
$p $s/pose_seed.py teeth2 seedarc3 --profile precam2
$p $s/pose_seed.py teeth2 seedarc4 --profile precam2 --incisors
$p $s/gap_review.py seedarc3 bitearea2 --seed --profile precam2
$p $s/gap_review.py seedarc4 bitegap2 --seed --profile precam2
$p $s/history.py publish bitevisible2 bitegap2 --before bitearea2 --gate
# For an actual saved master, omit --seed and give explicit subdivision.
$p $s/gap_review.py teeth2 visiblemaster --level 1 --profile precam2
```

[Compare the low EE](http://127.0.0.1:5301/?study=bitevisible2&case=ee%2Flow&region=visible&metric=unpaired) and [the frontal gap](http://127.0.0.1:5301/?study=bitevisible2&case=ee%2Ffront&region=arch&metric=gap). The seed reports evaluate live controls using an approximation to the limit positions on the skin cage. Keep their comparison separate from actual reopened master reports.

## Procedure

On near-frontal views, trace vertical lines within 9 mm of the projected neutral centre. Take the longest contiguous enamel run of each row. Reject runs under 0.4 mm and inverted ordering. Measure the intervening space from pixel edges on the same line. Record it only where both teeth were seen. A positive image gap describes projected separation, never contact distance in 3D. A zero gap can also be one arch hiding another.

Evaluate the projected teeth and gums behind the lips, then the first visible surface of the complete pose. The faded arch image shows where the source aperture ends. Record lost paired width, upper and lower edge error, gap error and visible enamel area overlap. Track absolute errors per paired column so dropping difficult rays cannot improve the aggregate silently. The per-frame supports and signed biases are available in `report.json`. Missing support stays ungraded and is also charged to the separate lost-width measurement. The fit uses a robust gap loss across the same 41 live jaw samples used by the earlier area estimate. Require at least 6 mm of paired evidence with at least 0.58 mirrored agreement. Downweight inconsistent captures. Preserve the earlier fallback where no observation qualifies.

## Measured failure

| Action and camera | Reference gap | Area-only initialization | With gap evidence |
| --- | ---: | ---: | ---: |
| EE front | 2.56 | 0.00 | 1.28 |
| EE low | 3.20 | 0.32 | 3.20 |
| AA front | 19.52 | 16.80 | 18.88 |
| AA low | 21.60 | 19.04 | 21.28 |
| Smile front | 0.16 | 0.00 | 0.00 |
| Smile low | 0.32 | 1.44 | 0.32 |
| Bite front | 0.16 | 0.00 | 0.00 |
| Bite low | 0.16 | 0.32 | 0.00 |

Medians in mm behind the lips. The new jaw control estimates were 0.175 EE, 0.950 AA, 0.050 smile and 0.025 bite. Labial and OO have no reliable paired rays. The low EE is an instructive failure. It reaches 3.20 mm inside the mouth, while the actual lips hide the lower incisors. The frontal lower-arch overlap through the measured opening was about 0.87 even with the gap missing. The registered upper edge alone shifts relative to the reference between actions. In EE and AA the model's upper edge sits about 2–3 mm low. In bite and smile it is much closer from the front. Keep the upper teeth fixed to the skull through animation. Investigate rest seating, registration and source inconsistency instead of moving those teeth with the expression.

The regression comparison of all 12 pairs flags **12 worse, 7 improved, 52 stable and 49 unmeasured**. It is intentionally red. The gap term improves a specific measurement and remains an experimental seed. Recheck both the final aperture and the transition. Times were 24.09 and 25.38 s to estimate the poses, 11.19 and 12.00 s to build the two reports. Synthetic tests include specular outliers, a lost row, reversed order, an intentionally biased area curve and a reserved image.
