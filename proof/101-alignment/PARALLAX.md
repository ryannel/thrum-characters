# Which camera disagreements can a change in depth explain?

24 December 2026. A [front-only brow fit](LINES.md) helped both development actors in front but made the side coordinates worse. Separate the source disagreement from the mesh error before touching more anatomy. [Open actor A](http://127.0.0.1:5301/?study=seestereoa1&case=brow%2Fturn-forehead) and [actor B](http://127.0.0.1:5301/?study=seestereoa2&case=brow%2Fturn-forehead). For Nessa compare [oblique](http://127.0.0.1:5301/?study=seestereoa4&case=smile%2Fright45-right_eye) and [low](http://127.0.0.1:5301/?study=seestereoa5&case=smile%2Flow-left_eye).

## Diagnostic

Reopen a fixed preceding scaffold. Trace each visible front skin ray to its triangle. Reproject into the second camera using measured lenses, a depth veto, facing and visibility checks in both images. Test rest on the neutral surface, action on the neutral surface and action on the posed surface. Compare band-pass log brightness and 3D normals rotated to the frontal camera separately. The plates show one normal component. The metric uses all three. No generated lighting enters the geometry.

Compare zero shift, one common change in range along the second camera's rays (±9 mm sampled every 0.25 mm) and an unconstrained 2D translation up to 6 mm in the front plane. Fit offsets on alternate 3 mm blocks. Evaluate all options on common remaining pixels. Nearby pixels are correlated. No shifted values are used to improve the grade or to change the data. The desk error is one minus zero-shift correlation on these pixels. Inspect source coverage and the number of validation pixels as well. A printed −2 in the console stands for missing data. JSON keeps missing estimates absent.

`transverse` requires a displacement across the epipolar direction of at least 0.6 mm and correlation improvement >0.14 over both original and depth-only, with best shifted correlation at least 0.45. This tests one range offset per patch with fixed camera registration. It cannot exclude arbitrary varying depth, incorrect camera calibration, a different expression amplitude, drift between images or failure to observe a line. `depth_possible` indicates that moving the surface could explain a discrepancy. Disagreement across scales, weak signals, changes near the search limit or conflicting median landmark offsets warrant inspection. A diagnostic shift is never a measured skin displacement.

## What happened

| Region on posed surface, normal field at 0.84 mm | Original | Range only | Free translation | Interpretation |
|---|---:|---:|---:|---|
| A, raised forehead | −0.246 | −0.126 | 0.730 | 2.32 mm across the ray. Both cues flagged |
| B, raised forehead | 0.465 | 0.481 | 0.785 | 1.05 mm across. Both cues flagged |
| A, smiling forehead | 0.592 | 0.594 | 0.593 | Little benefit from alignment |
| Nessa, smiling right outer eye, oblique | 0.302 | 0.540 | 0.585 | +3.25 mm range remains a possibility |
| Nessa, smiling left outer eye, low | 0.053 | 0.750 | 0.841 | Ambiguous. No unique depth solution |

A at rest gave 0.674, 0.674 and 0.682 on the forehead. The action photograph, independently of predicted normals, gave −0.10, −0.06 and 0.62 on the posed mesh. The fine repeat at 0.50 mm hit a shift limit and left the photograph ambiguous on A. B retained both transverse warnings. For Nessa right eye the fine normal channel supported the depth hypothesis but the photo stayed ambiguous. Do not shift the brow to compensate. Check how much the pose changes between approvals and which regions can sustain triangulation. Use [the crease map](LINES.md) to check any revised sculpt in the untouched camera.

## Replay

Use the [study environment](README.md#reproduce-the-first-comparison) and fresh output names. All cameras are previously seen development views. No new spend or network use. Approximately 7–14 s per pair at default settings. The narrow crops use the same material for normal and image comparisons. The common fields are computed in memory. The plates, source hashes, landmark distances and scores stay local. Only the aggregate code and notes go to git.

```sh
$p -m unittest tests/test_parallax.py
$p $s/stereo.py broad paira brow --study fixtureadev1
$p $s/history.py publish showpaira paira
$p $s/desk_check.py checkpair --study showpaira --sample brow/turn-forehead
$p $s/stereo.py broad pairb brow --study fixturebdev1
$p $s/stereo.py broad pairs smile --study fixtureadev1
$p $s/stereo.py stable2 pairr smile
$p $s/stereo.py stable2 pairl smile --angle low --regions forehead right_eye left_eye right_fold left_fold
```

Repeat with `--px 488 --scale .5`. Local records `stereoa1` through `stereoa5` and `stereob1` through `stereob5` follow this order. The first prototype passed an image grid to a flat projection routine and stopped. The reprojection test now checks the exact tilted plane, occlusion and invalid materials. The 17 default plates matched the prototype byte for byte after desk integration. The second scale was also reviewed. The viewer stage test, matrix, no-result filter and desktop/mobile screenshots passed.
