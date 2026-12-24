# Which projections can a single sculpt satisfy?

24 December 2026. Development on Nessa. A matched front and a profile corner projected 14–19 mm short suggested a severe depth error. Before stretching any surface, ask how well even an unconstrained 3D point can meet the measured rays. Use [the offline environment](README.md#reproduce-the-first-comparison), the cached neutral turn and [the measured seed](SEED.md). No paid calls, additional captures or rentals. Never change registration while comparing two versions.

```sh
$p -m unittest tests/test_ray_consistency.py tests/test_side_lens.py tests/test_pose_seed.py
$p $s/profile_check.py precam2
$p $s/profile_check.py postcam2 --geometry aural
$p $s/profile_plate.py precam2 teeth2 checked2
$p $s/pose_seed.py teeth2 seedarc3 --profile precam2
```

Use unused output names for replay. Local results are under `.cache/review101/`. `trial.json` retains the input hashes, candidates including untouched calibration, selected cameras, per-region support and repeat under flipped normal/depth inference. `before.json` and `after.json` retain the original shape miss, least-squares point and residuals, numerical feasibility interval, witness, conditioning and selected leave-one-view-out fits. `checked2.jpg` and `checked2.json` show the reopened character at rest and in the original smile. The final column repositions the ears on a temporary skin copy. No changes were written to the master.

## Check the observations first

For each known material point and fixed camera, project a tolerance rectangle back into space. Four half-spaces per view and a 60 mm box on each side of the starting point give a small linear feasibility test. Bisect to 0.001 mm in the largest absolute image coordinate miss, scaled by the pitch of each image. The witness is a feasible 3D position. The lower bound is conditional on the correspondences, cameras, visible-view selection and search box. Interpret the singular values as a warning when views are redundant. Corners found by an image detector can slide around a lip. Moving silhouettes and occluded sites are especially poor tracks. A disagreement can be a measurement error, camera error or inconsistent source generation. This does not tell us which one.

| Neutral detector | Existing worst-axis floor (mm) | Alternative (mm) |
| --- | ---: | ---: |
| Outer eye 33 | 5.13 | 1.49 |
| Outer eye 263 | 7.65 | 1.70 |
| Nose 4 | 6.95 | 4.53 |
| Mouth 61 | 4.35 | 2.56 |
| Mouth 291 | 3.82 | 1.26 |
| Chin 152 | 4.25 | 5.45 |

## Evaluate camera alternatives separately

`precam2` uses the earlier `aligned` rest geometry. Fit the neutral outline above the mouth and local upper facial landmarks, excluding both lip landmarks and the chin. Test fixed yaw increments and bounded changes in scale, roll, pitch and screen location. Rank on those readings plus upper-face and orbit normal disagreement and the external-ear registration displacement. A weak ear observation incurs a penalty. A failed match does not mean zero error. Depth, the second sensor pass and the mouth and chin points stay outside selection. Retain all six pose parameters. The neutral head is itself fitted to references, so this is a sensitivity test. The additional observations share the images and models used for fitting.

| Profile | Yaw (degrees) | Outline RMS (mm) | Upper normal median (degrees) | Orbit normal median (degrees) | Orbit depth MAD (mm) |
| --- | --- | --- | --- | --- | --- |
| Left | 93.15 → 72.09 | 2.79 → 2.15 | 18.66 → 7.08 | 46.91 → 12.22 | 3.99 → 1.76 |
| Right | −88.25 → −73.20 | 2.21 → 1.67 | 13.16 → 7.51 | 31.37 → 12.31 | 5.76 → 1.27 |

Under flipped inference the orbit discrepancy also drops, from 46.26° to 13.22° and 32.59° to 12.15°. The near eye and pupil become visible in the expected places. Both far eyes remain occluded at rest and during smile. The original profiles effectively hid both pupils. The chin and lower lip are still poor. The frontal-only helper cuts the back of the head off at a fixed depth. The comparison explicitly restores all live triangles before rasterizing and uses limit positions on the skin cage.

The previous `aural` pass fitted posterior shifts of 29.23 and 26.28 mm to the old lenses before the 0.92 integration gain. It would be circular to verify those lenses using the relocated ears. Even starting from that adapted geometry, the new search (`postcam2`) picks 78.10° and −76.17°. The change of several degrees between trials limits precision. With the new neutral trial the individually measured jaw poses remained at 0.10 smile, 0.85 AA, 0.05 EE and 0.05 bite. A calibration improvement alone leaves the EE dental gap unresolved.

Local elapsed times were 9.08 s and 8.94 s for the two searches, 10.56 s for the comparison and 24.09 s to re-evaluate the six seeds. The earlier 650 px pilot sampled an approximate aspect ratio. Replay uses 640 × 800. `precam2` defines a separate experimental branch of measurements. Never mix scores with old registrations. Preserve every individual view and measurement in any subsequent shape optimization and repeat checks on reopened and subdivided meshes. No unseen actor was opened.
