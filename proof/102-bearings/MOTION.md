# Do the same two views stay compatible as the face moves?

24 December 2026. **A strong warning, with insufficient independent texture support for a geometric verdict.** [Original and reflected fields](http://127.0.0.1:5301/?study=rayfocus4&case=active%2Ffront_right45) · [Coverage and controls](http://127.0.0.1:5301/?study=rayfocus4&case=active%2Ffront_right45&plate=detail) · [Stricter agreement](http://127.0.0.1:5301/?study=rayfocus5&case=active%2Ffront_right45). Read [the separate exposed-edge experiment](ENAMEL.md) before interpreting this as a tooth discrepancy.

## Necessary geometry

Take one registered pixel in camera A. Over many expressions that ray can meet cheek, tooth, tongue or nothing. Any 3D position on that ray must still project to **one line** in fixed camera B. A changing visible material is fine. Each pixel pair within one expression must correspond, and both cameras must stay fixed after registration. No fitted camera angle, depth, head shape or tooth number is required to test the line.

For each eligible source pixel, the [strip test](../../pipeline/inspection/ray_motion.py) finds the narrowest strip enclosing the matched locations across poses. Its half width is the smallest possible worst perpendicular deviation. One or two locations cannot test a line. Insist on a smile and three other states in the main report. The camera, expression and material are allowed to change between trials, never within a control view of the same state.

[The study adapter](ray_tracks.py) follows native points on a 14 px lattice over the head with an ellipse around the mouth. The ellipse is 250 × 136 px in radii at this resolution. It includes a large area of cheek. Use the same positions, original inputs, mirror inputs and [upper-head registrations](../101-alignment/SKULL.md) throughout. The median example shows a **cheek**. A mutual match requires 0.5 overlap in each direction and 3 px or less round-trip error, for both native and reflected predictions. Require their targets to agree within 6 px. Restore the original orientation before averaging. Track the intersection of valid states and pixels across the real references and the known rig separately from the available support in each. Shared image coordinates need not correspond to identical material on different heads.

## Front to right turn

| Expression set | Poses and pixels shared | Photos, median px | Rig, median px | Rig with 25 px error |
| --- | ---: | ---: | ---: | ---: |
| Active, average | 24 | 9.62 | 0.37 | 5.40 |
| Active, original measurement on the same support | 24 | 9.33 | 0.39 | 5.19 |
| Active, 3 px reflection check | 16 | 10.23 | 0.36 | 4.91 |
| Rest also allowed, average | 57 | 6.45 | 0.23 | 7.27 |
| Active, upper head | 322 | 0.95 | 0.38 | 2.14 |

On all 73 qualifying active reference pixels at the mouth, median 6.46 px. On all 99 qualifying rig locations, 0.26 px. Only eight shared active rays in the reverse direction, fewer elsewhere. The 25 px control moves one **observation** of the smile vertically, then recomputes the narrowest strip. The line can rotate, so this score can be much smaller than the introduced error. It establishes sensitivity on this case. No new synthetic image or matcher run was used for the injection. Fewer than 12 spatial samples abstains. The exploratory alarm at 2 px is specific to these pilots.

The motion control is the evaluated `contour3` mesh through multiple expressions, with all the errors of that sculpt. The cameras are fixed between expressions and the upper teeth are rigid. Both are known by construction. The shader, resolution and texture differ from the reference set. The spatial samples are correlated, and most intersection support lies on one side of the mouth.

## Try to explain the warning away

[ray_sensitivity.py](ray_sensitivity.py) fits residual perspective change from forehead and upper face measurements alone. Approximate the local correction by three points on an anterior depth plane. Re-sample both correspondence fields, then require every original state to survive on each retained ray. Vary five historical cameras, fixed or adjustable focal length, and five depth and relief profiles. Median misses across the 50 fits range from 8.02 to 9.79 px. This is a finite sensitivity test. Several held-head errors reached 7.1 px. The alternate fits are not known true poses.

A second check looks for unique local texture near the predicted correspondence. Inspect `.cache/review101/rayfocus1/check.jpg`. Rows are native, warped turn, and their band passes. Texture at one angle is often absent at the other. At three scales search normalized correlation within 19 px. Require a peak over 0.55, separation over 0.08 outside 5 px, and a displacement below 8 px. None of the 24 locations has qualifying texture in four states. This weakens geometric attribution. The check itself uses the initial warp. These points cannot anchor irreversible shape changes. For a small number of confirmed matches check agreement on original pixels, including what was visible.

## Replay

Use the [local environment and immutable fields](README.md#offline-replay). Do not use any reserved turn. Precompute only what is missing. All derived files stay private. `.cache/review102` holds raw fields and controls. The reports are under `.cache/review101` for the local viewer. The last measurement intentionally exits 2 on insufficient coverage or a screen failure after writing the evidence. Treat comparisons with a change of support as sensitivity tests. A lower average with less coverage never earns a release.

```sh
$p -m unittest tests/test_dense_match.py tests/test_ray_motion.py tests/test_rigid_drift.py
for a in aa ee bite labial
do
  $p $s/known.py clay$a --action "$a"
done
$p $s/correspond.py field1 aa ee bite labial --stride 2
$p $s/correspond.py flip1 aa ee bite labial --stride 2 --reflect
$p $s/correspond.py field1 clayaa clayee claybite claylabial --stride 2 --count 6
$p $s/correspond.py flip1 clayaa clayee claybite claylabial --stride 2 --count 6 --reflect
$p $s/ray_check.py rays4
$p $s/ray_check.py rays5 --only
$p $s/ray_sensitivity.py rayfocus1 --source rays4
$p $s/ray_check.py rays6 --tolerance 3 --gate
$p proof/101-alignment/history.py publish rayfocus4 rays4 --before rays5
$p proof/101-alignment/history.py publish rayfocus5 rays6 --before rays4
```

Additional matching took 70.62, 76.04, 77.69 and 77.67 seconds on Metal. Four control runs took about 10 s each. The three audit replays took 10.35, 12.08 and 10.85 s. Sensitivity took 14.48 s. The first adapter trial exposed integer interpolation when sampling a binary mask on an integer grid. The regression test now covers integer and floating queries. The earlier comparison mistakenly scored increased sensitivity to the injected error as a regression. The updated row measures the shortfall below the detection limit. Raw scores and figures were unchanged on replay. No external spend.
