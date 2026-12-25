# Why does the chin pull back?

25 December 2026. **An old jaw key still moves facial skin along a different path than the lower teeth.** On top of that, the portrait-shaped endpoint moves the chin independently. The [measured repair](http://127.0.0.1:5301/?study=chintrack2&case=smile%2Fright) improves the motion even on the opposite profile. It also exposes a separate error in the starting outline. Keep the trial separate. Neither endpoint build passed every check. No transfer or promotion claim.

## Separate what we measured

[Extract](chin103.py) the forward contour from the registered image pair and independently from the opaque first hit of the reloaded mesh. The cameras use the same head registration for rest and action. Exclude the lips and the neck by using the lower end of the connected forward contour. For nine directions from 5° through 85° measure the position of the furthest point along the direction. Fit a two-coordinate displacement to the middle seven differences, reserving both extremes to check shape change. Repeat with widths 48/52/56 and heights 19/21/23 nominal mm. The nine windows are correlated. Reject incomplete contours and tangencies at the crop boundary. A silhouette support can move to a different material station.

[Fit a rigid motion](../../pipeline/inspection/chin_motion.py) to the lower tooth row. Require the upper arch to stay still, sufficient geometric rank, a proper rotation and residual below 0.005 mm. Apply it to the rest mesh to predict how the contour would travel if the skin were carried by the bone. The measurement does not establish an anatomical hinge location or imply that skin should move rigidly. For a second test, [mute one key at a time](chin_layers.py) in memory, estimating both resting and active effects and measuring restoration and unmodelled motion. Automatic support sites on the neutral cage stay fixed throughout this test.

On `slip3`, AA travelled 17.20 mm posteriorly in object coordinates at those material sites. `jawOpen` alone contributes 26.77 mm, `Detail Aa` cancels 9.91 mm and `Corrective response aa` adds another 0.93 mm. The actual lower arch would carry those sites 10.64 mm back. The residual after summing all muted contributions is under 0.005 mm here. On bite the lower teeth do not move, yet the chin sites drop 8.13 mm. `Detail Bite` accounts for 6.36 of that. Projected quantities in the table are different measurements.

## Try two mechanisms

On `coupled2` move the pad softly toward the actual arch motion (72%, saturating at 8 mm before blending), preserve the inner wall and lip rings, regularize the deformation gradient. A useful ablation, though the labial speech worsens and the bite drops too little. In `chins2` estimate a sagittal correction from paired silhouette travel. One vote per bearing, median over the reliable camera trials. Keep the sideways displacement unobserved, use the lower row to supply a weak rotation relative to the pad centre and limit strain on the evaluated cage. The first run failed at gradient 0.403 for a 0.38 target. Increasing the number of projection iterations from 250 to 1450 cleared the strain check. Use only the left-hand profile in this second solve. An expression without this support retains its previous sculpt. Reopen each copy and check the stored keys, endpoint geometry and contacts.

Values are forward / down in nominal projected mm in the recorded camera, 52/21 window. Right smile did not drive this incremental fit. Its image has been used in prior studies and is **not** an unseen identity or a blind test.

| State | Photo | Parent | Rigid prediction | Soft attachment | Measured motion |
| --- | ---: | ---: | ---: | ---: | ---: |
| AA left | −9.2 / 17.7 | −15.7 / 22.1 | −7.7 / 20.0 | −11.1 / 21.3 | −10.8 / 18.9 |
| Smile left | 1.1 / 2.4 | −4.5 / 5.6 | −0.7 / 2.3 | −2.0 / 3.2 | −0.4 / 3.3 |
| Smile right | 0.4 / 1.1 | −3.3 / 5.0 | −0.6 / 2.4 | −1.3 / 2.9 | 0.6 / 2.5 |
| EE left | −1.2 / 3.5 | −2.7 / 6.1 | −1.7 / 5.5 | −2.1 / 5.5 | −1.9 / 3.8 |
| Bite left | 1.4 / 3.8 | 0.9 / 6.4 | 0.0 / 0.0 | 0.9 / 1.6 | 1.9 / 4.0 |
| Labial left | 0.8 / 2.9 | −0.5 / 3.8 | −1.6 / 5.1 | −1.2 / 4.7 | 0.9 / 2.9 |

**Decision.** 113 improved, 8 regressed, 6 lost, 6 new, 209 stable, 18 unmeasured. All eight regressions concern absolute pose. The six lost come from fewer valid windows on one EE trial. Absolute neutral left error projected onto the anterior axis swings from +3.3 mm at the recorded camera to −7.6 mm at the shared camera. A previously wrong movement can partially cancel a wrong starting outline. The separate mouth check shows left smile lower outline error 0.80 → 1.86 mm even as excursion improves. This fixed interval includes part of the chin. 649 crest checks stable and 11 unscored. Side AA still lacks the expected visible enamel. The groove under the lip is too sharp. Do not select a camera, alter the resting jaw or infer a contraction from these residuals alone. Resolve the common neutral frame and re-evaluate before spending time on a full path sweep for the trial. The tested motion file remains [the parent](PATHS.md).

## Replay

[Environment](README.md), fresh labels on replay. The three comparisons with regressions exit 2 by design. Inspect `.cache/review103/chinread2/pair.jpg`, the [left AA trial](http://127.0.0.1:5301/?study=chintrack2&case=aa%2Fleft) and [the lower outline](http://127.0.0.1:5301/?study=jawedge2&case=smile%2Fleft). Desktop, reload and mobile layout checked through Chromium.

```sh
$p -m unittest tests/test_chin_motion.py tests/test_jaw_coupling.py
$p $s/chin103.py witness2 --master travel1 --level 2
$p $s/chin103.py witness3 --master slip3 --level 2
$p $s/chin_layers.py chinkeys1
$p $s/chin_layers.py chinkeys2 --master travel1
$p $s/chin_master.py coupled2
$p $s/chin103.py chinout2 --master coupled2 --level 2
$p $s/chin_fit.py chins2
$p $s/chin103.py chinscan2 --master chins2 --level 2
$p $s/chin_scores.py chinread2 chinscan2 --before witness3
$p $s/chin_scores.py chinpast3 witness3
$p $s/chin_scores.py chintrial2 chinscan2
$p $a/history.py publish chintrack2 chintrial2 --before chinpast3 --gate
$p $a/mouth.py slip3 mouthslip3 --actions smile aa --level 2
$p $a/mouth.py coupled2 mouthpad2 --actions smile aa --level 2
$p $a/mouth.py chins2 mouthedge2 --actions smile aa --level 2
$p $a/history.py publish jawpad2 mouthpad2 --before mouthslip3 --gate
$p $a/history.py publish jawedge2 mouthedge2 --before mouthslip3 --gate
$p $a/outline_run.py outlinechin2 --master chins2 --level 2
$p $a/history.py publish jawoutline2 outlinechin2 --before crestout1 --gate
$p $a/lineup.py tablechin2 slip3 chins2 --titles Before Trial --states smile/left aa/left smile/right aa/front --pixels 390 --width 180 --light -60
$p $a/desk_check.py chinbrowser1 --study chintrack2 --sample smile/right
```

Archive times, in seconds, were 17.17 and 22.96 for the two baseline extractions, 12.88 and 13.00 for the key traces, 27.12 + 26.60 for the attachment and check, 18.11 + 16.69 for the measured trial and check. Its mouth comparison took 12.42, crest 26.98 and lineup 16.88. Local offline work, $0 and no GPU rental.
