# Fit whole lip travel on the editable master

24 December 2026. **Useful profile change, rejected as a general replacement.** The silhouette of the upper lip now rises and rolls in the right direction from a substantially better rest pose. The frontal smile still shows too much gum. The thinner upper lip and the hidden lower teeth of the vowel are important failures. Open [the profile motion](http://127.0.0.1:5301/?study=newlip3&case=smile%2Fleft), [visible tooth misses](http://127.0.0.1:5301/?study=lipcuts3&case=aa%2Ffront), [the mouth opening](http://127.0.0.1:5301/?study=lippair3&case=smile%2Ffront) and [the wall of the lip](http://127.0.0.1:5301/?study=lipform3&case=smile%2Ffull). See [the origin of the fault](CREST.md) first. Nessa, development only. No acquisition, holdout access or rental. $0 additional spend.

## Causal test

Freeze the cameras, interior of the mouth, jaw controls, and all prior motion recipes. Keep the nose and chin in one common photographic frame. Use [the scanner](outline_run.py) at subdivision two on `teeth2`. On the resting upper and lower lip estimate depth along the forward axis from the signed distance to the nose–chin line. Then estimate lift and retraction of the upper lip and motion of the nose tip relative to that same neutral frame. Stack the complete profiles over five correlated lens estimates, differentiate each projection at its own material support, and reject a singular observation. The [goals](../../pipeline/harness/contour_fit.py) have no subject offsets. There is no observation of active lower lip travel in this solve.

Interpolate around three patches on the resting skin. Allow 1,183 vertices to move in six fields. Penalise strain, anchor stationary tissue and protect the lining and rigid oral surfaces. Generate candidate changes jointly for rest and the active poses. Test contacts at actual control values. Each intersecting pair gives separating planes in its original pose. Pull them back through the subdivision weights and the coefficients of that pose into the one shared problem. A recheck restricted to previously failing samples can reject an update. Always require the full test to accept it.

[Cache](oral_stack.py) 209 poses at each resolution from the actual original Blender performance. Use a temporary UV chart to match Blender vertices to the Catmull–Clark stencils. The contact predictor uses the original triangulation, frozen sculpt detail and linearised skin response. A cage-only pilot left **22** skin–tooth pairs in `mouthFunnel` at level one despite clearing zero and two. The predictor located the same pairs. The unprotected goal had 430 intersecting rest skin–tooth pairs. The first protected solution still had 77 failing poses on the cage. A later pass found a new `mouthClose` failure and then one fine bite pair. The last three complete scans were clean.

[Install](contour_sculpt.py) one editable always-on rest layer and five corrective differences driven by the existing expression keys. Keep the original file. The largest nonlinear difference was 0.0325 mm on the smile. On the cage reloading reproduced the saved positions, with no measured displacement of the rigid components. Reopen the result again for the independent sweep with live triangulation. Zero detected intersections in **209 sampled poses at each of levels 0, 1, 2** for `contour3`. This does not certify continuous contact, physical strain, the frozen export, or every blend.

## Same camera, before and after

Nominal image mm at the recorded lens, actual reloaded subdivision two. Negative retraction means motion forwards.

| Measurement | Reference | teeth2 | contour3 |
| --- | ---: | ---: | ---: |
| Rest left upper projection | −5.64 | −1.75 | −5.52 |
| Rest right upper projection | −5.19 | −1.68 | −5.39 |
| Left smile rise | 8.16 | 5.60 | 8.00 |
| Right smile rise | 7.52 | 4.48 | 7.04 |
| Left smile retraction | 2.14 | 4.82 | 2.54 |
| Right smile retraction | 1.74 | 4.10 | 2.06 |
| Left AA retraction | −1.46 | 1.75 | −0.92 |
| Left bite nose forwards | 0.07 | −2.09 | −0.16 |

The [crest comparison](crest_compare.py) improves 423 rows, 184 stable, 42 worse, 11 unmeasured. The independent [profile bands](PROFILE_ORIGIN.md) now overlap their targets in all three views across the camera trials, with 64 measurements better and 15 worse. The broader oral review has 239 better, **129 worse**, 721 stable, 503 unmeasured and 12 lost. The lip wall check has 172 worse and only 75 better across 1,092 rows. Median upper-lip depth in the full smile changed from 4.76 to 3.14 mm. Each trial recomputes its neutral lining correspondences. A changed column can affect that comparison. The independent crown audit has 31 better, 15 worse, 269 stable and 81 unmeasured. These are correlated readings. A higher number of improvements cannot excuse a regression on a locked feature.

Of 77.1 mm² of confident lower enamel in the frontal vowel, 22.4 is visible, 22.8 ambiguous at the registration margin, 12.4 blocked by skin and **19.5 has no lower crown on the ray**. The target incisal gap measures 19.52 in front and 21.60 from below. Behind the lips the sculpt gives 18.72 and 21.12. The gap is already slightly small. Both rows sit low relative to the image. Investigate rigid registration before closing the jaw. Measure the rolling inner edge independently of the outer crest and monitor wall thickness and contact in every proposal.

## Replay

Use the [study environment](README.md#reproduce-the-first-comparison), the `teeth2` development master and the [margin4 measurements](CREST.md). Choose new labels when replaying. All generated files are local. The displayed movie of the earlier two-resolution pilot uses `contour2`. The three-resolution fit has small differences at the bite and lip contact, up to 0.78 mm.

```sh
$p -m unittest tests/test_contour_fit.py tests/test_outline_motion.py tests/test_profile_span.py
$p $s/oral_stack.py intact1 --master teeth2
$p $s/contour_sculpt.py contour3 --stack intact1 --bench margin4
for level in 0 1 2
do
  $p proof/100-cast/articulation100.py --label contour3 --level "$level" --extra
done
$p $s/outline_run.py contourmeasure3 --master contour3 --level 2
$p $s/history.py publish newlip3 contourmeasure3 --before margin4
$p $s/crest_compare.py secondlip3 margin4 contourmeasure3 smile/left aa/left
$p $s/profile_origin.py overhang3 --master contour3 --level 2
$p $s/history.py publish changedlip3 overhang3 --before origin3
$p $s/mouth.py teeth2 lipsbefore1
$p $s/mouth.py contour3 lipsafter3
$p $s/history.py publish lippair3 lipsafter3 --before lipsbefore1
$p $s/tooth_layers.py teeth2 cutprev3 --level 2 --actions smile aa bite ee labial
$p $s/tooth_layers.py contour3 cutnew3 --level 2 --actions smile aa bite ee labial
$p $s/history.py publish lipcuts3 cutnew3 --before cutprev3
$p $s/gap_review.py contour3 gapmeas3 --level 2
$p $s/oral_shape.py teeth2 priorcontourwall1 --sweep
$p $s/oral_shape.py contour3 newcontourwall3 --sweep
$p $s/history.py publish lipform3 newcontourwall3 --before priorcontourwall1
$p $s/lineup.py lensother3 teeth2 contour3 --titles Before Trial --states smile/left aa/left smile/front aa/right45 --pixels 370 --width 180 --light -60
$p $s/passage.py contour3 livepose3 --level 2 --size 608
```

Cache times 19.88, 78.8 and 149.11 s. Fit, install and reopen 101.55 s. Independent live sweeps 24.59, 82.86 and 163.65 s. Crest readings 37.29 s. Profile bands 40.51 s. Opening 20.02 s, individual crown audit 16.43 s, gap 18.67 s and lip wall 13.28 s. Inspected both sides, the two light directions, all new comparison plates and the local desk. The two-level pilot movie took 166.95 s, including an evaluation of all 130 frames. Keep newly generated Blender masters, photos, movies and contact samples outside git.
