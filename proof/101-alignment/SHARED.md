# Can the same head and a rigid arch explain the five smiles?

24 December 2026. **A single rigid curve can get quite close in a joint fit. Its prediction of unseen teeth fails.** On a control with known tooth IDs the wrong assignment can win. The old profile conflict does not establish that the generated smile views require different teeth. Nor can we claim five consistent photographs. Hold the candidate cameras and labels. Keep the approved images unchanged.

[Fit and leave out teeth](http://127.0.0.1:5301/?study=camera_arc4&case=smile%2Fleft&map=open) · [Predict from bite](http://127.0.0.1:5301/?study=camera_arc4&case=predict%2Fleft) · [Check the same cameras outside the mouth](http://127.0.0.1:5301/?study=camera_arc4&case=smile%2Ffront&plate=detail). The unedited native-resolution smile is the background of each comparison. The dots are the observed seams. Rings are projected endpoints. No inpainting, relabeling during an iteration or local slide of the mouth.

## Reproduce

Use the [study environment](README.md#reproduce-the-first-comparison), [upper head registration](SKULL.md), [seam network](GEOMETRY.md), [sensor support](TOOTH_FIELDS.md), [pupil measurements](PUPILS.md) and the two earlier dental masters. Choose new labels. The last command exits 2 on a diagnostic hold, after writing the evidence. Keep it upstream of any candidate using those labels. It does not change the legacy builders.

```sh
$p -m unittest tests/test_arch_bundle.py tests/test_rank_guard.py tests/test_silhouette_rays.py tests/test_pupil_anchor.py tests/test_camera_sensitivity.py tests/test_view_conflict.py
$p $s/shared_camera.py common1 --network sourcegeo1 --pupils eyetrial2 --fields fieldcheck2
$p $s/history.py publish common_view common1
$p $s/arch_control.py ranked1 --shared common1 --level 1 --factor 2
$p $s/arch_control.py ranked2 --shared common1 --level 2 --factor 3 --gate
```

Read `.cache/review101/cameraone4/shared.json`, `ranktrial4/replay.json` and `ranktrial5/replay.json`. Look at `smile.jpg`, `bridge.jpg`, `head.jpg`, then `ranks.jpg` and both ID renders in each control run. Local results took 18.20, 17.92 and 20.33 seconds. Earlier runs with the level-one and level-two pupil records matched numerically and produced identical figures. Mixing a different upstream network with the original field receipt failed as intended. No new generation, paid inference, rental or imported asset. All imagery and private records stay local. The CLI uses the Nessa development captures. No blind actor or reserved camera was opened.

## Shared cameras

The [independent review](REVIEW.md) suggested testing one pinhole per bearing for all the anatomy and a parabolic upper arch. [HeadBundle](../../pipeline/inspection/arch_bundle.py) uses the photographed neutral face with the smile measurements registered on texture above the mouth. The head mesh, the adapted ears and mesh-projected crown IDs are absent from this fit. Fix the front orientation and reference scale. The assumed 63 mm pupil span sets a gauge. Estimate six camera values in the other views with a common focal length and centred principal points. Triangulate paired near-pupil and central facial features. Fit a shared set of seven sites on one curve, where height and depth are quadratic in the same lateral coordinate. The landmarks represent visible ends of gaps. They approximate material points. An individual tooth shape and the hidden mouth remain undetermined.

The native observations carry different uncertainties. The recipe tests the effect of upper-face normals, relative optical depths, bilateral regularization, image-localized pupil centres, central facial detections and [common tangent planes](../../pipeline/inspection/silhouette_rays.py) through pairs of cameras. In each usable pair find the highest ray on each outline relative to the camera baseline. The same complete object has the same upper supporting plane viewed from either camera. Report disagreement near a point inside the head. This condition is necessary only for complete silhouettes. Foreground extraction has finite resolution. We use the upper segment and exclude weak and nearly diametrical baselines based on the initial geometry.

For a separate check, sample each upper contour ray at 0.5 mm intervals and look for a common point inside all the other foreground masks. Measure how far outside the masks the best point remains. A positive margin cannot certify the shape. A miss can also come from the mask, sampling or calibration. This differs from an RMS test on the full skull outline of a reconstructed mesh. Phases of the experiment used the same five views during development. Excluded sites measure sensitivity and prediction on this set, not blind generalization.

| Joint fit with a 6,500 px lens | Result |
| --- | ---: |
| 24 visible divisions, uniform RMS | 5.55 px |
| Same measurements with seven free points | 4.01 px |
| Arc fit after head-only calibration | 13.17 px |
| Eight pupil projections | 3.34 px |
| Central upper facial landmarks | 8.23 px |
| Excluded brow and outer lid landmarks | 33.00 px |
| Other excluded ocular and nasal anchors | 15.34 px |
| Eight pairs of upper supports | 0.90 nominal mm |
| Largest remaining silhouette miss | 3.40 nominal mm |

The 6 px diagnostic target from the review applies to gap RMS. The UI flags each view over that target for further inspection. There is no 6 px anatomical acceptance rule. The fitted curve places the left profile at 83.2° and right at 79.2° absolute yaw. Using 4,400 or 14,000 px gives 79.3/77.1° or 84.1/81.2°. Permitting all the old peripheral brow and lid points in the fit improves the dental RMS to 4.80 px and degrades the pupils to 18.76 px. The brows are inferred on a hairless face. Low residuals alone cannot choose the lens. Projecting a pupil point does not prove that the correct iris will be visible through actual eyelids.

## Withhold the evidence that could identify the mistake

Errors are Euclidean RMS in native pixels. Each column has a separate fit. The five prediction folds keep neutral measurements of the target angle, omit its smile teeth completely and solve the arch on the other four smiles. The two middle tests freeze all 3D sites and all other cameras from that fold. Refit the single camera in both cases on head points, pupils and silhouette tangencies, once also with a different expression at that angle. The last test replaces the omitted teeth with the corresponding bite set and repeats the whole fit. No step consumes the omitted smile's dental data. Same-angle images can inherit the same generation bias. No suitable right bite exists.

| Angle | Seen in fit | Predict from four | Single lens on neutral | Single lens with bite | Refit with bite |
| --- | ---: | ---: | ---: | ---: | ---: |
| Front | 3.95 | 11.31 | 8.93 | 6.57 | 5.01 |
| Low | 5.47 | 14.66 | 14.82 | 10.78 | 8.25 |
| Oblique | 4.57 | 20.47 | 20.54 | 15.37 | 14.36 |
| Left | 10.11 | 40.60 | 40.65 | 20.49 | 10.23 |
| Right | 3.18 | 20.66 | — | — | — |

The overall five-fold error is **20.72 px**. On the 21 comparable sites the three bite experiment columns read **20.40 → 12.57 → 9.23 px**. Altering only the camera can recover a large part of the dental error. On the left that also increases the central head error from 9.2 to 12.3 px. Attributing the entire difference to the camera would be wrong. Separate tests withheld each gap from calibration in every bearing, then located it along the curve using the other angles. Predicting the omitted pixel this way gave 10.77 px RMS. Keeping the original joint cameras when refitting just the arch gets 9.10 px on the omitted views. Those cameras had seen the target and that number is diagnostic only.

## Deliberately give the wrong tooth a chance to win

[arch_control.py](arch_control.py) reopens two earlier Blender masters. Render the 14 upper teeth alone at the calibrated cameras, with IDs derived from the connected geometry. Rigidly centre the row at the fitted arch. The resulting camera and true IDs of each control render are known. Compare exactly the same 24 visible junctions using the nominal order and shifting the three left labels one place towards the midline. Compare fixed cameras and joint recalibration on the same real neutral upper-head evidence. This is a hybrid control. The synthetic **teeth** are consistent by construction. The real-world neutral measurements still have all their original uncertainties.

| Left test, lower is better | Correct order, fixed | Wrong order, fixed | Correct order, refit | Wrong order, refit |
| --- | ---: | ---: | ---: | ---: |
| Earlier rigid arch | 4.34 | 6.20 | 4.66 | 4.72 |
| Sculpted rigid arch | 4.42 | 6.07 | 4.79 | **4.66** |
| Sculpted, higher subdivision and 3× raster | 4.34 | 6.08 | 4.73 | **4.58** |

On the sculpted control the wrong labels improve the measurement score while the RMS evaluated at the real IDs deteriorates from 4.79 to 9.54 px. Exact material probes on that arch triangulate within 0.0001 px. The visible divisions are viewpoint dependent. Even exact material probes need not lie on a parabola. The original photograph's corresponding numbers are 5.39 and 5.80 when held at the nominal fit, then 5.55 and 5.27 with recalibration. We do not know its true labels. The calibrated photograph cameras themselves depended on the original assignment. Choosing only the 5.27 would repeat a demonstrated failure.

[The guard](../../pipeline/inspection/rank_guard.py) checks for identical sample support, held-view leakage, per-view prediction misses, reversals and wrong winners on known geometry. The level-one run held 11 issues. The second resolution also held. The original master and cameras remain unchanged. The next experiment should use the visible lower surfaces of individual crowns and test their support under occlusion. Keep the camera and dental assignment tests independent.
