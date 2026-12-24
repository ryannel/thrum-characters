# Can a consistent mouth fail the photograph test?

**Yes.** If the true camera and point identity are known, all projections of a rigid 3D point agree. The visible end of a seam between two adjacent crowns can be made by a different pair of surface points at each angle. We need to measure this effect before declaring two source images incompatible.

## Rigid positive control

With [the offline environment](README.md), choose fresh names. First create the [photo network](GEOMETRY.md). Use the same accepted observations and cameras. Render exactly the same recovered upper arch at every bearing. Repeat on the two existing geometries before and after tooth sculpting. Verify that the derived markers remain stationary between the reloaded rest and action geometries to within 0.003 mm.

```sh
$p $s/seam_control.py controls1 --network sourcegeo1 --level 1
$p $s/seam_control.py controls2 --network sourcegeo1 --level 2
$p $s/camera_sensitivity.py sourcegeo1 anglesensitivity
$p $s/camera_sensitivity.py sourcegeo1 priorchange --profile 90
$p -m unittest tests/test_camera_sensitivity.py tests/test_view_conflict.py
```

The left image of each pair shows a fixed spatial probe, the midpoint between a closest pair of vertices of two crowns. It can be under enamel, behind the visible edge or fully hidden. The image is an X-ray diagnostic of that marker's projection. On the right measure the last adjacent row of the exact visible IDs from a z-buffer. Use the same three proximity thresholds as for the original photographs. Test the isolated crowns and the complete head separately. Recompute the intersection of corresponding rays for each type of feature before looking at any residual.

| Same 24 smile samples, RMS pixels | Fixed lenses, visible seam | Difference after estimating per-image displacement on other seams | Predict an omitted image pixel after the same estimate |
| --- | ---: | ---: | ---: |
| Fixed spatial marker on either rigid arch | <0.0001 | <0.0001 | <0.0001 |
| Prior `rimclean1` | 3.02 | 3.94 | 8.23 |
| Sculpt `teeth2` | 4.09 | 5.27 | 9.46 |
| Source photos, same `precam2` lenses | 12.64 | 4.21 | 8.29 |

For `teeth2` the isolated smile crowns alone gave 3.64 px. Doubling raster resolution with the complete head gave 4.18 px in native units. Subdivision level two at double resolution gave 4.00 px. The corresponding 20 bite samples at the first resolution scored 2.83 and 3.48 px on the two known meshes and 11.72 px on the source. In each repeat the spatial probes closed with essentially zero error. Seams did not. Both arches are from the same development subject. This is a control for the measurement, neither a universal noise allowance nor a validation of their likeness. The source has a much larger **common** residual. Its remaining seam-wise error after a diagnostic shared displacement is comparable to the rigid controls. The data do not establish that a specific tooth must change shape between angles.

## Can an alternative camera family explain this?

`inspection.camera_test.CameraTest` takes sparse image tracks with missing views. Fit raw neutral facial landmark positions and per-camera poses in a pinhole bundle with free 3D points. The front rotation and its scale fix the gauge. The 63 mm assumed pupil spacing only sets the unit. Trial common focal lengths are 4,400, 6,500 and 14,000 pixels. The initial angular guesses are experimental priors. Keep the principal point at the centre of each photo. Transport the dental observations into the neutral pixel frame using [upper head texture](SKULL.md). No template points, teeth geometry or surface normals are in the bundle. This is a check on sensitivity to calibration, independent of the mesh fit but still dependent on image detectors and registration.

Fit on bridge, near orbit, brow and nose samples. Exclude the outer eye corners, selected nose points, cheek and peripheral spots and all bite pixels. Reserved bearings remain excluded. The zero weight case excludes every dental observation. Then add the smile landmarks at three relative residual multipliers. Withhold all views of each tooth junction in turn from calibration before triangulating it. Report both the fitted and the omitted errors. These are development diagnostics.

| 6,500 px focal length | Fit region RMS | Excluded eye and nose RMS | Peripheral RMS | Smile, in fit | Smile, junction withheld | Bite, excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upper face alone | 5.47 | 8.46 | 21.21 | — | 12.37 | 9.66 |
| Add dental landmarks at ×1 | 5.93 | 8.48 | 19.77 | 6.39 | 7.71 | 7.03 |
| ×2 | 6.35 | 8.99 | 19.44 | 4.25 | 5.75 | 5.75 |
| ×4 | 6.68 | 9.48 | 18.39 | 3.35 | 5.41 | 5.43 |

Errors in native pixels. With a 90° starting profile the ×2 result was 5.72 pixels on withheld junctions but the left yaw hit its 55° bound. With 74° initialization it landed at 48.6° yaw and −5.2° roll, despite a 61.7° yaw and 8.0° roll on the opposite side. These profile estimates, their dependence on the prior and the peripheral errors are not credible enough to replace the cameras. The test shows why a dental residual alone cannot localize the problem. Several camera hypotheses explain the features to similar precision. Test independent silhouette, ocular occlusion and field data first.

Local runs took 23.85 and 27.48 seconds for the two subdivision levels (`knownrows2` and `knownrows3`). The image-only sweeps took 17.88 and 20.56 seconds (`independent1` and `independent2`). A 19.59 second repeat (`independent3`) exactly matched the original 12 results. Unit tests include known rotation and scale changes with held points, missing observations, and a displaced individual feature. No new acquisition, external spend or blind subjects.
