# Do the accepted smile angles agree?

24 December 2026. **The stored lenses and the visible seams cannot all be right at pixel precision.** The eyes and mouth both show calibration problems. We have no demonstration that the accepted pictures require different arch shapes. There is separate [source drift across expressions](SKULL.md). Keep those questions separate when deciding whether to reacquire the original views. All results below are on Nessa development views. No reserved camera or blind subject was opened.

## Replay the diagnostic

Use the [study environment](README.md) with the archived `crowncache1`, [profile](CAMERA.md) and [second camera trial](NEUTRAL.md). Use fresh labels. To test only existing lenses, pass `--alternates` without arguments.

```sh
$p $s/fixed_skull.py skullnew
$p $s/source_geometry.py networknew --skull skullnew --alternates precam2 fixedcam1
$p -m unittest tests/test_view_conflict.py tests/test_ray_consistency.py
```

Open `smile.jpg`, `bite.jpg` and `network.json` inside `.cache/review101/networknew`. For every location retain both the raw photograph and registered coordinates, the segmentation fingerprint, lens receipt, original image hash, alternative upper-head alignment, observation sensitivity, triangulation support and signed residuals. Green marks denote detected seams. Orange is the nearest least-squares explanation by free 3D points in the original lens system. There is no digital dentition, jaw, blendshape, estimated tooth depth or dental regularizer in this solve. The original framing and lenses were informed by the earlier geometry.

## Compare hypotheses without building a replacement

* Measure the last adjacent row of each pair of independently segmented upper crowns. Repeat with three membership bands and three adjacency distances. Keep counts and pixel ranges. Order the visible patches from the central division near the upper lip centre in non-profile views, or from the anterior end on the near side in profiles. A narrow foremost sliver can be the far incisor. Inspect the raw patches. Only the middle and first three divisions on each side with at least four readings and more than one view enter the diagnostic. A missing or merged segmentation can shift the ordinal sequence. An apparent seam can slide with foreshortening. This probe cannot certify tooth identity.
* Give each division its own unconstrained spatial point within a 140 mm cube centred on the mouth. The cube must remain in front of every lens. A weak baseline or an optimum on the box boundary cannot establish position. Report the per-point **minimum possible worst-axis** discrepancy by [intersecting projection cones](CAMERA.md) separately from least squares. For example L1 under the recorded cameras needs at least 24.37 px in some coordinate even with an otherwise unconstrained point. With `precam2` that floor falls to about 10.16 px.
* Test a common 2D error per view. Fit points and offsets, minimizing squared native pixel errors plus `0.20²` times squared offsets. The small penalty selects a solution in a weakly constrained family. These offsets are **diagnostic only**. Never shift the photographs or grade a sculpt using them. A whole-row displacement may be due to camera, correspondence, repeated generation bias or arch placement relative to the head.
* Refit the shared errors excluding every observation of the division being tested. Triangulate that point and report its remaining reprojection error. In a stricter test, also remove the particular bearing of the point before triangulation and predict that pixel. Only report predictions with an observable remaining baseline. Calibration still sees the other features in that image. No angle is a blind holdout here.
* Repeat on the separately generated bite. On the four common bearings, use **only bite** to estimate common offsets and evaluate the smile. Also reverse roles. The same source bias may carry across expressions. Repeat with a registration using upper-head texture alone and with the two sets of alternative side lenses.

| Lens and registration | Fixed | In-sample common offset | Division withheld from offset estimate | Predict missing pixel, before → after |
| --- | ---: | ---: | ---: | ---: |
| Historical | 14.79 | 3.76 | 5.54 | 34.37 → 13.29 |
| Historical + upper head | 13.56 | 3.72 | 5.34 | 30.72 → 12.95 |
| Neutral search | 12.64 | 2.85 | 4.21 | 23.26 → 8.29 |
| Neutral search + upper head | 12.29 | 2.86 | 4.10 | 23.52 → 8.20 |
| Second camera trial | 12.31 | 3.18 | 4.63 | 23.84 → 8.62 |
| Second camera trial + upper head | 11.40 | 3.19 | 4.58 | 21.72 → 8.71 |

Each cell is RMS Euclidean distance in native pixels across 24 smile measurements of seven divisions in five views. Estimated nominal scale varies from about 0.145 to 0.159 mm per pixel. Neither the nominal scale nor a 2D projection error determines the physical 3D discrepancy. The independent bite-to-smile test on 21 comparable measurements reduced 13.49 to 5.97 px with the historical choices. In the other direction it reduced 11.06 to 5.53 px over 20 measurements. The neutral search reduces 10.29 to 5.32 px in the bite-to-smile test.

There is a substantial coherent component and an unresolved local component. A rigid arch can produce different apparent edges when the view changes. These measurements do not identify an inconsistent tooth in the original images. A hard view lock cannot force a feature below its conditional error floor. Diagnose the inputs before deciding to relax a constraint.

The synthetic tests inject one displaced camera, one displaced observation, exact projections, degenerate baselines, missing observations, unordered tooth regions and occlusion gaps. For the altered observation the withheld predicted pixel changes by exactly the injected vector. Missing evidence stays absent. `sourcegeo1` took 11.51 seconds, offline with no new service calls. `sourcegeo2` took 12.49 seconds with the separately replayed neutral refinement, matched all original and registered measurements and produced byte-identical images. All plots and captures remain local.
