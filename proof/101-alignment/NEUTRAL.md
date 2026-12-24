# Sensitivity to the neutral camera

The nominal profile angle is a request to the image generator. It is not a camera measurement. In the archived `aligned/lenses.json` the profile initialization was +88.84° and −89.22°. It started at ±90° with a 3° prior scale and downweighted profile landmarks in `harness.portrait.calibration`. The next local contour and field solve produced +93.15° and −88.25°. The `aural` master inherited those camera records. Its ears were then adapted to them. An error in viewpoint can therefore persist through both identity and expression.

[The previous guarded calibration](../100-cast/CAMERA_FIT.md) did win on its own outline comparison. That experiment did not verify which part of the eye should remain visible. [Searching a wider angle range](CAMERA.md) against the earlier head changed which profile exposes the eye, the depth and normal residuals around the socket, and the tooth numbers proposed by overlap. That evidence is stronger than the original yaw prior. It still leaves several degrees of uncertainty.

## A second, independent run of the refinement

Use the [study environment](README.md). Pick new tags for every run. The starting point is the neutral search `precam2` in [the camera study](CAMERA.md).

```sh
$p $s/refine_profiles.py precam2 fixedcam3
$p $s/profile_plate.py fixedcam3 teeth2 profilecomparison3
$p -m unittest tests/test_side_lens.py tests/test_neutral_fields.py
```

The two profiles share a single recipe. Hold the neutral geometry still. Update six camera coordinates against upper-head normals, optical depth with a free additive offset, upper silhouette, chin silhouette and sparse markers. Recalculate visibility after each small step. Keep pixels near the mouth out of these field observations. Do not select on the expression, a dental projection, or the mirrored second reading. The upper head mesh was itself developed on these sources. The other sensor pass uses the same photo. This is a sensitivity test only.

| Second reading, neutral | Left before → after | Right before → after |
| --- | ---: | ---: |
| Yaw magnitude, degrees | 72.09 → 70.72 | 73.20 → 74.78 |
| Upper-head median normal error, degrees | 7.25 → 6.56 | 7.41 → 7.22 |
| Orbital median normal error, degrees | 13.09 → 10.64 | 12.09 → 13.31 |
| Orbital depth MAD, mm | 1.76 → 1.24 | 1.13 → 1.10 |
| Outline RMS, mm | 2.17 → 1.69 | 1.76 → 2.14 |
| Landmark RMS, mm | 4.82 → 6.53 | 3.46 → 4.35 |

The right orbit and outline and both landmark scores regress. No camera was replaced. The `clearprofile1.jpg` and JSON under the private study cache compare `fixedcam1` against the historical camera. The last column also changes the ears, so it cannot isolate the effect of the lens. The checked `fixedcam1` and `fixedcam2` runs produced identical side records in 3.60 and 3.62 seconds. Three synthetic tests on closed convex surfaces reduced a known displacement from 5.3 px RMS per axis to under 0.3 px. An 87 mm change in the arbitrary range origin preserved the result within tolerance. These synthetic checks do not prove accuracy on generated face images.

All work was local and offline. No spend or new crops in version control. Preserve the earlier and the trial lenses separately, including every individual error, until visibility and a second independent measurement support a replacement.
