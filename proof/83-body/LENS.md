# How much perspective belongs in the hollow?

[Eyelid at 23×](http://127.0.0.1:5204/sculpt/?walk=f403cef8eb59349a79ebe6b58b2d01e6ab3fecbe653048dffbe80b8e27d3195e&run=narrow&mode=clay&before=1&versus=body&region=head&x=-0.0250355&y=-0.397017&z=23) · [Quality table](http://127.0.0.1:5204/sculpt/?walk=f403cef8eb59349a79ebe6b58b2d01e6ab3fecbe653048dffbe80b8e27d3195e&run=narrow&qa=9b0c810b1fdbd85151c4ccc7fc6cf9d69f213b980acdc73ec60ba4b45027bf5e&panel=quality&band=0&mode=clay&region=head&x=0.001776&y=-0.394886&z=6.5) · [Finger contacts](http://127.0.0.1:5204/sculpt/?walk=f403cef8eb59349a79ebe6b58b2d01e6ab3fecbe653048dffbe80b8e27d3195e&run=narrow&mode=clay&before=1&versus=body&region=hand1&x=0.4124&y=-0.093&z=22) · [Foot errors](http://127.0.0.1:5204/sculpt/?walk=f403cef8eb59349a79ebe6b58b2d01e6ab3fecbe653048dffbe80b8e27d3195e&run=narrow&qa=9b0c810b1fdbd85151c4ccc7fc6cf9d69f213b980acdc73ec60ba4b45027bf5e&mode=errors&err=both&band=0&before=1&versus=previous&region=foot0&x=0.191&y=0.43&z=8.5) · [Full estimate](http://127.0.0.1:5204/sculpt/?walk=da961343f15da381bf1441685235e7e1eca2e54c57bd6e7cd31f7f4a5605019f&run=detail&mode=clay&before=1&versus=narrow&region=head&x=0.001776&y=-0.394886&z=6.5)

**Use Short reach at half the estimated perspective for comparison. Leave the front unlocked.** Body only fits the original maps slightly better, while losing most of the turn at the upper lid margin. Long reach adds a little more lid relief and increases disagreement elsewhere. The same saved Revised exposure supplies the colour, original maps, registered offsets and tight crops. No new generation, prediction or second view enters this test.

## Why revisit the camera?

A 3D point prediction also says where each point would project. [Fit a single lens](h3_sensor_height.py) to 267,942 interior XYZ predictions on alternating 96 × 96 blocks of the 1,364 × 2,046 chart. Reserve the other 260,215. On these blocks a parallel camera misses by a median 5.11 px and a 95th percentile 29.98 px. A pinhole fit brings those to 1.52 and 3.19 px. The fitted focal lengths are 2,443.77 and 2,443.09 px. Use their mean and principal point (645.80, 943.56). The predictions come from the model. The real lens and the physical scale of the invented subject are unknown.

Hold the scale of the reference plane fixed. Test zero, half and all of the fitted inverse camera distance. Compare the direction implied by the four-offset depth gradient with the original normal expressed in that chart. On reserved points, median disagreement over the toes falls from 15.10° through 6.70° to 3.73°. Across the whole front it goes from 2.94° through 2.71° to 2.83°. The full setting also has 891 measured rays below the provisional incidence threshold, versus zero at half. These checks guide the choice of camera. They are separate from the triangle scores.

[Logarithmic height](../../pipeline/depth/integration/ray_height.py) lets the head solver integrate a finite camera. With inverse distance k, axial depth z positive toward the eye and the principal point at the origin, use h = −log(1−kz)/k. A normal in camera axes (right, up, toward eye) gives an equivalent direction proportional to (nx, ny, nz − x nx/f + y ny/f) for pixels right and down. Apply the same mapping at the exact pixel centres of the five tight windows. Limit grazing incidence only for the provisional fit. Invert h, unproject each vertex along its own ray and score the original directions on the resulting faces.

## What survives reloading the mesh?

Each row counts all 624,446 original valid points. Both requires depth within 1 mm and direction within 5° at the same point. All three adds depth within 1 mm of the average of four offset predictions, which includes the original. The last two columns include missing measurements. The table keeps both the earlier parallel-camera surface and the control that carries its axial depths into each new camera.

| Camera and solve | Depth | Normal | Both | All three | Miss 20 mm | Miss 25° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Parallel · Finger detail](DIGITS.md) | 63.66% | 88.35% | 60.01% | 53.27% | 77 | 530 |
| Half · Parallel heights | 63.66% | 91.92% | 60.88% | 53.72% | 77 | 506 |
| Half · Body only | 65.08% | 93.80% | 62.95% | 56.77% | 77 | 675 |
| Half · Short reach | 65.02% | 93.44% | 62.76% | 56.57% | 77 | 443 |
| Half · Long reach | 64.78% | 91.92% | 61.89% | 55.71% | 77 | 470 |
| Half · All measured | 65.02% | 93.44% | 62.76% | 56.57% | 0 | 367 |
| Half · Floor normals | 65.01% | 93.43% | 62.76% | 56.57% | 487 | 774 |
| Full · Parallel heights | 63.66% | 87.54% | 59.38% | 52.59% | 77 | 891 |
| Full · Body only | 64.96% | 93.63% | 62.52% | 56.42% | 77 | 732 |
| Full · Short reach | 64.95% | 93.06% | 62.35% | 56.27% | 77 | 555 |
| Full · Long reach | 64.84% | 91.60% | 61.63% | 55.47% | 77 | 583 |

At half perspective the three solves bend the upper lid margin 0.7°, 20.6° and 21.9° over 12 pixels of the fixed crop. Short reach lets the tight directions change the surface over 3 mm and Long reach over 8 mm. Both use the same finger splits. The short fit has 12 negative readings under 26 dark forehead spots. Its upper crease and upper margin turns are 17.5°, 20.6°, 19.9° and 33.0°. This is evidence for a fold. The exact relief, pores and underside remain unknown. The left cover still turns 8.53° at its edge against 2.82° nearby. Watch the blue boundary in the original predictions.

| Short reach at half perspective | Wider samples | Within 5° raw | After one rotation | Tilt |
| --- | ---: | ---: | ---: | ---: |
| Head | 148,309 | 8.34% | 74.30% | 9.67° |
| Hand 0 | 50,814 | 34.10% | 76.05% | 6.23° |
| Hand 1 | 52,829 | 20.25% | 73.27% | 12.06° |
| Foot 0 | 64,611 | 1.59% | 84.05% | 12.76° |
| Foot 1 | 68,142 | 2.62% | 76.92% | 14.29° |

Each wider check uses reserved blocks of the same model on the same exposure. A large gain after alignment leaves absolute orientation unresolved. With the full lens the head gets 4.28% raw and 72.34% aligned. None of these verifies a true individual wrinkle.

[Keeping every measurement](http://127.0.0.1:5204/sculpt/?walk=f403cef8eb59349a79ebe6b58b2d01e6ab3fecbe653048dffbe80b8e27d3195e&run=every&mode=clay&before=1&versus=narrow&region=foot0&x=0.212&y=0.430&z=21) retains a floating-looking protrusion at the heel. Short reach excludes 77 predicted pixels and 1,609 unsupported ones around the floor. [The photograph at the toe](http://127.0.0.1:5204/sculpt/?walk=f403cef8eb59349a79ebe6b58b2d01e6ab3fecbe653048dffbe80b8e27d3195e&run=narrow&mode=clay&region=foot0&x=0.219&y=0.454&z=18) shows a narrow lip remains. [Removing floor-facing normals](http://127.0.0.1:5204/sculpt/?walk=f403cef8eb59349a79ebe6b58b2d01e6ab3fecbe653048dffbe80b8e27d3195e&run=shadow&mode=clay&before=1&versus=narrow&region=foot0&x=0.219&y=0.454&z=18) clears the lip but cuts into the toe outline and costs 410 more predictions. Treat floor contact as disputed. Keep all original scores.

A [necessary condition on incident edges](h3_sensor_bounds.py) still fails at 1,247 of 611,850 interior pixels at 1 mm and 5° in the half camera. With the repeated depth it fails at 43. This bound applies to the original unsplit pixel grid only. At 81,273 pixels the two depth targets already differ by more than 2 mm. No surface can satisfy both within 1 mm at those pixels.

## Offline replay

Start with the [saved inputs and parallel comparison](DIGITS.md#replay). The camera changes the first-hit geometry. Keep separate sealed reports for [half](lens-half.json) and [full](lens-full.json). Each method must have one open component, correct winding, no transverse intersections and the intended silhouette on its fitted grid. The [export test](h3_sensor_file.py) checks bitwise first-hit and depth equality on reloading the GLB at normal and double sampling. Rounding world positions to float32 displaces some projected heights relative to their intended values. The maximum for Short reach at half perspective is 0.425 µm. Reject a discrepancy over 2 µm. This is a numerical export check only. No observation tolerance changes.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_sensor_review.py --lens half --check
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_sensor_review.py --lens full --check
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_body_sensor.py
npm test
```
