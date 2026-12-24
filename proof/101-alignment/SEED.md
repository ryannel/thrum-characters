# Start each expression from evaluated neutral controls

24 December 2026. **A model of the sliders was predicting the wrong surface.** This check uses Nessa's [shared dental fit](DENTAL.md), the calibrated performance cameras and [mouth observations](ORAL.md). All source measurements are cached. No new spend or held subjects. Work is private research on a fictional adult.

## What to separate

* The identity layer fixes the same teeth to the skull and moving jaw in every state. The motion prior uses only neutral and the generic channels. Do not initialize a fresh still from our already corrected smile or treat the chosen performance as the measured target.
* The image detector supplies a weak control prior. First solve on raw shape keys and measure the actual result. Repeat with the neutral live surface and derivatives sampled with constraints and drivers engaged. Measure mouth closure and tongue extension with their actuator open, so the linearization does not include jaw motion twice. Check the combined controls against the evaluated surface every time.
* Measure 41 positions on the actual jaw. At each position project only the two arches and gums. Intersect the visible lower enamel with the **observed** aperture. This diagnostic can work even if the starter rig's lip obscures the wrong tooth. Exclude very small slivers (below 10 mm²), weak mirror agreement, flat or poor matches. Weight the remaining curves by observed support and repeatability. Where no view qualifies, keep the first control fit and record no dental evidence. Refit the soft controls with the chosen arc position fixed. Reduce conflicting soft controls only if needed for a clear start. The fitter still has to build the actual lip form.
* [LTT Tracking](https://doi.org/10.1145/3680528.3687691) separates dental geometry, rigid pose, tongue and face while fitting observations together. It benefits from real scans and synchronized cameras. We use its distinction between what moves and what changes shape. No code, data or weights were taken from the paper. These generated portraits do not guarantee mutually consistent anatomy.

## Results

`seedarc1` took 23.41 s locally. The first pair of numbers measures the largest absolute coordinate error in mm at any lip cage vertex between the control prediction and the live mesh. The second pair measures front lip landmark RMS in mm against the image. Last columns give the jaw fraction, accepted camera count, and landmark error of the collision-free starting pose.

| Action | Key error | Live error | Key RMS | Live RMS | Jaw | Views | Seed RMS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Smile | 4.239 | .002 | 1.951 | 1.464 | .100 | 3 | 1.822 |
| AA | 14.001 | .003 | 3.392 | 2.365 | .850 | 4 | 2.415 |
| EE | 4.505 | <.001 | 1.617 | 1.198 | .050 | 3 | 2.109 |
| Bite | 7.050 | .003 | 2.605 | 1.758 | .050 | 4 | 4.119 |
| Labial | 2.082 | <.001 | .709 | .497 | .148 | 0 | .497 |
| OO | 3.884 | .001 | 1.563 | 1.247 | .281 | 0 | 1.247 |

The evaluated basis improves all six frontal landmark readings. It does not fix tooth visibility. The free live bite opens the jaw to 0.438 and has four skin contacts. The earlier saved bite already used a manual zero-jaw rule. A separate central-gap pilot found 0.0 automatically and 49 skin contacts. The projected dental rows give 0.05 and 30 contacts. Reducing the soft control amplitude to 0.8 clears this pose and worsens the lip landmark error. AA estimates by camera run from .825 to .925. These values are on the current rig scale. A contour can be clipped by tongue or affected by camera error. No value is an anatomical measurement of the actual joint. The posterior wall, mouth corners and the speech tongue are still missing substantial movement.

## Offline replay

Use [the environment](README.md#reproduce-the-first-comparison), the private `headoral2` cache and a new label.

```sh
$p -m unittest tests/test_pose_seed.py tests/test_view_lock.py
$p $s/pose_seed.py teeth2 seedarc1
```

Read `.cache/review101/seedarc1/initial.json` for source hashes, all control dictionaries, before/after errors, mirror agreement, curves and relaxation steps. Inspect `seedarc10.jpg` and `seedarc16.jpg` in the same cache at full size. The plates use the limit stencil on the base cage with driven internals, before any multiview tissue solve. Confirm real subdivision, contact and transition behaviour separately. Only the diagnostic port and its controlled tests are proven here.
