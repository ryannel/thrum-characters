# A small head residual need not certify the mouth camera

24 December 2026. **Allowing the optimizer to adjust known good cameras introduced dental error.** A stricter point filter reduced upper-head residuals and increased error on unseen teeth. Do not select a camera or a tooth identity using the first score alone.

Use [the environment and known renders](README.md#offline-replay). The output is private in `.cache/review102/measured1`. The 24 fits took 28.61 s here. Inspect `coverage.jpg`, then `prediction.json` for counts, rejected or sparse pairs, extrapolation distances, every camera and the separate errors. No rental, reference generation, cost or holdout exposure.

```sh
$p -m unittest tests/test_bearing_fit.py tests/test_dense_match.py tests/test_ray_motion.py
$p $s/bearing_check.py measured1
$p $s/bearing_plate.py measured1
```

The [calibration](../../pipeline/inspection/bearing_fit.py) holds the frontal camera and all focal lengths in pixels fixed. Change the other rotations, image centres and viewing distances, with a prior toward the initial value and a robust symmetric point-to-line residual in native pixels. No points from a smile or the interior of a mouth enter these updates. The starting lenses derive from earlier studies and are not independent of past fits. Three starting conditions, two neutral regions and two match tests on each of the original photos and the known control. The original upper band excludes the lower face. The wider band extends to the chin and excludes a rectangle around the neutral lips. Correlated spatial samples are thinned in both views before holding out about a quarter by 160 px cells in the first. Ignore training pairs under 12 points. Require graph connectivity.

On the exact control, sample the same 3D upper-crown vertices at all bearings without visibility filtering. These probes are a geometric check on camera extrapolation. They have zero epipolar discrepancy at the true lens. Check the separately measured ends of visible gaps too. Evaluating with the exact cameras gives 5.80 px RMS on a fitted curve through those measured seams. Material and gap errors are different measurements.

| Starting lens on the control | Region and filter | Held head median before → after | Exact dental median after | Exact dental p90 after |
| --- | --- | ---: | ---: | ---: |
| True | Upper | 1.36 → 1.41 | 4.89 | 9.20 |
| Combined | Upper | 5.84 → 1.37 | 2.85 | 5.97 |
| Historical | Upper | 14.68 → 1.57 | 8.17 | 17.56 |
| Historical | Upper, mirror confirmed | 13.31 → 1.15 | 5.39 | 38.92 |
| Historical | Wider | 14.91 → 1.52 | 3.15 | 7.95 |
| Historical | Wider, mirror confirmed | 14.11 → 1.18 | 3.83 | 35.20 |

The front-to-left pair has 35 training points in the upper band and 40 in the wider band. The mouth location in the front lies 308 and 79 px beyond their convex hull respectively. Requiring agreement with the mirror prediction within 6 px leaves **11** training matches. That baseline falls out of the fit and the mouth is 362 px outside the remaining pair's hull. It contributes no direct constraint to the camera. The hull is a description of coverage. It cannot certify matches inside it.

On the originals starting with `individual`, the upper band improves held median 14.62 → 1.48 px. The registered smile seam fit changes from 10.82 to 10.94 px RMS. With the wider band the smile error goes to 15.00 px. The [separate joint fit](../101-alignment/SHARED.md) saw the seams in advance. It cannot validate this neutral-only prediction. In production, compare coverage, multiple starting points and withheld anatomical evidence. Preserve the alternatives when their predictions disagree.

## Device control

The missing pair persists on a different backend. [Recompute](device102.py) four pairs with the pinned base model, same stride, same selection and five CPU threads. The primary run took approximately 35 minutes on CPU. The mean absolute change in overlap confidence per pair was 0.00044–0.00223. Both devices give zero surviving matches for the front to left oblique in the known neutral, and zero from front to below in the neutral photographs. The other two pairs survive (CPU and MPS counts 13,654 and 13,505 on the known low angle, 33,845 and 33,881 on the photographic oblique). This rules out a purely MPS-specific loss in those two pairs. It says nothing about the geometric accuracy of surviving matches.

With the [offline environment](README.md), run `$p $s/device102.py repeat1` to check the original four CPU archives under `.cache/review102/.test` by SHA-256 and compare them to the MPS observations. Use `--repeat` on a fresh output name to infer the CPU fields again when the four CPU archives are absent. No provider calls. No additional cost.
