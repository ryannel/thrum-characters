# Which unseen surfaces benefit from a generated volume?

24 December 2026. A second test of the [two front-conditioned TRELLIS.2 bodies](FUSION.md) on E. Direct attraction had hurt the six-view fit. Missing back views change the answer. Preserve the [complete rig](FEET.md), including the work on eyes, toes and fingers. Use the generated solid for a separate, bounded correction when the image evidence is sparse.

## Delete observations before the fit

Choose four subsets from the six development cameras. Each has a fresh human fit, camera bundle and gradient solution. The generated input is always the E front cutout. For each absent direction, fit a single camera against that subset's posed human cage before applying surface detail. Assert that the character parameters stay fixed. All versions share those fitted test cameras. The outputs in the table are evaluated only on the absent views, which come from the same generated turnaround. No call to the four reserved directions or to a different person. This is a development ablation with correlated estimates, so it cannot establish generalisation to an unseen character or a real scan.

| Available to the solver | Mean IoU, maps → guarded | Mean of median normal errors, maps | 1024 during integration | 1024 after integration, fresh distances | 1024 after pose correction and clearance |
|---|---:|---:|---:|---:|---:|
| Front | .91934 → .92072 | 9.609° | 9.282° | **9.260°** | 9.371° |
| Front and front obliques | .94070 → .94224 | 8.808° | **8.582°** | 8.832° | 8.622° |
| Front and profiles | .94356 → .94434 | 6.966° | **6.807°** | 6.981° | 6.859° |
| All except rear | .95738 → .95740 | 7.553° | **7.301°** | 7.697° | 7.399° |

The early 1024 prior helps the omitted cameras but changes the available silhouettes by −.00193, −.00465, −.00430 and −.00180. The last column changes them by +.00046, +.00002, +.00008 and +.00004. No strongly observed or strongly constrained contour vertex moved in the last column. A few poorly constrained vertices can still affect the raster. The small 512 prior during integration worsens the rear-only test to 7.808°. See `trial.json` for single, pooled and agreement-gated trials.

## What changes

Work on a copy of the jointed skin after fitting. Measure supported positions by joint normal and range confidence. Lock active silhouette endpoints, distal anatomy and opposing skin closer than a local safety band. Estimate a broad warp for looking up samples in the generated solid. Six point-to-plane updates over 84–46 mm diffusion radii absorb offsets in arm and leg pose. Apply only the residual distance along a smooth skin normal. Smooth using a 16 mm screened displacement solve with curvature regularisation. Test for collapse, then count intersections on the control and limit surfaces. The contrast between low-frequency correspondence and local detail relates to the [non-rigid registration survey](https://orca.cardiff.ac.uk/id/eprint/148411/1/Nonrigid_Registration_STAR.pdf). The implementation here uses our own sparse solver and fixed anatomical topology.

Without the opposing-surface guard, the forward and lateral subsets added 7 and 2 intersecting pairs on the limit surface at the underarm. After guarding, all three multi-camera subsets have zero detected pairs on both meshes. Front alone starts and ends with 24 control / 8 limit toe pairs. A negative result for a front-only body. It has none of the later toe registration or foot support work. Check `review/guard-contribution.jpg`, `review/guard-summary.jpg` and `forward/guard-compare.jpg` under `.cache/sculpt98/E`. Orange saturates at 2 mm. Area estimates use the local squared edge spacing.

With all six cameras and the plated toes, just .86% of estimated area moves over .3 mm, mostly on the back of the pelvis. The maximum is 1.122 mm. Mean silhouette overlap stays .96434. Normal discrepancy is 6.24787° → 6.24837° at level zero. No new intersections, minimum oriented area ratio .979. Both the original and the plated geometry show the same small effect. See `prioronfeet/guard-compare.jpg`. Keep `suggestion.npz` separate from the main sculpt until an independent measurement justifies the change. The optional generator has a stronger use case for characters with genuinely missing camera directions.

## Offline replay

Use the environment in [the main study](README.md) with the two cached oriented surfaces, `surface` and `plated`. The subset bank took 10.04–14.19 s each, the five first comparisons 6.75–8.47 s per bank, the guarded comparisons 4.48–4.76 s each and the six-camera diagnostics 6.73 and 6.55 s. Six synthetic tests passed. No provider calls, rentals or additional spend.

```sh
$p $s/withhold.py --label onlyfront --views front
$p $s/withhold.py --label forward --views front left45 right45
$p $s/withhold.py --label lateral --views front left right
$p $s/withhold.py --label wrap --views front left right left45 right45
for label in onlyfront forward lateral wrap
do
  $p $s/infill.py --label "$label" --tag local --unsafe
  $p $s/infill.py --label "$label" --tag guard
done
$p $s/holes.py --label prioronbase --source surface
$p $s/holes.py --label prioronfeet --source plated
$p $s/hole_review.py
$p -m unittest tests/test_sculpt_infill.py
```
