# Fit a character profile before fitting photographic relief

An accurate silhouette from a synthesized pose can still be the wrong person. In the Nessa trial two H3 turns retained the stance while losing about 34 mm of apparent depth at the chest in both directions. The in-place edit of the supporting Krea side exposure was within about 5 mm of that parent at three levels. Its arm positions conflict with the stance. Use the difference between the two outside edges in a strict side view. Preserve the six other complete views. No change to source pixels, segmentation of clothing or per-body morph decisions.

## Method

Use the usual pose fit, then add a residual to the anatomical shape solve. Intersect the actual triangular cage with 41 planes between 22 and 54% of nominal stature down from the crown. For side depth use only the torso and lower body of the **rig** as indicated by the standard skin weights. Differentiate both intersection points as the surface moves vertically and horizontally. The local slope is limited near a tangency. Smooth the photographic widths over approximately 13 mm and reduce the contribution near a hanging hand. Use the same height and camera convention as the existing bundle fit. `ProfileFit` is optional. Baselines and earlier builds have no extra residual.

To evaluate, use a Catmull–Clark subdivision after the existing twist correction. Measure the absolute difference in depth at every 0.2% of height from 21.6 to 54.7%. Averages use all the sampled sections, including rows where a hand may add to the photographed outline. Also report representative chest, waist and hip depths from fixed relative height bands. The compared profile views are not calibrated and may have correlated errors. Dimensions are apparent, in millimetres. They do not measure tissue under clothing. A hanging hand in front of the upper thigh can create a false rise in observed depth, visible in the curves.

## Nessa development comparison

Use `fixedright` for the separate profile observation. Compare with its Krea parent `oneside`. This is a reconstruction check, not independent evidence. The selected `oneturn` is an oblique with flexion in one knee and a far arm obscuring the waist, and supplies no direct profile width.

| Gain | Average of six silhouette overlaps | Chest / waist / hip depth | Mean / p90 gap |
|---|---:|---|---|
| 0 | 94.86% | 239 / 185 / 234 | 36.39 / 55.47 |
| 1 | 93.94% | 277 / 205 / 257 | 12.61 / 33.62 |
| 2 | 93.34% | 289 / 211 / 264 | 8.81 / 21.90 |
| 4 | 93.02% | 291 / 210 / 265 | 8.02 / 17.06 |
| Parent side photo | — | 286 / 204 / 261 | — |

The first controls at default proportions reached 90.94% overlap and 6.10 mm mean contour distance after camera and pose calibration. The unaugmented shape fit reached 3.43 mm average contour distance. All four models remained recognizably template-like at the face, palms and toes. All four torso comparisons were examined. Raising the gain tended to shorten the trunk and increase the rib cage as well as affecting the intended curves.

## Technical development set and freeze

Use the [82 technical archive](../82-references/HANDOFF.md), separate from later Orla E. Read the verified full-person silhouettes, frame, years, height and frontal pose only. Keep the two side views out of the original six cameras. Fit front, rear and four obliques. Then add widths from the right, and measure against the unused left. The two sides are generated as part of the same sheet. This tests transfer between technical subjects and viewpoints. It says nothing about real-world metrology or pore geometry.

| Subject | Baseline | Gain 1 | Gain 2 | Gain 4 |
|---|---:|---:|---:|---:|
| Orla | 15.48 | 4.05 | 3.62 | 3.97 |
| Mara | 11.10 | 5.96 | 5.79 | 4.93 |
| Ren | 12.34 | 6.16 | 6.02 | 5.80 |
| Arun | 34.78 | 9.97 | 7.62 | 6.80 |
| Ivar | 24.60 | 8.49 | 6.14 | 5.13 |
| Mean opposite-side gap | 19.66 | 6.92 | 5.84 | 5.32 |
| Mean overlap in the fitted cameras | 95.37% | 95.26% | 95.19% | 95.13% |

**Freeze gain 2**, fixed sample positions, rig arm exclusion and loss function as committed here, before opening Sanaa and Lev. Gain 4 had the smallest development mean. The extra improvement was approximately half a millimetre, below a pixel in the 880-pixel-high silhouettes. Gain 2 lost less overlap on the six views and required less compensating change on Nessa. Compare baseline and gain 2 only on the two held-out subjects. Keep failures in the report.

## Offline replay

```sh
export THRUM_OFFLINE=1 THRUM_SCULPT_SET=nessa HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/pipeline"
p=.venv/bin/python
s=proof/100-cast
$p $s/draft_body.py .cache/take100/nessa.json draft
for i in 1 2 4
do
  $p $s/draft_body.py .cache/take100/nessa.json sag$i --profile fixedright --gain $i
done
$p $s/profile_review.py sagdepth oneside draft sag1 sag2 sag4 --height 1.71
$p $s/section_bank.py orla mara ren arun ivar
$p $s/section_trial.py lateraldev dev
$p -m unittest tests/test_cast_profile.py tests/test_open_turn.py
```

Inspect `.cache/take100/review/sagdepth.jpg`, `draft.jpg`, `sag2clay.jpg` and `lateraldev<subject>.jpg`. Reusable results in `.cache/take100/body-transfer` include solver and input fingerprints. Use new labels for changed implementations. The five development rows took 64.7 s for four fits each. Seven local tests passed. No additional inference fees or rental for this solver.

## First held-out test

Freeze `d22bf75`. The two subjects had no method changes after the freeze. Sanaa 47.055 → 5.387 mm, Lev 13.971 → 3.568 mm. Related technical left and right views agreed to 2.348 and 2.381 mm respectively. Six-angle fitted IoU moved from .95473 to .95292 and .95252 to .95042. The four fits took 12.89 seconds.

**Failed as a mesh method.** In the Sanaa preview the torso had a sharp shelf. Reconstructing the undeformed pose using the recorded shape coefficients at five decimals found 142 pairs of non-adjacent triangles intersecting in the extra-profile variant and 208 half-quad triangles with nonpositive signed area relative to her standard frame. The former counts the actual triangulation of the quads. The latter counts both diagonal choices. Lev had no such contacts. Passing the profile test did not establish usable anatomy.

```sh
$p $s/section_bank.py sanaa lev
$p $s/section_trial.py lateraltest test --gains 0 2
```

## Material deformation follow-up

Freeze the new local material check after development on the five technical sets, the four Nessa comparisons and twelve generated adult stress cases, before opening twelve new stress cases (seed 503871) or rechecking the two known failures/successes. The new randomized cases test implementation robustness, not new photographed people. Rechecking the original transfer set after its failure is a regression check.

Use the same reference frame in the same stance for the triangle metric. Compute a contact correction and penalize compression, extension and orientation relative to both the cage and the Catmull–Clark limit. In the first attempt repeated separation based on opposing normals pushed neighbouring toes through each other. In the second attempt separating axes from the material reference kept the triangles on their proper sides. That failed if the template morph itself intersected. Use the unmorphed harness as a fallback for separation direction alone. Using its differential metric everywhere had changed unrelated joints. See `pipeline/harness/shape_guard.py` and `guard_check.py`.

All 26 development cages had zero crossing pairs on the cage, limit samples and first subdivision after the fifth test. The Nessa draft at gain 2 had 104 intersecting pairs on entry, primarily in the axillae and at the toes. Median motion was zero, p95 0.39 mm, maximum 11.51 mm. These checks cover one stance only. Thirty offline cast tests passed.

```sh
for group in current dev stress
do
  $p $s/guard_check.py "safe${group}5" "$group"
done
```

### Frozen check, then integration

The guard at `25ba651` cleared all detected crossing pairs at the three sampled resolutions on twelve new stress cases. No reference triangle was reversed or below the 0.35 stretch threshold at cage or limit. The largest displacement across these cases was 24.61 mm. This is a material safety test. A shift that large needs visual inspection.

On the repeated Sanaa gain-2 test the guard took 142 crossing pairs and 208 inverted triangles to zero at the cage, with a maximum change of 22.35 mm. The opposite-side depth gap went from 6.772 to 6.746 mm. Two triangles at the cage and sixteen at the limit remained compressed below the warning threshold. A conspicuous crease remains. **Fails the visual bar.** Lev retained a 3.732 mm mean gap with zero final crossing pairs. Both repeat tests use the same settings. Neither is fresh validation.

```sh
$p $s/guard_check.py safeunseen5 unseen
$p $s/guard_check.py safetest5 test
```

The version 3 lock in `take100.py` now includes the extra profile, outline and strength. On this path the continuous fitter starts with the guarded anatomical cage. The estimator receives the entire photograph. There is no cover selection, interpolation under swimwear or garment-specific displacement attenuation. The foreground boundary still supplies camera evidence. Earlier locks retain their previous behaviour. Fail on unresolved initial intersections or material inversion. Test again after adding detail. An initially clean cage can still self-intersect when the fingers are repositioned or surface relief is added.
