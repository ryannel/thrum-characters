# Can the biting edges identify the same teeth?

24 December 2026. **The order of adjacent edges carries useful information. Absolute placement remains unresolved.** A projected gap can slide on a rigid row, and measuring only the height of the next tooth can conceal a common placement error. Retain both. The photographs alone do not presently justify reassigning the front teeth or declaring the five smile views inconsistent.

[Left smile and front](http://127.0.0.1:5301/?study=crownsteps2&case=smile%2Fleft_front) · [Check the division](http://127.0.0.1:5301/?study=crownsteps2&case=smile%2Fleft_front&plate=detail) · [Bite and front](http://127.0.0.1:5301/?study=crownsteps2&case=bite%2Fleft_front&map=open)

## Reproduce

Use the [offline environment](README.md#reproduce-the-first-comparison), the [shared camera study](SHARED.md) and its upstream records. Use new output labels. This check reads only the fitting split, pins the mask fingerprint and source, checks the transform against every stored contact and reopens the two masters. The last command exits 2 on insufficient or contradictory evidence after saving the results.

```sh
$p -m unittest tests/test_crown_support.py tests/test_silhouette_rays.py tests/test_arch_bundle.py tests/test_field_support.py tests/test_rank_guard.py
$p $s/crown_contours.py outlines1 --shared cameraone4
$p $s/history.py publish outlines_view outlines1
$p $s/crown_contours.py outlines2 --shared cameraone4 --factor 3 --level 2 --gate
```

Read `.cache/review101/contours2/outlines.json` and `contours3/outlines.json`. Inspect `ambiguity.jpg`, all seven pairs of photographs and five pairs of ID buffers per master, including the low angle. The image marks use the head-only camera and likely segmentation. The tables span all the trials. The two replays took 27.46 and 27.32 seconds on this computer. The local browser reloaded the default image, detail and comparison map and displayed the case at mobile width. No character edits, network inference, GPU rental or new capture. No held-out subject or reserved angle was used.

## Method

The two optical centres and a tangent to the inferior edge of a visible crown define a common support plane. With complete coverage, both cameras must give the same support for that crown. The points attaining the extremes need not be the same material point. [The implementation](../../pipeline/inspection/crown_support.py) computes the discrepancy near the fitted midline on the [shared camera gauge](SHARED.md). It uses the crown silhouette and the camera pair, without projecting the authored tooth IDs onto the photo. The nominal millimetres are subject to camera, scale and visibility error.

Keep the first four visible near-side ranks. Try moving the assignment by one and two positions in either direction, skipping zero across the midline. Use only the same available ranks for both alternatives. For each rank record the signed support discrepancy. Also take the difference of this discrepancy between immediate neighbours. Compare RMS on at least two such intervals, without interpolating across a missing tooth. One score checks absolute placement. The other tests local shape independently of a common error. No offset is applied to an image, camera or mesh.

Inspect the core, likely and possible outlines under five existing lenses per view. The camera fits use the head alone, head and bite, all but that smile angle's dental data, the full fit, or a wider landmark set. They are sensitivity checks on the same pictures. A bite-derived lens is not independent of bite measurements. The ID control has one exact mask per tooth and includes the actual rendering camera.

The lower lip or a neighbouring tooth can truncate a visible edge. The first screen flags a lip within 0.48 nominal mm, a clipped or fragmented outline, or a possible line inside one region. The stricter screen also flags a lower tooth that close. The lower tooth might be behind the upper one. This test marks a risk, without inferring which tooth is in front. Same-arch occlusion still needs a depth order test. The internal line check looks for mean clipped luminance contrast of 8/255 over at least 1.92 nominal mm with flanks 0.8 mm away. This is a development heuristic selected after looking at the strips. It is not a calibrated detector. Bright reflections can trigger it. A light or dark line cannot itself split a crown.

The gate checks a claim about a whole ordering. An alternative needs one fully screened comparison on that side and action for both scores. A missing angle can abstain. A reversal on another screened comparison triggers review. Preserve every individual result and do not infer correct placement from a rank alone.

## Observations

* **Rigid controls.** Each of the two known meshes recovered the intended order by relative height in 100/100 comparisons, at both subdivision levels. Absolute placement recovered 81/100 for each. The two rows share a template. These are sensitivity tests, not independent identities or blind transfer.
* **References.** Before screening, 330 of 420 comparisons had enough adjacent edges. The starting order won 319 by relative height and 239 by absolute placement. The left smile against the front preferred that order over a one-place shift toward the centre in 15/15 trials, but only 8/15 against the opposite shift. Median relative errors for the latter were 0.38 and 0.42 nominal mm. The right smile against the oblique preferred the original over a one-place shift toward the centre in 15/15. Strict screening left too little evidence for any of the seven image pairs. The highest-precision replay agreed and exited 2.
* **A difference before the live rig.** The right profile has a separate narrow sliver beyond its first assigned incisor. The left has one broad segment with an interior line at the corresponding end of the row in both smile and bite. Contrast 12.0 and 10.9. The original and flipped normal estimates have negative mean turns there. Neither confirms a groove. A forced split would exceed the evidence.

Next, test independent geometric evidence for visibility and camera placement. Preserve the difference between disagreement across bearings of one smile, [displacement between actions](SKULL.md) and [the solver's use of unstable labels](ATTRIBUTION.md).
