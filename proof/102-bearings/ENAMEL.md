# A ray through solid enamel cannot show the empty cavity behind it

24 December 2026. **Four source conflicts between expressions, before fitting.** [Right turn AA](http://127.0.0.1:5301/?study=crownspace1&case=aa%2Fright45) · [Right turn EE](http://127.0.0.1:5301/?study=crownspace1&case=ee%2Fright45) · [Low AA](http://127.0.0.1:5301/?study=crownspace1&case=aa%2Flow) · [Low EE](http://127.0.0.1:5301/?study=crownspace1&case=ee%2Flow) · [Rigid upper row in motion](http://127.0.0.1:5301/?study=crownspace1&case=aa%2Fright45&plate=detail).

The anterior upper row should stay fixed to the cranium. Choose a ray with bright upper enamel in the smile. If another expression reveals the interior behind the same ray, and the change is larger than independently measured camera motion could explain, those observations are incompatible with this requirement. This tests states at a **repeated** bearing, separately at several angles. It cannot say which state is correct or whether any one smile could have been photographed from all five angles. A different shadow, an unlabelled occluder, the mouth detector and registration remain potential errors. Keep checks on the actual pixels.

## Why this test

The previous [edge measurement](../101-alignment/RIGID_DRIFT.md) found conflicts at the low angle. It deliberately abstained at the oblique. Two fixed bands centred on a lip landmark can land on a gap, occluded edge or different teeth. The [cross-view warning](MOTION.md) had poor independent texture support. This [alternative](../../pipeline/inspection/aperture_conflict.py) uses native light measurements and the cached two-pass material segmentation, without matching pixels between angles or naming any tooth.

* Restore the original position in each exposure via the separate upper-head alignment. Sample the native image with only that similarity. Move the material evidence back through its recorded crop and warp. The predicted upper enamel core must also be bright (8-bit luma above 132).
* In a second expression, for each column find the strongest bright-to-dark edge within 6 px of the envelope. Require a gradient above 6, certain tooth above, certain opening beneath, a luma ratio below 0.7 and no possible lower tooth, upper tooth or tongue on the dark side. Admit only dark pixels below that verified edge, within 45 px and with luma below 120. Coverage is intentionally small.
* Measure the intersection, its interior and the distance from the deepest conflicting location to the nearest pixel centre outside either mask. These are native pixels. The two crosses on the plate mark that same location. It is the strongest witness. Counts are spatial support, not independent votes.
* Repeat with blur 1, 1.5 and 2 px and depths 4, 5 and 7 px above and below the edge. For all 50 upper-head [perspective tests](MOTION.md), estimate where the original enamel point would land in the second exposure. Test that fixed location against the dark mask. Require 12 or more training and test features, converged motion, held median at most 1.5 px and at least 70% within 3 px each time.
* Reopen the animated level-two trial. Check the same colours on the control renders with visible material from the actual mesh and conservative two-pixel erosion. A second control shifts the measured smile enamel mask down by 25 px, with no wrap. This tests overlap detection and coverage. It does not validate the photo segmenter.

| Smile to vowel | Pixel intersection | Initial margin | Smallest detector margin | Smallest margin after motion | Injected margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low AA | 2,421 | 13.00 | 13.00 | 12.88 | 11.00 |
| Low EE | 3,597 | 11.00 | 11.00 | 10.69 | 9.00 |
| Turn AA | 1,006 | 9.22 | 9.22 | 8.89 | 7.07 |
| Turn EE | 417 | 5.83 | 5.83 | 5.43 | 8.25 |

For all four cases the unaltered control had zero overlap. Screening requires at least 4 px under both sensitivity checks, a control below 2 px, and the injected margin at least 4 px. The other 12 comparisons against the smile remain weak. Two injected shifts with usable support missed the sensitivity threshold. There is too little uncovered enamel or lower space in several views. None of these development thresholds establishes a perceptual or release tolerance. They are a reason to return to acquisition and check the same poses again. Do not bend or move an upper tooth in animation to reproduce one contradictory image.

## Offline replay

Use the [additional known action renders](MOTION.md#replay) and the older `angles`, `headoral2`, `origin2`, `skullcheck3` and `contour3` records. The test itself does not load the dense matcher. No held-out subject or reserved smile angle. The reported run took 37.61 s, with no rental or new generation. The original measurements live under `.cache/review101/enamelexposure1`. Fresh tags only. The optional gate returns 2 after writing the camera trials, figures and all 48 rows.

```sh
$p -m unittest tests/test_aperture_conflict.py tests/test_rigid_drift.py tests/test_ray_motion.py
$p $s/gap_check.py enamelexposure1 --gate
$p proof/101-alignment/history.py publish crownspace1 enamelexposure1
$p proof/101-alignment/desk_check.py deskair1 --study crownspace1 --sample aa/right45
```
