# Recover fine neck folds on the same full-body front

[See measurements](http://127.0.0.1:5204/sculpt/?walk=fb694194055d09338e10b073066c265fe821aca282edbd53fd15c06760e330d5&run=adaptive&qa=f67cfa84c1c7196fa60294f450f5740f0dcbed4ceaee513374f7b444adc4e6fb&mode=clay&band=0&panel=quality&region=head&x=0.001&y=-0.32&z=26) · [Strong versus adaptive](http://127.0.0.1:5204/sculpt/?walk=fb694194055d09338e10b073066c265fe821aca282edbd53fd15c06760e330d5&run=adaptive&mode=clay&light=-10&before=1&versus=firm&region=head&x=0.001&y=-0.32&z=26) · [Inspect the crop normals](http://127.0.0.1:5204/sculpt/?walk=fb694194055d09338e10b073066c265fe821aca282edbd53fd15c06760e330d5&run=adaptive&mode=normal&source=normal&crop=1&region=head&x=0.001&y=-0.32&z=26) · [Match the photograph](http://127.0.0.1:5204/sculpt/?walk=fb694194055d09338e10b073066c265fe821aca282edbd53fd15c06760e330d5&run=adaptive&mode=clay&light=15&region=head&x=0.001&y=-0.32&z=26)

Keep **Follow the fold** as the working neck. Look at the fine curved line
below the jaw in the photo and in both normal windows. The strongest setting
gets more full-body rays right but nearly erases this feature. Giving all
authority to the crop costs full-body matches. The adaptive fit retains
nearly as many bends as the crop alone, gains 26 joint matches on the full
front and loses five in the stricter reserved run. It leaves the stepped jaw
edge in place. The front is still open.

## A common test

Start every run from [Preserve folds](GRAZING.md) and reuse its 1,469,541
vertices. Fit a part of the 768 × 1,024 head prediction below the old facial
aperture. Exclude the open silhouette and keep a margin of at least 12
full-frame field pixels from the traced jaw. Fade the direction vote towards
the edges of the window. Keep all other positions, faces and observation
labels identical. The selected fit changes 12,203 vertices after float32
export. Median motion along the depth axis is 2.81 µm, p95 is 16.31 µm and
the largest is 52.00 µm in the assumed body scale. Those are changes between
fits, not a claim about sensor precision.

The tight crop supplies directions and line confidence. The [solver](h3_neck_fit.py)
transfers the measured direction into each triangle and solves for axial
depths, with the old surface as its prior. A [corner term](../../pipeline/depth/integration/sampled.py)
can push all faces that meet a measured full-body ray towards its normal.
Never round a new refinement vertex onto a nearby sample and count it as
another observation. Missing measurements get zero angular weight.

In the adaptive fit the corner gain is `8 × (0.05 + 0.95 × (1 − c)³)`,
where `c` is the triangle's mean line confidence after spatial tapering.
A high-confidence turn retains a small whole-frame vote. The test uses no
wider directions during fitting. The matching tolerances remain fixed.

| Trial | Repeated bends within 2° | Median bend error | Original depth | Original normal | Both | Both depths and every incident face |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Preserve folds | 214 | 2.27° | 1,866 | 3,251 | 1,684 | 1,424 |
| Crop alone | 437 | 1.32° | 1,867 | 3,249 | 1,666 | 1,418 |
| Strong limit | 90 | 2.84° | 1,868 | 3,532 | 1,811 | 1,638 |
| Measured corners | 373 | 1.70° | 1,867 | 3,301 | 1,696 | 1,475 |
| Follow the fold | 431 | 1.45° | 1,868 | 3,326 | 1,710 | 1,486 |

The first two columns use 606 held centres below row 732 where both windows
agree on a [bend](h3_line_audit.py). Chords of ±3 and ±6 samples measure
direction change beyond a linear trend. The 2° error is a chord equivalent.
The other columns use the 3,702 whole-frame rays at corners of affected
triangles, including all their incident faces for the final column. Depth
tolerance is 1 mm and normal tolerance is 5°. Common visibility and all
47,579,136 native outline pixels are unchanged.

Across all five detail windows, 3,954 of 15,695 repeated bends are within
2°, up from 3,735. Quiet matches rise by three to 228,671. Large excess
bends at transitions remain at 142. The eye, finger, toe and nose checks
do not change. On the full front 417,910 of 624,446 original rays match both
fields. Requiring agreement with the repeated depth as well leaves 391,768.
A prediction repeated at another framing is evidence of consistency only.

## Reserve two depth predictions

Rebuild from offsets 0 and 2, including calibration and the location of the
jaw. Open offsets 1 and 3 only after all trials have been exported. Of 869
nearby validation rays outside calibration, 855 match depth before and after.
Joint matches go from 834 to 829. Across the 259,095 reserved rays the
corresponding counts are 204,472 and 204,467. Both models see a single
photograph. The split checks sensitivity to padding. We inspected this split
while developing the adaptive fit, so it cannot stand in for new views or
the reserved characters.

## Offline replay

Use the saved inputs and the [underarm checkpoint](GRAZING.md). Run from
the repository root. The first three commands check the study. The last two
recreate and inspect only the selected front.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_neck_review.py --check
.venv/bin/python proof/83-body/h3_neck_audit.py --check
.venv/bin/python proof/83-body/h3_neck_reserve.py --check
.venv/bin/python proof/83-body/h3_hollow.py --fresh
.venv/bin/python proof/83-body/h3_hollow.py --check
```
