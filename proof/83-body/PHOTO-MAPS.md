# Two independent maps from one covered front

For the current maps use [Front maps](PHOTO-FRONT.md). The comparisons below preserve the first outline and the original depth correction.

23 December 2026 · [First full-body pair](http://127.0.0.1:5204/references/?person=orla&geometry=aa0834a11772804e222ea73c7924c858c8036e02bbd63d0e80b9f54253d1eee2&a=e957274a2c24abeecbd2e5b91ed9182ae33b382f0bc174ed578168943f0bb9aa&b=e957274a2c24abeecbd2e5b91ed9182ae33b382f0bc174ed578168943f0bb9aa&region=Fit&l=normal&r=depth) · [The four finger gaps](http://127.0.0.1:5204/references/?person=orla&geometry=b59299c5ad6726c029bebc09c978d4ac67fb703639294f9770a136cbc333c634&a=b7d6fa67a599c3fbbe8e3e48735e7982598615fff239ea42cedaf38417f6872c&b=0903aadb9a5fa129730c5985f612e22076858fedbdbd7da962aa0a711f6b38ff&region=Fit&l=normal&r=normal&native=1&x=0.28411909&X=0.28411909&y=-0.09541489&Y=-0.09541489&z=2.4&Z=2.4) · [Depth slopes before and after the periodic correction](http://127.0.0.1:5204/references/?person=orla&geometry=a67cb17c4d7402f2dd0f617c1415fc9edbf4b50d44dfe3cdf335a2e650a0baaf&a=e957274a2c24abeecbd2e5b91ed9182ae33b382f0bc174ed578168943f0bb9aa&b=cadb7562bf5acb8bfe85bf0e3881351fbe9f8b0c93453fbbe3fe0dbfffd089e4&region=Fit&l=slope&r=slope&native=1&x=0.00165323&X=0.00165323&y=-0.39901845&Y=-0.39901845&z=1.15&Z=1.15)

The [capture receipt](PHOTO-BATCH.md) fixes the private colour source, model
revisions, crops and shifts. The [comparison record](photo-composites.json)
contains metrics and digests only. Use the same covered Orla photo for both
maps. Keep the 5,632 × 8,448 photo grid through every comparison. The
10,804,375 foreground pixels do not represent that many independent
measurements. The two predictors both use this photo and can share mistakes.

## What to inspect

1. Start with **Colour** against **Normals**. At the fingers, compare the
   nail edges, creases and each strip of background. At the face, compare the
   lid folds, nose, lips and ear rims. Skin marks in the normals can be
   a response to pigmentation. This study cannot establish relief at pores.
2. **Depth** is a height map, brighter toward the camera. **Depth slopes**
   measures the change in height between neighbouring photo pixels, mapped
   to the same colours as the normal prediction. It makes thin bands and
   stair steps visible. A jump between two visible surfaces can also be a
   real occlusion. Amber means a missing neighbour on one axis.
3. At native scale, check the edge of the blue colour, the underside of
   the chin, the armpits, fingers, lower contact, and toes. Copy the link
   with the selected layers and mark. Compare the underlying float arrays
   if display precision matters.

## Normals first

Use [the centre coordinates](../../pipeline/depth/photo_fields/mosaic.py)
of each original camera cell. Reversing an input shift never wraps padding
to the other side. Discard out-of-photo contributions. For a reflected
observation reverse the columns and negate X. Sample only foreground
neighbours and carry their interpolation weight separately. A value with no
direct support is flagged. One full-body normal pass needed 28 nearest-ray
extensions. The final 28-window composite needs none.

[Registration](h3_photo_normals.py) changes directions by a robust rotation.
It does not move a single input pixel. [The composite](h3_photo_composite.py)
gives one vote to the repeated readings within each window. Weight by inverse
cell area, frame margin and support. Match the six tightest crops through
the larger head, hands and feet, which receive three times the ordinary
weight. A gap in the previous outline enclosed four small backdrop islands.
[Trace](h3_photo_support.py) from each island to the exterior in RGB.
Reopen 266 supported backdrop sites, add zero, and retain the prior, new
outline and exact change mask. There is one connected subject and one
connected background.

[Ten checks](h3_photo_checks.py) use five unused wide windows and five
earlier re-framings. On each check crop, even 96-pixel squares calibrate one
rotation against the body. Measure in odd squares, 12 sensor pixels inside
the outline. Compare a four-cell chord in X and Y with the same chord in
the held reading. Cosine measures the pattern, the magnitude ratio catches
contrast loss. The check is sensitive to real detail and shared model error.

| Four-cell cosine | Whole | Six inserts | 28 direct to body | 28 through parent |
| --- | ---: | ---: | ---: | ---: |
| Head | 0.727 | 0.978 | 0.965 | 0.970 |
| Hand A | 0.463 | 0.981 | 0.971 | 0.978 |
| Hand B | 0.869 | 0.983 | 0.989 | 0.989 |
| Torso | 0.885 | 0.975 | 0.960 | 0.962 |
| Leg A | 0.969 | 0.969 | 0.973 | 0.973 |

Six inserts were competitive at the head and torso. The larger set covers
the limbs, reduces several edge errors and eliminates extension. Across the
photo, the median weighted spread between different contributing windows is
0.94° in equivalent chord length, 2.36° at the 95th percentile and 50.25° at
the worst web. A single contributing window has zero spread by definition.
This excludes disagreement within a reflection or repeated pair.

## Then depth

[Depth](h3_photo_depth.py) uses only the Z readings. Four translated
full-body observations anchor the height scale. The signed conversion is the
existing 1.71 m design convention. Register each local observation by a
robust scale and offset. A coarse B-spline represents the slowly varying
difference against the full frame. Keep the measured local height variation.
Simple scale and offset gave 3.59 mm median spread across contributing
windows. The 144-pixel spline interval reduced it to 0.13 mm. That measures
agreement after registration, with the shared anchor, in assumed units.

[A translation check](h3_photo_period.py) separates four horizontal offsets
from twelve other reads per anchor. The single reading has a strong
four-cell diagonal. Fit only the sine and cosine at that measured period
from complete 2 × 2 cells. Using the eight-cell neighbourhood reduced the
median derivative mismatch to the twelve other reads by 28–48% on all five
anchors. Raw and corrected arrays stay separate. No normal targets or
broad smoothing enter the height calculation.

[Check](h3_photo_validation.py) the five wider depth windows using the
same body anchor, with alternating 32-cell blocks for calibration and
evaluation. Leave the held observations' residual pattern in place. Compare
depth-derived directions separately to the fixed 28-window normal field.
Use the [existing lens](lens-half.json), one sample every seven pixels in the
interior, and every pixel in the 25-pixel band beside the outline where both
axis derivatives exist. The table gives median and 95th percentile angles.

| Depth | Interior | Boundary | Held torso median difference |
| --- | ---: | ---: | ---: |
| Single full frame | 32.85° / 79.39° | 44.91° / 123.11° | 0.88 mm |
| Four full frames | 3.10° / 9.38° | 5.82° / 72.73° | 0.18 mm |
| 28 with scale and offset | 4.62° / 12.91° | 5.02° / 21.88° | 2.82 mm |
| 28 with broad registration | 3.16° / 8.14° | 3.42° / 17.48° | 0.13 mm |
| After detector correction, 80 px | 3.08° / 8.16° | 3.46° / 19.50° | 0.16 mm |
| After detector correction, 144 px | 3.02° / 7.96° | 3.36° / 17.43° | 0.13 mm |
| After detector correction, 256 px | 2.88° / 7.87° | 3.31° / 16.72° | 0.36 mm |

The 256-pixel spacing agrees better with the normals in several regions
but loses repeatability against a wider torso observation. Tightening to 80
reduces the fitted spread and worsens the boundary. Keep 144 for the
baseline. Neither direction nor depth is ground truth. The angle score
depends on the camera. No geometry has been added or approved.

## Offline replay

Keep the private [inputs](PHOTO-BATCH.md#replay-offline), the prior
silhouette under `.cache/sculpt81/review/` and the existing model readings.
Run from the root. The full study rebuild includes the rejected alternatives.
Omit `--rebuild` for a file and evidence check.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest tests/test_body_photo_batch.py tests/test_body_photo_fields.py
.venv/bin/python proof/83-body/h3_photo_replay.py --rebuild --check
```

Inside `.cache/body83/photo-maps/`, the direct baseline uses
`balanced/normal.npy` and `period/depth.npy`. Their neighbouring JSON files
record the transforms and precision. Preserve `normal-window.png`, both
spread images and `support/{outline,changes}.png`. The false-colour
previews in the browser use eight bits. For data use float32 or load
`normal16.png` and `depth16.png` as linear unsigned 16-bit integers. All-zero
pixels are background. For normals subtract 32768, divide by 32767 and
normalise in RGB order, camera right, up and toward the eye. For depth
subtract 32768 and multiply by 0.25/32767 metres. Quantisation error bounds
describe the export only. Do not equate these with reconstruction accuracy.
