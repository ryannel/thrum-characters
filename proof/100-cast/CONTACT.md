# Adjustable contact depth for clothing

24 December 2026. A closed garment can change a sensor’s depth field. [The same-pose test](CAMERAS.md) measures sensitivity, with no known unclothed surface to compare against. We retain the complete field and preserve the original rig's editable clearance. The new allowance defaults to zero. No thickness inference or automatic change of proportions.

## Method

The support of a verified [CC0 morph](../../pipeline/harness/space.py) identifies two local chest landmarks on HM08. Each has a centre of 16 controls, a surrounding ring and an outer ring. Fit a shared outward direction from normals on the limit surface and vary the centre with a decaying response on the two outer rings. One unit of the Blender key changes the **average centre-to-ring projection by 1 mm** on the unloaded Catmull–Clark limit. This differs from maximum travel of a vertex.

An early fixed ±2 mm range inverted a cage triangle on the older male test (signed area ratio −0.371). Now all displacement vectors within one patch are parallel. Projected oriented area is affine in the dial. Bound both ends of each independent slider to at least 50% of the original area for both diagonal choices at the cage and the limit. The controls have disjoint support. The test only establishes these local bounds on the inspected surface. Multires detail, external contact, unusual poses and combinations with other controls still need checks.

| Procedural adult | Original projection, mm | Allowed range, mm | Minimum oriented area ratio |
| --- | ---: | ---: | ---: |
| Female, 27, 1.56 m | 3.640 | ±1.84 | .501 |
| Female, 61, 1.67 m | 3.798 | ±2.00 | .505 |
| Male, 30, 1.86 m | .307 | ±1.40 | .503 |
| Male, 75, 1.72 m | .256 | ±.72 | .507 |

The other inputs to the four shapes are recorded in `contact_check.transfer`. Controls were tested on a separate new build from the E layers with two subdivisions and linear skinning, loaded again in a fresh Blender process. At frame 1 the commanded 1 mm gave 1.00076 mm on each side. The same displacement projected onto the **rest** direction produced .916–.939 mm in the reach, bend and weight shift. Movement of the patch changes this projection. No active crossings were found in the sampled trials. The worst local area ratio at the sampled resolution was .893. Neutral return was exact. The E study serves as a development subject. No new subject-transfer claim.

## Replay

From the repository root with its cached MPFB2 data and study 98 development layers, using a fresh trial directory. No rent, upload, download or paid jobs.

```sh
export THRUM_OFFLINE=1 THRUM_SCULPT_SET=E PYTHONPATH=pipeline
p=.venv/bin/python
$p -m unittest tests/test_cloth_clearance.py
out="$PWD/.cache/take100/fitContact"
test -e "$out/master.json" || "$p" proof/98-sculpt/master.py --source contour4Skin --label "$out" --levels 2 --sigma 30 --clearance
$p proof/100-cast/contact_check.py fitContact --trial
```

The trial master took 3.48 s. Inspect `.cache/take100/review/contact_fitContact.jpg` and the adjacent JSON. The input E layers and earlier masters remain intact. The optional shape keys `Chest contact mm.L` and `Chest contact mm.R` are on Master. The implementation uses no colour information or coverage segmentation. There is no fabric simulator in this test.
