# Which pupil are we seeing?

25 December 2026. **A mark on the front of the globe turns into a sliver in profile. A pupil viewed through a refracting cornea stays visible.** This matters when using the eye to judge a camera for the whole head. In the two neutral profiles the change reduced apparent area errors. On the oblique image the error increased. There is also a clear light reflection across those pupils. The detector sees a dark component and cannot establish the true aperture on its own.

See [the reflection and occlusion controls](REFLECTIONS.md) for what the pupil measurements can support and the effect on the withheld dental predictions.

See also [the editable master and motion test](MASTERS.md), [transfer to two more heads](SOCKETS.md), [the camera diagnostic](REGISTRATION.md) and [the exported motion study](../106-articulation/README.md).

## Optical control

[Berard and colleagues](https://cgl.ethz.ch/publications/papers/paperPas14a.php) separate the sclera, iris and cornea when modelling a human eye. [Aguirre](https://pmc.ncbi.nlm.nih.gov/articles/PMC6597540/) models the apparent entrance pupil through refraction. [Mathur and colleagues](https://pubmed.ncbi.nlm.nih.gov/23648308/) measured a broader change with viewing angle than projecting a flat circle would predict. Their study involved dilated pupils, eye-specific offsets and a particular camera arrangement. Its curve width provides a sanity check, without determining a fictional subject's gaze.

Use the unaccommodated, zero-refractive-error branch of the [Atchison schematic eye](https://onlinelibrary.wiley.com/doi/10.1111/opo.13406) as a starting model. Anterior and posterior radii 7.77 and 6.40 mm, conic constants −0.15 and −0.275, thickness 0.55 mm, indices 1.376 and 1.3374. Put a circular stop at 3.70 mm depth. This planar stop, symmetry, alignment of the two axes and the assumption of a clear cornea are approximations. The design has no optical prescription.

[Ray tracing](../../pipeline/harness/entrance.py) uses the fitted iris rim and the original frontal pupil size. Intersect the two conics, reject rays on the wrong side, apply Snell's law at each surface and test the intersection with the stop. Invert the frontal mapping to choose its physical radius. A measured 1.454 mm frontal radius gives a 1.285 mm aperture in this test. Project through the existing camera. [Keep actual skin, tissue, globe and lid visibility](../../pipeline/inspection/entrance_pupil.py) ahead of the optical test. No recentring by hand.

Without a lid or a highlight, the fitted short-to-long ratio at 0°, 45°, 60° and 80° is 1.000, 0.764, 0.601 and 0.349. A flat disc gives 1.000, 0.707, 0.500 and 0.174. A cosine broadened by 12% gives 1.000, 0.764, 0.594 and 0.318. Equivalent axial depth inferred from the apparent centre varies from 3.09 mm at 15° to 2.53 mm at 80°. The earlier camera check had assumed one static point on an engraved surface. Run [the angular control](width105.py) for three aperture sizes and three viewing distances.

## Photo test

Use the [previously registered eyes](../101-alignment/PUPILS.md) and [neutral study camera and shape](../104-neutral/PREDICTION.md), `inspect1c7`. At each position compare the existing surface, the new dome with the same surface labels, the stop behind the dome, and the same optical system recessed 1.45 mm. Hold the skin fixed for this experiment. **These hypotheses are not approved rigs.** The centres were used to fit these neutral cameras. The smile check is an expression repeat. The starting expression sculpt has seen these views before.

| Neutral eye, nominal mm² | Dark region | Old surface | Dome only | With refraction |
| --- | ---: | ---: | ---: | ---: |
| Left front | 5.98 | 6.09 | 6.06 | 6.04 |
| Left profile | 3.45 | 1.48 | 1.36 | 3.20 |
| Right profile | 3.05 | 0.72 | 0.75 | 2.66 |
| Right oblique | 2.94 | 4.41 | 4.38 | 5.09 |
| Left oblique | 2.45 | 3.90 | 3.91 | 4.61 |

On eight neutral and seven smile observations the mean absolute area miss fell from 1.46 to 1.10 and 1.33 to 0.97 mm² respectively. Mean apparent centre error went from 0.50 to 0.65 and 0.75 to 0.69 mm. Recessing the eye produced a mean neutral centre error of 1.34 mm. A first rougher 0.11 mm grid gave 1.40 → 3.22 mm² on the left. The archived results use 0.105 mm and a wider crop. Do not equate the measured dark area with the complete stop. See the 37 original inputs in `raw1/eyes.jpg`.

## Lid support test

First test a dome on the reopened `slip3` master. Draw the original rest and smile shapes, central and opposing oblique gaze, four blink fractions and two resolutions. Intersect actual triangles after evaluation. Of 48 cases, the original was clear and the dome alone failed 24. Moving the globe backward by 0.50, 0.90, 1.20 and 1.45 mm left 7, 6, 10 and 10 failed cases respectively. A large shift can push the side or back of the globe into tissue.

[The new correction](../../pipeline/harness/corneal_lid.py) computes an outward displacement from the actual height difference on the existing eye mesh. Its centre and direction follow the anterior pole and eye axis in the pose. Choose the smooth falloff radius to cover every changed point. The derivative bound on the continuous map helps keep depth ordered. Straight triangles joining displaced samples can still cross. On the same 48 checks, four failures remain, all skin against skin at full closure on the unsubdivided cage. On a wider set of 300 checks the cage fails 51 times. At subdivision one the same 300 pass.

The long triangles between the upper and lower lid regions can cut across each other when closing. Test a flat central region on the cage only, varying its width and falloff. The results in `span2/sweep.json` span 67 failures to zero. A plateau of 1.5 support radii followed by a 0.9-radius falloff gave zero in the 300 cases. This moves a larger area than the finer level. Test how that looks and measure strain before crediting it to a production LOD. None of these trials alone proves motion between samples.

## Reproduce

Use the [neutral study](../104-neutral/README.md#replay) and its pinned assets. Sanaa and Lev stay reserved. Private experiments only. The [casting terms](../100-cast/README.md#rights) and [instrument conditions](../102-bearings/INSTRUMENT.md) still apply. No external code or data from the publications, new service calls, charges or rental. Outputs under `.cache/review105` are local. Choose fresh labels.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 THRUM_SCULPT_SET=nessa
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=proof/105-eyes:proof/104-neutral:proof/103-mouth:proof/102-bearings:proof/101-alignment:proof/100-cast:proof/83-body:proof/98-sculpt:pipeline
s=proof/105-eyes
a=proof/101-alignment
p=.venv/bin/python
mkdir -p .cache/review105
$p -m unittest tests/test_entrance.py tests/test_pupil_anchor.py tests/test_eye_depth.py
$p $s/width105.py raywidth1
$p $s/source105.py raw1
$p $s/look105.py window1
$p $s/look105.py window2 --source inspect2c7 --light -55
$p $s/look105.py window3 --source recorded --light 52
$p $s/closure105.py blink1
$p $s/carry105.py support1
$p $s/carry105.py support2 --levels 1 --extent all --full --single
$p $s/bridge105.py span1
$p $s/bridge105.py span2 --extent all --full --levels 0
```

Angular grid 5.63 s. Original eye measurements 3.95 s. Projection tests about 16 s each. Initial intersections 18.20 s, moving support 19.08 s and 64.53 s, cage plateau 6.73 s and 34.53 s. All timings local with concurrent work.
