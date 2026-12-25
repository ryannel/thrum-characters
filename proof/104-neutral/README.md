# Can we predict the teeth from the neutral face?

25 December 2026. **A very close outline can still place the upper teeth tens of pixels away.** We can now reproduce that failure on a known human. Solving five camera positions and one shared surface with the observed normal fields recovers much of the lost position. The result is a diagnostic camera and shape hypothesis. No replacement master, licence change or transfer claim.

## What changes in the solver

The [earlier camera study](../102-bearings/BEARINGS.md) found that a collection of good matches high on the skull could extrapolate poorly at the mouth. Fit a shared neutral surface from the upper head through the chin. Exclude all dental measurements and all smile pixels from each new optimization. The starting development sculpt already used Nessa's expressions. Keep that prior exposure in mind when reading predictions. The `combined` initialization also used smile information and serves only as a sensitivity check.

* Each [camera](../../pipeline/harness/pivot_frame.py) moves about one anatomical anchor. Hold optical centre and pixel focal length fixed per trial. Solve two lateral positions, three rotation components and the log of the scale at that point. A change of viewing distance preserves the internal lens parameters.
* One smooth [deformation](../../pipeline/harness/head_frame.py) uses a deterministic spread of centres on the neutral skin. Each displaces its neighbourhood in 3D. A small fixed denominator damps out the field beyond the head. All views share the same displacements. The rigid-only control has no centres.
* Recompute visibility, signed half-pixel silhouettes and surface normals after every update. Compare visible skin only. Average direct and reflected estimates, downweight disagreement and use the same smoothing scale on the measured and rendered fields. Work from 3.4 to 0.76 nominal mm. Differentiate the projected location, changing surface normal and movement across the measured fields. Eliminate one free range offset per camera. Use robust weighted least squares and bound the size of each step. This is a local solve. Visibility switches are discrete and the smoothed linearization is approximate.
* Optional [rigid markers](../../pipeline/harness/rigid_marker.py) travel with both eyes, each by its own rotation and translation fitted to the field. The derivative includes movement of the rotation centre. The image detector sees a dark region. Its centre may differ from the projected material centre under lid occlusion, perspective or refraction.
* Record iteration history, camera settings, sampled gradient and least local volume ratio, source fingerprints, field coefficients and shape change. A smooth field inside the skull can tell us where the fitted surrounding tissue would carry a virtual point. Do not bend teeth, change the jaw joint or install that field as a skin modifier without checking the actual attachments and motion.

Relevant work includes [rigid stabilization of facial performances](https://la.disneyresearch.com/publication/rigid-stabilization/) and the [local anatomical face model](https://la.disneyresearch.com/publication/local-anatomical-face-model/). The [Skullptor paper](https://arxiv.org/abs/2602.21100) couples normals and inverse rendering. At inspection its [repository](https://github.com/ubisoft/ubisoft-laforge-Skullptor) lacked the required trained weights and its [licence](https://github.com/ubisoft/ubisoft-laforge-Skullptor/blob/main/LICENSE.txt) limits use to research. [UVFaceFusion](https://arxiv.org/abs/2607.18798) suggests combining estimates in shared surface coordinates. These are ideas for comparison. No code, weights or actor data from those projects entered this test.

## Controlled experiment

Reopen `contour3` at subdivision two. Photograph one known head in each of the five `individual` cameras and run the [previously cached sensor](../102-bearings/INSTRUMENT.md) on the results. Its two field estimates are real inference. The foreground mask in this control is perfect. The exact mode replaces the learned estimates with the actual depth and normals too. The solver starts at the old `recorded` cameras. The synthetic and real inputs use a 432 × 540 sample grid with native 2048 × 2560 coordinates.

Perturbation one moves the lower face back up to 7 mm, down up to 3 mm and widens it, with a second smaller field by the eyes. Two narrows the front and moves it forward while varying the cranium. Both are smooth deformations applied once before fitting. In each view find the 90th percentile distance between projected upper tooth vertices carried by the hypothesis and their true locations, even behind closed lips. Report the **worst of five** in native pixels. These hidden sample points are a test of camera and shape extrapolation. They are never used as markers.

| Measurements and degrees of freedom | True starting shape | Perturbation 1 | Perturbation 2 |
| --- | ---: | ---: | ---: |
| Fixed surface, full observations | 2.27 | 31.08 | 14.23 |
| 32 centres, silhouette alone | 28.16 | 42.56 | 34.03 |
| Silhouette and range | 19.91 | 19.39 | 21.74 |
| Silhouette and normals | 3.37 | 7.98 | 5.28 |
| Silhouette, normals and range | 5.30 | 8.18 | 6.30 |
| All three with tighter displacement prior | 3.16 | 10.48 | 5.74 |
| All three with 57 local centres | 4.81 | 9.05 | 6.79 |
| All three with 22 broad centres | 3.24 | 7.72 | 6.15 |

Averaging the foreground outline RMS across the five views gives only 0.16, 0.25 and 0.24 nominal mm on the silhouette-only row. On the fixed true shape the left upper tooth p90 starts at 77.1 px and finishes near 0.2 with exact measurements and 2.0 with the sensor. Allowing extra degrees of freedom can harm a correct shape. On perturbation one the left p90 stays near 27 px **even with perfect fields** if the shape is fixed. With the shared surface and the same exact fields it drops to 6.3. Never attribute all projection error to the image generator or sensor.

## Replay

Use the [previous local setup](../103-mouth/README.md#reproduce), the pinned `origin2` camera file, `angles`, [corrected pupil records](../101-alignment/PUPILS.md#correction-to-the-expression-alignment), `sensor1`, `contour3` and `slip3`. All receipts, original views and renders stay private. Respect the earlier [provider restrictions](../100-cast/README.md#rights) and [sensor conditions](../102-bearings/INSTRUMENT.md). No new acquisition, network calls, rental or cost. Nessa development only. No reserved character or reserved smile image. Use new output labels on a populated machine. Reruns refuse an existing directory.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 THRUM_SCULPT_SET=nessa
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=proof/104-neutral:proof/103-mouth:proof/102-bearings:proof/101-alignment:proof/100-cast:proof/83-body:proof/98-sculpt:pipeline
s=proof/104-neutral
p=.venv/bin/python
mkdir -p .cache/review104
$p -m unittest tests/test_head_frame.py tests/test_pivot_frame.py tests/test_rigid_marker.py
$p $s/neutral104.py exact1 exact
$p $s/neutral104.py inst1 instrument
$p $s/neutral104.py raw1 photo
$p $s/trial104.py knownx1 exact
$p $s/trial104.py knownx2 instrument
$p $s/trial104.py knownx3 exact --distortion 1
$p $s/trial104.py knownx4 instrument --distortion 1
$p $s/controls104.py bench1
$p $s/focal104.py derive1 instrument --distortion 1
$p $s/focal104.py derive2 instrument
$p $s/focal104.py inspect1 photo
$p $s/focal104.py inspect2 photo --omit left right
```

Read `.cache/review104/<name>/neutral.json`, `field.npz` and `fit.jpg` where rendered. The 24 numerical comparisons in `bench1/measures.json` took 175.93 s total. Input contact sheets took 8.47–10.53 s. Standalone camera trials took 12–17 s. Each ten-setting focal comparison took 72–82 s. The true field experiment used these additional settings.

```sh
for i in 1 2
do
  $p $s/trial104.py "mixeda$((2*i-1))" exact --distortion "$i" --points 32 --sigma 32 --spread 3 --iters 18
  $p $s/trial104.py "mixeda$((2*i))" instrument --distortion "$i" --points 32 --sigma 32 --spread 3 --iters 18
done
```

Continue with [the omitted smile views and crossed camera tests](PREDICTION.md).
