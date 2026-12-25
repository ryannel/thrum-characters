# How much of the smile error comes from the dental arch?

25 December 2026. **Both profiles favour a deeper arch. The unconstrained solution fails the bite and lip checks.** Starting from the earlier rig teeth, the average share of labelled pixels assigned to the intended crown on an omitted view rose from 45.7% to 76.5%. The most flexible trial stretches the teeth and produces intersections. Do not install it. A common shift of the tooth numbers explains less than a change in arch shape. The five smile photographs have yet to establish a physically consistent solution. There is separate [evidence of disagreement between expressions](../102-bearings/ENAMEL.md).

The important comparisons are [the overhead diagram](../../.cache/review107/gated1/arch.png), [reference against complete mouth](../../.cache/review107/gated1/full.jpg), [the same views with just the upper arch](../../.cache/review107/gated1/isolated.jpg) and [the detector disagreement](../../.cache/review107/audit2/audit.jpg). All are private. In the isolated maps, blue means the projected crown has the expected provisional number, amber means a neighbouring crown, white means a miss, mint means enamel without an assignment and red means an intrusion. The numbers exclude the mint pixels. A bright white specular patch on a tooth is not itself a tooth boundary.

For the next controlled experiment see [linked crowns, lower arch and the moving bite](CHAIN.md), then [the coupled tissue response, projection errors and playback checks](RESPONSE.md) and [lip closure under oblique viewing](CLOSURE.md).

## Question and method

[Model-Based Teeth Reconstruction](https://vcai.mpi-inf.mpg.de/projects/MZ/Papers/SGASIA2016_TR/paper.pdf) uses shared shape knowledge and projected contours from sparse images. [MonoTeeth](https://xufeng.site/publications/2026/zwx%203D%20Teeth%20Shape.pdf) uses tooth segmentation and a learned shape representation to fill in missing structure from a face image. [Oral3R](https://arxiv.org/abs/2612.23706) studies five **intraoral** photographs, including views our smile does not provide. We used the first paper's separation between shape and projected contours as a testable idea. No new weights, dental scans, learned models, third-party code or data were imported. The shape here comes from the rig.

1. Keep the original Nessa smile cameras fixed in each run. Use the same pixels as [the earlier bearings study](../102-bearings/SENSOR.md). Pin images, original and reflected fields, affine transforms, geometry and calibration. The photo frame called C7 uses the [neutral head fit](../104-neutral/README.md), including two pupil anchors and the longer focal length. C1 uses the shorter one. The archived and individual cameras use other assumptions. None is ground truth on photographs.
2. Count the rays requiring enamel, the subset with a provisional ID, and weak exclusions from the mouth cavity. These last rays can see a different material in front of enamel. Censor exclusions in a possible individual crown with two samples of margin. Never fill in missing positives from the sculpt. For each discrete shift of the projection in a ±17.6 nominal mm square, count missing positives, wrong labels including missing crowns, and excluded rays occupied by a crown. Divide by the positive count. Calibrate the minimum with and without the identity term. No shifts from this check enter the fit.
3. [Fit one arch in space](../../pipeline/harness/visible_arch.py) under the fixed camera set. For each violation use the nearest relevant discontinuity in the projection. At an overlap the **nearer** surface moves the edge, including when it belongs to a neighbour. Use perspective-correct barycentric weights and a robust step. Recompute the z-buffer every iteration. Keep unrepresented crowns in the loss. Penalise large changes and reduce the step at subpixel scale. The broad deformation adds width, length, curvature, height, inclination and incisor flare to overall scale and rigid placement. This intentionally tests the limit of an unconstrained shared fit.
4. Predict each omitted view by refitting the other four. Compare on the full grid of the omitted view. Shift the first four visible near-side ranks by one either way on the **same pixels** as a separate challenge. Test sensitivity to camera, prior and disputed pixels. The controls use a known rendered subject and the exact camera that made it. The original teeth, fitted teeth and known subject share a topology. Withholding a dental view here is conditional on the existing image alignment, numbering and rig. No new subject, blind test, or accreditation of absolute photo depth.
5. Put the candidate back in the unchanged face and compare the actual visible teeth. Check the original mandible, tongue, skin and gingiva in neutral and smile. Exempt only a tooth meeting its own row's gum. The gate rejects any other pair touching the upper assembly. A pass at these two poses would still require path, resolution and reload checks.

## Results

The two readings disagree on 227 pixels at their cores. Even the exact synthetic control has 11 rays from the left with enamel behind a supposed exclusion. On C7 with the previously fitted teeth, the left profile's best horizontal shift for any enamel was −1.76 mm, versus +4.64 with crown identity. On the right these were +1.60 and −6.40. On the known geometry with the real camera of the render all ten minima were zero displacement. An overall tooth-coloured area is inadequate supervision.

For the shadow challenge, falsely mark every visible tooth from rank 4 back as free space in the low view of the known scene. This affects 2,949 rays. Starting from the earlier rig, the 90th percentile change on teeth 1–4 versus the clean solve was 0.80 mm. Where the separate tooth proposals still saw those pixels, excluding disputed negatives brought this down to 0.05 mm. Damaging all five views yielded 2.89 and 0.45 mm. This bounds one specific failure. Genuine omissions can escape both detectors.

| Start and calibration | Omitted mean, rigid | Omitted mean, flexible | Flexible by view in order front, low, turn, right, left |
| --- | ---: | ---: | --- |
| Earlier teeth, synthetic, exact | 84.6% | 91.3% | 93, 93, 94, 90, 86 |
| Same control, C7 substituted | 49.2% | 65.4% | 75, 73, 62, 67, 49 |
| Earlier teeth, photographs, C1 | 47.7% | 78.1% | 86, 75, 91, 60, 79 |
| Earlier teeth, photographs, C7 | 45.7% | 76.5% | 91, 74, 91, 56, 71 |
| Earlier teeth, photographs, archived | 42.9% | 31.4% | 63, 58, 32, 3, 2 |

The margin between confident cases and failures is much larger than the rounding difference between trials. With the known arch displaced by 4.12 mm, the 90th percentile position error on the near teeth after fitting all five was 0.21 mm, rising to 9.06 mm when the archived cameras replaced the true ones. The starting rank sequence won all 20 paired challenges by mean training loss. These are related configurations. A local merged or split incisor remains possible. Dropping the identity term altogether reduced all-view agreement on the earlier rig in C7 from 87.3% to 51.3%.

The original rig's front pair sits 5.2 mm ahead of the canine centres on average. C7 suggests 10.3 mm after fitting, and 9.0–10.5 across omissions. These are **vertex centroids**, not anatomical tips. The synthetic fit using the same basis yields 4.9 mm for a 4.8 mm truth. In a separate diagnostic orbit allow the entire upper arch image to translate freely, zoom and change yaw around the incisor midpoint. The rigid prior prefers 43.7° and −58.7° with 1.16× zoom, compared with head estimates of 76.7° and −79.7°. An earlier trial before subpixel damping picked −55.7°. The true synthetic subject selected zero correction in both views. This is a grid search on an isolated arch, with unrealistically free cameras. It cannot determine whether these profiles are internally inconsistent.

In C7 the earlier rig's central height increases from 10.3 to 14.3 mm. The median mesh edge reaches 124% of its old length. [Magne, Gallucci and Belser](https://magneeducation.com/wp-content/uploads/2024/07/Magne_WidthLengthRatio.pdf) measured a mean length of 11.69 mm for unworn upper central incisors in their particular sample. Different axes, wear and gum coverage preclude using that as a hard bound. Check local dimensions and contacts separately. The earlier upper arch already conflicts if simply transplanted into the later face. Starting instead with the intact `slip3` assembly, there are zero flagged pairs before the trial and 856 in neutral plus 1,288 in smile afterwards. On this start, left/right visible agreement goes from 19.4/9.2 to 83.7/70.3%. The rendered incisors pass through the lower lip. Reject this apparently high score.

## Offline replay

Use the pinned private setup from [104](../104-neutral/README.md), [sensor restrictions](../102-bearings/INSTRUMENT.md) and [original acquisition](../100-cast/README.md#rights). No new GPU rental, network inference, generated images or paid calls in this study. Use new output labels. With the materialised `fields1` only, start at `evidence107.py`. If rebuilding, `capture107.py` must create `fields1` in an empty study cache or supply the fresh source name explicitly to the dependent scripts. Output folders are exclusive.

```sh
export THRUM_OFFLINE=1 THRUM_SCULPT_SET=nessa HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=proof/107-occlusion:proof/106-articulation:proof/105-eyes:proof/104-neutral:proof/103-mouth:proof/102-bearings:proof/101-alignment:proof/100-cast:proof/83-body:proof/98-sculpt:pipeline
s=proof/107-occlusion
p=.venv/bin/python
mkdir -p .cache/review107
$p -m unittest tests/test_visible_arch.py tests/test_crown_support.py tests/test_silhouette_rays.py tests/test_arch_bundle.py tests/test_field_support.py tests/test_rank_guard.py
$p $s/capture107.py fields1
$p $s/evidence107.py audit2 --radius 110
$p $s/fit107.py known2
$p $s/fit107.py real2 --variant photo
$p $s/challenge107.py omit2 omit
$p $s/challenge107.py labels2 labels
$p $s/challenge107.py material2 material
$p $s/shadow107.py shadow1
$p $s/tilt107.py tilt2 --fit-name real2 --mode known --lens individual
$p $s/tilt107.py tilt3 --fit-name real2 --mode known
$p $s/tilt107.py tilt4 --fit-name real2
$p $s/show107.py recheck4 --fit-name known2 --prior rimclean1 --lens individual --mode known
$p $s/show107.py gated1 --fit-name real2 --prior rimclean1 --gate
$p $s/show107.py gated2 --fit-name real2 --prior contour3 --gate
```

33 focused tests passed. Capture 52.56 s, shift audit 8.69 s, known and photo series 10.44 and 28.24 s. The three challenges took 50.45, 41.85 and 18.94 s. Shadow injection took 6.29 s. Orbits took 7.56, 7.48 and 10.63 s. The control orbits used the identical source from `real1` before gain decay, irrespective of its solutions. The final two commands took 3.77 and 3.72 seconds and both exited 2 as intended. Figures were inspected across both profiles, low view, turn, front and the known control. Results are in `.cache/review107/<label>`. No change to a master, licensed release or held subject.
