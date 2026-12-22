# How much shape survives one front photograph?

Follow [the joint depth and direction check](BALANCE.md) for the later trials on this same photograph.

[Photo and hollow](http://127.0.0.1:5204/sculpt/?walk=e08d0a241ed640fbd4d4e04b40e59b27a29b99d0f9de3d17dd0686d52176333d&run=confirm&region=head&x=0.001776&y=-0.394886&z=6.5&mode=clay) · [The same face before and after](http://127.0.0.1:5204/sculpt/?walk=e08d0a241ed640fbd4d4e04b40e59b27a29b99d0f9de3d17dd0686d52176333d&run=confirm&before=1&versus=joint&region=head&x=0.001776&y=-0.394886&z=6.5&mode=clay) · [All scores](http://127.0.0.1:5204/sculpt/?walk=e08d0a241ed640fbd4d4e04b40e59b27a29b99d0f9de3d17dd0686d52176333d&run=confirm&region=head&x=0.001776&y=-0.394886&z=6.5&panel=quality&band=0&qa=d044f3e0b6ffa3b6789165dc67681ae4935afc15930a7de21191126f752c4854) · [Hand](http://127.0.0.1:5204/sculpt/?walk=e08d0a241ed640fbd4d4e04b40e59b27a29b99d0f9de3d17dd0686d52176333d&run=confirm&before=1&versus=joint&region=hand0&x=-0.397400&y=-0.086225&z=8.5&mode=normal)

Keep **Supported turns** as a detail experiment. Keep **Depth and normals** as the original combined baseline. The first camera remains open. Revising the input fields reduced ripples and let us retain lid folds. It also worsened agreement with the original depth. The mask outline agrees exactly after the [eye repair](COVERS.md). That tells us little about the lip margin, the join between head and neck or the underside of an arm.

## One photograph, six exports

All six start with the same 5,632 × 8,448 image, **Revised**. It is an experiment against the approved clothed sheet. No separate face was pasted in. Sapiens2 5B saw the same pixels at different scales and offsets. The first camera, height assumption and [original observations](feather-samples.json) stayed fixed. The head solver integrates depth and directions, then builds an open triangle surface. Every score below uses the reloaded GLB and the first visible face.

| Trial | Original depth ≤1 mm | Original normal ≤5° | Four-offset depth ≤1 mm | Wider head ≤5° raw | Wider head ≤5° aligned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw depth | 100.00% | 6.16% | 59.59% | 2.17% | 2.94% |
| Depth and normals | 65.44% | 89.52% | 61.76% | 13.26% | 66.03% |
| Four offsets | 51.61% | 89.55% | 81.65% | 13.60% | 66.31% |
| Denser frame | 51.32% | 88.80% | 80.12% | 12.48% | 71.60% |
| Local directions | 51.28% | 88.40% | 79.93% | 9.07% | 81.23% |
| Supported turns | 51.30% | 88.46% | 80.22% | 10.31% | 75.97% |

All 624,446 original valid rays hit. The number of depth errors over 20 mm increases from 65 in the baseline to 131 with four offsets. The four-offset column measures agreement with an input to the last four fits. Treat the raw and aligned wider scores as two different questions.

1. **Depth.** Move the padded model input by zero through three integer columns. Undo each move and average the four estimates **at each ray**. The median triangular slope error on 112,163 clear samples goes from 38.20° to 14.77° with two offsets and 2.87° with four. This interior differs from the [common rays across families](HIGH-RESOLUTION.md). The normal target is unchanged.
2. **Sampling.** The first three meshes have 1,287,558 triangles. The last three have 1,999,912. Only the head and both hands get closer spacing. Denser frame uses directions from the 1,536-row full frame there. Local directions uses registered native windows from the same exposure. Supported turns admits the local face direction where the denser full frame also bends. It leaves the two hand fits alone. None of these methods generates another image.
3. **Check.** The solver receives no wider predictions. Reserve an extra 25% of context around the head, each hand and each foot. Map predictions back to the same photo coordinates. Use alternating 96-pixel blocks to estimate one rigid correction per region against the whole frame. Use the other blocks for scoring every export. For the head that correction is **9.67°** over 148,309 test rays. The raw ranking reverses after alignment. The validation shares the same camera, predictor and source. Alignment favours the whole-frame orientation and cannot settle the absolute tilt.
4. **Transfer within the photo.** On the two hands the aligned scores change from 63.90% and 56.60% to 68.73% and 62.80%. On the two feet they move from 80.24% and 76.93% to 79.59% and 76.58%. Finer spacing at the hands helps. The feet have no local fit.

## Why keep less detail?

[Compare the forehead](http://127.0.0.1:5204/sculpt/?before=1&region=head&run=confirm&step=1&versus=locally&walk=e08d0a241ed640fbd4d4e04b40e59b27a29b99d0f9de3d17dd0686d52176333d&x=0.007361778846153855&y=-0.4303977272727273&z=19) · [Compare the eyelid](http://127.0.0.1:5204/sculpt/?before=1&region=head&run=confirm&step=1&versus=joint&walk=e08d0a241ed640fbd4d4e04b40e59b27a29b99d0f9de3d17dd0686d52176333d&x=-0.025035511363636354&y=-0.39701704545454547&z=23) · [Probe data](feather-relief.json)

Choose the spots from colour alone. The fixed warm, dark peak test finds 27 candidates on the forehead. One lacks the required border in the measurement masks. At the other 26, compare average axial neighbours with the centre at radii three and six on the 768 × 1,024 head grid. A quarter of the wider contrast minus the narrower one cancels a quadratic surface. At each site check four nearby samples ten pixels away. The scale comes from the assumed height.

Local directions gives 24 negative responses, with a median of −6.28 µm against −0.06 µm nearby. Supported turns gives 13 negatives, +0.01 µm against +0.05 µm. This is a colour bias check. It cannot certify pore depth. Keep the colour in the photograph.

Across four lid sites, eleven parallel chords spanning 12 original pixels each give median turns of 6.0°, 0.6°, 7.9°, 5.2° in the first combined fit. Local directions gives 17.3°, 19.8°, 20.3°, 31.1°. Supported turns retains 17.5°, 20.0°, 20.3°, 31.1°. The wider prediction turns further still. The cosine of 12-pixel direction changes across the head improves from 0.803 to 0.913. The iris, ear rims, teeth, interior of the mouth and obscured surfaces remain uncertain.

## Can one exact height stamp meet both targets?

For either diagonal of the original pixel grid, each incident triangle must contain at least one axial edge at that sample. Its normal must be perpendicular to that edge. For each of the four possible edges, take the best possible direction at the allowed endpoint depths. The best of those four is an optimistic bound. See [the calculation](h3_front_observe.py#L107).

| Lower bound on failures at 5° over 611,850 interior sites | Original depth | Four offsets |
| --- | ---: | ---: |
| Exact depths | 391,042 | 36,748 |
| Allow 1 mm at both endpoints | 1,641 | 83 |

This rules out perfect simultaneous agreement on that grid. It does not apply to arbitrary subpixel triangulations. It also cannot tell us which estimate is right. Inspect [the cover tests](COVERS.md) and check abrupt occlusion edges independently before locking a second view.

## Offline replay

Start with the original private exposure, observations, sample predictions and the [capture replay](COVERS.md#offline-replay). The commands read the saved model outputs, check source hashes, recover or generate the local exports, score the reloaded geometry and rebuild the private viewer reports. No inference, payment or separate close-up is required.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_sample_job.py check
.venv/bin/python proof/83-body/h3_sample_audit.py --check
.venv/bin/python proof/83-body/h3_relief_check.py --check
.venv/bin/python -m unittest tests/test_body_relief.py tests/test_body_urgt.py
```

With the [viewer](../81-sculpt/HANDOFF.md#inspect-saved-work-first) running, open **Orla · Front study → Compare**. Select **Quality**, then **Compare forehead**, **Compare eyelid** or **Cover edges**. Use **Mark** and **Copy link** to share a precise comparison on a machine with these private files. To check a new measurement, preserve this report and publish another content key.

## Does the cover reach the exported surface?

[Photo and torso normal](http://127.0.0.1:5204/references/?person=orla&a=7035a12997b6a9c9186de0a004a1e3a792e5f44cc8129a4ea93f438a0adf9c95&b=7035a12997b6a9c9186de0a004a1e3a792e5f44cc8129a4ea93f438a0adf9c95&u=Front&v=Front&region=Fit&l=colour&x=-0.0446201&y=-0.1883959&X=-0.0446201&Y=-0.1883959&z=12&Z=12&r=nearNormal) · [Photo and clay](http://127.0.0.1:5204/sculpt/?walk=944918b41e47bdca2730f980522cb492c31d0130ddbf553f1a9ec4cf39e596cc&run=confirm&region=torso&mode=clay&x=-0.0861437&y=-0.2021017&z=8.07) · [All four edge checks](http://127.0.0.1:5204/sculpt/?walk=944918b41e47bdca2730f980522cb492c31d0130ddbf553f1a9ec4cf39e596cc&run=confirm&region=torso&mode=clay&x=-0.0861437&y=-0.2021017&z=8.07&panel=quality&band=0&qa=d044f3e0b6ffa3b6789165dc67681ae4935afc15930a7de21191126f752c4854) · [Counts and depth steps](feather-edges.json)

**Yes, most clearly at image left.** The photo already has a dark rim. The model also responds to an added colour boundary on unchanged skin. We cannot assign the ridge to just one of these causes. On this camera I would reject the edge for geometry and exclude all covered pixels from measured skin texture. Keep the original fields. No experimental correction below enters any export.

In **Quality → Cover edges**, select a row to centre the photo and clay. Switch either pane to **Normals**. The first number in each pair is the median change of direction across four pixels. The second is the median of the two equivalent readings eight pixels inside and outside, averaged per crossing before taking the median. Left and right refer to the displayed image.

| Revised, fixed 1,364 × 2,046 grid | Crossings | Prediction | Supported turns | Paired excess on clay |
| --- | ---: | ---: | ---: | ---: |
| [Left](http://127.0.0.1:5204/sculpt/?walk=944918b41e47bdca2730f980522cb492c31d0130ddbf553f1a9ec4cf39e596cc&run=confirm&region=torso&mode=clay&x=-0.0861437&y=-0.2021017&z=8.07) | 204 | 8.72° / 2.75° | 8.96° / 2.70° | 4.33° |
| [Right](http://127.0.0.1:5204/sculpt/?walk=944918b41e47bdca2730f980522cb492c31d0130ddbf553f1a9ec4cf39e596cc&run=confirm&region=torso&mode=clay&x=0.0905425&y=-0.2021017&z=8.07) | 223 | 4.41° / 2.23° | 4.29° / 2.59° | 0.14° |
| [Waist](http://127.0.0.1:5204/sculpt/?walk=944918b41e47bdca2730f980522cb492c31d0130ddbf553f1a9ec4cf39e596cc&run=confirm&region=torso&mode=clay&x=0.0036657&y=-0.0210166&z=5.52) | 136 | 0.64° / 1.18° | 0.59° / 1.05° | -0.38° |
| [Lower](http://127.0.0.1:5204/sculpt/?walk=944918b41e47bdca2730f980522cb492c31d0130ddbf553f1a9ec4cf39e596cc&run=confirm&region=torso&mode=clay&x=0.0036657&y=-0.0017107&z=5.52) | 208 | 8.58° / 5.99° | 7.70° / 5.67° | 1.58° |

The last column is the median **after subtracting** the nearby value at each crossing. It can differ from subtracting the two medians in the previous column. All six surfaces use the same grid, signed camera, supported rays and RGB-defined positions. The script reopens each GLB and uses the first triangle hit. A chord can cross a real crease, particularly at the lower edge. Use the [native torso comparison](COVERS.md#inspect-cover-edges) separately because each pixel there spans a different physical distance.

### Where to look before measuring

**Photo rim** uses only the saved image, even after maps arrive. On the 768 × 1,024 torso grid it samples encoded brightness roughly two, six and ten pixels outside the blue. It compares the nearest value with a linear extrapolation from the other two. Only warm samples with red exceeding blue by more than 12 codes at all three points qualify. To suggest one location, require a deficit of 16 levels at 30 or more crossings and at least one quarter of eligible samples. Pick the region with the largest fraction, then the actual crossing nearest the median coordinates of that group. Treat this as a visual shortcut. It never approves or rejects a photo. It can miss pale skin, feathered transitions and other lighting.

Of nine archived fronts, the shortcut flagged three. On Revised it located 86 of 232 darker crossings on the left. The torso normal had 13.75° paired excess at those locations and 1.75° elsewhere on that edge. The earlier Studio exposure showed 9.5° and 4.4°. On Inset it chose the waist, where the overall excess was **−0.43°**. It missed Flush, with **19.06°** at the waist. The lighting screen cannot replace a map or sculpt check. These samples are correlated points on the same Orla captures.

### Test a fix on a known false surface

The worker already supplied paired readings for a synthetic disc added to a clear area of the abdomen, away from the real covers. The known target is the predictor's answer on the same photo without the extra mark. Neither answer is an anatomical scan. See [measurements for every control](edge-response.json).

1. Withhold an annulus and solve for directions from fixed neighbours. Test minimum first differences and minimum squared Laplacian, each at six half-widths from 3 to 24 pixels. On Revised, the three-pixel case raises the median error from **3.74° to 4.02° or 4.15°**. Every one of the twelve tests worsens the median across all replaced pixels, even where the centre of a wider strip improves.
2. Measure the signed rotation away from the disc centre in 20 annuli out to twice its radius. For each of four recent torso crops, estimate a median profile from the other three. Undo that radial rotation only on the synthetic test. Within 1.38 radii the median error falls in all four cases, including **3.19° to 2.04°** on Revised. Applying that same estimate to the clean Revised control introduces **2.50°** of error.
3. Apply the profile from all four to five earlier comparisons without tuning it. Only the hard edge on the earlier torso crop improves, **2.27° to 1.94°**. The quarter and half fades worsen from **1.59° to 2.13°** and **1.01° to 2.20°**. On a smaller whole-frame mark, the hard and faded results worsen from **1.51° to 2.10°** and **1.83° to 2.98°**. The response depends on the framing and the transition. Reject this as a general correction.

### Replay the edge checks

Start with the [Revised front and archived controls](COVERS.md#offline-replay) and the [six-export study](#one-photograph-six-exports). The first command uses only the Revised front and its six exports. The second also needs the earlier [colour controls](FRONT.md#can-colour-move-the-surface) and four recent torso returns. The paired test is independent of the notebook. Missing evidence never starts a provider job.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_edge_checks.py --check
.venv/bin/python proof/83-body/h3_edge_response.py --check
```


## Which changes come from resizing?

[Face](http://127.0.0.1:5204/references/?person=orla&geometry=dc09616cb81f97fad38d1a222333eba9db503cb78fe92af1f76601da4b11c36c&a=9aa490692d874ce93133b46c77e8bdba12cddf2fdf010b9c881fcb6196e3695f&b=18dc87ba1432d9db771f9e55852f0fb637a9c7fb2766fe4b39a9f266faa1ac0b&region=Face&l=matchedGap&r=matchedGap) · [Whole front](http://127.0.0.1:5204/references/?person=orla&geometry=dc09616cb81f97fad38d1a222333eba9db503cb78fe92af1f76601da4b11c36c&a=9aa490692d874ce93133b46c77e8bdba12cddf2fdf010b9c881fcb6196e3695f&b=18dc87ba1432d9db771f9e55852f0fb637a9c7fb2766fe4b39a9f266faa1ac0b&region=Fit&l=matchedGap&r=matchedGap) · [Two paths at the hand](http://127.0.0.1:5204/references/?person=orla&geometry=dc09616cb81f97fad38d1a222333eba9db503cb78fe92af1f76601da4b11c36c&a=9aa490692d874ce93133b46c77e8bdba12cddf2fdf010b9c881fcb6196e3695f&b=18dc87ba1432d9db771f9e55852f0fb637a9c7fb2766fe4b39a9f266faa1ac0b&region=Hand&l=pathGap&r=pathGap) · [Measurements](studio-registration.json)

Choose **Saved takes → Revised → Depth difference**. The colours describe disagreement between depth estimates before fitting. At the design height of 1.71 m, a single depth is within 1 mm of both estimates only if they differ by at most 2 mm. Gold and red exceed that interval. Red also exceeds 5 mm. Dark areas have no measurement. These are constraints on two predictions from one photograph. A depth estimate can match the original exactly and still be wrong.

| Compared against the original stamp on 624,446 valid rays | Median change | Over 2 mm | Over 5 mm |
| --- | ---: | ---: | ---: |
| Single reading, direct conversion | 0.1809 mm | 4,559 | 263 |
| Single reading, matched conversion | 0.0081 mm | 0 | 0 |
| Four readings, direct conversion | 0.7886 mm | 81,273 | 6,588 |
| Four readings, matched conversion | 0.7886 mm | 81,199 | 6,361 |

**Direct fit** goes from the 1,024-row raw predictor straight to 2,046 rows. **Matched grid** goes through the original 1,023-row grid first. It uses exactly the measured neighbours available to the first stamp, normalising their weights at the contour. The original stamp replays byte-for-byte on the measured heights. Both grids have their own snapped camera for GLB export. Their centres can differ by half a pixel after scaling.

**Resize effect** compares the two conversions of each reading directly. For the four-reading mean, 1,111 rays move by more than 2 mm and 40 move by more than 5 mm. Every one lies within 16 pixels of missing support on the 2,046-row grid. Farther inside, 25,978 of 446,692 samples still differ by over 2 mm between the original and the matched four-reading estimate. The diagonal bands are visible around the scalp, face, neck and shoulders. The four readings reduce the alternating slopes, so raw depth agreement by itself would reward keeping some of the ridges.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_drive_front.py --check
.venv/bin/python proof/83-body/h3_drive_residual.py --check
```

### Does the correction improve the exported surface?

[Underarm in clay](http://127.0.0.1:5204/sculpt/?walk=b8c3912cb30d6a5befc4830523ea24617fc3c0f48c37cd16ca39ff828e3aabe9&run=matched&before=1&versus=confirm&x=-0.124267&y=-0.216276&z=9&mode=clay) · [The same area in normals](http://127.0.0.1:5204/sculpt/?walk=b8c3912cb30d6a5befc4830523ea24617fc3c0f48c37cd16ca39ff828e3aabe9&run=matched&before=1&versus=confirm&x=-0.122067&y=-0.217742&z=16&mode=normal) · [Face](http://127.0.0.1:5204/sculpt/?walk=b8c3912cb30d6a5befc4830523ea24617fc3c0f48c37cd16ca39ff828e3aabe9&run=matched&before=1&versus=confirm&region=head&x=0.001776&y=-0.394886&z=6.5&mode=clay) · [Quality](http://127.0.0.1:5204/sculpt/?walk=b8c3912cb30d6a5befc4830523ea24617fc3c0f48c37cd16ca39ff828e3aabe9&run=matched&panel=quality&band=0&qa=ae6e3ca788b8137103f879c98a89281b4638a5d6df8f0dbf4814955af0f516d2) · [Measurements](matched-fit.json)

I changed just the path from the four depth predictions to the fitting grid. Both runs keep the same mask, directions, regional detail, height calibration and cameras. After saving and reloading both surfaces, the largest depth change is **8.52 mm** near the underarm on the left of the image, at pixel (512, 580) on the 1,364 × 2,046 grid. The largest change in direction is 29.49° at (515, 577). Across all 624,446 original valid samples only 808 move over 1 mm and 15 over 5 mm. Only 242 first-visible triangle normals turn over 5° and two over 25°.

Against the original fields, the share within 1 mm goes from 51.30% to 51.32% and the share within 5° goes from 88.46% to 88.51%. Against the wider head, raw agreement goes from 10.31% to 10.54% and aligned agreement from 75.97% to 76.12%. Errors above 20 mm **increase** from 131 to 140 and the total length of sharp bends rises from 2.550 to 2.566 m. The raised ring still follows the cover. Keep the matched grid for diagnosing interpolation. These small, mixed changes do not justify replacing the current fit or locking the front.

Run this after the grid checks above. It uses the same archived observations and makes no inference requests.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_matched_fit.py --check
```

## Studio replay

[Try the saved example](../../notebooks/README.md#inspect-a-first-hollow) · [One vs four offsets](http://127.0.0.1:5204/references/?person=orla&geometry=4205f20f75b859fe85d8dfa4b9888040063cb49b10dd3c212b016f4b8ce254f4&a=2aed81a3f0329f21027316df5191024d212d3ad5bee877b3978d264b35d8fe6e&b=010d9944ebe086615cf8c6343a0364c02a2bc472bcc2ccd130f982c4ca1c59dc&region=Face&l=slope&r=slope) · [Four offsets vs normal](http://127.0.0.1:5204/references/?person=orla&geometry=4205f20f75b859fe85d8dfa4b9888040063cb49b10dd3c212b016f4b8ce254f4&a=010d9944ebe086615cf8c6343a0364c02a2bc472bcc2ccd130f982c4ca1c59dc&b=010d9944ebe086615cf8c6343a0364c02a2bc472bcc2ccd130f982c4ca1c59dc&region=Face&l=slope&r=normal)

Rebuild the two inspection layers from the archived model grids with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_drive_front.py --check`. The [measurement record](studio-offsets.json) identifies the original photograph, supplementary fields, two displays and sample counts. The paired display uses a common set of 112,163 interior triangles. The camera, RGB photo and target normal stay fixed. A local change of colour may affect both predictors.

For a new Studio front, choose measurements before dispatch. The standard job measures the whole photo, torso and registration control. A Detail front can add five pairs of local fields. The optional four-offset job includes those ten local predictions, four full-frame depths, two whole-frame normals and five wider checks. It requires the original photograph, saved pose, same model pins and eight minutes available at launch. The worker sends a separate completion marker after verifying and saving the extra fields. A standard map return alone cannot complete this option.

**Build first hollow** reads only the user’s selected 47.58 MP front, verified images, fields and review record. It uses the two original whole-frame fits. With four offsets it adds **Four offsets** and **Supported turns** and scores each surface on withheld wider regions. It measures the face position again. Forehead spots and preselected lid coordinates from Revised do not carry over. The links appear in **Saved takes** and on set replay when the surface, photograph and field hashes still match. No sculpt choice, approval or new angle is implied.

To exercise both branches on the private Revised fixture, run the following from the repository root. This uses a simulated provider, a temporary drive and real geometry. The test checks the reloaded exports, then deliberately damages a temporary export to check that its links disappear. No credential, inference or GPU is needed.

```sh
THRUM_OFFLINE=1 THRUM_DRIVE_ARCHIVE=1 THRUM_DRIVE_SCULPT=1 \
  .venv/bin/python -m unittest tests/test_h3_drive.py tests/test_h3_active.py
```
