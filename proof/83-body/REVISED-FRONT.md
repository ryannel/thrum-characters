# How much shape survives one front photograph?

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

With the [viewer](../81-sculpt/HANDOFF.md#inspect-saved-work-first) running, open **Orla · Front study → Compare**. Select **Quality**, then **Compare forehead** or **Compare eyelid**. Use **Mark** and **Copy link** to share a precise comparison on a machine with these private files. To check a new measurement, preserve this report and publish another content key.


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
