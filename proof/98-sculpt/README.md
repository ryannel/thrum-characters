# Orla E · one body from three sources of shape

23 December 2026. Private development study. The operator selected **E**, the later covered [Orla orbit](../83-body/orla-orbit.json) for this sculpt. Its front is `blend48`. Keep this identity separate from the signed wardrobe, the older head sheets and the other studies. Design height is 1.71 m. The character is fictional and adult. No groom or clothing stage.

[Shape and depth comparison](FUSION.md) · [Blender and motion](MOTION.md) · [Export and inspection](EXPORT.md) · [Local hand detail](HANDS.md) · [Face, jaw and aperture motion](ARTICULATION.md) · [Joint strain](JOINTS.md) · [Measured folds and aperture volumes](RELIEF.md) · [Overlapping body observations](TILES.md) · [Shading, moving folds and modifier order](SECONDARY.md) · [Foot form and floor contact](FEET.md) · [Skin transfer to glTF](REDUCTION.md) · [Generated volume in missing views](INFILL.md) · [Controlling surface artifacts](FAIRING.md) · [Local anatomical guides](GUIDES.md) · [Regional 3D tests](REGIONAL.md) · [Blink, jaw and nose](CLOSURE.md)

## Evidence contract

- Run [the original selection and receipt checks](../83-body/h3_sequence.py) against the original 5,632 × 8,448 images, full maps and native crops. Every job, raw channel and map hash is in the local lock. The selected ten-view fingerprint is `69f284e3f19b45e0157e1482cf9400f26a3195089061123c3969065efbaf41eb`. Old caches with a different identity fail closed. No files are written in the archive.
- Use the front, back, both profiles and the two front obliques for fitting. Keep both rear obliques and both elevated cameras out of shape fitting. Those four are visible on the sheet, so they are geometry checks, not blind humans. The camera angles are estimates. All ten are generated from related guides. Matching them does not imply a metric scan.
- Compare three contributions on the same body. A shape model predicts volume from the front. An anatomical cage supplies topology, skinning, internal parts and separate fingers. Camera-space normals and depth constrain the continuous surface. Preserve a usable cage even when the predicted shape fails. Compare the output of each step visually and numerically. A textured render cannot establish relief.
- Existing study 83 [colour masking](../83-body/h3_colour.py) filters broad geometry across the opaque marks. The illustrated sheet uses a blue legend on predicted normals. Colour is excluded from fitting, except for the outline and coverage veto. [Local maps](../83-body/h3_local_relief.py) improve fine gradients where the full frame and tiles agree. Overlapping foot tiles count once. The normal sheet is a set of two-dimensional observations.

## Replay the controls

Use the repository Python environment, the private study 83 bank, and the same pinned CC0 MPFB data checkout as [97](../97-harness/README.md). Run from the repository root.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/pipeline"
p=.venv/bin/python
s=proof/98-sculpt
$p -m unittest tests/test_open_turn.py tests/test_harness.py
$p $s/target.py
$p $s/sheet.py
$p $s/bind.py
$p $s/outline.py
```

Under `.cache/sculpt98/E` inspect `review/turnaround.png`, `review/outline.png` and `parametric/{pose,shape}.{jpg,json,npz}`. The private cache is required. No training images or weights are in the commits. A cold read with verification, normal filtering and caching took 22.49 s locally. The first paired rig fit including preview rendering took 5.66 s. Six focused tests passed. No provider requests or rentals. Incremental spend US$0.

## Anatomical baseline

One bilateral open stance, 47 anatomical controls and one camera per view. Fit using joint anchors and robust bidirectional contours. Camera calibration includes an inverse distance, rotation, pan and magnification. Every pose recomputes joint positions from the actual shape. Orient the palm from the metacarpals and distribute forearm twist along the chain. Retain the CC0 master’s 13,380 skin vertices and all 54 joints. Use its standard female frame with independently fitted stance and cameras as the first control.

| Fitting view | Posed control IoU | Shape IoU | Mean absolute projected contour residual before / after, mm |
|---|---:|---:|---:|
| Front | .9103 | .9622 | 5.29 / 2.00 |
| Left | .9349 | .9595 | 4.72 / 2.73 |
| Back | .9108 | .9571 | 5.55 / 2.46 |
| Right | .9087 | .9482 | 6.36 / 3.58 |
| Front left | .9016 | .9518 | 6.75 / 3.28 |
| Front right | .9053 | .9473 | 6.25 / 3.51 |

Mean silhouette overlap went from 91.2% to 95.4%. Contour residuals use the target edge normal and design scale in the sensor plane, subject to camera fit. The front obliques estimated at +37.8° and −35.6°. The gap in requested angle is large enough to change predicted depth. Side views expose outstanding wrist offset and shape, knuckles, posture and forearm twist. Raw cage previews show sharp edges from the bind, an over-pointed chest and a generic face. Do not treat them as the sculpt.

## Provenance and limits

The [CC0 assets](../../templates/LICENSE.ASSETS.md) and [pinned morph reader](../../pipeline/harness/space.py) allow a stable, inspectable rig. The archived trial has separate obligations. [H3 Image terms](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) distinguish outputs from model derivatives and impose territorial conditions. The [capture log](../83-body/H3-IMAGE.md) records a waiver. Verify the grant and commercial redistribution scope before releasing anything derived from E. Keep these files private. The [Sapiens2 agreement](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md) has use restrictions including biometric processing. No identity matching or real-person use here. Reusing the maps avoids repeating any inference. See also [provider notes](../../docs/provider-terms.md), [provenance](../../docs/provenance.md), and the [study 83 licence review](../83-body/open-weights.md).
