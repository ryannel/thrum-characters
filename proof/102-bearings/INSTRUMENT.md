# How much motion comes from the image estimator?

25 December 2026. **A stationary shape can look as if it moved.** On the front control, changing only the light produced as much apparent surface-direction change around the lids as the actual smile. The cheek lift and main fold are much better measured. This matters when deciding where to add dynamic relief and when to investigate the sensor.

See `.cache/review102/shape1/light.png`, all five views at `motionbands1/*.png`, and `calibration1/audit.json`. All compared renders, field pairs and motion maps were inspected. Use the private figures alongside the numbers.

## Establish truth independently

[Render](synthetic102.py) a fictional clay head after reloading `contour3` at subdivision 2. Use five known cameras for rest, smile, AA, a relit copy of exactly the same smile, and a 1024 × 1280 crop from the original 2048 × 2560 smile. The crop has the same source pixels and changes their presentation to the estimator. This is a measurement control. Its distorted gum exposure, oral opening and modelled creases are part of the known signal. No claim of anatomical fidelity. The bright and dark sides move between cameras. The relit pair changes only light in a fixed camera.

[Record](material102.py) fixed vertex addresses on the neutral skin and the same component IDs through all gestures. Recover visibility by intersection on the full mesh, including inside the mouth. Require a view cosine over .25 and recovered surface point within .01 mm of the original. Compare images and truth at the **same material vertex**. Only visible and resolvable samples count. No flow estimate or rendered tooth labels from a sensor take part in the truth. A covering triangle can change at an edge.

[Read](sensor_audit.py) the two inferred directions at each projected vertex, then compare their normalized mean to the actual normal. To compare depths use one median offset per measurement on at least 100 shared skull anchors. No rescaling or local dental alignment. The right turn and both profiles lose that support on the common set with the crop. Their matched absolute depth scores are missing. The table shows medians on the **same** eligible upper-tooth points across all three versions of each smile.

| View | Original normal error | Reversed light | Tighter crop | Absolute depth error in that order |
| --- | ---: | ---: | ---: | --- |
| Front | 14.80° | 15.82° | 10.95° | 14.53, 15.15, 15.35 mm |
| Below | 9.58° | 12.70° | 8.19° | 9.86, 9.12, 15.33 mm |
| Right turn | 12.75° | 11.79° | 15.15° | Missing |
| Right profile | 13.71° | 13.11° | 12.12° | Missing |
| Left profile | 13.24° | 12.24° | 12.34° | Missing |

These depths include any distortion of the depth gauge. On 659 of 3,931 matched frontal lid vertices, direct and mirror measurements agreed within 5° but their average missed the surface by over 15°. A mirror check alone cannot certify the field.

## Separate motion from light

[motion_bands.py](motion_bands.py) compares the true change, estimated change, mirror difference and fixed-pose relight on the material visible in all three images. Values below are root mean square chord lengths in small-angle degrees. They approximate angle for small changes. Cosine is between the full predicted and true **changes**. This detects a direction error even when amplitudes match. The [surface filter](../../pipeline/inspection/material_band.py) uses area-weighted implicit diffusion along the neutral triangle mesh. Separate lip surfaces stay separate. Nominal widths .38, 1.14 and 3.42 mm. Subtract adjacent scales for bands. Require over .8 visibility support and square root of vertex area no greater than twice the smaller scale in smoothed readings. Suppress groups under 30 samples. Empty areas include coarse topology. These tests cannot certify pores.

| Frontal region | Rig change | Estimated | Light alone | Cosine | Cosine at finest band |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forehead | 1.02 | .88 | 5.26 | .26 | — |
| Brow | 9.54 | 5.68 | 6.03 | .64 | .60 |
| Outer eye | 10.29 | 7.51 | 7.53 | .69 | .64 |
| Lids | 11.07 | 7.36 | 11.05 | .52 | .57 |
| Lower eyelid | 13.86 | 10.94 | 8.00 | .83 | .88 |
| Upper cheek | 13.88 | 13.21 | 9.81 | .96 | .60 |
| Nasolabial | 39.41 | 37.39 | 9.55 | .98 | .47 |
| Lip | 21.54 | 20.88 | 6.19 | .70 | .43 |
| Corner | 32.44 | 23.04 | 9.66 | .69 | .61 |
| Neck | .72 | 4.28 | 5.05 | −.68 | — |

The right turn has .96 cosine on the upper cheek and .33 on lids. The left profile gives .04 cosine on the fine lid band and .08 for fine lip changes. Local lower-lid structure is promising on this front view. Preserve these distinctions when applying [motion detail](../101-alignment/DETAIL.md). A light-only result measures sensitivity in this setup. It is not a calibrated noise limit on the original fictional photographs. Test another cast and match original image detail and exposure independently. The [depth test](SENSOR.md) asks what can be recovered with more than one view.

## Offline replay

Use the [study environment](README.md#offline-replay), `clay2`, `calm2`, `angles`, the frozen `sensor1` capture, and the [vowel receipts](VOWELS.md). Use fresh labels for new reports. The first command is needed only if the matching AA control is absent. The second recomputes 25 images and compares every byte without replacing originals. No sensor acquisition in replay.

```sh
$p $s/known.py clayaa --action aa
$p $s/synthetic102.py sensor1 --verify
$p $s/meter102.py audit
$p proof/100-cast/replay.py --closed
$p $s/sensor_plates.py sensorplates2
$p $s/material102.py tracks1
$p $s/sensor_audit.py calibration1
$p $s/motion_bands.py motionbands1
$p $s/motion_summary.py shape1
$p -m unittest tests/test_material_band.py tests/test_ray_support.py
```

Seconds here. AA control 9.51, original 25 frames 44.30, verification 43.40, plates 15.52, truth tracks 21.69, sensor audit 9.33, motion maps 18.13. An early display grouped the unaltered and separately generated frames under the same name `still`. Added distinct group names and refused duplicates, then made a fresh set of eight sheets. All original input and measurement files were distinct throughout.

## Acquisition and cost

[Meter](meter102.py) verifies the byte-pinned synthetic renders. On the fifth Canadian A40, stage only those 25 renders. Measure the 18 separate portrait edits already generated there. Skip the two uncut sheets. The explicit remote operations were `meter102.py stage --label fifth` and `meter102.py measure --label fifth` inside the active block, never in the offline workflow. The initial instrument warm-up preceded the installation of Pillow and was repeated after bootstrap. Cache each normal and point map with both original and mirrored estimates. Verify source SHA, pinned models, payload hash, shape and finiteness. Rechecked 86 files locally. Inference receipts sum to 285.09 s for normals and 331.89 s for point maps. These images and results stay private.

20 H3 renders, instrument measurements and boot shared **one** rental. Receipts show deletion by 23:40:03 UTC on 24 December after 2,740.27 s. Estimated $0.46601 for this fifth lease at $0.59/h plus $0.0222/h temporary storage. With [the previous four](../101-alignment/ACQUISITION.md), estimated total **$3.45123**. All five have deletion receipts. The inventory verified 73 Krea and 162 H3 files, plus six cancelled requests without completed renders.

Acknowledgement to Meta for [Sapiens2](https://github.com/facebookresearch/sapiens2), the [normal](https://huggingface.co/facebook/sapiens2-normal-5b) and [point-map](https://huggingface.co/facebook/sapiens2-pointmap-5b) estimators. Respect the [pinned revisions](../83-body/h3-turn-models.json), [model licence](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md), [project restrictions](../100-cast/README.md#rights) and [provider notes](../../docs/provider-terms.md). Fictional geometry research only. No weights, captures or release clearance in git.
