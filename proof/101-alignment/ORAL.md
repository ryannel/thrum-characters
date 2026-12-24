# Which surfaces can the camera see?

24 December 2026. A fast entry point for the [profile smile](http://127.0.0.1:5301/?study=oralchange&case=smile%2Fleft), [open vowel](http://127.0.0.1:5301/?study=oralchange&case=aa%2Fright45) and [other speech tests](http://127.0.0.1:5301/?study=oral&case=ee%2Ffront). These measurements compare observed appearance with the z-buffer of an actual reopened asset. They complement [multi-view facial motion](README.md), [the oral assembly](../100-cast/ORAL.md) and [articulation checks](../100-cast/VIEWS.md).

## Fast replay

Use the environment at the top of [README](README.md). Private measurement inputs are already stored in `.cache/review101/headoral2`. Their image and calibration digests are checked on load. The run takes about seven seconds per master on this machine for the two actions below. Do not mix different camera pixels, subdivision levels, regions or score definitions. New runs and publications need unused labels. No external service, inference, training or fee is involved in this comparison.

```sh
$p $s/mouth.py fold9 viewprior --actions smile aa
$p $s/mouth.py vd8a viewnext --actions smile aa
$p $s/history.py publish testoral viewnext --before viewprior --gate
# An exit status of 2 signals review. The evidence has still been published.
$p $s/history.py serve
# In another terminal, with the same environment
$p $s/desk_check.py checkoral --study testoral --sample aa/right45
$p -m unittest tests/test_inspection_visibility.py
```

The checked local reports are `mouth3` and `mouth4` for the two masters. `mouth2` covers six actions, 27 measured pairs and two retained camera rejections in 14.06 seconds. See `ui5` for the live desk screenshots. The first headless run was blocked by the desktop sandbox. A clean Chromium run with local browser permission verified both stage switches, filtering and the responsive page. In the first revision the same display colour labelled the upper and lower mesh lips. Separate them using a second interpolated coordinate around the ring. The lip-band score is for both together.

## Findings

Projected areas in mm² at the registered lens. The range varies the score threshold and direct versus mirrored input. It measures the sensitivity of an estimate. It is not a statistical confidence interval. There is deliberately no local recentering.

| Camera and material | Image | Estimate range | Earlier `fold9` | `vd8a` |
|---|---:|---:|---:|---:|
| Left smile profile, teeth | 256.69 | 233.27–289.05 | 0.00 | 82.46 |
| Right oblique smile, teeth | 359.35 | 323.25–396.31 | 208.15 | 346.65 |
| Right oblique smile, tongue | 0.00 | 0–1.08 | 5.58 | 48.82 |
| Front AA, teeth | 113.56 | 93.88–134.48 | 293.86 | 252.52 |
| Right oblique AA, tongue | 187.98 | 173.06–203.90 | 11.37 | 4.48 |

The AA tongue is clearly visible frontally and almost disappears at the oblique. Upper and lower enamel should form separate short arcs. At present, rear crowns dominate. The profile smile has a much shorter oral opening than the photo. The left profile AA is a problem in both the estimated labels and the camera. It even places a broad strip of dark cavity beside the visible tongue at an extreme yaw. Never force the cheek or teeth through the opposite side to fit it. Use independent profile and intermediate cameras and hold out the designated check bearing. Current cameras are development evidence.

For each material compare projected area, raw Dice overlap, signed horizontal and vertical displacement, robust spans, bidirectional mean and tail boundary distances and the area outside a margin set by registration uncertainty. The bright and dim oral diagrams indicate agreement and disagreement under mirrored input. Display the full reference and render alongside them. A low-confidence label, a silhouette that leaves the view or missing evidence cannot establish closure. If neither source has a measurable patch, leave the question open. A missing patch in the mesh with a strong source remains a measured failure. Overlap and area still apply even though a missing centroid cannot be measured. A new measurement rule means both sides must be replayed. Rows with weak evidence on both sides are now explicitly unmeasured.

Skin triangles use a temporary inspection attribute set on HM08 oral ring indices. The Blender subdivision stack propagates the template row and position. Verify identical geometry to 0.0002 mm after installing it. The cut between wet and dry is row 2. The outer limit is 7.5. Both are approximations, sensitive to the template. The iris, tongue, teeth and gums keep their actual evaluated material IDs. Detect which teeth belong to the moving arch by opening the jaw, then reset all channels. Render only the nearest visible material, including the lining behind the lip. The inspection attribute is never saved to the master.

## Rebuild private measurements

[FLRSeg](https://github.com/YangLeiSX/FLRSeg) limits use and requests academic contact for the full dataset. [TongueDB](https://github.com/steliosploumpis/tongue) requires an agreement and limits its data to non-commercial research. Neither was used. The frozen [SAM 2.1 small image sensor](https://huggingface.co/facebook/sam2.1-hiera-small/tree/ee5bba1d82bb8749febdf90f45e84b687142ba03) has [Apache 2.0 checkpoints](https://github.com/facebookresearch/sam2#license). No external photos were used. All weights, the local classifier, maps, character assets and screenshots stay private. The old generated examples have their own provider and release review in [provider terms](../../docs/provider-terms.md). This calibration is for internal measurement. It does not grant downstream rights.

A one-time explicitly online fetch of the listed files is only needed if the sensor is missing. Fetch exactly `PINS` in [the reader](../../pipeline/inspection/sam.py) from its pinned `BASE_URL` into `.cache/review101/models/sam21small/`. Verify every digest before use. The main safetensors file is 184,305,280 bytes. The local image model reports that the combined checkpoint is typed as a video model. The required image tensors load with no missing or mismatched keys. No remote code is used. This trial used transformers 5.8.1 and CPU torch 2.12.0. Once the files are present, run offline.

```sh
$p $s/archive101.py oral1
$p $s/calibrate101.py localfit
$p $s/calibrate101.py localnessa --source localfit --actor nessa
$p $s/mouth.py vd8a localview --source localnessa
```

First experiment with point prompts returned high quality boundaries for individual teeth. Asking for an entire row was less reliable. In one case SAM scored the whole cheek more highly than the lip. Never use a clicked point to fix an actor. Read the cached 64 and 128 pixel feature maps from the frozen sensor and calibrate a small dense classifier with local contrast and chromaticity. Old archive maps were generated by a separate model. Their semantics and original colour repairs are in [oral labels](../../pipeline/oral_labels.py). Use Mara and Ivar, with independent flips, for exactly ten epochs. Discard mirrored duplicate source cells. Ren is a third development subject for comparison. The script refuses other archive names. Each input is processed independently of the rig or any expression prompt. No automatic uploads.

The first classifier run failed because area resampling did not support eight channels together. Resample each label separately. `oral1` took 106.17 s to read 87 archive examples both ways, `readout2` took 23.12 s including evaluation and `headoral2` took 41.71 s. Local CPU, zero new fees. Cached predictions can be used without the feature extractor. The original measurements against Ren's archived generated labels were as follows. Pool by intersection and union over cases with a combined region larger than 40 pixels.

| Class | Cells | Pooled IoU | Median IoU |
| --- | ---: | ---: | ---: |
| Aperture | 19 | .9588 | .9559 |
| Teeth | 18 | .8932 | .8849 |
| Upper teeth | 18 | .9234 | .9218 |
| Lower teeth | 15 | .7893 | .8278 |
| Tongue | 11 | .8170 | .7868 |
| Lips | 29 | .8780 | .8690 |

These numbers measure agreement with fallible generated labels. Some of them fill nearly all the dark interior with tongue. There are tooth and gum confusions and detached patches near the nostrils. On Nessa the detector misses the bottom incisors in the extreme AA profile, sometimes labels a dark central patch in OO as tongue and overstates tongue area in deep shadow. The study first checks direct and mirrored classifications, removes distant components, and preserves uncertain rows. Inspect hard image contours and a second view before treating any one estimate as a geometric objective. No blind actor claim follows from these numbers.
