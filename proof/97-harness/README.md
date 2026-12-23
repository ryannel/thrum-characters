# 97 · Fit the existing harness to the signed clothed design

23 December 2026. A coarse shape control for the [sculpt study](../98-sculpt/). No new images, API calls or rented compute. The five current designs are distinct from the earlier technical subjects in 80 and 82. See the [design registry](../82-references/designs.json). Never mix a portrait or a depth turn from a different design into this fit.

## What changes

Keep the 13,380 skin vertices of `templates/master.blend`, the 54 joint conventions including both eyes and the original weights. Use the same joint cube indices and the same base data in numerical form. Add 29 or 30 bilateral axes using only target data from [MPFB](https://github.com/makehumancommunity/mpfb2/blob/0bf1118c5918b60c6f86c7ad7f05fa3cf1012613/LICENSE.md#c-the-license-for-the-bundled-assets). Adult frame, age if present, build descriptors, outfit and stature come from the brief. Use equal contributions from the three template bases. This stage outputs parameters and comparisons only.

Alternate projection, contour correspondence and damped least squares. The same candidate moves the joint helpers and surface. The two arms and two legs can move separately in the photograph. Bone lengths remain constant within a pose. Fit long-lens camera parameters per image. Seed from local MediaPipe landmarks, then match the silhouette in both directions with normal compatibility and an allowance for clothing. The rig does not inherit the pose. Projection uses the same fixed-weight skin across subjects. This is related to [Anny's interpretable human basis](https://github.com/naver/anny) and [MHR's distinct identity and pose controls](https://github.com/facebookresearch/MHR). Neither model is required for 97.

## What happened on development

Mean bidirectional contour gap in model mm over 8–84% of design height. Include clothing and gaps between limbs. Zero could be bad when it implies a tight match to a thick coat. Use the independently posed frame column as the stronger control. Shared pose uses the fitted stance and cameras on the height-scaled starting mesh. It isolates the visual contribution of the shape but can disadvantage the baseline.

| Subject | Height only, pose refit | Frame, pose refit | Shared pose | Fit |
| --- | ---: | ---: | ---: | ---: |
| Orla front |14.23|11.87|20.14|6.09|
| Orla profile |15.42|14.34|19.45|5.68|
| Mara front |15.77|13.33|20.96|7.01|
| Arun front |31.31|29.81|40.16|19.52|

Reviewed all four outlines and landmark images. An early bounds error shrank the entire subject because it clamped camera scale as a shape coefficient. Separated bounds before comparison. The fit improves the waist, hip and thigh silhouettes but underfills Arun's middle and legs. Both mass and shin length reach or nearly reach their limits there. Single-view depth is an estimate. A match here says little about creases, articulation or actual body measurements.

## Reproduce

Use the repository Python environment and local private design bank, including the original briefs. The pose and face model paths and SHA-256 digests are in [observe.py](../../pipeline/harness/observe.py). The archived pose task comes from [Google](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task), the [face model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) is the existing repository detector. The separately obtained `.cache/mpfb2` git checkout must contain commit `0bf1118c5918b60c6f86c7ad7f05fa3cf1012613` and its corresponding target files. Only those data files are read. Check the [existing licence ledger](../../docs/provenance.md).

```sh
export THRUM_OFFLINE=1
.venv/bin/python -m unittest tests/test_harness.py
.venv/bin/python proof/97-harness/measure.py orla mara arun
.venv/bin/python proof/97-harness/outline.py --fit orla mara arun
```

Under `.cache/harness97/NAME` inspect `proof.jpg`, `outline.jpg` and `fit.json`. All observations and processed files stay local. Detection took 18.4 s cold including font cache and 0.55 s warm. Three optimisations took 0.8–1.4 s total per person on the local Mac. The solver is frozen here before testing the signed Ivar and Ren. Unused Orla views are a separate camera test. Sanaa and Lev have no signed designs here and remain reserved for the technical study.
