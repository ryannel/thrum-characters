# Performance targets from a registered portrait

24 December 2026. A preliminary capture and calibration experiment on the [Orla E master](../98-sculpt/CLOSURE.md). The user then requested [a new Krea 2 character](../100-cast/README.md) with a neutral surface audit before further expression work. Retain the two targets for testing the method. No solved deformation is claimed here.

## Observation

Use the exact original hairless head window of the chosen adult E frame. Private location `.cache/sculpt98/E/shape3/frame-front-reference.png` at 690 × 772. The two built-in image model edits of this same crop live in `performance/{smileV1,sadV1}` beside it under the E root, each 1186 × 1327, with the original prompt, source hash, lock digest and result hash in `receipt.json`. No pricing was exposed for the two edits. No GPU rental. Inspect `performance/fields.jpg` and `performance/stage.jpg`. The normal preview shows projected relief, including the smile folds and tooth edges. It cannot be used as evidence of three-dimensional detail on the rig.

The resting character already scores approximately 0.48 on both mouth smile channels in the MediaPipe estimate. The smile scores 0.94 and 0.95. Counting the entire score again on top of the fitted resting face will bias the result. Absolute depth also changes by about 15 cm across the three estimates despite the fixed camera instruction. Fit changes relative to the reference after registering to skull texture and stable landmarks, and remove nuisance depth offsets. Eyelids, brows and lips are moving measurements.

The camera in `capture.py` reproduces the calibrated native crop from [study 98](../98-sculpt/GUIDES.md). Robust optical flow and fixed landmarks gave 186 retained matches for smile and 141 for sadness, with median residuals of 1.21 and 1.08 reference pixels. At roughly 0.332 mm per projected pixel, the inner-lip gap changed by about 16 mm on smile. Both corners moved out about 8 mm and up 6 mm. Sadness moved the corners down 4.5–5.5 mm and raised the medial brow landmarks 4.9–5.7 mm. The median ignores substantial remaining outliers. Check the original tooth boundary and the chin before solving. These are image-space estimates at design scale.

## Replay

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/.cache/sculpt98/tools/tf527:$PWD/pipeline"
p=.venv/bin/python
s=proof/99-performance
for kind in features normal pointmap; do "$p" "$s/observe99.py" "$kind"; done
"$p" "$s/review99.py" --tag replay
"$p" "$s/capture.py"
"$p" -m unittest tests/test_performance_camera.py
```

Use `--run` only to measure a missing local observation. The [local Sapiens 2 setup](../98-sculpt/TILES.md) needs the pinned Transformers environment. An initial import using the default version failed. The verified Metal pass took 46.15 s for the normals and 46.07 s for point maps, including both horizontal orientations on all three cropped frames. Three shape and registration checks pass.

## Design leads

[OmniFaceRig](https://arxiv.org/abs/2606.08043) motivates corresponding expression anchors and an explicit oral model. [Disney's anatomically constrained face work](https://studios.disneyresearch.com/app/uploads/2024/05/Anatomically-Constrained-Implicit-Face-Models-Paper.pdf) separates bone and tissue motion. [Facial deformation transfer](https://studios.disneyresearch.com/2025/05/11/neural-facial-deformation-transfer/) and [RigAnyFace](https://arxiv.org/abs/2511.18601) are comparison methods. These papers guide experiments. No paper-specific weights, fitted subjects or data were imported. A target smile can constrain visible front teeth. Hidden roots, tongue and the occluded arch must still follow the working anatomical rig.
