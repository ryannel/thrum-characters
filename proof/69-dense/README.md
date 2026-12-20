# 69 · Orla from ten views without Tripo

[Open the comparison viewer](http://127.0.0.1:5198/) · [Matched frames](compare.jpg) · [Hair off, colour and clay](modes.jpg) · [Final outline overlay](orla/registration.jpg)

The previous four-view study is above and the new ten-view study is below. Switch builds in the viewer to preserve zoom, angle, material and hair visibility. Both are static previews. The published cast is unchanged.

![Previous and current Orla at matching camera angles](compare.jpg)

## Inputs and fit

[Approved flat colour sheet](../68-ten-view/flat/orla/sheet.jpg) · [Depth](orla/depth.png) · [Camera-space normals](orla/normal.png) · [Preview GLB](orla/head.glb). Large assets are local. Both new images are 12,244 × 5,248 lossless PNGs, one Nano Banana response each. The 8K setting describes the whole atlas. Each head occupies part of it.

The [replay](replay.py) stages only [these assets](inputs.json) in a temporary project. MakeHuman HM08 and the earlier pre-Studio references initialize the head. No Studio sculpt, guided views, prior GLB or fitted character cache enter the reconstruction. The [four-view GLB](../67-direct/orla/head.glb) enters the viewer only for comparison.

- The new frontal landmarks reposition features. Both profile silhouettes constrain the crown, jaw and back of the head. Mean absolute contour distance at that step fell from 11.29 to 1.34 model mm on those same profiles. This measures agreement with the fitted outlines. No external scan or unseen pose was used to measure anatomical accuracy.
- Depth and normals match the colour silhouette at over 99% intersection over union in each cell. Internal agreement varies. The fitter samples the fields at quarter linear resolution, calibrates relative depth independently, checks normal signs and visibility, then solves for smooth relief. The two profile normal fields also locate the ears by matching local surface detail. A disagreement between sides disables that step.
- All ten views contribute to the surface. The [report](orla/report.json) records per-view weights and residuals. Omitting depth or normals separately from the last relief solve changes vertex positions by 0.198 or 0.079 mm RMS respectively, holding ear registration and scale fixed. These numbers measure sensitivity. The broad shape change comes mostly from the profiles.
- The front, sides and rear supply skin colour. Using one frontal projection for the central features avoids multiple copies of the eyes and lips. Hair uses the previous separate hair captures refitted to the new skull.

The front reads softer, especially around the nose and eyes. The profile follows the new source more closely. The jaw still looks angular and the lower neck has a crease in clay. The hair shell leaves the temple exposed and can look like a cutout. Eyes and lips are photographic projections over closed openings. The preview has no gaze, teeth, expressions or animation. [GLB validation](validation.json) checks format only.

## Replay locally

From the repository root with the cached inputs present, run the following in order. The first command only verifies cached maps when offline. The server stays running while the last command runs in a second terminal.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/69-dense/fields.py orla --two-paid-maps
THRUM_OFFLINE=1 MPLCONFIGDIR="$PWD/.cache/mpl" .venv/bin/python proof/69-dense/replay.py
.venv/bin/python proof/69-dense/serve.py
.venv/bin/python proof/69-dense/review.py
```

[Capture script](fields.py) requires the approved sheet digest. The original paid invocation omitted the offline flag. There are no automatic retries. Keep both receipts with the PNGs.

Two isolated offline runs produced the same GLB SHA-256 `62d2e48d9b3f43e88fa1e778f037e036718ffd0fbfa6598dbb90120773ed4a5a`. The validator recorded zero errors and zero warnings. Local Chrome loaded both models and exercised all ten camera presets, material modes and hair visibility.
