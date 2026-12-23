# Which pixels reach the sculpt?

23 December 2026 · [Jaw](http://127.0.0.1:5204/sculpt/?walk=e89f063264c57b0ec9a762ca3c4b6f8a56785ae43554a05e6f1ba2775fbbdf6e&light=45&region=head&run=hinges&source=normal&step=1&x=-0.00405503349965626&y=-0.328860526335923&z=8.09651898420766) · [Arm and torso](http://127.0.0.1:5204/sculpt/?walk=e89f063264c57b0ec9a762ca3c4b6f8a56785ae43554a05e6f1ba2775fbbdf6e&run=hinges&region=torso&source=normal&mode=normal&x=-0.13&y=-.199&z=9.6) · [Hand](http://127.0.0.1:5204/sculpt/?walk=e89f063264c57b0ec9a762ca3c4b6f8a56785ae43554a05e6f1ba2775fbbdf6e&mode=normal&region=hand0&run=hinges&source=normal&step=1&x=-0.3973999957724567&y=-0.08622470970869417&z=5.7) · [Same hand from the crop](http://127.0.0.1:5204/sculpt/?walk=e89f063264c57b0ec9a762ca3c4b6f8a56785ae43554a05e6f1ba2775fbbdf6e&aligned=1&crop=1&mode=normal&region=hand0&run=hinges&source=normal&step=1&x=-0.3973999957724567&y=-0.08622470970869417&z=5.7)

[Read the original chin pixel](http://127.0.0.1:5204/sculpt/?walk=e89f063264c57b0ec9a762ca3c4b6f8a56785ae43554a05e6f1ba2775fbbdf6e&light=45&region=head&run=hinges&source=normal&step=1&x=-0.00405503349965626&y=-0.328860526335923&z=8.09651898420766&mx=0.5021994134897361&my=0.16862170087976538&panel=details&qa=50e5717efb2830c78ce90aec2cbb4afed290c8380035f0f104b85379146bdc81) · [Earlier scoring mask](http://127.0.0.1:5204/sculpt/?walk=e89f063264c57b0ec9a762ca3c4b6f8a56785ae43554a05e6f1ba2775fbbdf6e&light=45&region=head&run=hinges&source=normal&step=1&x=-0.00405503349965626&y=-0.328860526335923&z=8.09651898420766&mx=0.5021994134897361&my=0.16862170087976538&masked=1) · [Read the torso pixel](http://127.0.0.1:5204/sculpt/?walk=e89f063264c57b0ec9a762ca3c4b6f8a56785ae43554a05e6f1ba2775fbbdf6e&run=hinges&region=torso&source=normal&mode=normal&x=-0.13&y=-.199&z=9.6&mx=0.37023460410557185&my=0.2644183773216031&panel=details&qa=50e5717efb2830c78ce90aec2cbb4afed290c8380035f0f104b85379146bdc81)

The line under the chin and dots across the arm and torso came from the
old inspection mask. The source files still contain the original predictions.
The photos and surface have the same hashes as [Shared edges](PROFILES.md).
The front remains open.

## How to read the viewer

For the working build use [the processing stages and coverage map](MAPS.md).
These older links retain their original source data. The labels below refer
to the archived display.

In Sculpt, choose **Normals** on the left. The colours encode which way
the surface faces. The right pane can show the same camera on the clay,
the directions rendered from the mesh or errors. Switching predictions
leaves that mesh alone. The quality checks use the visible triangle planes.

| Control | What the left pane shows |
| --- | --- |
| Body | Prediction from the entire photo at 682 × 1,023. The default preview clips to the photo outline. |
| Close-up | Separate 768 × 1,024 prediction from this region of the original 5,632 × 8,448 exposure. No second colour image. |
| Rotated | Same close-up after one rotation of every normal to match the body camera. Relative angles and pixel locations stay fixed. |
| Earlier filtered preview | Earlier display. On Body, black includes points excluded from the score. On the crop, it shows the earlier preview mask. |
| Inspect | Read the mark or centre. Choose **Model output** below the image for background samples. |

The old labels Target, Raw crop and Aligned correspond to the masked body,
close-up and rotated close-up. The numerical readout uses the original
float32 channels, before rotation, even where an earlier preview was black.
In the model axes x points right, y up and z toward the camera. The viewer
flips red so that left-facing normals appear red on both sides. A higher
raw depth points farther away. The scale varies by input. The preview uses
a monotone contrast curve. Use the actual numbers to compare values.

## The reported gaps

A 5 × 5 neighbourhood was required inside the initial body estimate. This
avoided attributing background depth to an edge. Then the original score
required normal z above 0.16 and range within 0.85 model units of the median.
The second camera grid doubles each dimension using only supported inputs.
This adds no new information. The coverage test and the final outline serve
different purposes. The default now uses the photo outline independently
from these exclusions, including around the eyes, fingers and jaw.

| Original body map | Inside colour outline | Scored | Border exclusions | Angle exclusions |
| --- | ---: | ---: | ---: | ---: |
| Whole front | 159,812 | 156,505 | 295 | 3,012 |
| Hand on screen left | 5,385 | 5,149 | 158 | 78 |
| Hand on screen right | 5,611 | 5,312 | 27 | 272 |
| Head | 20,731 | 20,510 | 20 | 201 |

No additional point failed the depth range check. The marked chin pixel
(342, 172) has a normal z of 0.1290. At (252, 270) by the arm it is
0.1567. Both have finite raw depths. The score for the registered front
still uses the same 624,446 samples at 1,364 × 2,046.

The left hand occupies 139 × 186 original body samples and 279 × 372
scoring cells. A crop gives the hand 768 × 1,024 predictions from
1,152 × 1,536 colour pixels. The single 9.24° rotation raises agreement
with this mesh from 22.32% to 60.52% within 5° on 147,199 common
close-up samples. The original body prediction resampled at the same
positions scores 83.13%. On the body grid the registered score is 79.19%
of 20,497. These counts use different populations. The fit itself uses
the rotated normals, so its score alone cannot establish recovered detail.

## Replay

Run from the root with the archived Revised front and [profile study](profile-study.json).
The [script](h3_map_sources.py) verifies the sealed inputs, rebuilds previews,
rebuilds the private numeric tiles and checks the [summary](source-checks.json)
and [viewer link](source-study.json). No inference or paid worker is needed.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_map_sources.py --check
```

All preview pixels and measurements stay in the local review banks.
The overlay hides background with the original colour silhouette on
the registered grid. Toggling it leaves all saved values available.
