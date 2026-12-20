# Light at a moving mouth corner

[Five matched A poses](folds.jpg) · [Orla and Mara speaking at −47°](speech.mp4) · [Largest increases per person](adverse.jpg) · [All angles and frame hashes](join.json) · [Summary](summary.json) · [Motion records](speech.json)

A bright triangular step appeared inside the far lip on a turn. In the same picture there could be a dark patch in front of the tongue on the near side. The two edges have different causes. Projecting each part of the posed head shows a transition between skin and the inner cheek on the far side. On the near side the visible tongue can be more than 15 mm behind that cheek. A colour change on the tongue would affect the wrong surface.

A geometry trial moved the cheek back. It lost backing at the end of the lips during the approach to a vowel. A second trial moved it sideways with a travel limit derived from the opposite silhouette. Even when it covered less tongue, a notch appeared in the near outline on Mara. [The lateral trial](lateral-trial.jpg) shows Mara above Orla, each at +47° then −47°. Compare the two middle columns to isolate the shift. The last column uses the retained lighting on the original shape. The [frame hashes](lateral-trial.json) identify the source renders. The original profile, clearance and curvature checks remain in force.

The shader now evaluates both tissues against the same point on the moving lower lip at the height of the fragment. It uses the direction of the **posed** cheek triangle to distinguish its two faces. A crease behind the wet border shares light with the lip. The side below a tooth receives a softer return from below. The effect follows the existing speech controls, including approach and release. It does not move the mesh or change the full-smile action.

## Isolating the shader

These are development comparisons with fixed head, camera, controls and Capture lighting. The previous renderer already included the earlier cheek and speech fixes. We changed only `web/oral.js`. The two films have the same head, hair and motion hashes per actor. They show 175 consecutive frames per actor at 30 Hz. The hard wedge is less prominent, but the boundary of the cheek remains discernible in wide A. The capture of each film uses the moving viewer head, so the camera yaw and the instantaneous face angle differ a little.

The analysis projects each glTF surface at WebGL pixel centres. It measures the absolute sRGB luma step between like pairs of samples about 0.2 mm either side of the projected boundary. For each boundary the table gives the mean of the per-view 90th percentiles over available ±47° and ±60° views in A. Lower values mean a less abrupt transition. This is a contrast measurement. A real edge in depth can legitimately have high contrast.

| Actor | Far lip and lining | Near lining and tongue | Near lip and lining |
| --- | ---: | ---: | ---: |
| Arun | 43.9 → 39.4 | 44.0 → 36.2 | 63.1 → 51.6 |
| Orla | 75.7 → 63.2 | 21.6 → 15.9 | 75.8 → 70.3 |
| Ren | 70.7 → 36.7 | 54.9 → 22.4 | 85.3 → 72.5 |
| Ivar | 56.3 → 22.4 | 43.5 → 32.1 | 54.7 → 51.7 |
| Mara | 65.4 → 26.1 | 46.3 → 22.9 | 63.8 → 52.8 |

A and E are inferred for Orla and Arun. The other three have vowel studies. Speech timing is inferred for everyone. All 275 jaw, full, stretch, laugh and gentle PNGs in this test were byte-identical across the two lighting versions. The 165 A, E and speech-transition frames changed. Across those 165, none of 2,504,310 sampled pixels inside the teeth, gums or tongue changed by more than two code values. This control excludes 0.3 mm around material borders. Antialiasing can mix surfaces at the borders.

**Regressions.** Of 296 scored combinations of boundary, angle and pose across A, E and the speech transition, 57 had a higher 90th percentile. The largest was a 30.4 increase in Arun's −90° A on a very short edge of nine samples. The far side of the intermediate speech pose on Arun worsened at the four oblique views on average, 38.4 → 39.5. Orla's +47° A far edge increased by 14.7 on 34 samples. The [summary](summary.json) lists every increase with its sample count. Missing edges have no score. The moving lip can still occlude the cheek abruptly in profile.

## Repeat the audit

Run each fixed sweep against a viewer serving the same validated heads, with the two versions of the shader in separate viewer folders. Keep the first JSON and PNGs. Point the second run at the first camera records. The projection audit requires local files matching both sweeps.

```sh
python scripts/mouth_sequence.py arun orla ren ivar mara --out .cache/oral-before \
  --url http://127.0.0.1:5201/ --width 1000 --height 620 --span-mm 109 --raise-mm 7.5 \
  --poses A speech5 E jaw full stretch laugh gentle \
  --angles 47 -47 60 -60 0 25 -25 75 -75 90 -90
python scripts/mouth_sequence.py arun orla ren ivar mara --out .cache/oral-after \
  --url http://127.0.0.1:5202/ --width 1000 --height 620 \
  --poses A speech5 E jaw full stretch laugh gentle --camera-from .cache/oral-before \
  --angles 47 -47 60 -60 0 25 -25 75 -75 90 -90
python scripts/check_lip_join.py arun orla ren ivar mara \
  --pair .cache/oral-before .cache/oral-after --out .cache/lip-join.json
```
