# A ridge at a colour edge

[Before and after](http://127.0.0.1:5204/sculpt/?walk=3759d0be0ddfae5c3a5268827218e969883586f4f5c95e4051cebb74037354a5&run=radial&mode=clay&before=1&versus=tangent&light=70&region=torso&x=-0.0861437&y=-0.2021017&z=8.07) · [Rotated](http://127.0.0.1:5204/sculpt/?walk=3759d0be0ddfae5c3a5268827218e969883586f4f5c95e4051cebb74037354a5&run=radial&mode=clay&before=1&versus=tangent&light=45&yaw=35&region=torso&x=-0.0861437&y=-0.2021017&z=8.07) · [Profile](http://127.0.0.1:5204/sculpt/?walk=3759d0be0ddfae5c3a5268827218e969883586f4f5c95e4051cebb74037354a5&run=radial&qa=106ced1e396ab30bcced7988f701bba8b8b707eb8a4a67f5a3b878148d9bf34e&mode=clay&band=0&panel=quality&region=torso&x=-0.0861437&y=-0.2021017&z=8.07) · [Cost in agreement](http://127.0.0.1:5204/sculpt/?walk=3759d0be0ddfae5c3a5268827218e969883586f4f5c95e4051cebb74037354a5&run=radial&qa=106ced1e396ab30bcced7988f701bba8b8b707eb8a4a67f5a3b878148d9bf34e&mode=errors&err=both&band=0&before=1&versus=tangent&region=torso&x=-0.0861437&y=-0.2021017&z=8.07)

**Keep Weighted directions as the working front.** Across the rim removes much of the thin crescent under raking light. It matches more reserved depths but fewer original normals. That is useful evidence of conflicting measurements. This experiment cannot reveal the covered surface. Keep it accessible in the comparison picker.

## Is there a turn in the depth too?

Reopen the [profile](http://127.0.0.1:5204/sculpt/?walk=3759d0be0ddfae5c3a5268827218e969883586f4f5c95e4051cebb74037354a5&run=radial&qa=106ced1e396ab30bcced7988f701bba8b8b707eb8a4a67f5a3b878148d9bf34e&mode=clay&band=0&panel=quality&region=torso&x=-0.0861437&y=-0.2021017&z=8.07). The 49 samples run horizontally towards the centre of the frame on row 609, centred at the inner edge of the screen-left patch. Colour alone sets the row and endpoints. The graph shows the camera-space horizontal normal angle from the forward axis, in degrees. **Mark largest difference** selects the largest disagreement between the original normal and the slope of the four-offset depth on this row. It is 13.4° at column 612. Reopen the copied link to share the same spot.

Use the [paired flank test](REVISED-FRONT.md) on the unmodified fields. Across 204 left crossings the median extra turn is **+4.61°** in the raw normals. Directions inferred from the original depth give −0.45°, from the four-offset depth −0.48°, and from shorter chords of the same mean −0.70°. The latter two share the original prediction. The sign of the edge response differs even before fitting.

For a separate [local experiment](h3_chord_fit.py), derive camera-space directions from [log depth secants](../../pipeline/depth/integration/chords.py) at ±4 samples on both heights and ±2 on the mean. Require complete neighbourhoods. Flag locations where the original turn on either grid axis at spans of four or eight samples exceeds all three corresponding estimates by at least 5°. Keep flags within six samples of a detached colour boundary. Count crossings within three samples of a flag. Require a strict majority. This selects **134/204 left**, leaving **89/223 right** below the line. Leave the lower piece alone because it meets a leg fold.

Change only the directions requested of the pinned triangle solve, with a ten-sample limit from the flags and reduced influence near missing or grazing measurements. Depth chords uses both components from the longer mean chords. Across the rim retains the original plane's component around the colour centre and takes only the radial slope. Reopen the actual triangles for all scores. No map, camera, cutoff or shading change enters the comparison.

| Surface | Extra turn, median / p90 | Original depth ≤1 mm | Original normal ≤5° | Both | Both and repeated depth |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weighted directions | 2.87° / 18.36° | 432,812 | 585,863 | 417,850 | 391,728 |
| Across the rim | 0.52° / 3.48° | 432,923 | 585,190 | 417,307 | 391,271 |
| Depth chords | 0.33° / 3.23° | 432,943 | 585,181 | 417,316 | 391,282 |

Keep all 624,446 tests including 555 disputed floor misses. The 1,536-row body comparison at 5° falls from 118,945 to 118,722 and 118,702 of 159,159 respectively. Across the rim moves 3,562 vertices by a median 0.073 mm and at most 0.713 mm. Depth chords moves the same vertices by at most 0.739 mm. The [audit](h3_chord_audit.py) checks the other 1,465,979 positions byte for byte, the same faces and boundary, all five local detail scores and every silhouette sample at 5,632 × 8,448. The unsupported jaw connections remain.

## Check with two depths held out

[Fit again](h3_chord_reserve.py) on offsets zero and two, including calibration and flag selection. Evaluate once on the odd pair in [reserved blocks](TANGENTS.md#reserve-two-depths-before-calibration). Both left and right crossing counts repeat. Among the 1,184 reserved points with positive weight, passes at 1 mm go from **750 to 790** for Across the rim and **786** for Depth chords. Add the original normal test and 744 becomes **663** and **653**. The normal is used in the fit. Changing the padding tests the same model on the same exposure. Neither result can resolve the actual geometry independently. Every earlier [reserve control](depth-reserve.json) must still match exactly.

[Surface measurements](chord-fit.json) · [Unchanged regions and graph samples](chord-checks.json) · [Two-offset comparison](chord-reserve.json) · [Viewer record](chord-study.json)

## Offline replay

Start with the [Weighted directions comparison](TANGENTS.md#replay) and saved front observations. Run from the repository root.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_chord_review.py --check
.venv/bin/python proof/83-body/h3_chord_audit.py --check
.venv/bin/python proof/83-body/h3_chord_reserve.py --check
```
