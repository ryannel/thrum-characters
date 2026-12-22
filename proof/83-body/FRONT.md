# Orla’s first hollow surface

22 December 2026 · [Inspect the original front error](http://127.0.0.1:5204/sculpt/?band=0&err=normal&mode=errors&qa=4cf070b3facf242d130a928593ab746a45d2d254f20907d7e6347638b649308b&region=head&source=normal&step=1&walk=671e4ff62d69d1a5abb0262bd4e5f750d411faf85c4ac40661173f048c3a4825&x=0.002652727272727362&y=-0.3939539393939394&z=4.3). This study uses one photograph, `blend48`, and the [existing first-step test](ORBIT.md#check-the-incoming-view-before-advancing). Keep the original witnesses fixed. No later camera or holdout enters the fit. Depth in millimetres assumes the design height of 1.71 m.

## Compare the five front trials

[First hollow and overlaps](http://127.0.0.1:5204/sculpt/?walk=efb72919a86047f743b03ec423877491099f241bf9a9d45dad6f79cec9e989e3&run=folds&before=1&versus=previous&region=head&x=0.0024858&y=-0.3925&z=6.6&mode=clay) · [Eyelid](http://127.0.0.1:5204/sculpt/?walk=efb72919a86047f743b03ec423877491099f241bf9a9d45dad6f79cec9e989e3&run=folds&before=1&versus=previous&region=head&x=-0.0248580&y=-0.4029356&z=20&mode=clay) · [Hand normals](http://127.0.0.1:5204/sculpt/?walk=efb72919a86047f743b03ec423877491099f241bf9a9d45dad6f79cec9e989e3&run=folds&before=1&versus=whole&region=hand0&x=-0.3535156&y=0.0409564&z=10&mode=normal) · [Arm overlap](http://127.0.0.1:5204/sculpt/?walk=efb72919a86047f743b03ec423877491099f241bf9a9d45dad6f79cec9e989e3&run=folds&before=1&versus=three&region=torso&x=0.1276634&y=-0.2076231&z=9&mode=clay&yaw=8) · [Measurements](http://127.0.0.1:5204/sculpt/?walk=efb72919a86047f743b03ec423877491099f241bf9a9d45dad6f79cec9e989e3&run=folds&region=head&x=0.0024858&y=-0.3925&z=6.6&panel=quality&band=0&qa=0c5162a231910af767001da66fc65b411c8a19bf8ae213d4de200647c4160e2e)

These are alternatives on one earlier technical exposure. Its face was rejected. **No candidate passes the first lock.** The Library entry **Orla · Front study** opens the five choices. A point on the strip changes only the right build. Set the other build at bottom left. Choose **Quality** and scroll to **Wider crop** to follow a region across all five. The top table and the error colours always refer to the original front measurements. The lower table answers a separate question.

Do the normals of the visible triangles agree with a wider window excluded from the fit? Each cell shows the percentage within 5° before and after the same angular correction to that window. See [the comparison code](h3_transfer_audit.py) for how the tilt was estimated on separate samples. A miss remains in the denominator. The two hands are named by screen position.

| Export | Head | Hand on left | Hand on right |
| --- | ---: | ---: | ---: |
| First hollow | 23.42 / 53.23 | 37.86 / 50.67 | 22.95 / 53.47 |
| Whole frame | 21.14 / 58.42 | 41.29 / 63.82 | 33.15 / 79.50 |
| Face + hands | 20.02 / 62.45 | 53.76 / 98.41 | 38.00 / 97.46 |
| Eyelids | 19.77 / 63.08 | 53.76 / 98.41 | 38.00 / 97.46 |
| Overlaps | 19.77 / 63.08 | 53.76 / 98.41 | 38.00 / 97.46 |

The hand windows help under either comparison. The head ranking **reverses** with the 9.92° correction. The two hands need 6.20° and 5.54°. Overlaps misses 0 of 154,304 head rays and 11 of 57,570 and 88 of 56,946 hand rays. On the original 645,092 valid rays, 1 mm agreement falls from 60.08% to 56.93%, while 5° agreement rises from 66.31% to 78.03%. The strongest local turn below the eye changes from 8.51° to 18.69°. Median sampled relief at 62 dark spots moves from −5.10 µm to about zero. This removes a systematic dent. Neither the relief test nor an aligned crop verifies anatomical detail.

Restore the margin, creases, folds and sampling reviews first. The comparison reopens the corresponding GLBs. It does not invoke a model or change the legacy ten-view sequence.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_front_selection.py --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_selection_browser.py --browser "$CHROME"
```


## Where do two visible surfaces meet?

[Compare the lower edge](http://127.0.0.1:5204/sculpt/?walk=c7a6fb7edb8e83d0cf8c11ee532531668a05e7e946d74a1a4421733166b3d226&run=folds&before=1&versus=bounded&region=torso&x=0.10557185&y=-0.1808915&z=15&mode=clay) · [Rotate away from the front](http://127.0.0.1:5204/sculpt/?walk=c7a6fb7edb8e83d0cf8c11ee532531668a05e7e946d74a1a4421733166b3d226&run=folds&before=1&versus=continuous&region=torso&x=0.10557185&y=-0.1808915&z=15&mode=clay&pitch=-6) · [Normal errors above 25°](http://127.0.0.1:5204/sculpt/?walk=c7a6fb7edb8e83d0cf8c11ee532531668a05e7e946d74a1a4421733166b3d226&run=folds&region=torso&x=0.10557185&y=-0.1808915&z=15&mode=errors&err=normal&band=2&qa=0c5162a231910af767001da66fc65b411c8a19bf8ae213d4de200647c4160e2e) · [Depth errors above 20 mm](http://127.0.0.1:5204/sculpt/?walk=c7a6fb7edb8e83d0cf8c11ee532531668a05e7e946d74a1a4421733166b3d226&run=folds&region=torso&x=0.1276634&y=-0.2076231&z=9&mode=errors&err=depth&band=2&qa=0c5162a231910af767001da66fc65b411c8a19bf8ae213d4de200647c4160e2e) · [Measurements](front-folds.json)

**Four edges** is the stronger overlap hypothesis. The visible chest passes in front of the upper arm on each side and in front of the lower torso along two curved edges. One continuous height field stretches triangles between the near and far skin. In the first revision the long vertical steps were separated. An arc of large normal errors remained below each side of the chest, well away from the blue pigment.

The [revised fit](h3_front_folds.py) starts at **Face + hands**, repeats the [vertical split](#does-the-arm-meet-the-torso) and applies the same face refinement as **Limit · 4×**. In the arm neighbourhood solve for the actual triangle directions. For an image height gradient `g` in pixel units the direction is the unit vector along `(−gx, gy, 1)`. The cost of a face with unit target `t` and direction `n` includes `d + 50d²` where `d = 1 − dot(t,n)`. A small quadratic slope penalty restrains nearly vertical faces. Use a 20 mm screening length and eight damped Gauss–Newton iterations. Keep the four-pass range, single full-frame directions, original camera and original scoring. This improves the arm without chasing every mixed range value.

For the other two curves require a vertical depth drop above 2 mm and a drop of more than nine green-channel levels on the same pair of samples. Fit one quartic arc per long connected run. Start at the first 4 mm step and extend to the silhouette. Turn the screen axes by a quarter turn to reuse the existing cut solver. The matched **Keep joined** control uses the same curves, 16 px neighbourhood, range and slopes with continuous triangles. These exploratory parameters belong to the registered Orla chart. They do not prove which edge is in front on another subject. No appearance texture, extra camera, spatial blur or hidden surface enters the solve.

| Reloaded trial | Within 5° | Over 25° | Over 20 mm | Lower band over 25° | Lower band over 20 mm | Lower centre vs torso crop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Limit · 4× | 501,572 | 525 | 291 | 151 | 4 | 7.98° |
| Arm angles | 502,867 | 495 | 241 | 150 | 1 | 7.94° |
| Keep joined | 502,203 | 571 | 252 | 224 | 12 | 6.74° |
| Four edges | 503,392 | 349 | 274 | 2 | 34 | 4.03° |

Read the first three columns over all 645,092 measured rays. The lower band contains 4,824 rays within 14 registered pixels of the curved cuts. The centre has 903 rays within three. The last column is median angle against a separate torso crop of this photo, without rotation. Its depth scale and offset use 167,876 distant samples. It was excluded from the fit, but used to compare methods during development. The crop is a consistency check. It still differs by a median **16.81 mm** at those centres. Splitting the lower two arcs increases local depth failures. **Arm angles** has fewer gross whole-body depth errors. The choice favours the clearer edge supported by both sets of directions. In the arm centres, median disagreement against the torso prediction falls from 8.62° and 6.98 mm to 8.28° and 6.29 mm.

All trials retain the identical 11,140,141 native hits and unchanged distant depth and normals. At the registered centres each exported height is bit-exact against its fitted field. A fractional first vertex on a clipped face initially changed a height at the opposite lattice vertex by less than a nanometre in the rasteriser. Starting that same triangle at a lattice vertex preserved winding and removed the rounding discrepancy. None of the 699 pairs in **Four edges** reverses depth order. Their separation ranges from 0.28 to 83.61 mm. Each new pair shares an image coordinate. Its true depths and the hidden return remain ambiguous. Rotate to see the open seams. Keep the first view unaccepted.

Reproduce from the private [earlier controls](#where-did-the-eyelid-go) without paid calls. The [review](h3_folds_review.py) rebuilds the three controls, reads the saved GLBs, projects them at both sampling rates and preserves the earlier measurements. The check verifies the pinned meshes, silhouettes, topology, overlap results, intersections and original scores.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_folds_review.py
.venv/bin/python proof/83-body/h3_folds_review.py --check
.venv/bin/python -m unittest tests/test_body_front_folds.py tests/test_body_front_occlusion.py
```


## How much error comes from sampling an edge?

[Depth at the arm](http://127.0.0.1:5204/sculpt/?walk=18f4611942ae0870bcf8005ca256ced1403526982598062f49c1fa02369abde1&run=folds&page=inputs&sensor=self&peer=depth&against=observed&field=depth&region=torso&x=0.1276634&y=-0.2076231&z=18) · [Normals](http://127.0.0.1:5204/sculpt/?walk=18f4611942ae0870bcf8005ca256ced1403526982598062f49c1fa02369abde1&run=folds&page=inputs&sensor=self&peer=normal&against=observed&field=normal&region=torso&x=0.1276634&y=-0.2076231&z=18) · [Grid comparison](http://127.0.0.1:5204/sculpt/?walk=18f4611942ae0870bcf8005ca256ced1403526982598062f49c1fa02369abde1&run=folds&page=inputs&sensor=matched&peer=depth&against=observed&field=depth&region=torso&x=0.1276634&y=-0.2076231&z=18) · [Numbers](http://127.0.0.1:5204/sculpt/?walk=18f4611942ae0870bcf8005ca256ced1403526982598062f49c1fa02369abde1&run=folds&page=inputs&sensor=self&peer=depth&against=observed&field=depth&region=torso&x=0.1276634&y=-0.2076231&z=18&panel=details&qa=0c5162a231910af767001da66fc65b411c8a19bf8ae213d4de200647c4160e2e)

The arm in front of the chest has two different heights on either side of one edge. The original measurements occupy a 682 × 1,023 grid. Registration estimates the intermediate values on a 1,364 × 2,046 grid. Even a perfect input with a 120 mm step acquires 30 mm of error on the two rays either side of it in [a known example](../../tests/test_body_front_footprint.py).

Keep all 645,092 measured rays and the **Four edges** export fixed. The [forward check](h3_front_footprint.py) reproduces the saved registration from the original arrays, including holes and direction normalisation. Then it renders the verified GLB at the smaller camera. Average visible samples within each pixel and register those simulated measurements back with precisely the same code. The depth units are relative to the design height. No filter or correction touches the observations, mesh or original score.

| Samples per coarse pixel | Missing after registration | Over 20 mm vs original | Over 20 mm vs same mesh | Large in both original and self test, same sign |
| --- | ---: | ---: | ---: | ---: |
| Direct triangles | 0 | 274 | 0 | — |
| One central ray | 174 | 186 | 81 | 45 |
| 2 × 2 | 0 | 140 | 111 | 70 |
| 4 × 4 | 0 | 152 | 123 | 83 |

Missing rays are separate from the threshold counts. A single central ray misses 88 points on the native grid. A 2 × 2 pattern uses the exact registered pixel centres. At 4 × 4, 110 of the 123 large self errors occur along the two arms. The median for all rays is only 0.0143 mm. The corresponding direction test has 125 errors over 25°, against 349 on the real predictions.

The two denser controls reproduce 59 of the same original outliers. All three reproduce 36. None of the shared errors has the opposite sign. These are sensitive to sampling. The real predictor's footprint is unknown. We cannot subtract a fixed number of errors, assert that the cut is correct or claim an exact fit. The diagonal component in **Original error** is absent from **Sampling only**. See the [four positions](front-phase-maps.json) for the separate range problem.

```sh
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_body_front_footprint.py
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_sampling_review.py --check
```

The second command regenerates the [maps](front-sampling-maps.json) and checks the [measurements](front-footprint.json) offline. Use the same command without `--check` to recreate a missing map report from the saved private inputs and mesh. **Original error** compares triangles to observations, **Sampling only** compares the triangles to their own resampled values, and **Matched grid** compares the resampled values to observations. All use the original bands. Black is unmeasured.

## Do more source pixels fix a smooth face?

[Eye at two source sizes](http://127.0.0.1:5204/sculpt/?walk=8b8d4c375d43d82369a7b506793e6ef4a19f1ea3874baeb88feb18506aafa3d6&run=bounded&page=inputs&sensor=div1&field=normal&peer=normal&against=div8&region=head&x=-0.0248580&y=-0.4029356&z=20) · [Hands](http://127.0.0.1:5204/sculpt/?walk=8b8d4c375d43d82369a7b506793e6ef4a19f1ea3874baeb88feb18506aafa3d6&run=bounded&page=inputs&sensor=div1&field=normal&peer=normal&against=div8&region=hand0&x=-0.3535156&y=0.0409564&z=10) · [Smaller field of view](http://127.0.0.1:5204/sculpt/?walk=8b8d4c375d43d82369a7b506793e6ef4a19f1ea3874baeb88feb18506aafa3d6&run=bounded&page=inputs&sensor=tight&field=normal&peer=normal&against=div1&region=head&x=-0.0248580&y=-0.4029356&z=20) · [Measurements](front-response.json).

Hold one 5,632 × 8,448 exposure fixed. Cut the original head and two hand windows. Reduce both dimensions by 8, 4 or 2 using Lanczos, then return to the exact original grid using bicubic interpolation for the experiment. Keep a native control. Run the same 768 × 1,024 normal estimator in each case. This asks what information these original pixels contribute. Generating a smaller composition from scratch may give different results. No filtered version enters the sculpt.

The tables compare with a 25% wider window of the native photo. Use alternate 96-pixel blocks to estimate one rotation and report the remaining blocks. The last column is the cosine between short changes in direction on held head samples, with 1 meaning identical change up to a common gain. The wider window and reflection are consistency tests of the same model on the same exposure. They share errors.

| Source height equivalent | Head median before / after tilt | Hand on left after | Hand on right after | Head short changes |
| --- | ---: | ---: | ---: | ---: |
| 1,056 | 1.20° / 1.21° | 2.85° | 2.49° | .950 |
| 2,112 | 1.17° / 1.10° | 1.65° | 1.46° | .935 |
| 4,224 | 1.10° / 1.07° | 1.45° | 1.15° | .953 |
| 8,448 | 1.08° / 1.07° | 1.36° | 1.15° | .959 |
| Original, whole body through 1,536 rows | 9.37° / 2.32° | 4.21° | 4.07° | .844 |

**Keep a well-framed native window.** The full-size eye has a clear lower fold missing in the reduced result. The small change in the head median hides the local gain. Finer samples did little for the smooth brow. Even the coarsest head window turns 60 of 62 dark forehead spots inward in the signed bend test. The sharpest window does so at 59. Hand range also improves. On the first palm the median triangle-to-normal disagreement drops from 15.14° to 6.52° between the two extremes when range is scaled to the four-pass frame. Changing the calibration target changes this number. Use the same target across a comparison.

Test an even tighter cut of 768 × 1,024 original pixels, with no resampling at model input. Compare against the normal crop restricted to these same central rays. Aligned median differences rise from 1.03° to 1.86° on the head, 1.09° to 2.17° and 0.95° to 2.46° on the hands. The lower fold looks stronger. Its position and width still need checking. Increasing the apparent scale by dropping context has a cost.

All eight repeated fields reproduced their float32 values exactly. Repeating the 1,024-row range across the four horizontal positions, four vertical positions or all sixteen combinations gave median one-pixel errors of 3.71°, 3.77° and 3.67°. Reversed horizontal edges were 50, 50 and 51 of 114,282. The mixed-difference median fell from 0.0054 to 0.0035 mm between four horizontal and sixteen passes. The matched reflection differed by 2.62 and 2.32 mm respectively. The sixteen-position version costs four times as much for a small change. Keep the four horizontal positions.

## Can colour move the surface?

[Original and extra spot in depth](http://127.0.0.1:5204/sculpt/?walk=080bebe46f381630c914122deab53badab0a884da0256059bc910774a579b4b6&run=bounded&page=inputs&sensor=hard&field=depth&peer=depth&against=base&region=torso&x=-0.041788856&y=-0.13525390625&z=6) · [Hard and faded boundaries in slopes](http://127.0.0.1:5204/sculpt/?walk=080bebe46f381630c914122deab53badab0a884da0256059bc910774a579b4b6&run=bounded&page=inputs&sensor=fade&field=slope&peer=slope&against=hard&region=torso&x=-0.041788856&y=-0.13525390625&z=6) · [Change only hue](http://127.0.0.1:5204/sculpt/?walk=080bebe46f381630c914122deab53badab0a884da0256059bc910774a579b4b6&run=bounded&page=inputs&sensor=tint&field=normal&peer=normal&against=base&region=torso&x=0&y=-0.054&z=4.8) · [Results](front-colour-response.json).

At model input add a circular test mark on clear skin, centred on (312, 373) with radius 24 on the 682 × 1,024 grid. Compare a hard edge with a fade across the outer half of the same radius. The centre has the same opaque colour. A separate control changes blue-dominant samples in the existing pigment towards green at fixed linear luminance. These changes exist in memory only. Keep the reference, coverage, mask, camera and support intact.

Use the same normal pass and four range passes for each condition. Fit one depth scale and offset on alternating blocks more than 50 pixels from either affected area. Compare against the unchanged prediction. Run the same [whole-body solve](h3_front_transfer.py) on each pair of fields. Read the resulting heights back at sensor resolution. Median absolute changes, including at the same distant check pixels, follow.

| Control and area | Direction | Range | Fitted height | Distant fitted height |
| --- | ---: | ---: | ---: | ---: |
| Hard spot centre | 1.24° | 14.03 mm | 11.01 mm | 1.29 mm |
| Soft spot centre | 2.80° | 1.54 mm | 1.01 mm | 0.20 mm |
| Hard spot boundary | 2.04° | 4.82 mm | 2.83 mm | 1.29 mm |
| Soft spot boundary | 1.47° | 2.03 mm | 1.85 mm | 0.20 mm |
| Hue change, upper left edge | 1.42° | 1.47 mm | 1.70 mm | 0.61 mm |
| Hue change, upper right edge | 1.58° | 1.55 mm | 1.76 mm | 0.61 mm |
| Hue change, lower edge | 3.99° | 1.51 mm | 1.15 mm | 0.61 mm |

The hard spot falsely projects towards the camera. The soft spot has less range error, yet changes the centre normal **more**. Its signed median fitted movement is −1.00 mm against −0.97 mm in the nearby ring. Inspect the local shape alongside global shifts. Never turn this control into a rule that all blue pixels sit a fixed distance above the true surface.

On the existing **Limit · 4×** export, take five-pixel chords across the measured colour boundaries. Place identical parallel chords ten pixels in and out along the same axis. Compare first-hit triangle directions, then subtract the two flanking changes averaged for each crossing. Use the fixed original normals to exclude grazing samples. At 196 and 186 upper crossings the paired median excess is −0.35° and −0.04°. At 383 lower crossings it is +0.51°, with a 90th percentile edge angle of 18.89°. Restricting that comparison to the upper strip above row 953 leaves 252 samples and reduces those values to +0.31° and 2.17°. The overlap with the leg crease makes the full lower contour ambiguous. This is a local ridge test. It cannot rule out a broad change of volume.

### Flag a false step before trusting the range

The [boundary check](h3_front_jumps.py) compares the change of height with the sum of the predicted slopes over eight sample spacings. Take both symmetric placements at each crossing. This span puts both endpoints on the same phase of the decoder. Trigger inspection when at least three quarters of 32 or more eligible crossings disagree by more than 1 mm in the same direction. This is a proposed warning for this camera. It is insensitive to sparse, shallow or broad changes. Never erase a feature merely because the measurements disagree.

[Recorded checks](front-jumps.json) on the same 256 crossings found a median difference of −12.26 mm for the hard marker. All 256 crossed the 1 mm threshold in the same direction. None crossed on the unchanged or faded control. On the actual upper pigment areas, the largest one-way counts were 67 of 196 and 61 of 186. On the lower area it was 14 of 383. These local exceptions still warrant review.

Only on the artificial test, drop the range term inside the marker. Bring its weight back across the next 14 mm, solve from each original normal and hold the exterior fixed. Compute the signed change in the median central height relative to a ring 12–23 sensor pixels outside. This test uses the 2,046-row registered chart directly. The hard marker falls from +12.74 to +1.13 mm. Applying the same re-fit indiscriminately would move the clean control by −0.52 mm. With the warning active, the clean and faded controls stay identical to their initial solves. The published hollow and raw predictions have not changed. The warning has one strong positive control. It does not validate folding, seams or true occlusions, nor does it demonstrate that an arbitrary colour edge can be safely repaired.

## Replay the response checks

The [worker](h3_front_response.py) has a fixed 80-pass plan. There are 24 normal and 56 pointmap predictions. Their recorded forward and save times sum to 262 s. One Canadian A40 at $0.615/h including disk shared the lease with one separate [source edit](REALISM.md). The entire 20.7 minutes including setup and transfer cost an estimated $0.212. Deletion was verified. No render entered these measurements.

Keep the earlier field, window, phase and candidate archives. Restore the private `.cache/body83/front-response/returns` directory with its report. The following commands replay only saved observations and exported geometry.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_front_response.py --check
.venv/bin/python proof/83-body/h3_response_audit.py --check
.venv/bin/python proof/83-body/h3_colour_audit.py --check
.venv/bin/python proof/83-body/h3_response_maps.py --check
.venv/bin/python proof/83-body/h3_front_jumps.py --check
.venv/bin/python -m unittest tests/test_body_front_jumps.py
.venv/bin/python -m unittest tests/test_body_front_response.py tests/test_body_response_audit.py
```

## Where did the eyelid go?

[Reported build](http://127.0.0.1:5204/sculpt/?before=1&mode=normal&region=head&run=three&source=normal&step=1&walk=cdb87f924b37dba750a46235a3bfb28d40adb30d767074d42342dfb17233d4e6&x=0.0024858&y=-0.3925&z=6.6) · [Original brow](http://127.0.0.1:5204/sculpt/?mode=normal&region=head&run=three&step=1&walk=cdb87f924b37dba750a46235a3bfb28d40adb30d767074d42342dfb17233d4e6&x=-0.005102605318185464&y=-0.42761734301545024&z=21.43762800165651) · [Original lower lid](http://127.0.0.1:5204/sculpt/?mode=normal&region=head&run=three&step=1&walk=cdb87f924b37dba750a46235a3bfb28d40adb30d767074d42342dfb17233d4e6&x=-0.025&y=-0.397&z=21.43762800165651) · [Old and revised clay](http://127.0.0.1:5204/sculpt/?walk=7fbf74c0cc40debf3c3ab9ae346f29db7a43fd3dbf6f2a672cb2624f4a4e0a89&run=bounded&before=1&versus=joint&region=head&x=-0.0248580&y=-0.4029356&z=20&mode=clay) · [Triangle result in normals](http://127.0.0.1:5204/sculpt/?walk=7fbf74c0cc40debf3c3ab9ae346f29db7a43fd3dbf6f2a672cb2624f4a4e0a89&run=bounded&before=1&versus=joint&region=head&x=-0.025&y=-0.397&z=21.43762800165651&mode=normal) · [Isolate spacing](http://127.0.0.1:5204/sculpt/?walk=7fbf74c0cc40debf3c3ab9ae346f29db7a43fd3dbf6f2a672cb2624f4a4e0a89&run=bounded&before=1&versus=coarse&region=head&x=-0.0248580&y=-0.4029356&z=20&mode=normal) · [Isolate the limit](http://127.0.0.1:5204/sculpt/?walk=7fbf74c0cc40debf3c3ab9ae346f29db7a43fd3dbf6f2a672cb2624f4a4e0a89&run=bounded&before=1&versus=strict&region=head&x=-0.0248580&y=-0.4029356&z=20&mode=clay) · [Lip with and without a cap](http://127.0.0.1:5204/sculpt/?walk=7fbf74c0cc40debf3c3ab9ae346f29db7a43fd3dbf6f2a672cb2624f4a4e0a89&run=direct&before=1&versus=bounded&region=head&x=0&y=-0.3679&z=19&mode=clay) · [Values](front-creases.json).

The forehead in this exposure has freckles and a broad change of plane. There is no clear line to reproduce across it. At each lower lid the photograph shows a lip of skin and a finer fold. On the left of the photo near (2676, 846), the crop and its mirror predict an upward normal angle of about 30°. The whole frame gives −19°. The previous solve discards 100% of a crop correction if it differs by 38° or more. At that location the discarded estimate includes the ridge.

Start from the joint arm trace. Keep the screen on the existing surface and the full-frame test for a nearby turn. In the [second fit](h3_front_detail.py), compare rejecting a strong turn with keeping up to 21° of its excursion on the unit sphere. Also test taking its full value. This cap is an exploratory tradeoff on Orla. Screen over 4 mm and limit movement to 2 mm. Keep all support and the measured domain. Subdivide only near the face with the previous conforming split. No new observations. At 2× and 4× the pitch is approximately 0.447 mm and 0.223 mm. The photograph samples about 0.216 mm at the design scale.

| Trial | Faces | Wide eye 99th raw | Wide eye 99th aligned | Mirror 99th aligned | Head short chord cosine | Original misses over 25° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Incoming | 2,518,482 | 31.68° | 28.85° | 35.82° | .798 | 536 |
| Limit · 2× | 2,518,482 | 22.56° | 17.16° | 24.27° | .867 | 554 |
| Reject · 4× | 3,274,706 | 32.28° | 30.73° | 37.88° | .817 | 512 |
| Limit · 4× | 3,274,706 | 22.28° | 17.05° | 24.02° | .882 | 525 |
| Open · 4× | 3,274,706 | 17.63° | 11.84° | 17.70° | .901 | 787 |

The [audit](h3_detail_review.py) tests 8,568 fixed eye samples on held blocks. The wider and reflected estimates are consistency checks from the same exposure. They influenced the choice of settings. The 99th percentile highlights the small creases that a whole-face median misses. For the limited 4× trial, median aligned eye error improves from 3.38° to 3.20°. The same comparison against the original whole-body directions falls from 77.76% to 77.75% of the front within 5°. There are still 291 original depth errors over 20 mm. Support around the 62 dark forehead spots shows no systematic dent in the signed relief test. Neither a smooth brow nor this test establishes pore geometry.

Keep **Limit · 4×** for inspecting detail and **Limit · 2×** as the cheaper shape comparison. The rule for handling a disagreement contributes more to this change than subdivision. Open transfer sharpens the mouth further but gives up too much agreement with the original field. Both eyeballs still share one connected surface with the face. The lids are relief on an open front. No hidden or movable eyelid structure has been recovered.

Replay [the overlap](#does-the-arm-meet-the-torso), then run `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_detail_review.py --check`. Omit `--check` to recreate the five-way comparison and the original control.

## Does the arm meet the torso?

[Original join and split](http://127.0.0.1:5204/sculpt/?walk=c3c49155dde204d3ffb275417918d0cee58e7f6062884e629b44b1850df13b04&run=joint&before=1&versus=three&region=torso&x=0.1276634&y=-0.2076231&z=9&mode=clay) · [Rotated 8°](http://127.0.0.1:5204/sculpt/?walk=c3c49155dde204d3ffb275417918d0cee58e7f6062884e629b44b1850df13b04&run=joint&before=1&versus=three&region=torso&x=0.1276634&y=-0.2076231&z=9&mode=clay&yaw=8) · [Which edge to follow](http://127.0.0.1:5204/sculpt/?walk=c3c49155dde204d3ffb275417918d0cee58e7f6062884e629b44b1850df13b04&run=joint&before=1&versus=separate&region=torso&x=0.1276634&y=-0.2076231&z=9&mode=clay) · [25° misses](http://127.0.0.1:5204/sculpt/?walk=c3c49155dde204d3ffb275417918d0cee58e7f6062884e629b44b1850df13b04&run=joint&before=1&versus=three&region=torso&x=0.1276634&y=-0.2076231&z=9&mode=errors&err=normal&band=2&qa=757931375a415bdbb88005c092747dcc163cbe1987a26d008148c9773e79762d) · [20 mm misses](http://127.0.0.1:5204/sculpt/?walk=c3c49155dde204d3ffb275417918d0cee58e7f6062884e629b44b1850df13b04&run=joint&before=1&versus=three&region=torso&x=0.1276634&y=-0.2076231&z=9&mode=errors&err=depth&band=2&qa=757931375a415bdbb88005c092747dcc163cbe1987a26d008148c9773e79762d) · [Geometry](front-banks.json) · [Other estimates](front-overlap.json).

The [detector](h3_front_occlusion.py) looks for long, consistent horizontal range jumps ending at a gap in the colour silhouette. Confirm them against an abrupt change in direction. In Orla’s front the two traces run from rows 547–627 and 549–626. The original triangulation bridges across the overlap. Cut only the crossing triangles. Keep both new edges in the same image columns and join them at a shared tip. Keep the other end on a real open boundary. Reject reversed depth order, folds, transverse intersections, detached components and any changed native silhouette sample. The [controlled re-fit](h3_occlusion_review.py) solves for heights from projected triangle slopes and the four-pass range with a fixed exterior. No new measured support is granted.

The [separate check](h3_occlusion_audit.py) uses a common strip of 762 samples within three pixels of the first trace, excluding its ends. The 1,536 and 2,048 row depth measurements and the torso crop use a single scale and offset each, fitted on even blocks more than 48 pixels from both traces. Keep the normal axes unchanged. These are consistency checks on one exposure. They cannot establish a true physical gap.

| Hollow | Original outside 20 mm | Original outside 25° | Centre median original Z | Centre median original direction | Centre median torso direction | Centre median 2K direction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Face + hands | 26 | 1,626 | 4.65 mm | 53.75° | 46.59° | 57.76° |
| Joined re-fit | 396 | 2,926 | 11.09 mm | 56.58° | 41.01° | 61.22° |
| Split at horizontal turn | 336 | 637 | 11.07 mm | 8.00° | 9.41° | 11.26° |
| Split at depth and turn | 291 | 536 | 10.27 mm | 7.68° | 8.62° | 10.80° |

The first two columns cover all 645,092 valid rays. The last trial also improves the centre depth median against the torso crop from 10.56 to 7.10 mm. The median against 2K stays poor at 40.48 mm. The largest one-pixel steps across the two profiles grow from about 19 mm on the four-pass 1K field to 39–46 mm at 2K. The joint trace reaches 61–66 mm. It reduces the bright line at the upper end but leaves a visible residual there. It has one connected component, 2,518,482 faces and identical native coverage on all 11,140,141 hits. The open edges become visible on rotation. Never count them as a recovered armpit. Keep both **Face + hands** and **Depth + turn**. Neither passes the original front test. Encourage a visible gap with the next capture pose.

Replay the [window comparison](#which-windows-earn-their-place), then run the following. Omit `--check` to recreate the reports in the private work area.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_occlusion_review.py --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_occlusion_audit.py --check
```

## Which windows earn their place?

[Full body and crop on the same hand](http://127.0.0.1:5204/sculpt/?walk=cdb87f924b37dba750a46235a3bfb28d40adb30d767074d42342dfb17233d4e6&run=three&before=1&versus=whole&region=hand0&x=-0.3535156&y=0.0409564&z=10&mode=clay) · [Palm before and after the margin change](http://127.0.0.1:5204/sculpt/?walk=cdb87f924b37dba750a46235a3bfb28d40adb30d767074d42342dfb17233d4e6&run=three&before=1&versus=rim&region=hand0&x=-0.3535156&y=0.0409564&z=10&mode=clay) · [Face](http://127.0.0.1:5204/sculpt/?walk=cdb87f924b37dba750a46235a3bfb28d40adb30d767074d42342dfb17233d4e6&run=three&before=1&versus=whole&region=head&x=0.0024858&y=-0.3925&z=6.6&mode=clay) · [Upper eyelid](http://127.0.0.1:5204/sculpt/?walk=cdb87f924b37dba750a46235a3bfb28d40adb30d767074d42342dfb17233d4e6&run=three&before=1&versus=whole&region=head&x=-0.0248580&y=-0.4029356&z=20&mode=clay) · [Toes](http://127.0.0.1:5204/sculpt/?walk=cdb87f924b37dba750a46235a3bfb28d40adb30d767074d42342dfb17233d4e6&run=five&before=1&versus=three&region=foot0&x=0.057&y=0.439&z=8&mode=clay) · [All measurements](front-margin.json).

The [solver](h3_front_margin.py) allows measured slope constraints to reach the outline. Fading the displacement inside the body left a groove around the little finger and the palm. Retain the fade only at the rectangular edge of a window. Anchor to the common whole-frame fit with a 30 mm screen length and a 5 mm displacement limit. Where it already differs from the four-pass range by 5–13 mm, gradually increase that range weight. On grazing feet use 18 mm, 4 mm and one quarter of the original directions. These are exploratory scales for Orla. Each trial uses the same fitted contour, camera, 2,517,786 triangles, projected XY and support. The common full-frame 1,536-row prediction supplies the fine directions unless a local window is chosen. Preserve the strong-turn rule for the face.

| Fine directions | Original Z ≤1 mm | Four-pass Z ≤1 mm | Original ≤5° | Wide head ≤5° | Hands left / right | Feet left / right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full body | 57.01% | 76.34% | 78.49% | 58.42% | 63.82 / 79.50% | 72.97 / 64.18% |
| Face + hands | 56.93% | 76.59% | 77.70% | 62.45% | 98.41 / 97.46% | 72.97 / 64.18% |
| Add feet | 56.87% | 76.71% | 77.60% | 62.45% | 98.41 / 97.46% | 74.71 / 66.61% |

Left and right refer to the displayed photo. All local columns use the 5° test against aligned wider estimates. The wider and mirrored predictions stay out of the fit. They inform model selection. 11 of 57,570 left hand checks and 88 of 56,946 right hand checks miss the surface and count against every method. At the registered frontal resolution all foreground and background samples agree exactly. With mirrors, the hands go from 42.83 / 69.51% to 88.28 / 94.72%. The head improves from 50.46 to 54.48%. Before alignment the median wide head error rises from 6.78° to 6.85°. After alignment it falls from 4.53° to 4.29°. Lid turn grows from 8.48° to 18.27° and median signed response to 62 dark forehead spots stays at +0.05 µm. This is a relative relief diagnostic at the design scale.

Prefer **Face + hands** for studying detail. Extra foot windows introduce small pits near the toes for a small change in consistency. The three crops also give up some agreement with the original directions. The original 20 mm and 25° limits still fail at 26 and 1,626 samples. Against the older **Fitted edge**, four-pass agreement at 1 mm falls from 82.09% to 76.59%. Keep both visible. This remains an open front.

Run the earlier [dense comparison](#what-survives-on-the-dense-mesh) and [outline](#can-the-original-photograph-improve-the-outline) first, then [publish and check](h3_margin_review.py) offline.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_margin_review.py
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_margin_review.py --check
```

## Can the original photograph improve the outline?

[Fingertips](http://127.0.0.1:5204/sculpt/?walk=98d22e6f794d64f315d114067cddf01db1a894d1b4a83c521f5238355d5019cc&run=rim&before=1&versus=select&region=hand0&x=-0.3535156&y=0.0409564&z=10&mode=clay) · [Foot](http://127.0.0.1:5204/sculpt/?walk=98d22e6f794d64f315d114067cddf01db1a894d1b4a83c521f5238355d5019cc&run=rim&before=1&versus=select&region=feet&x=0&y=0.4469697&z=5&mode=clay) · [Jaw](http://127.0.0.1:5204/sculpt/?walk=98d22e6f794d64f315d114067cddf01db1a894d1b4a83c521f5238355d5019cc&run=rim&before=1&versus=select&region=head&x=0.0024858&y=-0.3925&z=6.6&mode=clay) · [Palm against source](http://127.0.0.1:5204/sculpt/?walk=98d22e6f794d64f315d114067cddf01db1a894d1b4a83c521f5238355d5019cc&run=rim&region=hand0&x=-0.3535156&y=0.0409564&z=10&mode=clay) · [Native counts](front-outline.json).

Keep the 653,464 registered heights from **Selective** fixed, including 8,372 inferred samples. Recover the foreground owner of each of the 12,164 half-pixel contour points from the head stamp. Along that edge, follow the original warm or blue colour threshold in the 5,632 × 8,448 source. Preserve topology by keeping each crossing between 8% and 92% of the edge. 2,409 crossings hit that bound, including 225 where no transition was bracketed. All these points retain zero measured support.

[Tracing alone](h3_photo_rim.py) increases the total length of edges with a dihedral over 50° from 0.361 m to 0.975 m. A least squares fit to the inner slopes on incident triangles brings this to 0.149 m. The fit changes the heights of the contour points alone. No intersections were detected. Both traces reduce disagreements with the colour test from 35,838 to 8,323 in the same 401,132 native pixels. This is the band where a 9 × 9 neighbourhood of the nearest-upsampled original silhouette contains both foreground and background. Missed pixels go from 16,631 to 3,429 and excess pixels from 19,207 to 4,894. At the left of the photo the hand goes from 3,537 disagreements to 720. The head goes from 3,341 to 816. These counts measure fit to the same image.

The [replay](h3_rim_review.py) checks both exports against the unchanged front camera, all heights and all background samples. The fitted edge still exceeds the 20 mm and 25° bands on 41 and 1,785 registered samples. The existing closure algorithm expects half-pixel positions. Preserve crossing ownership and generalise the chart before using a displaced rim in a lock.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_rim_review.py
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_rim_review.py --check
```

## What survives on the dense mesh?

[Photo and clay](http://127.0.0.1:5204/sculpt/?walk=f8e3940d856b2ad473c5f98f33e930ed1cedb171aeb3f61d7a4b7f929029c68e&run=select&region=head&x=0.0024858&y=-0.3925&z=6.6&mode=clay) · [Full frame compared with selective crops](http://127.0.0.1:5204/sculpt/?walk=f8e3940d856b2ad473c5f98f33e930ed1cedb171aeb3f61d7a4b7f929029c68e&run=select&before=1&versus=frame&region=head&x=0.0024858&y=-0.3925&z=6.6&mode=clay) · [Eyelid](http://127.0.0.1:5204/sculpt/?walk=f8e3940d856b2ad473c5f98f33e930ed1cedb171aeb3f61d7a4b7f929029c68e&run=select&before=1&versus=frame&region=head&x=-0.0248580&y=-0.4029356&z=20&mode=clay) · [Fingers](http://127.0.0.1:5204/sculpt/?walk=f8e3940d856b2ad473c5f98f33e930ed1cedb171aeb3f61d7a4b7f929029c68e&run=select&before=1&versus=frame&region=hand0&x=-0.3535156&y=0.0409564&z=10&mode=clay) · [Original 5° errors](http://127.0.0.1:5204/sculpt/?walk=f8e3940d856b2ad473c5f98f33e930ed1cedb171aeb3f61d7a4b7f929029c68e&run=select&before=1&versus=frame&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3&mode=errors&err=normal&band=0&qa=d44e1df39bddca235681f96bc8b5d697fc92925d344c1c31ad2a2ce99144f669) · [Chin before and after](http://127.0.0.1:5204/sculpt/?walk=f8e3940d856b2ad473c5f98f33e930ed1cedb171aeb3f61d7a4b7f929029c68e&run=select&before=1&versus=previous&region=head&x=0.0024858&y=-0.348&z=12&mode=clay). **Compare** puts a second sculpt in the left pane. Use the selector under it to change the left-hand trial. **Mark** and **Copy link** keep both builds and the camera.

The [fit](h3_front_transfer.py) integrates the full-frame four-pass range with the original directions on the foreground grid. Range gets additional weight near jumps. Continue the final edge slope to the half-pixel outline on the [existing head stamp](../../pipeline/sculpt/sequence.py). The denser trials use the [same conforming split](h3_refine.py), 2,070,132 faces, and the same camera. Change heights alone. Reproject the sealed GLBs at 1× and 2× and check triangle directions, shading, topology, intersections and the entire background. All four new sheets pass these integrity checks. Each preserves every fitted height and all 653,464 foreground samples at the registered resolution.

The **full frame** uses the paired 1,536-row normal field to refine three areas. **Three crops** replaces those directions with 768 × 1,024 predictions on original pixels in those regions, correcting a single apparent tilt per crop. **Selective** uses the same hand directions but only admits the head crop where the whole-frame field also changes rapidly. In all three cases use a 12 mm integration length anchored to the common surface and limit local changes to 3 mm. Taper displacements at unsupported margins. Never splice in a new range origin, a new exposure or a generated replacement texture.

| Export | Original depth ≤1 mm | Four-pass depth ≤1 mm | Original normals ≤5° | Wide head ≤5° | Wide hand on left ≤5° | Wide hand on right ≤5° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 60.08% | 60.82% | 66.31% | 53.23% | 50.67% | 53.47% |
| Balanced | 66.92% | 68.67% | 82.10% | 51.11% | 59.02% | 66.08% |
| Four passes | 58.68% | 83.46% | 79.77% | 48.21% | 59.32% | 66.48% |
| Full frame | 58.54% | 81.92% | 78.57% | 52.34% | 65.50% | 75.67% |
| Three crops | 58.38% | 81.88% | 78.09% | 57.80% | 78.86% | 88.21% |
| Selective | 58.43% | 82.09% | 78.19% | 55.52% | 78.86% | 88.21% |

Use the [separate consistency audit](h3_transfer_audit.py) and [full records](front-details.json). The original measurements include all valid rays. The four-pass column is **fit agreement** with the cleaner depth used by the new trials. The wider window has 25% more context and never enters a surface fit. Align its directions to the full-frame normals using a single rotation on even blocks. Evaluate odd interior blocks in the original window and count missing rays as failures. The same transform and test pixels apply to every GLB. Before tilt calibration the median head error is 6.98° on the full frame and 7.00° on selective. After calibration it is 4.82° and 4.58°. Reflections and the wider windows helped compare methods. Both come from the same observation. Neither is an anatomical measurement or a blind character test.

Three crops gives the highest aligned head agreement, but introduces an inward displacement at 60 of 62 dark forehead spots. Median signed centre response after removing quadratic curvature is −18.1 µm. Selective brings it to +0.06 µm while keeping the lid turn at 19.8° vs 8.5° with full-frame detail alone. The visible gains at lids, lip edges and fingers justify testing registered windows. The unobserved chin, stepped contour, jaw ridge, small hand edge creases and overlapping torso remain unresolved. Selective still fails the original 20 mm and 25° bands on 41 and 1,784 samples. Do not advance to the next view.

Run the earlier original-front and phase-map replays first. The [publisher](h3_transfer_review.py) takes about 83 s on an uncached solve and the independent GLB check about 71 s. The separate detail report is derived from those exports. All three are offline.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_transfer_review.py
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_transfer_review.py --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_transfer_audit.py --check
```

## Does a dense crop turn colour into relief?

Inspect the [same forehead pixels](http://127.0.0.1:5204/sculpt/?walk=d6fdb67ae79af9b9c3eeb45bb89d72105c820efa43d3423a22dae312e2cc6d35&run=balanced&page=inputs&sensor=tile&field=normal&region=head&x=0.0000000&y=-0.4337121&z=20). The [probe](h3_front_bias.py) selects 62 small warm dark centres **from RGB alone** on the head grid. It compares each with four sites ten pixels away. For the predicted normals, take the signed change along each image axis across six pixels, subtract half the change across twelve pixels, then halve their sum. Report the small-angle equivalent in degrees. Linear slope changes cancel. This is a local bend diagnostic, distinct from a measured normal error.

The local estimate bends inwards at 59 of 62 centres. Median absolute response is 1.73° vs 0.26° nearby. The wider window also shows the effect. The 1,536-row full-frame estimate gives 0.017° vs 0.018°. In the four-pass local depth, subtract the surrounding four axial neighbours at radius 3, then subtract a quarter of that measure at radius 6 to remove the underlying quadratic curvature. The centre absolute median is 3.9 µm vs 4.8 µm nearby. There is no comparable evidence for small pits in this range. These are units of the model prediction at the design scale. No skin microgeometry is verified.

## Does a pinhole model explain the disagreement?

The [calibration check](front-bias.json) estimates two focal lengths and a principal point from camera-space XYZ on alternating blocks only. Fit a separate scale and offset on each axis for the parallel alternative. At 1,024 rows median held pixel residual goes from 2.51 px to 0.74 px. Differentiate the pinhole ray on the estimated tangent plane to predict depth derivatives. The angular difference from centred depth slopes at the feet drops from 10.37° to 3.09° on held blocks. Across all held blocks the medians are 4.01° and 4.01°. Focal lengths inferred at higher input resolutions disagree even when divided by image height. This is evidence for perspective inside the estimator. It does not establish a physical lens for the generated photograph. Preserve the published camera.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_front_bias.py --check
```

## Did we use the open weights correctly?

Start with [the same input tensor in Meta and Transformers](http://127.0.0.1:5204/sculpt/?walk=d7faac0d70c365ff940ba582f86cc64048704305b79e9ed61c68e6128aa39455&run=balanced&page=inputs&sensor=hf&field=slope&peer=slope&against=meta&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3), [the half-precision community path](http://127.0.0.1:5204/sculpt/?walk=d7faac0d70c365ff940ba582f86cc64048704305b79e9ed61c68e6128aa39455&run=balanced&page=inputs&sensor=kijai&field=slope&peer=slope&against=pair&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3) and [the sharper Marigold eye](http://127.0.0.1:5204/sculpt/?walk=d7faac0d70c365ff940ba582f86cc64048704305b79e9ed61c68e6128aa39455&run=balanced&page=inputs&sensor=mg&field=normal&peer=normal&against=middle&region=head&x=0.0024858&y=-0.3910985&z=12.5). The [worker](h3_front_native.py) reads the [pinned code, templates and weights](h3-native-models.json). The [audit](h3_native_audit.py) and [full results](front-native.json) store the input checksums, model output precision controls, held spatial blocks and failed attempts. All are for this one covered exposure.

- The [Meta demo](https://github.com/facebookresearch/sapiens2/blob/7e5bae88456ac418ff0e58e74106c9fe192055d4/sapiens/dense/tools/vis/vis_pointmap.py) can smooth the point grid at export. Take the canonical floating-point XYZ directly from the task model before this step. The [4K backbone](https://github.com/facebookresearch/sapiens2) does not by itself give a 4K task head. At 1,024 rows, run the exact same normalized tensor through the Meta and [Transformers](https://huggingface.co/docs/transformers/en/model_doc/sapiens2) task models. Interior normal directions differ by a median 0.19°. Depth after independent scale and offset differs by 0.17 mm. The official raw output reverses 51,357 of 114,282 horizontal edges. Both implementations have the artefact.
- Follow the [Kijai example](https://github.com/kijai/ComfyUI-Sapiens2/blob/5090003002b66cab52565cdac765d0a9e1ef69c2/example_workflows/sapiens2_example_01.json) through its loader, image transform and inference. Read the tensors before colour previews, masks or mesh conversion. It uses a different resize, 683 rather than 682 visible columns, and returns half precision. Two passes yield a centred slope vs own normal median of 8.84° on 5B and 22.43° on 0.4B. Isolate storage precision by rounding the official raw 5B outputs to FP16 and converting back before addition. One pass then has only 119 distinct interior Z values instead of 107,170. For the same two-pass arithmetic the centred slope error against the **original** normal rises from 3.39° to 7.96°. Keep float32 through integration.
- For [Marigold V2](https://github.com/huawei-bayerlab/marigold-v2) execute the actual Comfy nodes with the [depth](https://github.com/Comfy-Org/workflow_templates/blob/413543c5d469526da711a17f47ca27565c129525/templates/image_marigold_v2_depth_estimation.json) and [normal](https://github.com/Comfy-Org/workflow_templates/blob/413543c5d469526da711a17f47ca27565c129525/templates/image_marigold_v2_surface_normal_estimation.json) overrides. Keep native relative log depth. At 2,016 rows the median centred slope difference from its own normal is 16.90°. Reversing the mirror and changing the sign of X gives a 9.55° normal difference. The 1,536-row paired human model gives 7.51° and 1.42°. Marigold returns strong contours around the iris, lips and palm. Check for colour cues leaking into shape. This comparison tests the specified templates and relative-depth calibration. It cannot rank all releases on all scenes.

## What did a centred slope miss?

[Two versus four passes on native triangles](http://127.0.0.1:5204/sculpt/?walk=d6fdb67ae79af9b9c3eeb45bb89d72105c820efa43d3423a22dae312e2cc6d35&run=balanced&page=inputs&sensor=four&field=slope&peer=slope&against=two&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3) · [Predicted normal vs triangle](http://127.0.0.1:5204/sculpt/?walk=d6fdb67ae79af9b9c3eeb45bb89d72105c820efa43d3423a22dae312e2cc6d35&run=balanced&page=inputs&sensor=four&field=slope&peer=normal&against=four&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3) · [Reproduce the measurements](h3_phase_audit.py) · [Raw results](front-phases.json).

Two opposite neighbours of a checkerboard have the same error. A centred derivative jumps over the middle value. It makes the two-pass depth look much cleaner than the actual triangles. Measure each right triangle formed by the centre and one neighbour on each axis. The first three entries use the same normal field throughout. Restore each prediction to the exact original grid by integer indexing. Average offsets 0 and 2, or all of 0, 1, 2 and 3. The four-pass mean combines **four estimates of each ray**, with zero contribution from adjacent rays. No blur or separate colour capture.

| Full frame | Passes | Centred median | Right and lower triangle | Reversed X edges | Median change from original depth |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 27.72° | 38.12° | 51,429 | 0.01 mm |
| 1,024 | 2 | 4.05° | 14.88° | 135 | 0.79 mm |
| 1,024 | 4 | 4.01° | 3.71° | 50 | 0.82 mm |
| 1,536 | 2 | 7.51° | 23.21° | 15,309 | 4.21 mm |
| 1,536 | 4 | 7.38° | 7.40° | 163 | 4.23 mm |
| 2,048 | 2 | 9.91° | 30.22° | 209,300 | 7.02 mm |
| 2,048 | 4 | 9.93° | 10.01° | 330 | 7.12 mm |

The other three triangle orientations at 1,024 rows give 3.88°, 4.39° and 4.50° after four passes. The 2,048-row range changes less on reflection than 1,536 (1.74 vs 2.29 mm), but its directions disagree more and it changes the earlier range considerably. The 1,024-row depth is the starting candidate. All these statistics describe interior samples of a field. They do not measure the exported sheet.

## Do crops of the same pixels help?

[Head](http://127.0.0.1:5204/sculpt/?walk=d6fdb67ae79af9b9c3eeb45bb89d72105c820efa43d3423a22dae312e2cc6d35&run=balanced&page=inputs&sensor=tile&field=normal&peer=normal&against=middle&region=head&x=0.0024858&y=-0.3910985&z=12.5) · [Palm](http://127.0.0.1:5204/sculpt/?walk=d6fdb67ae79af9b9c3eeb45bb89d72105c820efa43d3423a22dae312e2cc6d35&run=balanced&page=inputs&sensor=tile&field=normal&peer=normal&against=middle&region=hand0&x=-0.3535156&y=0.0409564&z=10) · [Foot](http://127.0.0.1:5204/sculpt/?walk=d6fdb67ae79af9b9c3eeb45bb89d72105c820efa43d3423a22dae312e2cc6d35&run=balanced&page=inputs&sensor=tile&field=normal&peer=normal&against=large&region=foot1&x=-0.1129261&y=0.4446023&z=11) · [Head with more context](http://127.0.0.1:5204/sculpt/?walk=d6fdb67ae79af9b9c3eeb45bb89d72105c820efa43d3423a22dae312e2cc6d35&run=balanced&page=inputs&sensor=wide&field=normal&peer=normal&against=tile&region=head&x=0.0024858&y=-0.3910985&z=12.5) · [Window measurements](front-windows.json) · [Script](h3_window_audit.py). Select **Focus** and move between a hand, the head and a foot. Each side occupies its own exact rectangle on the native photograph. The depth images stretch their display contrast separately. The normal colours use the same axes.

Take the original head, hand and foot boxes from the archive and repeat in FP32. Median differences from the archived directions are below 0.002°. Compare against a second box enlarged by 25% in both dimensions, translated to fit at the edge of the image. Keep the wide predictions out of the fit. Compare the same pixel centres. The first pair below are median differences in direction on odd blocks *without* fitting. The next pair compare short changes in direction after one rotation fitted on even blocks. The score is a cosine over horizontal and vertical four-sample chords. It reaches one for coincident changes up to an overall gain. The last column compares the **four-pass** crop depth after fitting a single scale and offset to the 1K paired Meta whole-frame field on even blocks.

| Region | Full 1.5K vs wide | Crop 1K vs wide | Full change cosine | Crop change cosine | Held depth difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Head | 9.37° | 1.08° | .844 | .959 | 9.07 mm |
| Hand on left | 8.44° | 1.58° | .871 | .982 | 1.50 mm |
| Hand on right | 6.40° | 1.06° | .882 | .985 | 2.40 mm |
| Foot on right | 8.01° | 1.87° | .828 | .980 | 17.81 mm |
| Foot on left | 7.95° | 2.17° | .878 | .957 | 21.37 mm |

The head and both hands are worth testing as **normal constraints**. Their colour remains in the original frame. A 1.5K crop was less consistent than 1K with the wider crop on all five median held direction tests after alignment. Do not copy the local Z values as absolute heights. At x = 2,830 the photo’s lip transect is darkest at y = 1,115. The strongest nearby upward normal change is at 1,117 in the crop, 1,117 on reflection, 1,119 with more context and 1,124 in the 1.5K full frame. Even if the pixels align exactly, these are different interpretations of the surface. The checks use one photograph and related predictors. None proves physical pore height or the depth of an occluded crease.

## Repeat the implementation and window checks

Use the private `.cache/body83/front-native` bank alongside the earlier fixed exposure and prediction banks. No local inference or provider is needed. A missing measurement stops the check. The proposal mode of each audit writes to `.cache/body83/front`. The two map publishers also restore the content-addressed viewer images.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_native_audit.py --check
.venv/bin/python proof/83-body/h3_window_audit.py --check
.venv/bin/python proof/83-body/h3_phase_audit.py --check
.venv/bin/python proof/83-body/h3_phase_maps.py --check
.venv/bin/python proof/83-body/pod_spend.py --closed
```

The [worker controller](h3_session.py) selects `--native` for this study. Keep the closed receipt. The online sequence was setup, geometry, maps, complete, fetch, regions, tiles, relative, ranges, probe, controls and terminate. The first 44 jobs yielded 37 outputs. [Metadata and memory recovery](h3_native_padding.py) retained a padding tuple already computed by Meta, finished the three affected normal jobs and released the encoder before the 2K depth decoder for four out-of-memory jobs. A repeated 2K control gave zero maximum difference. [Five native regions](h3_native_windows.py), [whole-frame offsets](h3_native_phases.py) and [window offsets](h3_window_phases.py) added 45, 8 and 20 arrays. Total 118 arrays including the repeat. No redraws or automatic retries. The A40 in CA-MTL-1 was verified deleted after 46.7 minutes. Estimated cost including disk was $0.479. Across the five closed rentals, estimated RunPod spend is $5.338 of $10. The two Nano requests are separate.

## Can one sheet reproduce both fields?

Run from the root with the archived photo, original Sapiens2 fields and its same-image windows.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_front_observe.py --check
```

[Measured inputs](front-evidence.json) · [Derivation and replay](h3_front_observe.py). The 5,632 × 8,448 image currently supplies a 682 × 1,023 whole-body prediction. The registered comparison has 1,364 × 2,046 pixels. Its outline comes from the photo at that grid. 653,464 pixels are on the body. Of those, 645,092 have a field estimate. The rest are unsupported even when the mesh covers them.

On the regular range grid each incident triangle at an interior vertex has at least one horizontal or vertical image edge there, whichever diagonal splits the quad. Its normal must be perpendicular to that edge in 3D. For each of the four possible edges, take the angle between the predicted normal and the nearest perpendicular direction. Keep the **smallest** of these angles. Even this generous lower bound exceeds 5° at **384,937 of 632,376 interior samples** if depths stay exact. With a ±1 mm allowance at both ends of each edge the bound still exceeds 5° at 1,651 locations. The worst is 76.63° at (855, 569). These neighbourhoods can overlap. They rule out simultaneous agreement everywhere on this grid. They do not give a minimum number of failed rays on an arbitrary mesh.

The earlier [head conflict](ORBIT.md#can-both-normal-estimates-be-right) has a large systematic component. Fit one rotation to the crop directions on alternating 96 × 96 blocks, then use the other blocks for the table. The image coordinates stay fixed. No rotation enters the original score.

| Window | Fitted pitch component | Median disagreement before | After |
| --- | ---: | ---: | ---: |
| Head and neck | +9.86° | 9.62° | 2.95° |
| Hand A | −4.74° | 6.19° | 5.05° |
| Hand B | −2.05° | 5.90° | 3.83° |
| Foot A | −11.64° | 9.61° | 1.93° |
| Foot B | −11.94° | 9.77° | 1.98° |
| Torso | +3.63° | 3.30° | 1.28° |

The apparent rotation changes sign between head and feet. Both predictions share the same photograph and network. Better agreement only measures consistency. Neither reading proves the physical orientation, or recovers the underside of the jaw.

## Pose margin

The shortest clear span along eight lines joining neighbouring distal finger segments is about 25 native pixels, 6 in the registered outline and 3 at the original prediction size. The narrow point between the upper thighs after they separate is 9, 3 and 1 pixel respectively. At the smallest size 22 rows have fewer than three clear pixels. The native measurement uses a local warm-colour test. It is an estimate on those lines only. The exact silhouette check uses the registered mask.

Keep the current photograph fixed for diagnosis. For future capture, start with a slightly wider stance and modestly splayed straight fingers, palms facing the lens. Verify a continuous gap on the actual model input. A practical trial target is at least six pixels at the closest measured approach past the webbing and thigh opening. The target needs testing. Changing the pose on only one camera would introduce a new registration problem.

## What survives the first stamp?

[Compare the range copy against the original](http://127.0.0.1:5204/sculpt/?walk=3ad04dc023ca38b17466e9ee684859bf8c7b702b170ecdb54e1d3ce842339b95&run=literal&step=1&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3&mode=clay&before=1&field=normal) · [Compare errors at 5°](http://127.0.0.1:5204/sculpt/?walk=3ad04dc023ca38b17466e9ee684859bf8c7b702b170ecdb54e1d3ce842339b95&run=balanced&step=1&qa=dfd6f16dace39ac040065bff7be97e19704264ea73288e16c147ff1d52924e71&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3&mode=errors&err=normal&before=1&band=0). Use the bottom row to change one fit at a time. **Before** shows the earlier body fit at this exact camera. **Normals** in the sculpt pane uses the surface. The error display uses the first hit triangle, including missed rays as failures.

| First hollow | Outline IoU | Depth within 1 mm | Triangle within 5° | 95th depth error | Interior bends over 50° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier body | 99.84% | 60.08% | 66.31% | 7.54 mm | 0.011 m |
| Unchanged range | 100% | 100% | 5.32% | 0 | 82.24 m |
| Head solver, 9 mm | 100% | 72.38% | 65.09% | 2.91 mm | 26.40 m |
| Measured neighbours, 20 mm | 100% | 66.92% | 82.10% | 3.48 mm | 27.14 m |
| Normal priority, 40 mm | 100% | 46.67% | 93.13% | 7.20 mm | 27.04 m |

Use the [head stamp](../../pipeline/sculpt/sequence.py) directly on a single open chart. Reload the GLB and compare all rays and actual face directions against the same original. Independently check the fitted height array against the projection and compare stored shading normals with normals computed from triangles. Each new chart preserves the supplied outline and its own fitted heights exactly. The unchanged range also reproduces every measured depth, but introduces diagonal grooves across the face. The [screened solver](../../pipeline/depth/integration/screened.py) trades depth for orientation agreement by fitting heights to adjacent measured directions. The screen length is an integration parameter. There is no spatial blur in this solver.

These are rejected controls. Even after suppressing most interior ridges through normal integration, long sharp edges remain close to the unsupported rim and under the jaw. The earlier, coarser fit has fewer such edges. Compare bend length with care when the grids differ. The measurements count true sharp features too. Keep checking both eyes, lips, fingers, chin and the entire outline. No method clears the original front test.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_front_review.py
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_front_review.py --check
```

The first command writes a private proposal. The second audits the published [comparison](front-review.json). Keep the original witnesses when testing a new estimator.


## Is the source good enough?

Keep the original 5,632 × 8,448 exposure. Inspect [the eyelid](http://127.0.0.1:5204/sculpt/?walk=5649d4544bf48ccff2a0b46fb584088d231139a5602598b18d6f583ac7d4f16e&run=balanced&page=inputs&sensor=s2048&field=normal&region=head&x=-0.0248580&y=-0.4029356&z=20), [both lips](http://127.0.0.1:5204/sculpt/?walk=5649d4544bf48ccff2a0b46fb584088d231139a5602598b18d6f583ac7d4f16e&run=balanced&page=inputs&sensor=s2048&field=normal&region=head&x=0.0024858&y=-0.3910985&z=12.5), [one palm](http://127.0.0.1:5204/sculpt/?walk=5649d4544bf48ccff2a0b46fb584088d231139a5602598b18d6f583ac7d4f16e&run=balanced&page=inputs&sensor=s2048&field=normal&region=hand0&x=-0.3535156&y=0.0409564&z=10), [the other palm](http://127.0.0.1:5204/sculpt/?walk=5649d4544bf48ccff2a0b46fb584088d231139a5602598b18d6f583ac7d4f16e&run=balanced&page=inputs&sensor=s2048&field=normal&region=hand1&x=0.3487216&y=0.0350379&z=10) and [the toes](http://127.0.0.1:5204/sculpt/?walk=5649d4544bf48ccff2a0b46fb584088d231139a5602598b18d6f583ac7d4f16e&run=balanced&page=inputs&sensor=s2048&field=normal&region=feet&x=0.0000000&y=0.4469697&z=5). Select **Photo** on the left and **1∶1**. Confirm that the caption changes to **Original**. Compare the 2K full-frame normals at the same framing on the right. The eyelid fold and lid edge are distinct. At x = 2,676 their dark lines cross y ≈ 770 and 798, a 28-pixel spacing that becomes just 3.4 samples at 1,024 rows. The lip line and ten finger silhouettes are readable. Some palm lines and the narrow nail edges disappear in the normals. Toes touch and the soles and underside of the chin are unobserved. Fine variations on the cheek are colour evidence. A height for each pore cannot be established from this photograph.

## What does one whole-frame prediction preserve?

Inspect [one pass](http://127.0.0.1:5204/sculpt/?walk=5649d4544bf48ccff2a0b46fb584088d231139a5602598b18d6f583ac7d4f16e&run=balanced&page=inputs&sensor=raw&peer=normal&field=slope&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3) and [the same input two columns apart](http://127.0.0.1:5204/sculpt/?walk=5649d4544bf48ccff2a0b46fb584088d231139a5602598b18d6f583ac7d4f16e&run=balanced&page=inputs&sensor=dual&peer=normal&field=slope&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3). Left is the predicted normal. Right is a normal calculated from the depth by adjacent central differences at the decoder grid. **Details** reports the grid and errors. The black borders of open-weight maps use a common photo mask for display only. Measure before encoding any PNG.

The [5B pointmap](https://huggingface.co/facebook/sapiens2-pointmap-5b) has strong diagonal, four-pixel oscillations in X, Y and Z. Strict FP32 still reverses the order of 51,429 of 114,282 horizontal edges on the interior before any resize or post-processing. The [5B normal](https://huggingface.co/facebook/sapiens2-normal-5b) is much less affected. Increasing the input size alone makes raw slope agreement worse. The decoder after resizing to 1,023 rows and the exact 1,024-row array are different tests.

| Decoder on the full frame | Median slope vs own normal | Median depth change on reflection |
| --- | ---: | ---: |
| 5B 1,024 rows, cropped and resized to 1,023 | 23.65° | 2.47 mm |
| 5B 1,536 | 43.56° | 2.95 mm |
| 5B 2,048 resized to 2,046 | 42.48° | 2.17 mm |
| 5B 4,096 resized to 4,095 | 63.16° | 3.12 mm |
| 1B 1,024 | 16.34° | 2.15 mm |
| [DAViD](https://github.com/microsoft/DAViD), 512 square | 3.89° | 6.49 mm |

The larger input grids bypass the fixed-size scalar head and retain relative geometry. Fit one scale and offset to the original range on alternating 48-pixel blocks, report the remaining blocks separately. The [DA3 Mono](https://huggingface.co/depth-anything/DA3MONO-LARGE) 2,016-row slopes differ from the original normals by a median 9.44°. It has no paired normal. Agreement between models, reflected inputs and windows on the same photo measures repeatability, never ground truth. The [measured cases](front-sensors.json) include held-window rotations, reflected fields, offsets, failed runs, recovery controls and file hashes.

**Two-pass test.** On the exact 1,024-row output, run the same input at offsets 0 and 2 in its black horizontal padding. Undo the shift by integer indexing, then average the two XYZ estimates of **each ray**. The first independent normal prediction is unchanged. No spatial blur or resampling enters this comparison. Reversals fall to 135. The fraction of mixed-difference power around the diagonal frequency falls from 77.08% to 0.11% for Z. The median slope error falls from 27.72° to 4.05°. Held depth changes by a median 0.79 mm. Offsets 1 and 3 reproduce the result with 130 reversals and about 4.08°. This addresses a specific decoder pattern. Check the hands and occlusions separately.

## Can Nano Banana recover the fields?

[Two independent 4K requests](http://127.0.0.1:5204/sculpt/?walk=5649d4544bf48ccff2a0b46fb584088d231139a5602598b18d6f583ac7d4f16e&run=balanced&page=inputs&sensor=nano&field=normal&peer=depth) · [Native depth slopes vs normals](http://127.0.0.1:5204/sculpt/?walk=5649d4544bf48ccff2a0b46fb584088d231139a5602598b18d6f583ac7d4f16e&run=balanced&page=inputs&sensor=nano&field=slope&peer=normal&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3) · [Prompt and receipts](h3_front_nano.py) · [Measured pair](front-fields.json). Both requests used the same 5,632 × 8,448 JPEG of the covered front. No retries. Both returned 3,328 × 4,992 PNGs. The estimated total was $0.408 at the [provider rates](https://aistudio.google.com/docs/pricing#gemini-nano-banana-3). The depth and normal silhouettes overlap the reference by 99.64% and 99.62%. None of 34,140 interior blue samples have a vector length within 10% of one. The median length is 1.53. On the clear interior the depth slope at the requested scale differs from the returned normal by a median 49.61°. One grey step would represent 2.23 mm. Reject the pair for geometry.

## Replay the whole-frame checks

Use the original and the private sensor bank in `.cache/body83/front-fields`. Run the following in order after the first-hollow replay. These checks use no provider. All four leases through the resolution tests have verified deletion. The last A40 cost an estimated $0.543 including disk and idle time.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_front_nano.py --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_front_resolution.py --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_front_maps.py --check
```
