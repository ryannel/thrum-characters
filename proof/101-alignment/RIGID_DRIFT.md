# Can an unseen change in head pose explain the edge displacement?

24 December 2026. **Strong conflict in two low-angle vowel images. The five angles of one smile remain a separate question.** The [inter-expression investigation](SKULL.md) used 2D registration. Small rotations can shift a rigid point relative to the upper face through parallax. This test tries to explain the measured edge with a 3D head turn, including simultaneous changes in distance and focal length. No alteration to the references or controls.

[AA from below](http://127.0.0.1:5301/?study=poseguard1&case=aa%2Flow) · [EE from below](http://127.0.0.1:5301/?study=poseguard1&case=ee%2Flow) · [Frontal AA](http://127.0.0.1:5301/?study=poseguard1&case=aa%2Ffront)

## Independent prediction and a forced explanation

* Keep the verified original smile and the same two incisor bands from the previous test. Recover the same spatial partition of upper-head feature matches. Withhold every fourth distinct location before alignment. Use the other matches in the initial consensus for the camera fit. Report the median of **all held matches with surface support**, including those far outside consensus. Forehead and temple skin can move. A mark does not establish a rigid skull landmark.
* Reopen [the saved trial](CONTOUR.md). Rasterise the smiling head only to obtain a depth for each observed fixed pixel. Back-project those exact pixels. Probe the two edge positions at an anterior dental depth. No tooth number or desired 3D placement sets a pixel. Test the five [existing cameras](PROFILE_ORIGIN.md), each at the nominal depth model and four perturbations with depth variation scaled by 0.6 or 1.3, the putative feature placed 16 mm farther or 12 mm closer. Refit with constant focal length and then with a multiplicative focal change in [2/3, 1.5]. These 50 correlated variants are sensitivity tests.
* Fit the six rigid degrees of freedom to the upper head alone. Predict the unseen mean vertical change of the upper incisors. Refit on exactly the same support after forcing the average change to equal the observation. Allow horizontal displacement and a difference between the bands. The [solver](../../pipeline/inspection/rigid_drift.py) eliminates camera-plane vertical translation analytically. An initial high penalty produced almost the same displacement but exhausted the iteration count in some focal trials. Keep any unconverged test weak.
* As a positive control on the same spatial samples, project a known 2.8° by −1.7° rotation with translation and realign by similarity. Use the training points only. Test again with 25 px of introduced feature drift. This checks camera algebra on known points. It does not test feature matching, estimate depth uncertainty or validate the photographic edge detector. Separate unit tests check withheld contamination, degenerate depth, invalid inputs and focal change.

## Results in native pixels

The first five numeric columns use the original fixed focal length. Negative means up. The last column spans the 50 fits without dental evidence.

| Comparison to smile | Edge seen | Predicted | Held | Free median | Forced median | Predicted range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low AA | −26.50 | +0.31 | 25 | 0.49 | 3.87 | −0.13 to +0.48 |
| Low EE | −24.99 | +0.67 | 24 | 0.46 | 4.39 | −0.32 to +1.07 |
| Low bite | −6.67 | +0.19 | 50 | 0.51 | 1.55 | −0.34 to +0.37 |
| Front AA | −9.05 | +0.91 | 54 | 1.14 | 2.07 | −0.68 to +3.45 |

The lowest forced median was 2.31 px on low AA and 2.08 px on low EE. Both still failed after changing masters. On the first camera the number of held matches within 3 px dropped from 23 to 8 of 25, and 24 to 5 of 24. Low bite and front AA were ambiguous. The frontal bite, EE and lip contact had insufficiently reliable support. Seven known rigid controls recovered the mean change within 0.001 px and all seven displaced controls were flagged.

The screening rule requires 12 or more locations on each side of the split and a converged solve. The median held error must be at most 1.5 px with at least 70% of held matches within 3 px throughout. Mark a conflict only if the shift remains more than 4 px wrong and forcing the shift at least triples the held median and adds at least 1 px in every trial. These exploratory tolerances were chosen during development. A different edge, occlusion change, systematic depth error or motion of the skin can still fool this test. It provides grounds to investigate the **source before editing the rig**, without identifying which exposure is right. It says nothing about the truth of an occluded tooth or the cause of the profile disagreement within one smile.

## Local replay

Use [the environment](README.md#reproduce-the-first-comparison), the `skullcheck3` exposure receipts and `origin2` camera set. Pick fresh tags. The first two runs used 15.91 and 15.98 seconds. The browser comparison recorded 25 stable and three unmeasured rows. Requiring all measurements with `--gate` returns 2, including for weak or ambiguous evidence. The level-two run took 17.48 s and returned 2 as expected, with both low vowels in conflict. All images and per-exposure records are local. Nessa development split only, $0 spend.

```sh
$p -m unittest tests/test_rigid_drift.py tests/test_frame_evidence.py
$p $s/pose_audit.py perspective1
$p $s/pose_audit.py perspective2 --master teeth2
$p $s/history.py publish poseguard1 perspective1 --before perspective2
$p $s/desk_check.py deskdrift1 --study poseguard1 --sample aa/low
$p $s/pose_audit.py perspective3 --level 2 --gate
```
