# Lower incisors in a moving jaw

25 December 2026. **We introduced the lower front gap during transfer of the upper fit.** A new fit to the facing sides of four lower crowns brings the narrowest space near the biting edge from 0.709 to 0.154 mm at centre. The gum, jaw and animation stay in place. The front and low AA improve. The turned AA remains poor and loses 14 labelled lower-tooth pixels. The frontal EE still misses nearly the entire lower row. The profile diagnosis and the [independent upper-row conflict](../109-mandible/README.md) remain open. No new capture, GPU or provider cost. Development only, on Nessa.

[Trace the cause](../../.cache/review112/trace1/comparison.jpg) · [Chosen change](../../.cache/review112/meet1/comparison.jpg) · [Lower enamel](../../.cache/review112/check1/views0.jpg) · [Residual failures](../../.cache/review112/check1/views1.jpg) · [All measured regions](http://127.0.0.1:5301/?study=contacts2&case=aa%2Ffront) · [Reopened Blender master](../../.cache/sculpt98/nessa/paired2/Nessa.blend) · [Relit motion](../../.cache/review101/livepose23/orbit.mp4) · [Reload comparison](../../.cache/review106/meetfilm/motion.mp4) · [Interactive comparison](http://127.0.0.1:5306/?frame=64&region=mouth&yaw=10&map=1&field=form)

## Reproduce the defect without a camera

* [Follow the same material addresses](origin112.py) from procedural dentition to the [previous master](../111-crowns/README.md). Cast through opposing triangles in the separating plane, with positive vertical distance measured from the biting edge toward the neck. Use 0.035 mm sampling and report the minimum in the 5–20% height band, the height of nearest approach anywhere, and the plane clearance separately. None of these is a measurement of a shadow in an image.
* Centre clearance near the biting edge was 0.171 mm generated, 0.196 before transfer, 0.709 after separation and 0.709 after seating. The closest part moved from 34% to 82% of crown height. The raw per-tooth transforms without separation cannot keep all three adjacent pairs apart. The separation rule preserves clearance in one direction. It does not preserve the location of that clearance. Final common translation cannot fix it.
* [Replay the controls separately](ablate112.py). Cancelling the upper incisor turn inherited by the lower teeth brings the gap to about 0.20 mm. Applying the turn by itself brings it to 0.64. Pivoting about the lower arch still gives 0.63 at full strength. Cancelling the turn without accounting for adjacent motion gives **872 forbidden pairs in the smile** and 204 in the bite. This is diagnostic only.

## Competing fits

[Independent lower rotation](../../pipeline/harness/opposing_arch.py) preserves rigid shapes. Of 3,200 trials 2,518 were distinct, 261 survived smile projections and 10 survived the additional incisal, height and other-view screens. The first proposed reorientation in `align1` reached 0.454 mm. Gaps near the two canines widened. No detected contact in five target expressions, 544 installed checks or the lowest and highest resolutions of the deeper check. **Rejected** after six skin/gingiva pairs at 8/40 tongue extension at the middle resolution. [Reopening](paths112.py) reproduced them at that pose and in both adjoining sweeps. The earlier file stayed clean. Keep this regression case, even in jobs that only edit the teeth.

[Fit the facing surfaces](../../pipeline/harness/proximal_fit.py) while keeping the arch and gum seats. Linearize the two ray hits by triangle barycentrics. Form an overdetermined least-squares problem using anatomical height fractions and penalize spatial gradients of displacement on triangles. In pilots an edge and Laplacian penalty alone allowed an area ratio near 0.03 or inverted faces. Use the template profile as a prior. Require evidence in the actual projections, including interactions with every other part. Screen the [combined change](edges112.py) at 0.035 and 0.052 mm pitch, check areas and normals, re-render all 21 cases, allow at most 0.008 paired Dice deterioration per supported reading and recheck the published thresholds.

`meet1` selected the first combined choice. The three gaps near the edge went from 0.432, 0.709, 0.408 to 0.103, 0.154, 0.108 mm. The centre's nearest point now sits at 27% height and the minimum separating plane clearance there is 0.065 mm. Changes adjacent to the canines were under 0.01 mm. Minimum normal cosine 0.874, area ratios 0.553–1.638 and maximum displacement 0.602 mm. [Remeasure on the reopened file](reopen112.py). Worst difference from rigid jaw transport under 0.000292 mm at five expressions, zero change observed elsewhere.

| Visible lower teeth | Before Dice | After Dice | Added | Lost |
| --- | ---: | ---: | ---: | ---: |
| AA front | .7699 | .7919 | 110 | 1 |
| AA below | .6194 | .6457 | 90 | 7 |
| AA turn | .0560 | .0558 | 0 | 14 |

The profile lacks usable lower-tooth support. The desk compared 912 stable readings and 290 unmeasured. Stable means within tolerances. The old tongue groove remains visible. The lip speed and acceleration extrema at the sampled frames matched the prior take. This says nothing about whether the inherited lip motion is natural.

## Motion and transfer checks

The accepted `paired2` passed 673 checks at each of three detail levels in the surrogate, 544 installed checks, 390 intervals, both oblique closure runs and 39 interior tongue positions with 38 adjoining sweeps at each of the three resolutions after reload. All 28 pairs of expressive controls passed at each resolution with 896 samples and 868 connecting segments per resolution. Inspected the 130-frame relit orbit and the re-import comparison. Both actual GLB readers passed all 517 samples and the connecting sweeps. The portrait export is 28,069,640 bytes with 253 soft keys, jaw and eye joints. Worst sampled position error 0.039581 mm. It omits the body, optical assembly and high-resolution folds.

[Measure relative to the moving gum](motion112.py) using independent rigid registration of unchanged reference sites. The [test](../../tests/test_take_difference.py) injects identical slippage in both takes, a one-sided change and motion outside the allowed region. Across the two readers 197 sites moved by over 0.0005 mm. Maximum deviation of changed crowns from either expected jaw motion below 0.000028 mm. The same bound held for residual change outside those crowns. The master and both decoders are independent evidence. These are finite samples, with no transfer claim for an unseen subject.

## Offline replay

Start with the [preceding study](../111-crowns/README.md#replay) through `live4`, its environment and the same private caches. Use fresh tags for new outputs. Failure of `paired1` at level 1 is expected. `bind107.py` writes failure counts even if its process exits successfully. Check the report before treating the job as passed.

```sh
b=proof/112-mandibular
export PYTHONPATH=$b:$PYTHONPATH
$p -m unittest tests/test_crown_chain.py tests/test_proximal_fit.py tests/test_take_difference.py
$p $b/origin112.py trace1
$p $b/ablate112.py cause1
$p $b/fit112.py intervene1 --controls
$p $b/fit112.py align1
$p $r/bind107.py score112a --check align1 --targets travel6 travel7 travel8 --sweep
$p $r/master107.py paired1 align1 --full --gate
$p $b/paths112.py verify1 paired1 rigid1
$p $b/edges112.py meet1
$p $r/bind107.py score112b --check meet1 --targets travel6 travel7 travel8 --sweep
$p $r/master107.py paired2 meet1 --full --gate
$p $s/screens108.py cleft2 rigid1 paired2
$p $s/bounds108.py panels2 cleft2 rigid1 paired2
$p $r/other107.py ends2 rigid1 paired2
$p $r/ledger107.py ends2 paired2 shift2
$p $a/history.py publish contacts2 shift2 --before shift1 --gate
$p $d/poses109.py live5 --master paired2 --level 2 --steps 2 --limit .01
$p $b/reopen112.py check1
$p $b/paths112.py verify2 paired2 --gate
$p $a/intervals.py paired2 pairedcheck2 --levels 0 1 2 --gate
$p $a/passage.py paired2 livepose23 --level 2 --size 608
$p $r/oblique107.py inclines3 paired2 --gate
$p $r/oblique107.py inclines4 paired2 --gate --probe --step .044
$p $s/ribbons108.py surface7 paired2 --steps 31 --gate --no-cache
$p $f/samples106.py meetsample --master paired2 --steps 4
$p $f/export106.py meetclip --source meetsample --joint-samples
node $f/decode106.mjs meetclip
$p $f/decode106.py meetclip
$p $f/check106.py meetclip three --gate
$p $f/check106.py meetclip blender --gate
$p $b/motion112.py jaw2 ridgeclip meetclip
$p $f/film106.py meetfilm --source meetclip --compare --movie --pixels 320 --samples 5
$p $f/view106.py --before ridgeclip --after meetclip --port 5306
# In another terminal
$p $r/browser107.py meetverify --port 5306
```

Wall seconds on the study machine, overlapping where independent. Trace 2.29, ablations 2.82, controls 22.41, bearings 41.16, rejected checks 43.68, build 79.92, reopen comparison 69.12. Surface fit 17.74, sweep 44.12, build 100.54, screen 27.56, bounds 5.28, other views 33.01, desk 20.42, pose extraction 12.90, jaw audit 16.16. Interior path 45.65, intervals 128.45, orbit 144.00, oblique 90.32 and 103.64, pairs 1,000.06. Capture 51.75, export 3.66, decodes 3.65 and 1.63, checks 23.48 and 25.16, material comparison 3.48, relit comparison 99.10. Full offline Python suite 2,546 tests with two skips in 108.27 seconds.
