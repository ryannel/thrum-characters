# Follow the tongue through an open vowel

25 December 2026. **The pronounced V originated in the procedural blade and grew during the vowel.** Changing the installed AA target and its path improved the visible outline in three supported views, with no change to the rest of the face in the imported take. The unsupported profile still shows too much tongue and too little lower enamel. A smooth surface and a correct lip profile are separate problems. Development on Nessa. All work in this study was offline at zero provider cost.

[Source interventions](../../.cache/review113/origin3/ablation.jpg) · [Reopened change](../../.cache/review113/check1/confirmed.jpg) · [Profile](../../.cache/review107/ends3/aa_clay.jpg) · [Motion](../../.cache/review101/livepose24/orbit.mp4) · [Reloads](../../.cache/review106/dorsalfilm/motion.mp4) · [Editable master](../../.cache/sculpt98/nessa/phoneme1/Nessa.blend) · [Evidence](http://127.0.0.1:5301/?study=contacts3&case=aa%2Flow) · [Imported takes](http://127.0.0.1:5307/?frame=64&region=mouth&yaw=8&map=1&field=form)

## Reproduce the defect

[Trace the construction](trace113.py) before optimizing. Register by a proper rigid transform. The generated rest after compensation agrees to 0.00015 mm. Reconstructing the earlier AA from recorded settings leaves about 0.039 mm residual. Keep the residual and subsequent fit fixed when ablating specific construction terms. The [sections](../../pipeline/inspection/lingual_profile.py) use the shoulders on either side of the same plane. Test band membership on a translated sloped surface. An early measurement included different samples on one boundary after translation.

* Average physical centre depression in sections at 9.5%, 15% and 22% of length behind the tip was 1.754 mm seated, 2.654 at calibrated rest, 2.911 with the hinge, 4.121 with the vowel and 2.851 installed. Removing the groove alone leaves 0.46, 0.696, 0.732, 1.036 and 0.122 mm respectively. Removing just the side relief produces 68 forbidden pairs. Removing both produces 60.
* In the low view the visible edge in the middle 10% sits 15.50 pixels below the two shoulders at 17–37% of the core width. Removing the groove improves overlap from 0.772 to 0.808 but **reverses** the sign to −2.42 pixels. The image suggests 9.62 with a 6.07 to 12.93 core-to-possible interval. Those numbers describe a projection. They cannot establish an internal cross-section, muscle activation or a universal groove for a phoneme.
* A previous model of the tongue fitted to the teeth can block or reveal different enamel. [Keep that interaction](../108-evidence/BEARINGS.md) in the image test. Removing a part to reveal a tooth can expose the wrong tooth.

## Fit only supported observations

Use [ten coupled controls](../../pipeline/harness/lingual_shape.py) on the tongue, preserve the root and solve the volume against the achieved rest of 18,905.25 cubic mm. [Rank](fit113.py) on the visible surface using the original lenses and shared uncertain labels. Confirm by casting again with the surrounding geometry. The first prototype screened 927 candidates and all 15 shortlisted changes failed, including blocked enamel. Its shallow screen has been replaced. With explicit tooth occlusion, `test2` passes the supported views but grows the weak profile from 5,182 to 5,688 visible pixels. Reject. Cap both total and excess in that view without fitting it. Of 4,027 proposals in `test3`, 1,545 reached the preview competition. The top choice passed the actual first-hit checks.

Omitting one observation during ranking is diagnostic. The inherited master already saw these views. Omitting the front costs frontal support. Omitting the low view predicts a 16.98 pixel dip and 32 contacts. Omitting the turn loses the enamel area check in the turn. No evidence here of a failed image generator or of blind transfer.

[Install](path113.py) changes to two channels, the AA target and a symmetric midpoint with weight `4u(1-u)`. Check the original skin and teeth on all sides. Across 73 affected states at each of three levels worst volume drift fell from 1.602% to 0.315%. A first attempt used the wrong array shape. Verify the replayed control coordinates and check all other channels before writing the file.

| Reopened AA | Previous overlap | New overlap | Lower paired gain |
| --- | ---: | ---: | ---: |
| Front | 0.925 | 0.935 | 0.005 |
| Below | 0.772 | 0.867 | 0.079 |
| Right turn | 0.729 | 0.771 | 0.033 |

The low dip is now 9.66 pixels. Mean absolute error along the traced edge fell from 11.37 to 2.82 pixels. Mean distance outside the uncertainty interval fell from 9.80 to 1.43, maximum from 25 to 6. Left profile visibility fell to 5,087 pixels. This does not certify the silhouette. Of the 1,202 recorded comparisons 10 improved, 902 were stable and **290 remain unmeasured**.

## Motion and export

[Reopen and verify](verify113.py) the installed AA to 0.00022 mm against prediction. Other endpoints were unchanged. No forbidden contact in 673 surrogate checks at each of three levels, 544 installed checks, 390 performed checks or the two off-axis closure audits. For every pair of eight expressions, 32 positions and 31 sweeps at each of three resolutions cleared the contact check. Inspected both 130-frame movies, including the still angular tongue, exposed lower incisors in the smile and weak profile. Motion away from the test paths remains unverified.

The 28,069,628-byte GLB passed both actual decoder checks. Worst sample error was 0.039582 mm. Both imports and the live samples showed at most 0.000004 mm difference outside the affected times and zero outside the tongue. Of 517 samples, 206 were active. Peak change 3.697 mm. Worst volume error fell from 1.602% to 0.336%, mean from 0.789% to 0.125%. Repeated after lossless compaction. The interactive test compared displayed measurements to the decoded results and exercised reload, mobile width and orbit.

## Replay

Use the [previous study](../112-mandibular/README.md#offline-replay) through `live5` and `meetclip`, the same private sources and environment, on an empty output tree. Use distinct tags on an existing machine. Omission studies are diagnostics. Check every report, including commands that can exit successfully after recording a failure.

```sh
l=proof/113-lingual
export PYTHONPATH=$l:$PYTHONPATH
$p -m unittest tests/test_lingual_profile.py tests/test_articulator.py
$p $l/trace113.py origin3
$p $l/fit113.py test2 --count 16 --no-guard
$p $l/fit113.py test3 --count 22
$p $l/fit113.py ahead1 --count 22 --omit front
$p $l/fit113.py below1 --count 22 --omit low
$p $l/fit113.py turned1 --count 22 --omit right45
$p $l/path113.py soften2 test3
$p $r/bind107.py score113a --check soften2 --targets travel6 travel7 travel8 --sweep
$p $r/master107.py phoneme1 soften2 --full --gate
$p $d/poses109.py live6 --master phoneme1 --level 2 --steps 2 --limit .01
$p $s/screens108.py cleft3 paired2 phoneme1
$p $s/bounds108.py panels3 cleft3 paired2 phoneme1
$p $r/other107.py ends3 paired2 phoneme1
$p $r/ledger107.py ends3 phoneme1 shift3
$p $a/history.py publish contacts3 shift3 --before shift2 --gate
$p $l/verify113.py reopen check1
$p $a/intervals.py phoneme1 vocalcheck1 --levels 0 1 2 --gate
$p $a/passage.py phoneme1 livepose24 --level 2 --size 608
$p $r/oblique107.py inclines5 phoneme1 --gate
$p $r/oblique107.py inclines6 phoneme1 --gate --probe --step .044
$p $s/ribbons108.py surface8 phoneme1 --steps 31 --gate --no-cache
$p $f/samples106.py dorsalsample --master phoneme1 --steps 4
$p $f/export106.py dorsalclip --source dorsalsample --joint-samples
node $f/decode106.mjs dorsalclip
$p $f/decode106.py dorsalclip
$p $f/check106.py dorsalclip three --gate
$p $f/check106.py dorsalclip blender --gate
$p $l/verify113.py motion local1 meetclip dorsalclip
$p $f/film106.py dorsalfilm --source dorsalclip --compare --movie --pixels 320 --samples 5
$p $r/view107.py meetclip dorsalclip --port 5307
# Another terminal
$p $r/browser107.py dorsalverify --port 5307
```

Wall seconds on the study machine, overlapping where independent. Trace 10.97, fits 25.75 and 33.83, omissions 30.36, 29.37 and 29.97, path 15.47, surrogate 56.66, build 118.67, posing 15.22, screens 33.27, bounds 6.00, reopened audit 10.36. Intervals 169.76, orbit 157.36, obliques 84.11 and 115.14, dense pairs 1,153.05. Capture 77.43, export 5.47, decodes 4.09 and 2.87, checks 29.59 and 25.79, material comparison 5.16 before and 5.75 after compression, movie 116.93. Combined offline suite including the following surface study ran 2,557 Python tests with two skips and 182 JS tests.
