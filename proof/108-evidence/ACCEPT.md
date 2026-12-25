# Preserve earlier views and test the spaces between expressions

25 December 2026. **A passing mouth-overlap score missed 20 regressions.** Keep the original [inspection desk](http://127.0.0.1:5301/?study=fitarch1&case=aa%2Ffront) alongside [its stricter successor](http://127.0.0.1:5301/?study=fitarch2&case=labial%2Ffront). Both compare Nessa to the same `occlude5` baseline. See [the final check](#reopened-results) below. All experiments here use existing images offline and private development files. No provider cost. No rights or transfer status changed.

## What counts as a lock

* Keep the cameras, pixels, upper/lower assemblies, recipes and surrounding tissue fixed. Change the soft response of five actions in their existing channels. Fit [contours](PROFILE.md) and follow the *visible* tissue that conceals a tooth or the tongue. Preserve the earlier border normal displacement where the material had reliable support. This still lets the skin slide tangentially. Compare fitted, preserved and unsupported areas independently.
* Try each candidate at fractions 1, 0.75, 0.5, 0.25, 0.125. An action can stay unchanged. Reject forbidden contacts at cage, level one or level two. Reject a drop greater than 0.008 in the [worst change in shared-support Dice](README.md), a profile RMS increase over 0.05 projected mm or a loss over 0.008 in the visible agreement for an individual labelled crown of at least 4 mm². The same guard includes intrusion and missing-label rates. Source challenges keep their own reasons. Only eligible candidates compete on profile and mean overlap. A pass preserves earlier errors within stated tolerances. It does not certify their absolute accuracy.
* The first pass `guarded1` satisfied that test. After installing the transition layers and reopening `fair2`, 62 of 119 comparable overlaps improved, 48 were stable and nine uncertain. Yet the frontal AA lower-tooth 95th-percentile edge error went from 3.95 to 6.20 mm. Visible area, width and location also regressed on other views. Keep this failure as a test.
* [Bring the inspection evaluator into the search](full108.py). Verify that the cropped calculation reproduces the baseline without changes in status. Compare the rendered area, centroid, width, height, both edge statistics, material visibility and numbered smile, including newly lost measurements. Keep the final comparison on a full reopened file. `guarded2` updated only three actions. `fair3` still failed by four pixels after reload. The frontal labial lip-band error changed from 6.784 to 10.880 mm², against a 4 mm² allowed change. Do not adjust the threshold to accommodate the result.
* [Compute area and centre variations](../../pipeline/harness/screen_moments.py) by integrating projected speed across the actual visible interfaces. A moving pixel face contributes its signed displacement along the grid axis times its length. Also estimate changes of the 2nd and 98th percentiles from a smoothed distribution. The outer boundary of a clipped camera window has zero velocity. Report clipping. The left AA lip band reaches the image border over 40 samples. This is a measurement of what's inside the window. It cannot certify total area. The unmodified initial code stopped here.
* [Add these derivatives](moments108.py) to the smooth constrained cage fit by solving for their effect on the sparse normal equations through a small dense system. Use a portion of the old error or keep the same measured value. Try three such proposals and two preserved-boundary candidates. In the search leave 35% of the inspection desk's tolerance in reserve for differences between the model and the installed file. Do not change the final evaluation thresholds.

## Interpolation

The original 130-frame take missed failures on the explicit paths between controls. [Enumerate](ribbons108.py) rest and all seven expressions with a single active Detail control and check all 28 pairs. Read the actual weights, poses and deforming triangles in Blender. At every grid point check both the configuration and the swept segment from the last point. This tests straight chords of the real trajectory. It cannot exclude a more tightly curved event between samples or failures involving three controls.

On `edges1`, 25 intervals per pair gave 31, 16 and 5 failing steps at levels 0, 1 and 2. At the final level they were all between EE and the labial. First solve the previously known failing controls against the original bank. Then [fit the remaining paths](ribbonfit108.py) using the saved evaluations. Because all candidates share the same jaw, weights and underlying rig, subtract the previous local response and add the proposed one on that grid. Keep the full set of endpoint checks. Use only terms `4 u v` on the two active controls so the corrective vanishes at both ends. Refuse an observed rest transition failure as that term cannot treat it. Use a 0.025 mm constraint margin on detected crossings. This does not imply a globally measured clearance.

The all-angle check after installation uses a *different* spacing, 31 intervals. Each level contains 896 evaluated states, including repeated endpoints, and 868 swept segments. `edges2` cleared the grid with maximum new corrective 1.426 mm, but inherits the visual errors from `edges1`. `fair2` cleared with 0.160 mm. Stage agreement is approximate. Verification on the file is essential.

## Reopened results

| Profile RMS, projected mm | Original | Overlap only | Full evaluator | Area-aware |
| --- | ---: | ---: | ---: | ---: |
| Smile, left | 2.64 | 1.92 | 1.92 | 1.92 |
| Smile, right | 2.73 | 1.86 | 1.86 | 1.86 |
| AA, left | 4.61 | 2.18 | 4.18 | 3.99 |
| EE, left | 2.09 | 1.32 | 2.09 | 1.85 |
| Bite, left | 3.16 | 2.50 | 3.16 | 2.93 |
| Labial, left | 1.21 | 0.87 | 0.97 | 0.88 |

`guarded3` chose half of `shield2` on the smile, one quarter of `flux5` on AA, all of `flux4` on EE, half of `flux4` on the bite and three quarters of `flux6` on the labial. No per-image or per-person correction. After refitting transitions on 636 bank entries per resolution and then all 525 expressive intervals per resolution, the `fair4` host passed its 544 cage checks. The worst deviation of the installed change from the model was 0.074 mm. Reopening at level two gave 16 robust region improvements, 83 stable, 20 undecided, 28 withheld. The worst measured lower bound was −0.0068. Inspect the [outline traces](../../.cache/review108/change7/traces.jpg), [smile](../../.cache/review107/actual7/smile_clay.jpg), [EE](../../.cache/review107/actual7/ee_clay.jpg) and [AA](../../.cache/review107/actual7/aa_clay.jpg). EE still hides lower enamel. Several teeth are too widely separated, the tongue has an unnatural central valley and the lip surface lacks relief. [Isolate the jaw](../109-mandible/README.md) before choosing a new source or shape.

The full desk reports **35 improved, 877 stable, 290 unmeasured, zero regressions** on 1,202 readings. They are correlated tests on one development actor. [Inspect the reopened result](http://127.0.0.1:5301/?study=fitarch3&case=smile%2Fleft). Zero refers to the tested regressions. The absolute fit still fails. The moving-light orbit revealed the same high local strain as the earlier trial. At level two, stretch reached 4.15 during speech and compression reached 0.13 in the smile. The 130-frame take passed all 390 tested intervals.

The [reimported comparison](http://127.0.0.1:5304/?frame=17&region=mouth&yaw=66) pairs the earlier `occlude3` with `fair4`. The first is a slightly older baseline than the desk's `occlude5`. Compare both [motion](http://127.0.0.1:5304/?frame=17&region=mouth&yaw=66&map=1&field=motion) and shape. A tiny change on a bright map is still tiny. The 28,069,640-byte GLB passed 517 samples and the intervening sweeps in Three.js and Blender. Maximum error was 0.039581 mm in the tested region of each. The 130 paired reimport frames under moving light include the same facial limitations. This is the [diagnostic cage](../106-articulation/README.md), with 244 skin and 101 tongue morphs and four joints. It omits the detailed surface and refractive optics.

## Offline replay

Use the [environment](README.md#offline-replay), [earlier contour trials](PROFILE.md) and their pinned inputs. Run only on fresh tags or a fresh cache. Omit `--gate` only to preserve a known failure as diagnostic output. A failed gate returns 2.

```sh
$p -m unittest tests/test_screen_moments.py tests/test_paired_evidence.py
$p $s/shield108.py shield1
$p $s/shield108.py shield2 --pull 0 --preserve 6
$p $s/shield108.py shield3 --pull 3 --preserve 4 --level 2
$p $s/shield108.py shield4 --pull 2.5 --preserve 9 --level 2
$p $s/shield108.py shield5 --pull 0 --preserve 15 --level 2
$p $s/inspect108.py safer1 shield1 shield2 --images shield1
$p $s/inspect108.py safer2 shield3 --images shield3
$p $s/inspect108.py safer3 shield4 shield5 --images shield4 shield5
$p $s/select108.py guarded1 edge1 edge3 shield1 shield2 shield3 shield4 shield5
$p $s/inspect108.py safer4 guarded1 --images guarded1
$p $s/between108.py safe1 guarded1 --margin .06 --slack .002 --gate
$p $r/master107.py fair1 safe1 --full --gate
$p $s/screens108.py pixels3 occlude5 fair1
$p $s/bounds108.py change4 pixels3 occlude5 fair1
$p $r/other107.py actual4 occlude5 fair1
$p $s/ribbons108.py surface1 edges1 --steps 25
$p $s/ribbonfit108.py sampled3 surface1 --gate
$p $r/master107.py edges2 sampled3 --full --gate
$p $s/ribbons108.py surface2 edges2 --steps 31 --gate --no-cache
$p $s/full108.py guarded2 edge1 edge3 shield1 shield2 shield3 shield4 shield5
$p $s/between108.py safe2 guarded2 --margin .06 --slack .002 --gate
$p $s/moments108.py flux4 --pull 0 --preserve 12 --budget 24 --move 0 --rounds 4
$p $s/moments108.py flux5 --pull 1 --preserve 9 --budget 14 --move .16 --rounds 2
$p $s/moments108.py flux6 --rounds 3
$p $s/full108.py guarded3 shield2 shield5 flux4 flux5 flux6 --fraction .65
$p $s/inspect108.py safer5 flux4 flux5 flux6 guarded3 --images flux4 flux5 flux6 guarded3
$p $s/between108.py safe3 guarded3 --margin .06 --slack .002 --gate

# Three successively stricter comparisons. Inspect each. The first two fail the desk.
for i in 1 2 3
do
  n=$((i+1))
  h=$((i+3))
  w=$((i+4))
  $p $s/ribbonfit108.py sampled$h surface1 --candidate safe$i --gate
  $p $r/master107.py fair$n sampled$h --full --gate
  $p $s/ribbons108.py surface$((n+1)) fair$n --steps 31 --gate --no-cache
  $p $s/screens108.py pixels$h occlude5 fair$n
  $p $s/bounds108.py change$w pixels$h occlude5 fair$n
  $p $r/other107.py actual$w occlude5 fair$n
  $p $r/ledger107.py actual$w fair$n chosen$i
  $p $a/history.py publish fitarch$i chosen$i --before profileprev1 --gate
done
$p $a/intervals.py fair4 chosencheck3 --levels 0 1 2 --gate
$p $a/passage.py fair4 livepose21 --level 2 --size 608
e=proof/106-articulation
$p $e/samples106.py fluxsample1 --master fair4 --steps 4
$p $e/export106.py fluxclip1 --source fluxsample1 --joint-samples
node $e/decode106.mjs fluxclip1
$p $e/decode106.py fluxclip1
$p $e/check106.py fluxclip1 three --gate
$p $e/check106.py fluxclip1 blender --gate
$p $e/film106.py fluxfilm1 --source fluxclip1 --compare --movie --pixels 320 --samples 5
$p $r/view107.py archclip1 fluxclip1 --port 5304
# In another shell in the same environment
$p $r/browser107.py fluxcheck1 --port 5304
```

Wall times in seconds. Shield proposals 31, 26, 32, 26 and 30. Three searches 53, 126 and 72. Area proposals 29, 24 and 28. Original pair grid 782, first repair 99, installation 87 and check 1,211. The second grid check on `fair2` took 1,348, the next on `fair3` took 1,250 and the last on `fair4` took 1,102. All three passed at all three resolutions with no detected forbidden contact or swept collision. Final transition repairs 61 and 87, installation 114, screen, bounds, remaining views and ledger 32, 6, 37 and 28. The take check and orbit took 176 and 186. Export sampling, packing and the two decodes took 74, 5, 5 and 2. Both import checks took 63 combined and the film 113. CPU, local graphics and private cached inputs only.
