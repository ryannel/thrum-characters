# Follow the fitted arches through speech

25 December 2026. **Keep the paired dental fit for the next experiment. Hold the rig.** On the reopened `occlude3` head both profiles expose more of the right crowns, without the premolar collision. The closed lips still show a sliver of inner mouth in eight steep views. The open vowel misses the left outline badly. The teeth have a square, repetitive lower edge. The tongue has a heart-shaped split at the front. Neither small playback errors nor a clear contact report justify promotion.

Private comparisons on this machine include [the left smile](http://127.0.0.1:5301/?study=pairedarch1&case=smile%2Fleft), [the left open vowel](http://127.0.0.1:5301/?study=pairedarch1&case=aa%2Fleft), [the new and old smiles](http://127.0.0.1:5303/?frame=17&region=mouth&yaw=66) and [the change in motion since rest](http://127.0.0.1:5303/?frame=17&region=mouth&yaw=66&map=1&field=motion). Static backups include [smile](../../.cache/review107/actual2/smile_clay.jpg), [vowel](../../.cache/review107/actual2/aa_clay.jpg), [tongue section](../../.cache/review107/section2/section_short.png), [relit orbit](../../.cache/review101/livepose17/orbit.mp4) and [coarse playback](../../.cache/review106/archfilm1/motion.mp4). The [editable Blender file](../../.cache/sculpt98/nessa/occlude3/Nessa.blend) and [GLB](../../.cache/review106/archclip1/portrait.glb) are local experiments.

## What moved and what broke

1. Start with [the linked dental rows](CHAIN.md). On 349 measured states plus 129 chords, transporting tissue by a spatial field about the posed teeth failed 157 checks. Keeping the rest field failed 165. Narrower kernels and more sites failed 202. The visible smile improved in this failed trial, so pursue a coupled motion with explicit contact constraints.
2. Fit the desired displacement of 1,751 skin and 226 tongue vertices jointly to the measured control activations. A foundation plus expression, jaw, glide and intermediate responses took 53 shapes. Bone and detail terms alone took 25. Extra pair products took 74. These failed 123, 127 and 127 checks respectively. Retain the simpler of the two full control fits. A pose is an independent row in this solve. No actor-specific keyframe is added.
3. [Solve for small corrections](../../pipeline/harness/articulated_contact.py) to the same fields. Find a separating direction on the last clear geometry along the path from known parent to proposal. Propagate triangle support through the subdivision and control operators. Penalise roughness and changes in locked states. Optimise the nonnegative dual variables for the resulting linear inequalities. Refresh with actual intersections. This is a local approximation. A tight linear residual can coexist with severe new self-intersection. Re-test on the realised geometry.
4. `soft3` passed all 1,047 sampled poses at three levels, then failed 32, 12 and 46 chords. Reopening `occlude1` and evaluating the actual controllers at 16 subdivisions around take index 57 revealed 12, 4 and 5 bad samples. The lip swept through the left second premolar. Include the most restrictive witness per pair over 33 chord times and protect the expression endpoints. `soft4` changed a vertex by up to 0.276 mm, moving the endpoints by under 0.000001 mm. `occlude2` cleared the sampled take. Its driver check exposed a separate implementation error.
5. On take sample 70, jaw opening 0.49623669 should give 0.99994335 for the intermediate shape. Blender delivered 1.0. Its newly installed F-curve had generated endpoint keys. Linear interpolation retained the discrepancy. Clearing the mapping keys and updating the curve restored the driven value when evaluated on the object. `master107.py` now does this for the new channels. Replays of the older trial therefore differ in this respect.
6. Broader tests on `occlude2` found failures in the nose, moving lower arch and tongue. Re-seat the [lower arch over jaw travel](CHAIN.md). Freezing above a height plane blocked the inner upper lip. The 48 failing cage poses rule out this cutoff. Instead, measure surface distance from the nasal rim and lining. Protect the immediate neighbourhood, fading through 10 mm of tissue. This allows adjacent surfaces across an air gap to behave differently.
7. Projecting each tongue collision away from the tooth in `soft7` folded the tongue into itself. Instead raise the front 51% of the blade in the middle of tongue extension. Scan lift amplitudes with a 0.25 mm step and a `4t(1−t)` response. Select the midpoint of the continuous sampled clear range, 1–4 mm, giving 2.5 mm. This removes seven failures from 25 to 40 percent extension with the same endpoints. The section at x = 3 mm hid a collision with 34 triangle pairs at 32.5% extension. Show [the cut](../../pipeline/inspection/mesh_cut.py) at −0.5 mm alongside whole-volume counts. This plane was selected after locating the failure. It does not enter the fit.
8. Correct the remaining nine level-one issues. Replaying all 66 previously failing state and resolution combinations in memory clears them. `soft9` passes the approximation on 544 states and 129 chords at each of three levels. On the optical host `corneas2`, `occlude3` adds the editable dental shape and 54 corresponding layers on each of skin and tongue. Reopen, compare at material addresses against the predicted changes and test the actual triangles. The peak control discrepancy is 9.47e−8. The maximum measured position discrepancies are 0.081 mm for skin, 0.00081 for tongue and 0.00043 for teeth. Driven skin normals make a fixed stencil only approximate. Test the file.

## What the actual file shows

C7 is the [neutral calibration](../104-neutral/README.md). Keep it pinned and use the registered photo cutouts. The underlying visual features may still be misregistered or misclassified. Only the five smile angles supplied crown labels for this arch fit. The other expressions have been seen during earlier development. There are 21 available views over smile, AA, EE, bite and labial. Compare `corneas2` to `occlude3` with the same material bands. The table gives raw projected Dice, averaging each view equally. Higher is better. The viewer additionally reports source challenges, visibility by first surface, uncertainty, missing measurements and regressions.

| Region | Before | Trial | Improved views | Inspect |
| --- | ---: | ---: | ---: | --- |
| Lip band | .611 | .762 | 21 | Hard edges remain even where overlap is better |
| Opening | .599 | .790 | 19 | Left AA .649 to .392, left smile also worse |
| Visible enamel | .418 | .641 | 17 | Turned AA .374 to .214, left EE .404 to .315, right smile slightly worse, left AA unchanged at zero |

The fraction of labelled smile pixels meeting the expected provisional crown went from 54.6% to 91.1% frontally, 33% to 81% from below, 31% to 90% on the turn, 9% to 70% on the right and 19% to 72% on the left. Missing teeth count as errors. Camera bias and provisional labels still matter. These are measurements on the fitting views. No new conclusion about consistency between the five images, true dimensions, blind performance or clinical occlusion follows.

The actual take, 826 pose samples and ten paths through jaw travel, protrusion and expression changes cleared at all three tested subdivision levels. All 130 relit frames were inspected. Deformation in the lip region reaches principal stretch ratios of about 4.19 on one transition and 0.11 on another. The earlier peaks were 3.41 and 0.18. Keep the strain regression visible even though the contact checks passed. Check closure independently. The older file passed all 432 views. In `occlude3` rest and blink each fail at yaw −62° and −44°, pitch −48°, on both smooth levels. Visible oral areas are 0.0216–0.0684 nominal mm². The median sagittal gap at rest on level two rose from about 0.30 to 0.49 mm.

The [portable test](../106-articulation/README.md) uses the cage. It has four joints, 244 distinct skin targets, 101 tongue targets and 253 selected soft times. The 28,069,836-byte file has no sampled intersections in Blender or Three over 517 samples and 516 short sweeps each. The largest playback discrepancy is 0.0396 mm at frame 67.5. This quantifies reproduction of a coarse rig, including its faults. In the viewer, distinguish the change of form from the change after subtracting each file's own starting positions. [The comparison](../../pipeline/inspection/take_difference.py) requires identical topology, order and schedule. The first Chromium test compared page chrome, which picked up a small change in the native selector. Compare the rendered canvases before and after reload instead. All earlier optical limitations of proxy material IDs still apply.

## Offline replay

Start with the [environment](README.md#offline-replay), [chain inputs](CHAIN.md#offline-replay), `corneas2` and `adapt2`. Use fresh output labels and adjust dependent names when replaying. Commands labelled rejected record failures. Some return exit 2 with `--gate`. Earlier probes reflect the driver implementation at that time. The 107 scripts build and measure the proposal. Independent baked and live checks use the previous studies. No new images from providers, external calls, rentals, licence changes or spend.

```sh
a=proof/101-alignment
b=proof/102-bearings
f=proof/106-articulation
$p -m unittest tests/test_articulated_contact.py tests/test_mesh_cut.py tests/test_take_difference.py
$p $s/travel107.py travel4 --level 1
$p $s/travel107.py travel5 --level 2
$p $s/wrap107.py wrap1 --travel travel3 --sweep
$p $s/wrap107.py wrap2 --travel travel3 --mix 0 --sweep
$p $s/wrap107.py wrap3 --travel travel3 --width 6 --sites 288 --damp .003 --sweep
$p $s/checkwrap107.py paired1
$p $s/checkwrap107.py paired2 --light -36
$p $s/bind107.py response1 --plan simple
$p $s/bind107.py response2 --plan bones
$p $s/bind107.py response3 --plan pairs
for i in 1 2 3
do
  $p $s/bind107.py score$i --check response$i --sweep
done
$p $s/clear107.py soft2 response1 --rounds 8 --targets travel3 travel4
$p $s/bind107.py score4 --check soft2 --targets travel3 travel4 travel5 --sweep
$p $s/clear107.py soft3 soft2 --targets travel3 travel4 travel5 --rounds 11 --full --gate
$p $s/bind107.py score5 --check soft3 --targets travel3 travel4 travel5 --sweep
$p $s/master107.py occlude1 soft3 --gate
$p $a/intervals.py occlude1 archcheck1 --levels 0 1 2 --start 54 --end 64 --gate
$p $f/trajectory106.py livearch1 occlude1 --index 57 --steps 16 --levels 0 1 2
$p $s/clear107.py soft4 soft3 --targets travel3 travel4 travel5 --rounds 8 --full --sweep --lock --margin .13 --gate
$p $s/master107.py occlude2 soft4 --full --gate
$p $f/trajectory106.py livearch2 occlude2 --index 57 --steps 16 --levels 0 1 2
$p $a/intervals.py occlude2 archcheck2 --levels 0 1 2 --gate
$p $b/roll_audit.py occlude2 archroll1
$p $b/roll_audit.py occlude2 archroll2 --interleave
$p $b/sweep_path.py archpaths1 occlude2 rest/smile smile/aa sad/smile rest/aa oo/smile --steps 50 --gate
$p $b/sweep_path.py archpaths2 occlude2 rest/jawForward rest/jawLeft rest/jawRight rest/mouthFunnel rest/tongueOut --steps 50 --gate  # rejected
$p $s/travel107.py travel7 --steps 40 --level 1
$p $s/travel107.py travel8 --steps 40 --level 2
$p $s/extend107.py extend1 --limit height
$p $s/extend107.py extend2
$p $s/clear107.py soft7 extend2 --targets travel6 --rounds 12 --full --sweep --lock --margin .15 --gate  # rejected
$p $s/blade107.py blade1
$p $s/section107.py section1 --x 3
$p $s/section107.py section2
$p $s/clear107.py soft8 blade1 --targets travel6 travel7 --rounds 8 --full --sweep --lock --margin .13 --gate
$p $s/revisit107.py probes1 soft8 --gate
$p $s/clear107.py soft9 soft8 --targets travel6 travel7 travel8 --rounds 8 --full --sweep --lock --margin .13 --gate
$p $s/master107.py occlude3 soft9 --full --gate
$p $s/other107.py other1
$p $s/other107.py actual1 corneas2 occlude2
$p $s/other107.py actual2 corneas2 occlude3 --light -38
$p $s/ledger107.py actual2 corneas2 pairedprev1
$p $s/ledger107.py actual2 occlude3 pairednow1
$p $a/history.py publish pairedarch1 pairednow1 --before pairedprev1
$p $a/passage.py occlude3 livepose17 --level 2 --size 608
$p $a/intervals.py occlude3 archcheck3 --levels 0 1 2 --gate
$p $b/roll_audit.py occlude3 archroll3 --gate
$p $b/roll_audit.py occlude3 archroll4 --interleave --gate
$p $b/sweep_path.py archpaths3 occlude3 rest/jawForward rest/jawLeft rest/jawRight rest/mouthFunnel rest/tongueOut --steps 50 --gate
$p $b/sweep_path.py archpaths4 occlude3 rest/smile smile/aa sad/smile rest/aa oo/smile --steps 50 --gate
$p $b/seal_slice.py archcut1 corneas2 occlude3
$p $b/seal_angles.py archseal0 corneas2 --gate
$p $b/seal_angles.py archseal1 occlude3 --gate  # rejected
$p $f/samples106.py biteclip1 --master occlude3 --steps 4
$p $f/export106.py archclip1 --source biteclip1 --joint-samples
node $f/decode106.mjs archclip1
$p $f/decode106.py archclip1
$p $f/check106.py archclip1 three --gate
$p $f/check106.py archclip1 blender --gate
$p $f/film106.py archfilm1 --source archclip1 --compare --movie --pixels 320 --samples 5
$p $s/view107.py adapt2 archclip1
# In another terminal
$p $s/browser107.py lookarch2
```

On this Mac the first two smooth archives took 144 and 234 s. The extended ones took 244 and 328 s. Initial field tests took 7–8 s each. Control fitting took about 1 s, with 8–9 s for coarse checks. `soft2` through `soft4` took 22, 44 and 67 s. The nose extension took 2.15 s. The rejected projection took 50 s. Blade scan 10.52 s, sections 1.8 s, `soft8` 51 s, targeted audit 25.58 s and `soft9` 46 s. Final install and 544 cage checks 90.72 s. Source grids 6.63 s, paired projection 37.28 s and detailed records about 32 s per master. The relit orbit took 192 s, full interval checks 150 s, the two broader pose suites 366 and 363 s, extended path checks 378 and 307 s, sections 48 s and seal checks 108 and 102 s. Clip sampling 58 s, export 4.15 s, decoding 5.17 and 2.46 s, geometry checks 27 and 25 s, relit replay 120 s and Chromium 25 s. Some checks ran concurrently.
