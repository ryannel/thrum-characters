# Nessa · skin detail through a reach, a bend and a speaking jaw

24 December. Local study on a development subject. Keep the 1.71 m working height and all inferred depths provisional. Costs here are local time only. Both temporary rentals remained deleted. [Sensor accounting](SENSORS.md) covers acquisition. The study distinguishes three things that can all look like a crease in a still image.

1. An observed surface feature may survive a change of light, angle or crop.
2. A sharp edit can introduce nearly folded material even at rest.
3. Two nearby vertices can move differently because the rig discards a different bone at each one.

## Build and failed alternatives

**Evidence.** Six whole views, seven crops per view and both horizontal orientations produced 84 local Sapiens2 normal predictions in 448.26 s and 84 point maps in 481.53 s. Use the complete covered images. No local paintout or cover selection. The first unrestricted transfer (`gradient4`) produced 140 intersections and an inverted area ratio of −5.08. Limit the largest singular value of the displacement gradient, evaluated on both triangulations in material coordinates. At 0.28 the rest pose clears with minimum signed area about 0.76. Mean residual on the 42 fitting tiles was 1.1903 mm before transfer, 1.1566 with whole fields and 1.1539 with local fields. This is a tiny in-sample gain. I see a slight improvement in knee contours. It does not demonstrate that isolated detail crops buy adequate resolution on their own.

The shading pass on joints moves points by at most 0.482 mm. The initial anatomical site missed the navel vertically by 37 mm. A wider search for darkness alone was fooled by an edge. Require a trough bracketed on both sides and supported by at least two views. The resulting location shifted by [−7.4, −37.2, −0.6] mm. It is still too round. Foot contact and toe detailing passed the sampled bend checks, though the spread between some toes looks exaggerated.

**Shape proposals.** Additional front, rear and oblique lower-leg TRELLIS.2 volumes were compared on the same scaffold. The rear volume even puts toes on the wrong side. No regional displacement passed the multi-view evidence test on this subject. The corresponding anatomical model proposal only contributes hundredths of a millimetre. Keep those comparisons as negative evidence. Prefer skipping this cost if a later ablation confirms the same result.

**Rig weights.** The previous hard four-bone truncation failed in 86/145 frames at subdivision 1. Adding strain correctives failed in 22/37. Even with correctives off, 19/37 still failed. Small weight discontinuities matter disproportionately on a patch with fine relief. Subtract the first excluded weight before normalising. This cleared 145/145 at level 1 but 31/145 frames still failed at level 2. Changing modifier order alone failed 8/25. Aggressive support reduction relocated the fault to mobile folds. Easing in the remaining weights from .002 to .014 cleared 25/25 at level 2 but failed 8/13 at level 3.

**Layer allocation.** Inverse subdivision (`rebase100.py`) reduced median discrepancy between the smooth and detailed surface from 0.774 to 0.115 mm but damaged the contact annulus and still failed motion. Rejected. A slope bound of 0.32 on the first two layers still failed at the hip. Also bound the normal offset by 0.14 of the estimated local curvature radius. The change is small for most vertices, but locally large (as much as 8.13 mm). Preserve the head, hand and foot edits. Check the editable garment contact range separately. For a 1 mm request the reopened level 2 response was 0.983 and 0.984 mm at rest, 0.903–0.926 mm on the three other poses. It is an allowance an artist can change, with no assertion of measured anatomy underneath fabric.

**Result.** `stone` has 3,424,770 points at level 4, with a retained coarse cage. Base master build took 20.63 s, modifier ordering 1.47 s, folding layer about 3.8 s. The actual reloaded Blender timeline had no detected intersections in these samples.

| Level | Samples | Seconds |
|---|---:|---:|
| 1 | 145 | 40.01 |
| 2 | 145 | 126.99 |
| 3 | 145 | 408.32 |
| 4 | 25 | 296.59 |

This is a contact test, not a pass on believable motion. Maximum local stretch at the shoulder reaches 3.11× on level 3. At level 4 a few posterior midline triangles around 0.86 m above ground reach 0.019× compression and 4.41× stretch at different times. Eyelids compress sharply during closure. Dynamic elbow and knee creases are subtle, with maximum change about 0.12 mm. No usable lines in either front elbow or the back of the left knee. Inspect the shoulders, the torso line, the pelvic midline and the foot spread before promoting anything. There is no muscle or soft-tissue physics certification.

## Jaw, nose and modifier interaction

A reconstructed nasal patch looks more plausible than the shallow original, but the neutral check missed intermittent intersections inside the nostril at maximum jaw opening, lip funnel and unilateral nose sneer. The smooth limit stencil alone missed them too. `reloaded100.py` measures the difference between the evaluated mesh and the linear prediction on the same material triangles at each subdivision level. Solve the local separation constraints jointly for the implicated controls. Reapply to the working copy, remeasure and update. A one-pass solve still failed at level 2 for an open smile. The measured constraint counts were 57, 6, 9 and 0 on successive passes. Peak channel changes were 0.542, 0.438 and 0.251 mm. The solve took 55.37 s. Re-keying and verifying the saved channels took 2.56 s.

`testedd` is the motion-corrected version of `stone`. All 66 sampled facial actions and combinations passed the contact check on each level 0–4. The five sweeps took about 367 s. This says nothing yet about likeness in expression, lip synchronisation or arbitrary control mixtures. These are stock motions on the fitted face.

## Portable comparison

`stone` and `storm` are the plain and corrective level-1 GLBs from the earlier `stone` master. Both pass the Khronos validator with zero errors and warnings. Both use a 145-frame, 24 fps clip. At frame 43, correcting the portable response reduced maximum deviation from Blender from 6.879 to 0.878 mm. Over the full corrective clip the worst was 1.181 mm at frame 127. The dense Three.js reload had zero split seams and no detected intersections on all 145 frames. The camera, pose and moving light checks in the browser use the actual GLB. The browser does not prove a clean Godot or Unreal import. Re-export any later facial changes before evaluating those.

## Replay

From the repository root with the private camera lock, sensor caches and registered volumes intact. Follow [portrait setup](PORTRAIT.md) first. Leave off `--run` to print the commands. Use a separate private working directory for a fresh reconstruction. The builder checks source selection against the lock. Never overwrite approved captures.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 THRUM_SCULPT_SET=nessa
export PYTHONPATH="$PWD/pipeline:$PWD/proof/98-sculpt"
p=.venv/bin/python
s=proof/100-cast
u=proof/98-sculpt
$p $s/build100.py trunk feet proposals skin articulation exercise --run
$p $s/contact_check.py testedd
$p $u/runtime.py --label stone
$p $u/runtime.py --label stone --method arcs --target storm
node $u/validate.mjs stone
node $u/validate.mjs storm
$p $u/serve.py --label storm --port 5300
```

In a second terminal with the same environment, run `$p $u/browser.py --gpu --label storm --port 5300`, `$p $u/equivalence.py --label storm` and `$p $u/dense.py --label storm --all`. Use `$p $u/serve.py --label storm --select` when a loopback server is already running. `http://127.0.0.1:5300/?play&orbit&light` selects the animated comparison.

If local tile caches are absent, append `--run` to the two printed `tiles.py` commands with the pinned local weights available. The optional region proposals require `$p $u/solid.py lower lowerBack lowerTurn --size 512` before `proposals`. Generated observations and every proof image remain in the private cache. Inspect `stone/clayroom.jpg`, `stone/clip.jpg`, `testedd/exercise4.jpg` and `storm/transfer.jpg` under `.cache/sculpt98/nessa`. See `.cache/take100/review/contact_testedd.jpg` for the separate allowance exercise.
