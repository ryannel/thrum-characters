# Follow contact to the editable surface

24 December 2026. A polished still, the artist mesh and an engine mesh can give three different answers. The test case is Nessa during a [profile-guided opening](TRAVEL.md). This is development work. See the [contact comparison](http://127.0.0.1:5301/?study=rescored15&case=smile%2Fhead) and the [separate effect on fine relief](http://127.0.0.1:5301/?study=keptfolds2&case=smile%2Ffront&plate=detail&region=brow.L).

## What the instrument measures

1. Reopen the complete saved master without saving any inspection attributes. Tag each skin quad with its original index as an integer FACE attribute. Check exact descendants at each level, two triangles per child quad and four child quads per subdivision. Keep complete head quads to 101 mm below the neutral lip seam and all attached eye and oral objects. The inspector uses mm and subject-relative left and right.
2. Compare the neutral triangle layout held through motion with Blender's live triangles after posing. For each crossing, retain both triangle IDs, both material regions and both parent skin quads where applicable. Ring positions in the preview are projected triangle centres, including occluded areas. They identify patches, not penetration depths. The preview always says which level it shows. Counts measure pairs and depend on resolution. For layer tests, read the complete muted stack for each step. Several layers can interact.
3. Keep the intentional mixed tooth-root and gum contacts and the internal optical assembly separate. The old diagnostic returned a filtered total and an unfiltered pair list. This made a cheek contact look like an upper lip error. New site, extent and gaze analysis uses filtered pairs throughout. A second fit test is still needed for excluded interfaces. Shared vertices are excluded. Strain and visible seal tests are essential.
4. The native index refits a bounding volume hierarchy for each pose or linear interval. It uses separating axes recursively through a linear sweep. Any unresolved interval at the subdivision limit counts as possible contact. A clear interval says nothing about an arbitrary nonlinear driver between sampled poses. Live tessellation is checked at the sampled frames only. Both endpoints and the actual rendered or exported arrangement still need review.
5. The dense query matched Blender's overlap pairs on both dynamic smile and open vowel patches at levels one, three and four. On a 1,386,942 triangle patch the repeated query took 0.428 s versus 1.149 s in Blender on the same posed mesh. Tree build and mesh evaluation are additional. Independent random traversal, deliberate mid-interval crossing, ancestry, invalid indices, ignored contacts, idempotent close and pair buffer growth are in `tests/test_contact_sites.py`.

## Measurements and failed remedies

The first ten-action check took 61.68 s. Four of 50 action and level pairs failed. At level one the smiling right inner cheek had two crossings in fixed topology and zero live. At levels three and four, the brow had 27 and 177 fixed pairs respectively, 27 and 176 live. The latter vanished with the measured height layer disabled. The cage blink had four live outer-eye crossings and zero fixed. The rest of the eye assembly, gums and teeth did not cause these failures. A new gaze grid caught the live defect on 14 of 70 neutral closure samples at the cage, including all seven gaze endpoints.

The first repair, `stable1`, smoothed lining movement on the two affected parent quads and reduced the height multiplier at 74 of 1,480 active controls. The left outer eyelid needed a maximum movement of 0.0241 mm, driven by the same side's blink. All 50 static pairs cleared on reload. All three 209-sample fixed speech grids cleared. [Seven detail readings worsened](http://127.0.0.1:5301/?study=keptfolds&case=smile%2Ffront&plate=detail&region=lid.L), including the left frontal lid from 8.11° to 9.02°. On the 130-frame performed passage, the first subdivision had seven possible crossings approaching frame 51, just after the smile. The next level had two actual pairs at frame 51 and two suspect intervals. Local loss of tangent length preceded a total fold. Reject this repair.

`stable2` uses the same keyed lid repair. For each connected pinch, fit a proper rotation from rest to the surrounding moving tissue. Mix some of that transported shape back into the lining and reject corrections that still compress the target below the local floor. The measured cheek change peaked at 1.13 mm. For wrinkle failures that disappear with relief disabled, filter the displacement direction in the affected patch, keeping heights and muscle controls. The editable Geometry Nodes group varies the number of neighbour passes with the face count. This preserves a similar physical radius as resolution changes. On the full patch at level four, zero, two, ten and fourteen diffusion passes produced 176, 82, 13 and zero live crossings. The final group uses a local attribute, with a ceiling of twenty steps at level four. Re-evaluation is mandatory. Some contacts require modeling a different structure instead.

The second build took 56.31 s including a fresh reload. Maximum discrepancy at the cage was zero at the tested poses. Both layouts cleared all 50 static cases. All 489 measurable fine detail rows stayed inside the original comparison tolerance. The 337 unmeasured remain unknown. The left brow went from 3.62° to 4.48° in the failed test and recovered to 3.57°. The right oblique outer eye stayed at 3.00°. All 880 cage gaze combinations cleared both layouts, rigid rotation and the optical seal test. The crow's feet still look too soft. This is a geometric safety improvement on one development asset. It does not prove a correct expression, tissue behavior, or transfer.

Over frames 49 through 54, the shortest local length in the two right lining quads retained 1.67% at level two in the original, 0.08% after smoothing and 17.80% with the transported patch. At level four the same comparison was 2.24%, 0.37% and 16.25%. These are extreme singular values, not the thickness of the cheek or the length of a whole muscle. The completed run on the second treatment cleared all 130 frames and 129 linear sweeps at each of levels zero through four, 650 frames and 645 sweeps in 1,206.23 seconds. Three checks in the earlier smoothing-only run failed. The expanded gaze suite passed 880 eye pose combinations at each of levels zero through two, including under both triangulations. See the [reopened clip](../../.cache/review101/actstable22/orbit.mp4). These results belong to `stable2`. Every new geometry layer requires a new pass.

## Offline replay

Use the [study environment](README.md#reproduce-the-first-comparison), the cached master and fresh labels. No provider calls or extra spend. The older acquisition receipts and input restrictions still apply.

```sh
$p -m unittest tests/test_contact_sites.py tests/test_eye_clearance.py tests/test_labial_motion.py
$p $s/resolution.py liptrace12 fineold --ablate --actions rest smile aa sad oo ee bite labial blink seal
$p $s/stability.py liptrace12 trialdamp --damp
$p $s/stability.py liptrace12 trialturn
$p $s/resolution.py trialturn finenew --ablate --actions rest smile aa sad oo ee bite labial blink seal --gate
$p $s/history.py publish fineclear finenew --before fineold --gate
$p $s/intervals.py trialturn sweepfine --levels 1 0 2 3 4 --gate
$p $s/compression.py trialturn closefine fineold lining.R --start 49 --end 55 --levels 0 1 2 3 4
$p $s/passage.py trialturn reviewturn --level 2 --size 600
$p $s/detail_probe.py liptrace12 preskin --actions smile
$p $s/detail_probe.py trialturn postskin --actions smile
$p $s/history.py publish skintest postskin --before preskin --gate
for i in 0 1 2
do
  $p $s/gaze_matrix.py trialturn gaze$i --level $i
  $p $s/gaze_matrix.py trialturn far$i --level $i --extreme
done
```

Run the same motion and compression commands against the original and the damped baseline. Call the compression outputs `rawfine` and `dampedfine` respectively, then run `$p $s/collapse_plot.py lengths rawfine dampedfine closefine --titles Original Smoothing Transport`. Keep `fineold` as the locator so the measured material is identical. `intervals.py` writes all frame controls, site details, diagonal changes, visible and hidden regions, and a summary by resolution. The end frame is exclusive. `compression.py` uses the locator from an earlier failure and refuses to transfer the face indices across a different neutral asset. It reports the minimum and maximum tangent stretch and area ratios on that exact patch. A ratio of 0.02 means that in one principal direction only 2% of the original length remains. Never rank subjects by raw triangle counts across different tessellations.
