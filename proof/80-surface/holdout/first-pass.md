# Two unseen heads exposed three failures

The [protocol](protocol.md) was in place before capture. The two original runs are failures. They stay in the study even if a later method succeeds. These two identities are now development cases.

## Inputs

* Sanaa is 68, with broad cheeks, hooded lids, deep skin folds, closely set ears and a full neck. [Portrait instructions](sanaa-portrait.txt), [skin check](../transfer/sanaa/137-skin.json) and [input hashes](../transfer/sanaa/137-clean-chain.json).
* Lev is 31, with a long, narrow jaw, a prominent bridge, a lean neck and ears that project from the head. [Portrait instructions](lev-portrait.txt), [skin check](../transfer/lev/137-skin.json) and [input hashes](../transfer/lev/137-clean-chain.json).

Each turntable used only its own portrait and seed 137. All ten views come from one accepted colour sheet per person. The hairless preparation is deterministic. The original, conditioned sheet and two generated fields are available from **Original sheet** in the viewer. Both low views hide the eyes. Do not try to transfer an eyelid state from that angle. The skin operation also weakens some small age lines. Lev retains a cooler area near the nape.

The first normal-map call for Lev returned HTTP 400. The retry kept the approved sheet and prompt. The [ledger](../map-receipts.json) counts the failed attempt separately. The six successful responses increased the recorded estimate by USD 2.41372. The study has three attempts without confirmed billing. The allowance was unchanged.

## Sanaa

The [first run](../checks/runs/holdout/sanaa-failed.txt) stopped on the saved observation cut. See the [loader regression](reload.md). With only that issue corrected [the retry](../checks/runs/holdout/sanaa-solid-failed.txt) reached the first solid conversion. The output was one closed surface with Euler characteristic 0 instead of 2. The check rejected it. Neither attempt produced a head suitable for comparison. Missing results are failures of the process and are never counted as zero error.

## Lev

The original ten-view export `bd785a2335f6e151` and its refinement `9ca1601af089410a` used versions `2703f6bc28d27975` and `4688001a46245d03` respectively. The [comparison](../checks/runs/holdout/lev/comparison.md) and native camera tables for the [first](../checks/runs/holdout/lev/parent/per-view.csv) and [refined](../checks/runs/holdout/lev/refined/per-view.csv) GLBs keep the same reference and limits. Both have zero complete views within tolerance.

I inspected all ten registered views of the refined export in the live viewer with paired depth, paired triangle normals and photo alongside clay. I checked the first ten-camera export separately at the front, back, both rear obliques, left three-quarter and underside. The URLs in the viewer can follow newer versions. The identifiers above tie these observations to specific meshes.

* **Front.** The eyes, tapering cheeks, slender nose and lip line remain recognisable. The carved side of the nose looks sharp. Lumps on the cheek and a pointed upper ear are visible. The centre of the neck opening rises into a deep notch where the source ends flat.
* **Left and right three-quarter.** The nose tip projects strongly. The near ear loses internal definition on the left. The right rim flattens at its top. The unsupported neck edge curls upward on both sides.
* **Profiles.** Both profiles place the tip higher than the source and draw the jaw forward. The shallow notch in the near upper ear persists. An extra raised crescent appears behind the ear on the left profile.
* **Left rear, back and right rear.** The left rear is the simplest reproduction. A curved ridge projects out of a smooth patch about halfway across the tile. The same defect is present on the parent. It grows after refinement and has a weaker counterpart on the right. The back shows bent neck ends and squared lower ear rims. In the left rear camera the largest change of slope on smooth source regions is 16.6° before refinement and 18.6° afterward. In the left profile it rises from 8.3° to 34.3°. A better view-wide score would not excuse this.
* **Crown.** Overall shape is close. Ear projection is unequal and the forehead loses the low crease.
* **Under jaw.** [Registered orientation](registration.csv) was −2.52°. This is a front view of the mesh beside an underside reference. At the original stage 87,430 of 2,143,750 pixel centres miss the mesh. The 1,349,439 missed interior subpixel rays in the gap inspector are a separate quantity. Only 25.89% of valid depths agree at the first stage and 24.68% after refinement. Refinement misses 85,260 pixel centres and puts 568,360 outside the source. Its median and 95th percentile absolute errors on shared pixels are 8.66 and 53.36 model mm. The median angular error is 38.13°. The pixel hit rate of 96.02% alone would be seriously misleading.

The left three-quarter side window improves from 20.9° to 18.2° median angular error. Lost curvature increases from 39.9° to 41.1°. At the top of that window the peak loss increases from 25.3° to 35.2°. This repeats the smoothing trade-off on the first five. Use [the complete side measurements](../checks/runs/holdout/lev/changes.csv) when comparing a later build.

