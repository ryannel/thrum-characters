# 67 · Five neutral heads without Tripo

[Open the local study](http://127.0.0.1:5197/) · [Four angles per person](turns.jpg) · [Isolation record](isolation.json) · [GLB validation](validation.json) · [Preceding fit experiment](../66-template-fit/README.md)

![Viewer frames of Orla, Arun, Ivar, Mara and Ren](cast.jpg)

**Static research previews only.** The five GLBs use MakeHuman HM08, pre-Studio references and Nano Banana depth and normals. They are separate from the published cast. Skin colour includes lighting in the source images. Eyes and lips are closed mesh openings with photographic detail. The eyes appear open but do not move. Hair is a textured surface, and beard colour is projected onto the head. There are no separate strands, teeth, tongue, expression controls or animation. No release or open licence is implied.

## What was measured

* [The capture checks](capture.py) verify the original frontal source, four-view turnaround, frontal mask, depth, normals and isolated hair captures against their input and output hashes. [The replay](isolated.py) splits the sheet again and runs in a temporary project. Its input list excludes Studio sculpts, retextures, hair volumes, guided scans, fitted identities, derived motion priors and published GLBs.
* [The fit](head.py) uses the frontal landmark correspondences, depth calibration and normal equations from study 66. Both side outlines constrain projection. Their agreement is correlated. Dark areas below the nose get less authority over the shape. The skull length comes from a profile. No profile is held out here. All four original colour directions contribute to the surface, with high-resolution frontal projection over the eyes and mouth.
* [Hair](locks.py) uses the four isolated colour views. Each camera contributes relative depth relief and a local slope correction from its normal field. The coarse envelope is inferred. The field responses in each report describe contributions to the solver and do not measure reconstruction accuracy.
* The ten buttons move the camera around one reconstruction. Only front, both sides and rear are original colour directions. Only the front has a clean facial depth and normal pair. Existing side scans were conditioned on Studio renders. The six missing maps per person are listed in the individual reports. An automatic approval check blocked the first six paid outputs for Orla before upload. No paid calls completed. The mapping plan is separate from the solver. Additional face fields will require camera registration, visibility checks and solver integration before they can improve these models.

## Review

| Character | Local model | Observations |
| --- | --- | --- |
| Orla | [GLB](orla/head.glb) · [Report](orla/report.json) | Freckles and eyes read well from the front. The bob opens at the temple and forms a hard curl at the cheek. |
| Arun | [GLB](arun/head.glb) · [Report](arun/report.json) | The profile carries the nose projection. Moustache and beard lack their own volume. Inspect the ear edges. |
| Ivar | [GLB](ivar/head.glb) · [Report](ivar/report.json) | Forehead detail survives. Grey temples and the nape show the join to the hair shell. |
| Mara | [GLB](mara/head.glb) · [Report](mara/report.json) | Front colouring is distinct. The curls have rigid, broken edges near the ears. |
| Ren | [GLB](ren/head.glb) · [Report](ren/report.json) | The tied style is visible in the texture. The rear knot needs separate geometry. |

All five embedded GLBs passed the Khronos validator with zero errors and warnings. The two informational entries per file concern texture dimensions. Local Chrome loaded each model, cycled all ten camera buttons and switched hair, lit, colour and clay modes. The isolation report compares against development versions from before the last hair change. Orla matched directly. After rebuilding Arun with the same final code, the SHA-256 also matched the isolated run. The other three have no same-version repeatability claim.

## Next camera experiment

Use the approved portrait as the identity anchor. Keep the four-direction sheet for continuity and acquire individual close frames at 45°, 135°, 225° and 315° plus cameras at about +30° and −30° elevation. Keep the head still and the expression neutral. Use the same lens, crop margins and light. Include the crown, neck, ears and under-jaw area. Check eye spacing, roll, hair coverage and expression before requesting maps. Keep one independently captured oblique frame outside both fitting and texture generation.

First compare the existing four directions against a pair of obliques and the high and low views on one subject. For each accepted training frame measure depth and normals on the exact colour pixels. Fit per-camera scale and offset for relative depth, check normal signs, and test whether the added views improve the held outline, ear position, nose, jaw and texture joins. Only then extend to the full eight-angle ring or the remaining cast. Treat hair coverage separately from skin.

## Reproduce locally

The original local source files, Python environment, Three.js and validator are required. Generated GLBs remain local. The isolated build writes only study outputs after validation. The capture command below plans missing maps and makes local panels without submitting jobs.

~~~sh
THRUM_OFFLINE=1 .venv/bin/python proof/67-direct/capture.py orla arun ivar mara ren
THRUM_OFFLINE=1 .venv/bin/python proof/67-direct/isolated.py orla arun ivar mara ren
THRUM_OFFLINE=1 .venv/bin/python proof/67-direct/check.py
.venv/bin/python proof/67-direct/serve.py
~~~

With the server running, use a second terminal for the Chrome smoke test.

~~~sh
.venv/bin/python proof/67-direct/review.py
~~~
