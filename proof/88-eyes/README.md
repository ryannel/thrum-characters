# 88 · Blink, aim and re-export

[Motion viewer](http://127.0.0.1:5288/?asset=packed&person=arun&room) · [Control](http://127.0.0.1:5288/?person=arun&room). The room parameter adds two generated HDR softboxes to the whole scene. The key moves. The same setup lights both versions.

**Question.** Can we improve eyelid closure and add editable gaze to the clothed study 84 rigs, carry the study 85 profile through a subdivided Blender export and still retain contact in Three.js? Development set is Mara, Ivar, Orla, Arun and Ren. Freeze this code before Sanaa and Lev. Hold out people per experiment. The repository has older work on all seven.

[High-quality eye capture](https://studios.disneyresearch.com/2014/11/19/high-quality-capture-of-eyes/) and [Khademi et al.](https://openaccess.thecvf.com/content/WACV2026/papers/Khademi_Reconstructing_Realistic_and_Relightable_Eyes_WACV_2026_paper.pdf) motivate separate eye geometry, anatomy and reflectance. The portable approximation uses polar rings, sampled iris pigment, four gaze keys over a normalized ellipsoid, interpolated normal deltas and standard dielectric roughness. There is no separate refracting cornea or tear film. The saccade follows the programmed camera approximately. Independent eye tracking still needs a measured axis and convergence solve. The proposed blink shares a fitted lid contact curve, lifts exterior neighbours over the globe at rest and closure, closes quickly and releases more slowly.

## Failures found during development

- The matched arcs alone made penetration worse. Static 6.31 s tests showed up to 23.766 mm² visible on Ivar and 21.578 on Arun in front view. The exterior clearance pass removed the exposure. Also corrected a visible lower lid perforation in the open pose.
- Subdivision was previously lost during Blender publication. Evaluate a temporary unskinned copy once per key, restore the weights and action slots and publish it. The original packed quad cage, reversible wardrobe mask and editable controls stay intact. Blender truncates to four influences on publication. Local thumbnail-cache writes were blocked by the sandbox. Saving, reopening and checking the actual files succeeded.
- The unguarded profile pulled Arun's under-eye skin through the globe. A first, two-sided depth test measured 73.609 mm² vs zero with Profile disabled in the loader. On Orla it measured 0.219. Protecting the complete socket with an elliptical falloff restored closure. Final measurements use front-facing triangles and actual interpolated Three.js vertex positions, including skinning. The early analytic occlusion.py test only inspects the direct rest-frame morphs.
- On the five development rigs the worst study 84 blink peak was 7.516 mm². The new direct and reopened files had zero visible globe samples at the four tested peaks from all three angles at 8 pixels/mm. This tests occlusion only. Dark streaks still show at some contact edges. The whites are too even, the irises read flat and the two eyes pick up different highlights. Do not equate complete occlusion with correct lid contact or a lifelike gaze.

## Reproduce locally in bash

Use the study 84 portrait inputs, local landmarks, study 85 left.npy and the same research-only provenance. No paid calls. Direct build about 2.2 s, packed Blender master plus export 4.4–5.2 s, three-file sampled playback about 3 s per person. Never publish subject data with this code.

```sh
export THRUM_OFFLINE=1
people="mara ivar orla arun ren"
.venv/bin/python -m unittest tests/test_take_eyes.py tests/test_take.py
.venv/bin/python proof/88-eyes/build.py $people
.venv/bin/python proof/88-eyes/publish.py eyes88 $people
STUDY=88 node proof/84-take/check.mjs $people
.venv/bin/python proof/88-eyes/playback.py eyes88 $people
.venv/bin/python proof/88-eyes/view.py
# Separate shell, same people variable
ASSETS="take packed" .venv/bin/python proof/88-eyes/review.py $people
```

Files under .cache/eyes88/NAME include take.glb, take.blend, roundtrip.glb, take-packed.jpg, playback.json and audit.json. For playback compare the first four times for closure and the last four for open/transition. Check frontal open area for gross narrowing in addition to the closure score. Time samples and angle pairs are in the file. Compare the three views with the physical eye area projected into the head frame. Check continuity between samples visually. For the holdout pass replace the list with "sanaa lev" and change nothing else.
