---
name: thrum-surface-review
description: Trace missing or implausible human surface detail from native references through the editable sculpt, moving skin and the exported asset in Thrum. Use for realism reviews of wrinkles, anatomy, tissue motion, joint folds, contact and regional skin detail.
---

# Thrum surface review

Read `vision.md` first. Review a person at the intended camera distance, then magnify specific regions. An attractive thumbnail and a clean collision count can both hide missing structures. Identify **the earliest stage at which each important feature disappears or changes character**.

## Trace each feature

1. **Check the source at native resolution.** Pair the approved source with its direct edit. Confirm lineage, crop coordinates, camera, scale and expression. Open actual pixel crops, including both sides of the body. A sheet is an index. Check how many pixels span the feature before trusting a model to estimate it. Record the first unsupported surface. A generated side view can invent a convincing new line or change the bite.
2. **Follow the same patch.** Compare full-size RGB, geometric evidence, material chart, sampled displacement and clay. Lock framing and exposure. Examine the actual vertices with the disputed layer off, on, then off again. If a guide is strong and the skin is blank, check registration, visibility, filtering, subdivision, sampling density, driver values and layer order. Inspect projected pixel spacing and edge spacing *across* the crease. If the photo already lost it, revisit the original before changing the solver.
3. **Separate geometry and appearance.** Render untextured matte clay with normal, bump, pigment and occlusion textures disconnected. Reverse a grazing light without moving the camera. Also turn to an unfamiliar angle. Relief should change the local slope and shadow. Compare with bump alone, then the final material. Pigmentation should stay registered when the light reverses. A convincing painted crease can become a doubled shadow in motion. Keep measured location, estimated depth, procedural texture and intentional styling distinct.
4. **Watch the skin travel.** Scrub neutral → onset → compression → release → neutral plus a simultaneous neighbouring action. Play at speed and step through contact. Use the same lighting with motion first, then move the light independently. Track anatomy and nearby skin separately. Look for sliding UVs, folds that switch on all at once, frozen dimples, inflated joints, hollow bends and ridges that persist on stretched skin. Check whether region-specific strength and line direction reflect the observed compression. Compare matched frames after returning to rest.
5. **Reopen the saved master and export independently.** Check actual evaluated positions and channel weights, patches at each intended distance, LOD transitions and held-out combinations. A packed greyscale height map passed as a tangent-space normal map is a failure even if import succeeds. Rent nothing for replay. Use local caches and preserve earlier captures and baselines.

For study 100, follow [the inspection commands](../../../proof/100-cast/INSPECTION.md) if those caches are present. For older subjects use the appropriate study's own receipt, camera and viewer. Missing evidence is a limit to the claim. Do not silently substitute another character.

## Decide what matters in motion

Review from head to sole. Prioritise breaks in silhouette, contact, tissue support and identity before fine relief. Choose poses that expose the mechanics. These are inspection prompts, never a request to emboss every possible feature on every person.

| Region | Test and failure to look for |
|---|---|
| Eyelids, temples, forehead | Blink during a smile, squint, lift and knit brows. Inspect both outer corners, lower-lid bags, tear line and inner corner under reverse light. A fixed dark slit, parallel scratches, or wrinkles on only the shadowed side require investigation. |
| Lips, cheek, jaw, throat | Seal, purse, open and smile, then turn and look up. Check lip roll over the arches, cheek pads, chin bunching, folds at the nose, jaw angle and neck skin. Inspect the tendons separately from skin that slides over them. Use `thrum-face-review` for likeness and oral checks. |
| Ear, clavicle, shoulder blade and armpit | Turn, shrug, reach and lower. Check cartilage rims and lobes, clavicle projection, migrating shoulder blade, deltoid contour and both borders of the armpit. Watch for a pinched hole or a crease fixed in world space. |
| Torso, waist, pelvis | Breathe, bend and twist. Compare rib and abdominal volume, navel rim, flank folds, chest support and soft tissue against the moving rib cage. Check for baked garment edges and implausible symmetry. |
| Elbow, wrist and hand | Compare a straight arm, deep flexion, pronation and fist. Follow the olecranon, loose posterior folds in extension, inner compression in flexion, wrist cords, finger webs, knuckle pads, palm creases and fingertip flattening. Inspect nail beds, side walls, proximal folds, cuticles and free edges from a low oblique angle. |
| Hip, seat, thigh and knee | Transfer weight, sit, stand and squat. Check changing soft-tissue fullness, the boundary under the seat, tendon insertions, patellar tracking, the fold behind the knee and the thinning front skin as it flexes. Compare any cellulite under loading and release. Broad tethered depressions should vary with anatomy and tension. Avoid tiled noise or adding dimples without evidence. |
| Ankle and foot | Load one foot, roll onto toes and lift. Check ankle bone heights, heel cord and its hollows, arch and heel-pad flattening, toe pads, nail folds, sole creases and contacts with the floor. Distinguish planted pressure from foot sliding. |
| Local character across regions | Check pore size variation, fine lines, scars, age and asymmetry against approved features. Separate colour-only freckles, veins and marks from depressions, raised scars and visible vessel relief. Include less exposed surfaces and boundaries between skin types. |

## Keep the evidence useful

For each material failure give a location and side, camera and frame, which source still supports it, the first stage that fails, and a reproducible comparison. Report **visible**, **inferred**, **missing** or **untested** by feature, separately for the master and the runtime asset. Name a test that could falsify the proposed fix. Keep private observations, crops, receipts and clips out of git. A new method earns a transfer claim only after freezing and checking previously unseen subjects without individual adjustments.
