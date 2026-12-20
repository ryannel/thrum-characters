# Character portability and Thrum feature requests

Companion to the [character production plan](playable-character.md). This is a delivery plan. The new full-body kit has yet to be tested in any target.

## What we support and when

| Target | Responsibility | First evidence to collect |
| --- | --- | --- |
| **Thrum** | First-class native target from the first moving sample. Deliver the animation sources its asset cooker accepts, plus the shared GLB. | Cook a small human rig and compare rest, chair rise, two planted steps and gaze. Record the engine revision and any missing controls on every milestone. |
| **Three.js** | Everyday demo, review and distribution through a browser. | Play the plain GLB and the enhanced version side by side from a local bundle. |
| **Godot** | Early independent engine import and retargeting check. | Import the identical GLB in a clean project, play it, change a shape and transfer a different walk. |
| **Unity** | Required delivery profile. Account for its rig and material conventions during authoring. | Prepare the export and import notes. Editor installation and practical validation are deferred. |
| **Unreal Engine** | Required delivery profile. Preserve skeletal mesh, morph and modular outfit support. | Prepare the export and import notes. Editor installation and practical validation are deferred. |
| Other tools | Allow a recipient to use the standard files without our viewer or a Thrum installation. | Supply a standalone dressed GLB, editable source, named parts, ordinary textures and a documented skeleton. Announce only tested combinations. |

The initial proof can proceed with Three.js, native Thrum and Godot. A missing capability in Thrum leaves that feature open and visible on the roadmap. It need not block evidence collection elsewhere. Unity and Unreal remain on the completion checklist even if previews ship first.

## One source and a small common test

Start with the same authoring revision, outfit, groom, reference poses, cameras and timeline for every target. Produce all variants directly from that source. Record export settings and hashes. A repair made in an editor should become a reproducible preset or an upstream authoring fix.

- **Skeleton.** Give joints stable identities, parent order, local rest transforms, inverse binds, axis conventions, units, root and pelvis roles, hand sockets, sole markers and retarget chains. Keep the animator's controls in the editable rig. Export the deformation joints and evaluated clips. Record lost weight and visible error if a target needs fewer joint influences.
- **Shape controls.** Describe each control's name, neutral value, range, side, affected meshes and corrective relationships. Include jaw ownership, blink, smile, speech, one body change and the matching sleeve change. Export a ready-to-play clip and the information needed to author another. Check that a baked correction is applied only once.
- **Materials and modules.** Supply ordinary base colour, tangent normals, roughness, metallic and alpha data with channel packing, colour space and texture conventions. Include hair cards, a skinned outfit and fully mapped skin. Describe attachment bindings, covered regions, garment sizes, level-of-detail pairings and optional shader or simulation inputs separately. A recipient can use the basic look without interpreting custom attributes.
- **Motion.** Ship in-place and root-motion versions, with the intended world path, heading, contact intervals, audio timing and camera cuts or continuous camera path recorded separately. Test that horizontal movement is applied once. Preserve vertical movement of the pelvis during the chair rise.

Start with a short sample containing a body, a moving face, one removable sleeve and a hair card. Compare the seated pose, last hand contact, first planted step, blink, closed lips on “m”, smile peak and return to rest. Scrub backwards and reload halfway through. Change the sleeve and an expression while paused. Then use the [complete shot and performance tests](playable-character.md#performance-and-contact-tests) for the assembled character.

## Thrum as a first-class target

Reviewed [Thrum at `6d07d30d`](https://github.com/ryannel/Thrum/tree/6d07d30da917dbeaa73112fddc61fac7c9ef37ec) on 20 December 2026. This is a source review. Recheck the target revision before filing requests.

**What to reuse.** The [clearing example](https://github.com/ryannel/Thrum/blob/6d07d30da917dbeaa73112fddc61fac7c9ef37ec/examples/clearing/README.md) already includes a two-legged walker, stance changes and foot placement. The [locomotion importer](https://github.com/ryannel/Thrum/blob/6d07d30da917dbeaa73112fddc61fac7c9ef37ec/crates/thrum-cook/src/locomotion.rs) describes gaits, activities, contacts, bending and look chains. Use those capabilities as the starting point for the human asset test. Keep character creation here and engine changes in [Thrum](https://github.com/ryannel/Thrum).

**What to export.** The [mesh importer](https://github.com/ryannel/Thrum/blob/6d07d30da917dbeaa73112fddc61fac7c9ef37ec/crates/thrum-cook/src/mesh.rs) flattens glTF scenes to static geometry. The [cooker](https://github.com/ryannel/Thrum/blob/6d07d30da917dbeaa73112fddc61fac7c9ef37ec/crates/thrum-cook/src/cooker.rs) sends animation sources down a separate path. Plan a character-side exporter for the following native inputs.

| Input | Authoring decision | Acceptance check |
| --- | --- | --- |
| `.thanim` | Map the export skeleton, skin and sampled in-place clip to the [animation source format](https://github.com/ryannel/Thrum/blob/6d07d30da917dbeaa73112fddc61fac7c9ef37ec/crates/thrum-cook/src/animation.rs). Use parent-first joint order, four weight slots per vertex and the [current 256-joint limit](https://github.com/ryannel/Thrum/blob/6d07d30da917dbeaa73112fddc61fac7c9ef37ec/crates/thrum-asset/src/animation.rs). | Compare bind pose and posed vertices after cooking. Report pruning at shoulders, knuckles and jaw. Flag a rig that exceeds the limit before export. |
| Matching `.thloco` | Map the walk, stance, rise activity, foot contacts and head look chain. Respect the [in-place root checks](https://github.com/ryannel/Thrum/blob/6d07d30da917dbeaa73112fddc61fac7c9ef37ec/crates/thrum-asset/src/animation.rs#L379-L407) for local +X forward and Y up. Supply travel and heading to the host separately. | First compare sampled poses with playback controls held fixed. Then compare contact and gaze during host-driven movement. Record any deliberate foot or neck adjustments separately. |

Compare the native Mac run first, then the WebGPU route where available. Keep the same character revision visible in both reports. If a target cannot represent a feature, include the best supported sample and label the loss. A joint-only walk can pass the skeletal test while the dialogue test stays open.

## Draft requests for the Thrum repository

These are local drafts. Before submitting to [Thrum issues](https://github.com/ryannel/Thrum/issues), check the latest code and existing requests. Attach the smallest redistributable example, expected frames, actual result or source limitation, engine revision and a reproduction command. Keep private captures out of issues. Close each request against the original sample.

### 1. Support named shape animation on skinned meshes

**Needed for the first dialogue close-up.** The reviewed animation source admits joint transforms and skin weights but has no channel for vertex shape deltas or their animated weights. The [engine animation design](https://github.com/ryannel/Thrum/blob/6d07d30da917dbeaa73112fddc61fac7c9ef37ec/docs/plans/ANIMATION/DESIGN.md) places facial animation outside that work.

Allow a character to play and override independent shape weights while the skeleton moves. Demonstrate a blink, lip closure and asymmetric smile during a head turn, plus a matched arm and sleeve change. Compare deformed positions and normals at rest, halfway and at full weight. Check shadows, culling and return to neutral. Until supported, deliver the skeletal example and fitted body variants and show the full facial performance in the GLB reference.

### 2. Share a character pose across swappable skinned parts

**Verify before filing.** The reviewed [skinned placement code](https://github.com/ryannel/Thrum/blob/6d07d30da917dbeaa73112fddc61fac7c9ef37ec/crates/thrum-asset-gpu/src/skin.rs) describes a skin and its pose source. Test whether existing APIs can keep multiple independently materialled parts on the same evaluated pose through foot placement, a head turn and a detail transition.

If the parts diverge, request a way to bind body, jacket and hair to one actor and replace a compatible part without restarting the motion. Compare joint transforms and cuff, neck and hairline contacts on the swap frame. Reject incompatible bindings clearly. Offer preassembled outfit variants in the meantime.

### 3. Drive expression materials from animation controls

**Verify after the first face import.** Compare a portable skin material with the [existing eye, blink and wrinkle behaviour](faces.md) under a moving light. If the necessary inputs cannot be driven per actor, request animated material parameters synchronised with the pose. Two actors sharing a material must be able to blink independently, seek and return to rest without leaking values between instances. Keep ordinary skin maps and geometric folds as the basic look.

### 4. Consume optional cloth and groom motion inputs

**Investigate after stable skinned clothing.** Use a coat hem and lock of hair over the shoulder to determine which host features are missing. Request only the demonstrated gaps in attachment, collision or secondary motion. The example must remain usable with simulation off, recover after a seek and settle after an abrupt stop. Supply skinned versions and offline corrections irrespective of the engine's solver choice.

## Easy demos and independent imports

**Three.js.** Reuse the [existing viewer](../web/studio.js) and its [Vite setup](../package.json). Aim for one documented launch command after dependencies are installed and a static demo folder that can be served locally without generation services, private caches or editor installs. Include a permitted sample and local audio. Let a user play, pause, scrub, switch camera, outfit and hair, and reset the character.

Provide a plain mode using [GLTFLoader](https://threejs.org/docs/pages/GLTFLoader.html) and [AnimationMixer](https://threejs.org/docs/pages/AnimationMixer.html) with the GLB alone for character playback. A second mode enables the viewer's extra maps, control logic and hair motion. Switching modes at a fixed frame should expose any reliance on those extras. Check the static bundle from an empty browser cache with no external requests.

**Godot.** Use a clean project and the [standard GLB import](https://docs.godotengine.org/en/stable/tutorials/assets_pipeline/importing_3d_scenes/available_formats.html). Play the original animation before retargeting. Then provide a [BoneMap and humanoid profile](https://docs.godotengine.org/en/stable/tutorials/assets_pipeline/retargeting_3d_skeletons.html) and compare the second walk. Check hip height, feet, A-pose conversion, finger chains, retained face tracks, material transparency and sleeve binding. Save the import settings and reopen the project. Separate importer changes from retargeting errors.

## Required editor checks deferred

Prepare the FBX variants, separate texture maps, skeleton mapping, clip list and expected control values during export work. Check file contents and round-trip them through an independent reader when practical. Keep editor validation marked **untested** until the corresponding [roadmap item](roadmap.md#phase-10-portable-character-delivery) is complete. No Unity or Unreal installation is needed for the initial milestones.

- **Unity.** Import in a clean project. Compare the [Generic and Humanoid rig settings](https://docs.unity3d.com/6000.0/Documentation/Manual/FBXImporter-Rig.html), root node, Avatar mapping and rest pose. Check [Import BlendShapes](https://docs.unity3d.com/6000.0/Documentation/Manual/FBXImporter-Model.html), normals, weight ranges and animated facial tracks. Rebind a jacket, change a line and retarget a walk. Save the tested editor version, render pipeline and import preset.
- **Unreal Engine.** Import a skeletal mesh and animation with [morph targets enabled](https://dev.epicgames.com/documentation/en-us/unreal-engine/fbx-morph-target-pipeline-in-unreal-engine). Check the exporter against Epic's documented FBX 2020.2 pipeline. Verify scale, root, naming, curves and [IK retarget chains](https://dev.epicgames.com/documentation/en-us/unreal-engine/ik-rig-animation-retargeting-in-unreal-engine). Compare [modular assembly choices](https://dev.epicgames.com/documentation/unreal-engine/working-with-modular-characters-in-unreal-engine?lang=en-US) for preservation of morphs. Replay the same changed line, jacket and walk. Save the tested version and import preset.

## Evidence for each release

Keep one record per target, version, asset hash and feature. Use **works on import**, **requires setup**, **unsupported** or **untested**. A documentation review can inform a preset. Only a run in the receiving tool establishes practical support.

| Feature | Evidence to keep |
| --- | --- |
| Identity and deformation | Matched silhouettes, lid and lip boundaries, skin and joint samples, worst discrepancy and frame |
| Acting and contact | Audio offset, lip seals, eye convergence, foot and palm drift, contact and release frames |
| Customisation | Reversible outfit and hair swaps, body and sleeve controls at intermediate weights, saved and restored state |
| Appearance and cost | Plain and enhanced views, detail transitions, texture and mesh memory, draw calls, frame timing and hardware |
| Independent use | A second animator's clean import, changed line, new walk and outfit using only the supplied kit and documented setup |

Tie failures to the affected target and feature. Fix bad source data in the character kit. Put engine-specific conversions in the export profile. Send reproducible missing engine capabilities to Thrum as feature requests. Keep the reference assets and earlier validated exports available for regression checks.
