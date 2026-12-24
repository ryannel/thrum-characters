---
name: thrum-motion-inspection
description: Detect regional shape and motion regressions in Thrum characters. Use when comparing a reference pose with a sculpt, tracing lost expression or whole-body movement, evaluating a rig change across characters, or preparing a transfer test.
---

# Thrum motion inspection

A pose can clear every collision check while the wrong tooth shows, a cheek stays still or the foot slides. Start from the approved rest and action pair, then locate the earliest disagreement among image evidence, fitted movement, editable master and exported playback.

## Establish the comparison

Use the [inspection study](../../../proof/101-alignment/README.md) for the offline commands, report schema and private paths. A fast first check on the supplied study uses `expression.py --master vd8a --label fresh1 --actions smile --views right45` in that environment. Pick a fresh label. Compare both stages under the same cameras, controls or intended gesture, motion sample times and measurement code. Publish with `history.py publish name candidate --before baseline --gate`. Exit 2 means the comparison was recorded and identified a regression or lost coverage. Use Across views to find regional outliers and lost coverage. Select a cell to filter the table and share the resulting local URL. Check the report for rejected observations, including when a region has disappeared from view.

A signed normal change, a change in depth along a camera ray and the movement of an identifiable piece of skin answer different questions. Compare them to the same quantities on the **reloaded** geometry. Read the direction, coverage, noise and the worst area as well as the average. A missing track, a weak field, an occlusion or a drifting camera cannot certify stillness. Verify the effect in another view and with light from the opposite side. Check fine lines and material detail separately with [surface review](../thrum-surface-review/SKILL.md).

## Use the specialist checks

* [Mouth visibility](../../../proof/101-alignment/ORAL.md) compares the pixels belonging to each arch, tongue, opening and lip band against the material IDs of the deformed geometry. Run `mouth.py vd8a fresh2 --actions smile aa` with that study's environment and a fresh label. Compare both profiles and the two obliques with the frontal opening. Inspect weak classifications in the original pixels. A large area of dark mouth is ambiguous. A missing tongue with a strong source is a failure even if its centre cannot be scored. For missing enamel or tongue, use [the hidden layers](../../../proof/101-alignment/MANDIBLE.md). A blocked ray hits the expected object behind another surface. An absent projection can come from object placement, lens error or inconsistent source views. Pair the measurements with the oral contact sweep through the transitions.
* [Whole-body motion](../../../proof/101-alignment/BODY.md) starts with `pose101.py vd8a name`. Compare joint and angle misses before scoring soft tissue. Pass the same placement ledger to both runs of `joint_surface.py`. Check the outline in mm, changes of normals and depth, the removed tilt, and the detector disagreement. A pose mismatch in one arm can coexist with usable legs. A disconnected object or unreliable backdrop in the intake check holds the whole frame. Inspect what the foreground estimator discarded too. A detector returning the expected joint count cannot exclude an extra limb. Cross-check at least one other bearing and read the earlier pose, contact and volume data before attributing a difference to a muscle. Clothing can contribute to the signal.
* [Volume and motion](../../../proof/101-alignment/VOLUME.md) reports additive changes across the skin, including the legs and torso. Run `ablation.py vd8a fresh3` on a copy opened in memory. Treat the signed volume of intersecting geometry as suspect. Measure the effect of skinning and corrective shapes separately. Verify the whole clip and re-import before proposing an asset.

## Follow the whole action

For a smile trace the corner, arch, lower cheek, fold, upper cheek, lower lid, temple, brow and forehead, then the chin and neck. Look for an area staying still or moving in the wrong direction even if the opening matches. Use [face review](../thrum-face-review/SKILL.md) for oral and ocular ambiguities. For a bend track pelvis, spine, knees, ankles, planted feet and balance together. For a reach include the clavicle, shoulder blade region, torso and opposite support. Compare the same action with the proposed mechanism enabled and disabled if the cause is uncertain. A named muscle or bone in a file does not establish that it moves the skin.

Report the actor, action, frame or camera and region, the command and observed result, a comparison image, and what remains inferred. Keep the tags for seen cameras, reserved cameras and held-out people distinct. Freeze the method and thresholds before loading a held-out test. Record failures against that frozen version before making any further changes.
