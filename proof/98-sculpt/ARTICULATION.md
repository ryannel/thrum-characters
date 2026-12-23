# Orla E · one connected performance cage

23 December 2026. Start with [the selected E turnaround](README.md) and [the registered body and hand crops](HANDS.md). The reference is closed-mouth. No smile or inner-mouth photographs of another design enter this branch. Hidden structures and performance states are anatomical and artistic estimates.

## What contributes to the head

The body fit put frontal landmarks a median 2.997 mm from the target on its sensor plane. A smooth warp of the entire connected cage reduced that number to 0.539 mm using the same measurements that drove the warp. The crop-specific camera fit moved it to 0.972 mm. This establishes where to look for relief. It cannot establish likeness. The E profile and obliques disagree about the nose, mouth and eyes. Tracking the cameras again while fitting surface shape changed which solution looked best. Keep the initial crop transforms fixed for the following comparison.

An anatomical control point pass is similar in intent to the landmark constraints in [Wrap](https://docs.faceform.com/Wrap/Nodes/Wrapping/Wrapping.html). Unlike a scan wrap, there is no trustworthy target surface. Estimate local rotations from observed surface normals, apply the shortest swing to the surrounding edges, and integrate 3D vector changes on the connected skin. Nearby surfaces get a common motion prior even across the cavity. Allow the contour to adjust by the actual camera Jacobian. Compare to the earlier scalar displacement solver and to a 512 TRELLIS.2 prediction from the E head. A through-hole let one nasal depth sample hit the opposite wall. Median filtering precedes the comparison.

| Generated front depth weight | Front median landmark residual after two subdivisions, mm | Mean of six median normal errors | Profile median normal errors, L / R |
|---|---:|---:|---:|
| 0 | 2.449 | 6.284° | 8.275° / 7.476° |
| 0.10 | 2.127 | 6.378° | 8.361° / 7.486° |
| 0.30 | 1.861 | 6.507° | 8.503° / 7.601° |

The generated surface helped the frontal landmarks. The profiles, surface errors and full views favoured zero direct depth weight here. Keep this branch as a challenger. The 2D landmark values can drift as local shape and aperture width change. These measurements precede eye and lip conditioning. They refer to three particular fits and six development views of one character.

## Mechanics and failures

1. Reuse the body cage's original 52 controls in the new rest frame. The first smile intersected at 170 triangle pairs on the second smoothed level. A shared displacement field across the two wet bands removed these crossings. Jaw closure uses the additive convention of `jawOpen` and `mouthClose`. Isolated support corrections are propagated through the rings, including the inner return.
2. Build two mobile ellipsoidal eyes with a shallow iris and round pupils. Estimate the aperture in the camera of the front crop. Compute the nearest point to the optical centre on each triangle of the scaled socket during the blink. Reserve space along the sweep. The first projected pass corrected the outside but left 37 intersections at rest. Distribute displacement separately to the two endpoints and preserve thickness across successive rings.
3. On the reloaded file an arm correction pulled the hidden eye tissue through itself. Pin rigid head vertices before and after integrating limb corrections. With the new socket this took the deep bend from 378 facial intersections and 401 globe contacts to zero at level two.
4. The inherited combined dental mesh crossed the tongue in 854 pairs at rest, and the mouth wall in 21. Replace it with 28 separately contoured crowns using [the existing parametric arches](../../pipeline/dentition.py) and [the proximal separation solver](../../pipeline/proximal.py). Shorten the invisible gingival return, seat the CC0 tongue and give the entire lower arch an actual rigid jaw bone. The editable file drives that bone from the standard jaw controls. The exported clip samples it independently. The larger swing reduced undue exposure of the lower gums. All 26 scripted jaw, lateral and tongue-path probes cleared the reference cage. Crown roots intentionally enter their supporting gums. Those interfaces are excluded from the BVH counts.
5. The first independent expression test was clean on 56 of 64 states at level one. Even a contact-free blink showed up to 16.36 mm² of eye and a resting mouth showed 23.40 mm² of teeth in a 9 pixel/mm orthographic probe. Roll adjacent strips into a staggered contact and check the subdivided limit. Constrain the thin nostril return and re-evaluate the globe after subdivision. `sealed2` had no measured intersections in the checked head region at levels 0, 1 or 2 in 52 controls and 12 combinations. Rest, closed smile and pucker showed no teeth. Tiny areas of exposed white remained at the lid corners, up to 0.21 mm². The raised-eye shape test exercises the tissue control. The take exercises actual eye-bone rotation. Arbitrary joint and expression combinations can still fail.

Inspect `combined/Orla-E.blend`, `body.jpg`, `poses.jpg`, `portrait.jpg`, `exercise2.jpg` and `motion.mp4` under the private study cache. The three-level Blender file contains 856,194 skin vertices, 55 bones, 52 facial controls and 12 driven limb correctives. It took 7.30 s to build and reopen. The second-level 145-frame rotating light test took 51.77 s with at least 49 pixels of clearance to the frame. The first-level GLB took 25.43 s. Khronos reported zero errors and zero warnings. Three.js read 55 joints in the browser. At frame 43 the worst sampled skin difference still reached 2.389 mm near the neck, while 95% were within 0.007 mm. The full 145-frame level-one BVH sweep then cleared the tested interfaces in 32.13 s. This does not certify deformation quality. A triangle reached 16.53 times its resting stretch at frame 44. Investigate the location and skin weights. Added provider cost US$0.

## Replay

Run the earlier [hand](HANDS.md) and [geometry](FUSION.md) steps first, then use the same offline environment. The two weighted trials are comparison controls. The original scalar alternative is `cranium.py`. No image generator, rental or downloaded scans are needed for this pass.

```sh
$p $s/likeness.py --source cap --label lenses
$p $s/controls.py
$p $s/facial_volume.py
$p $s/vector_head.py --label front0 --weight 0 --steps 11 --levels 2
$p $s/vector_head.py --label front10 --weight .1 --steps 11 --levels 2
$p $s/vector_head.py --label front30 --weight .3 --steps 11 --levels 2
$p $s/expression.py --label orbit3 --source front0 --guard --socket --depth 1.03 --clear .74
$p $s/finish_face.py --source orbit3 --label moist2 --dental hinge2
$p $s/master.py --source hinge2 --label sealed2 --levels 2 --sigma 30 --correctives 95
for detail in 0 1 2
do
  $p $s/perform.py --label sealed2 --level "$detail" --full
done
$p $s/interior.py --label sealed2
$p $s/finish.py --source hinge2 --label ensemble --levels 3 --amount 1.18
$p $s/master.py --source ensemble --label combined --levels 3 --sigma 30 --correctives 95
$p $s/inspect_master.py --label combined
$p $s/inspect_master.py --label combined --movie --level 2
$p $s/quality.py --label combined
$p $s/perform.py --label combined --level 2 --full
$p $s/sweep.py --label combined --level 1
$p $s/runtime.py --label combined --level 1
node $s/validate.mjs combined
$p $s/serve.py --select --label combined
# With the loopback server running as described in EXPORT.md
$p $s/browser.py --gpu --label combined
$p $s/equivalence.py --label combined
$p -m unittest tests/test_sculpt_articulation.py tests/test_sculpt_patches.py tests/test_harness.py tests/test_open_turn.py
```
