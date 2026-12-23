# 93 · Editable hair that travels with the speaking body

This experiment asks whether one library cut can attach to multiple moving people, clear a jacket and survive a real Blender comb edit. It starts with the study 92 speaking masters and five earlier portrait grooms, not an image-to-hair prediction. All seven people and their charts, voice files, derivatives and outputs remain local research assets. The constraints and provenance of studies 84–92 still apply. No external uploads, paid renders or rental fees.

## Why this representation

[DiffLocks](https://openaccess.thecvf.com/content/CVPR2025/papers/Rosu_DiffLocks_Generating_3D_Hair_from_a_Single_Image_using_Diffusion_CVPR_2025_paper.pdf) and [Im2Haircut](https://im2haircut.is.tuebingen.mpg.de/) make strand proposals from an image worth testing. [CGHair](https://humansensinglab.github.io/CGHair/) and [PhysHead](https://openaccess.thecvf.com/content/CVPR2026/papers/Kabadayi_PhysHead_Simulation-Ready_Gaussian_Head_Avatars_CVPR_2026_paper.pdf) highlight the value of disentangling shape, rendering and movement. For a runtime representation [Strands2Cards](https://kenji-tojo.github.io/publications/strns2cards/) and [DiffCard](https://kuiwuchn.github.io/diffcard.html) motivate grouping strands in coherent wisps. [HairDeck](https://github.com/skyookys/hairdeck) also illustrates card authoring with secondary motion. No third-party model or code from those projects is embedded here. The prior signed portraits already have thousands of guide curves. Using them holds the hairstyle constant while testing transfer, coupling and authoring.

The Blender master has independently editable Groom Guides, a separate skinned Roots underlayer and Locks for the masked ribbon fallback. The exported material uses [glTF anisotropy](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_anisotropy) with a standard roughness and normal fallback. Coverage, strand tint, longitudinal light response and a shallow transverse normal vary across 16 lanes. This is a geometric fallback with approximated occlusion. There is no strand scattering or full hair simulation here.

## Fixed design

* First fit Mara, Ivar, Orla, Arun and Ren to their own cuts, then swap to a separate donor. Use Ivar's short sweep for all except its original owner who receives Mara's curls. The reserved pair receive Mara's curl example and Ivar's sweep, without tuning to either head. This tests style transfer. Their original portrait inputs do not establish approved cuts. Reapply the same scripted comb to the first cut on every head.
* Verify each portrait groom's SHA-256, bind its stored barycentric roots against the original face, then recover the common Catmull-Clark chart. Direct index reuse fails after edge splits. On Mara, 1,943 of 3,300 anchors used a vertex outside the first set of 12,640 split vertices. Reconstruct the limit stencil and reproject roots onto the actual triangulated Profile surface from the speech export. Store triangle corners and weights with stable guide IDs.
* Map the cut with a regularized affine fit plus a decaying 14-neighbour residual and exact root constraint. Raise occluded chords, settle tips over the upper envelope of 20 real jacket poses, and check head contact again. If blocked by a concavity, search a fan of smooth departures from the unchanged root. Retain the source groom. The dressed guides can be bent or shortened.
* Sample each guide at 25 stations, taper widths and narrow near the scalp. A 0.39 mm stand-off at the first bar keeps the depth-tested card above a 0.235 mm root shadow. Bind the base to the interpolated skin influences. Taper to full Head weight by 38 mm. Derive a bounded two-axis spring response from the animated cranium marker in each clip, using 60 Hz with four substeps, then export the two signs per axis as four positive shape channels. The result is a baked fallback for these clips. An engine can supply its own forces using the separate mobility, release and attachment data.
* Test sides, bars, both diagonals and interiors of the ribbons against both moving meshes, plus inward offsets against skin. Use a further 30 Hz moving jacket height field to bound the combined signed motion across the shot. Dilate each height field by the candidate horizontal reach. Reduce only the affected mobility and its neighbours. Reject an unresolved fitting pass. Cross-check at 22 times outside the 20 explicit contact poses, after GLB reload with the true skeleton, morph tracks and triangulated meshes. The 30 Hz envelope does include the full performance. This is a sample test, with no promise about every instant, self-collision, the underlayer, a changed outfit or arbitrary clips.
* Keep the evaluation script separate from the fit. Check every speaking line, two opposing full gusts and 120 Hz root motion through the Three.js loader. View from each ear, the crown and nape, the getting-up motion, the step, the gusts and a smile with changing light. Also decode the complete moving take with sound. Use the viewer's Hair toggle, wind slider, style chooser and Portrait and Orbit cameras for close inspection.

## Development failures and controls

The matched styles had 126 / 775 / 125 / 387 / 414 intersecting root-translated guides. The smooth warp reduced the counts to 11 / 5 / 23 / 32 / 7. Dressing and clearance removed them. For Mara the settle operation bent 396 locks and used a shorter fallback for four others. A clean static guide result still allowed 3 / 46 / 11 / 11 / 20 moving ribbon crossings with the head in the first export. Mara also had 25 against the jacket. The denser root layer closed obvious flashes of bald scalp in overhead views of Orla and Ivar. The painted hairline is still abrupt. From a distance the black and red cuts can read as solid masses.

Two additional failures appeared only when cuts were exchanged. A curl entering the jacket on Ivar migrated from segment to segment as the old solver lifted a single chord. Moving the whole distal end cleared it. A guide on Arun crossed the ear at departure. A clear ray in a neighbouring direction fixed the single hidden attachment without moving the root. Blender occasionally emitted an isolated zero tangent, including vertex 8768 of Ren's ribbon mesh. Normalize transported frames first, then rebuild only collapsed glTF tangent directions from incident UV derivatives and run Khronos validation again. The saved GLB has to pass unchanged bounds and channel tests.

Sampling the two motion axes at four extremes during five fitted poses was insufficient. On Mara the no-gust cases passed but the two full crosswinds cut through 55 and 29 locks at 0.74 s. The moving envelope reduced both to zero. Mean available horizontal tip travel went from 4.70 to 4.27 mm. It limited 361 tips and fully pinned 52. A long cut on Ivar also went outside the original 420 mm grid. Expanded to 640 mm and repeated the previous displacement checks to within one millionth of a millimetre. This wind allowance is a conservative envelope, with a bias toward stiffer contact near the coat.

## Replay

From the repository root in bash. Requires the private 92 files, matching 87 cage caches, verified portrait exports, bpy 5.3.1, the local npm install, Playwright Chromium and ffmpeg. Scripts read only the pre-existing donor archives. The baseline comparisons remain separate. Use --audit and --review without --build to inspect a cached run. The GPU switch selects local hardware WebGL, with the original software route available by omitting it.

```sh
export THRUM_OFFLINE=1
p=.venv/bin/python
s=proof/93-groom
dev="mara ivar orla arun ren"
$p thrum.py hair $dev --verify
$p $s/view.py   # separate terminal, loopback only
$p $s/replay.py $dev --build --audit --review --gpu
$p $s/changes.py $dev
$p proof/92-speech/player.py $dev --port 5293 --asset groom --gpu
for n in $dev; do mkdir -p .cache/groom93/final/$n; done
$p proof/90-relief/movie.py --gpu --root .cache/groom93/final --audio-root .cache/speech92 --port 5293 --asset groom --rate 30 --clip Approach $dev
```

[Review on localhost](http://127.0.0.1:5293/?asset=groom&person=mara&room). The fitted master is .cache/groom93/NAME/take.blend and its exported performance is roundtrip.glb. swap/ and edited/ have their own masters and exports. The corresponding fit, cards, publish, motion and verified JSON files are private receipts. Use only a verified.json that matches the SHA-256 of the current GLB. The private movie folder contains each decoded filmstrip and MP4. Earlier software-framed clips were timed separately.

## Brush round trip

In a copy of take.blend, hide Locks, unhide Groom Guides, switch to the armature rest position, and comb without moving the roots or changing point or curve order. Save outside the publication folder. Use `.venv/bin/python proof/93-groom/edit.py mara --master /absolute/path/to/artist.blend`, then `.venv/bin/python proof/93-groom/replay.py mara --assets edited --audit --review --gpu`. The current path assumes the same body, bind space, garment geometry and animation. Refit for a different one. The demonstration uses a scripted outward comb and small material edit on Suit. The latter is a test marker. Read the curves back after saving, regenerate the movable ribbons, preserve unrelated edits, check the exported material and reopen the new master. An explicit --build of edited runs the scripted demo again.

After committing the method, repeat with dev="sanaa lev", leaving donor verification on the original five. Both exports also have the previously reserved Pickup line. This is a transfer test for groom mechanics only. Voice performance, garment design, lighting fidelity, runtime LOD and complete hero likeness remain separate gates.

## Development readback at freeze

| Recipient | Fitted quads | Worst root error across three exports, mm | Distinct ribbons moved over 1 mm by the comb | Build and audit seconds, fitted / swap / edit |
| --- | ---: | ---: | ---: | --- |
| Mara | 79,200 | .134 | 1,171 | 50 / 63 / 40 |
| Ivar | 81,600 | .135 | 1,354 | 63 / 54 / 46 |
| Orla | 62,400 | .137 | 1,021 | 48 / 51 / 37 |
| Arun | 62,400 | .188 | 1,262 | 44 / 49 / 34 |
| Ren | 78,000 | .137 | 958 | 40 / 44 / 36 |

All 15 reloaded files passed glTF validation, clip and contact checks. Each of the 15 had zero ribbon intersections with skin and suit in 88 posed samples covering two lines and two gusts. Do not extrapolate to unsampled frames. The editable files occupy 39–44 MB and the fitted GLBs 58–67 MB. The latter is expensive for a runtime fallback. I inspected the static sheets, the new views from each style and the motion strips. The complete performance at 640 by 720, 210 frames plus audio, took 122–384 s per character with the software rasterizer and 6–10 s on Apple Metal amid other work. These are elapsed times on the shared M2 Pro.

A faster hardware review exposed an audio race. A superseded play promise could mute the next clip, and a browser without byte-range responses could resume from zero after a scrub. The loopback server now supports single ranges for the allowlisted WAV files. A monotonically increasing request ID ignores stale rejections. All five controls tests passed on native WebGL including switching, scrubbing, hair visibility and both air extremes. Nine focused unit tests passed including three format checks with no server or private inputs.
