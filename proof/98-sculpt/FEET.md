# Orla E · foot form and floor contact

24 December 2026. Starting point [woven4](SECONDARY.md). A support test can pass at the ankle while the skin slides. The incoming level-two left fifth toe sat 8.03 mm higher than the lowest point on the fitted sole. The first loaded master looked good at rest but put the ball of the foot 1.23 mm through the floor in the squat. The corrected file `fixed4/Orla-E.blend` keeps a working toe hinge and all 145 level-two frames had less than .001 mm of displacement on the plantar contact samples. These measurements describe the planted bend clip. A moving foot still needs an independent animation check.

## Correspondences

Extract toe sections on the connected skin from the CC0 joint helpers. A curved transverse cut advances until the mask contains five components with the right endpoints. Fit coupled shape modes bilaterally in the resulting foot frames. Include the heel, arch and ankle. The solver uses contour derivatives, local tangent errors relative to visible normals, pressure at seven sites on each foot and a weak target for the gaps between digits. Merge overlapping normal crops before computing evidence. Do not combine independent depth gauges in a cropped overlap.

For a second, independent cue about individual digits, read the pinned MPFB CC0 [nail masks](../../pipeline/harness/nails.py) and identify the associated quads. Fit an ordered sequence of light crescents to colour contrast and directional gradient patterns in each 5,632 × 8,448 capture. Jointly score the whole row. The strongest single response is often a crease or a floor shadow. Compare `moon1` through `moon6`. The first luminance template missed nail edges. Adding chroma worked on the front. Broader search and a prior on the amount of pad visible below the nail both left the right oblique off by a toe. Register the whole toe envelope before searching. Its estimated shift at this camera was 21.48 mm horizontally and 4.73 mm vertically, in image-plane units at design scale. `moon6` has the same 20 detections as `moon5`, including one weak big-toe observation. The wider review crop preserves its right edge.

Use absolute frontal positions and eliminate a two-coordinate nuisance translation for each oblique row in the residual and Jacobian. Leave all body cameras fixed for contour and normal evaluation. The median frontal residual to the detected nail centres dropped from 4.52 mm on `soles2` to 1.31 mm on `soles8`. The oblique median after removing shared translation dropped from 3.75 to 2.25 mm. Absolute median across all views on `soles8` is still 6.14 mm. These are fitted image cues and cannot establish true metric precision.

| Trial | Level | Foot overlap | Mean of median normal angles | Disposition |
| --- | ---: | ---: | ---: | --- |
| Initial | 2 | .9150 | 13.03° | Wide gaps and elevated pads |
| soles1 | 1 | .9247 | 12.70° | Intersections at other resolutions |
| soles2 | 1 | .9238 | 12.24° | Seed for nail locations |
| soles3 | 2 | .9212 | 12.21° | Pressure alone left excess clearance |
| soles4 | 2 | .9210 | 12.04° | Right oblique assignment wrong |
| soles5 | 2 | .9203 | 12.01° | Same indexing failure |
| soles6 | 2 | .9223 | 12.30° | Outer pad 1.52 mm high |
| soles7 | 2 | .9231 | 12.27° | Outer gap 2.45 mm |
| soles8 | 2 | .9224 | 12.37° | Retain and test soft support |
| soles9 | 2 | .9197 | 12.31° | Little gain for extra penalty |
| plated | 2 | .9225 | 12.36° | Load and spread on the continuous hierarchy |

The window covers the bottom 571 rows of both joined foot tiles. The six cameras used in the fit provide these diagnostics. Inspect the U-shaped gaps and nail profiles under grazing light. The E fingers and toes need their own correspondences even when the shape is complete.

## Continuity and motion

- The unrestricted fit had no detected intersections at the first limit level but 224 pairs on the cage and 58 at level two. Smooth the shape modes with a physical strain operator on both diagonals. On nearby pairs of non-adjacent triangles, use the most separating axis of the original triangles. Order all nine opposing corner pairs on that axis during each step. Project in the least-squares metric. Keep testing the actual triangles at every level because a local set of planes cannot cover every possible collision.
- Under a 1.5 mm rest load, compress the pads with a monotonic soft clamp. Expand soft tissue at the sides, bounded by the distance to the adjacent digit. Transfer the hinge with a local affine fit and extend all changes through the original Catmull–Clark parent faces. Preserve exact zero motion on patch boundaries. Tangent-plane nail vaults replaced irregular trenches around the raw mask. See `plated/pads.jpg` and the reloaded Cycles comparison `review/pressure-review.jpg`. Free edges, tissue spread, absolute depths and pressure are inferred. Residual concerns include the third nail and the smooth dorsal tendons.
- With `plated` the raw quads and limit surfaces at levels zero through four all passed the non-adjacent triangle test. At level four the smallest signed projected area ratio on either diagonal was .567. Pad minima for each digit, heel and ball were .010–.152 mm above the common plane. The minimum sampled distances between adjacent toe regions were .336–.726 mm. This is vertex sampling, without a certified safety margin.
- A reloaded `contact4` still drifted 1.418 mm through the reach and squat. Muting ankle correctives in memory brought the level-one frame 97 maximum from 1.368 to .209 mm, then muting the knee and hip correctives brought it below .001 mm. Limit the correction field smoothly as a fraction of ankle height. Also transfer residual shin weights near the ground to the foot, preserving toe weights. This leaves an unpinned skinned asset. Test `steady2` and `fixed4` with the same motion and a separate unloaded arc from −49° through +36°. Seven tested angles had no non-adjacent contacts. At level two, principal stretches stayed between .647 and 1.481 in that arc. The toe hinge is shared across the five digits on one foot.
- `fixed4` kept maximum sole sample drift at .0007 mm on the 145-frame level-two clip and .0006 mm on the five level-four key frames. Whole-rig sweeps passed 145/145 at level one in 40.2 s and at level two in 110.99 s. The separate moving-light turntable took 60.07 s. The repeatability checks include clearing a common image offset, camera derivatives, inactive and active collision constraints, template detection, floor compression, affine joint transport and skin weights. Thirty-one focused tests passed. No provider requests, GPU rental or fees.

## Transfer warning

The level-one portable copy of `fixed4` took 39.64 s, 36,698,564 bytes and had 167 animation channels. The validator found no errors or warnings. The local browser played the export in 4.53 s. On the [same WebGL sample test](EXPORT.md) the bones agreed to .0014 mm but a shoulder sample had 7.752 mm error on the reach. The squat 99th percentile was 1.655 mm. Reordering Multires improved the moving master, and created a real discrepancy in a skinned approximation to that master. Keep this export as a control. The original authority here is the reloaded Blender file.

## Offline replay

Use the [study environment](README.md) with `levelled` and `peaks` from [the fold pass](SECONDARY.md). The selected fit took 25.13 s after 10.94 s for the seed and 9.22 s for nail detection. Hierarchy and checks took 27.12 s. The three master stages took 19.63, 1.36 and 3.73 s. Plant and arc checks took 34.43 s and 25.37 s. The earlier failed `contact4` had no taper. Running the current build always includes it when ground metadata is present.

```sh
$p $s/soles.py --label soles2
$p $s/distal.py --label moon6 --seed soles2 --align
$p $s/soles.py --label soles8 --level 2 --steps 19 --plant 4 --gap 1.65 --margin .12 --desired .51 --anchors moon6 --weight 6.8 --border 2.45 --slope 1.8 --relative --smooth 2.5
$p $s/foot_layers.py --label plated --levels 4 --dome
$p $s/master.py --source plated --label fixed4Raw --levels 4 --sigma 30 --correctives 95 --strain 38
$p $s/order.py --source fixed4Raw --label fixed4RawCage
$p $s/fold_layer.py --source plated --label fixed4 --master fixed4RawCage --observed peaks --resolution .9 --gain .82 --response 1.24
$p $s/plant_check.py --label fixed4 --level 2 --step 1
$p $s/plant_check.py --label fixed4 --level 4 --step 72
$p $s/sweep.py --label fixed4 --level 1
$p $s/sweep.py --label fixed4 --level 2
$p $s/inspect_master.py --label fixed4
$p $s/inspect_master.py --label fixed4 --movie --level 2
$p $s/atelier.py --label fixed4 --part toes --level 4 --pitch 28 --yaw -28 --light -61 --tag after-dome --size 690 --samples 21
$p -m unittest tests/test_sculpt_plant.py tests/test_sculpt_articulation.py tests/test_sculpt_elastic.py tests/test_sculpt_patches.py
```
