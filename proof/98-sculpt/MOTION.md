# Orla E · transferring the sculpt to an editable asset

## Findings from the first reload

The first integral along raw vertex normals reversed 42 triangles at the underarm and covered chest. Using a smooth direction field and local backtracking of the displacement removed all measured reversals. The arm also went through the torso when lowered. A nonlocal triangle test caught intersections that local strain cannot see. The initial reference had 123 nonlocal pairs. Resolving opposing planes and smoothing the local strip reduced this to zero in one step. The three subsequent levels started with 7, 0 and 61 pairs, ending with 0 at each level, including the subdivided limit surfaces. The contact solve and geometry tests use Blender's BVH. Shared vertices are excluded. This does not certify a collision margin.

A temporary UV layer gives each coarse quad its own integer lattice. Map every evaluated corner of every Multires level back to the same face coordinates. Require a bijection and agreement at welded vertices. Check the closed Catmull–Clark limit against Blender, then transfer the differential and delete the temporary layer. No approximation by nearest world position. In this build the stock template loads all expression values at 1. Reset them explicitly. A first diagnostic with unreset values failed by metres. With the neutral reset, the two-level limit agreed to within 0.0006 mm and Multires reshape to within 0.0003 mm. These are transfer tolerances, not measurements of likeness.

## Deformation

Draw the skin weights toward their neighbours by geodesic diffusion, shorter at small joints. Limit to four influences. Compare Blender’s linear and preserve-volume skinning. Twelve corrective targets derive from independent canonical joint swings. Integrate the rotated edge frame at each edge midpoint, relax contacts in pose, then invert the local skinning transform to obtain an editable shape in bind coordinates. Blender drivers project the local joint quaternion onto each corrective direction. The two upper-arm swings use a dual basis. They work without referring to a frame number.

| Blender variant | Non-adjacent pairs on frame 97 | Triangles with shortest factor below .44 | Longest above 1.65 |
|---|---:|---:|---:|
| Initial fit | 477 | 575 | 1,224 |
| Resolved rest and 26 mm smoothing | 199 | 492 | 435 |
| Same with preserve volume | 203 | 400 | 558 |
| 40 mm smoothing | 191 | 402 | 340 |
| 32 mm plus 61 mm correction radius | 0 | 85 | 230 |
| 30 mm plus 95 mm correction radius | 0 | 38 | 213 |

All rows evaluate one subdivision of the actual reloaded file. Frame 97 is the deepest planted bend in a six-second reach-and-return. Triangle strain uses the two in-plane principal stretches relative to frame 1. At two levels the 61 mm variant had no contacts in neutral or frame 97 but 28 in the head on frame 43. The eye blink failed on all variants with 402 contacting pairs at level 1 on frame 17. This is a body checkpoint. The first face, eyes and blink are provisional. Do not treat this as the uninterrupted take or as validation of continuous contact. No holdout subject work on this single-character branch.

## Offline commands

After [surface replay](FUSION.md), use the same shell and the repository's bpy 5.3.1 environment.

```sh
$p $s/master.py --label block
$p $s/master.py --label soft --source surface --sigma 26
$p $s/master.py --label dual --source surface --sigma 26 --dual
$p $s/master.py --label soft40 --source surface --sigma 40
$p $s/master.py --label joints --source surface --sigma 32 --correctives 61
$p $s/master.py --label joints2 --source surface --sigma 30 --correctives 95
for variant in block soft dual soft40 joints joints2
do
  $p $s/quality.py --label "$variant"
  $p $s/inspect_master.py --label "$variant"
done
$p $s/quality.py --label joints --level 2 --frames 1 43 97
$p $s/inspect_master.py --label block --movie
$p $s/joint_review.py block joints2
```

Under `.cache/sculpt98/E/VARIANT` review `Orla-E.blend`, `poses.jpg`, `body.jpg`, `portrait.jpg` and `contact.json`. Open `joints2/compare.jpg` and `joints2/reach.jpg`. The movie command uses FFmpeg and produces a 145-frame orbit under changing light. A fixed frame width clips the hand briefly in the initial block movie. Master builds including reopening took 2.8–4.1 s. The first movie took 43.2 s. All local, incremental spend US$0.
