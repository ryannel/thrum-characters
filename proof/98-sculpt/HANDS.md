# Orla E · anatomically anchored local detail

The wide shot conceals two problems. A single projected thumb tip missed the profile landmark by up to 166 native window pixels. Also a predicted palm normal map reproduced the pads but missed most skin lines. The views show different hand rotations and finger spacing. Integrating full-strength normals in a fixed pose squeezes one side of a finger toward another.

## What worked

Reopen the original E window with its own colour, range and normal pixels. A crop is a change of sensor coordinates, with the original pixel centres and perspective. Detect the 21 joints four times, undo image rotations and keep the median. Choose the visible hand by reprojection, never by the file suffix. Solve the paired phalanx graphs with bone-length, symmetry and bending priors and a nuisance transform for each palm. Leave the forearm attached. Transport the fitted segments to the skinned cage and diffuse the displacement around the webbing. Save new rest-bone endpoints.

Use the front, back and two front obliques for surface measurements. The two profiles provide some joint evidence but their palms overlap other body parts. Test each result against the same camera transforms, before any optional local contour tracking. These are averages of per-window medians on valid pixels, a local outline score limited to a band around the hand, and the count of non-neighbour triangle pairs on the subdivision-two limit surface.

| Method | Normal error | Local overlap | Intersections |
|---|---:|---:|---:|
| Unrestricted rigid-view integration | 11.60° | 91.02% | 44 |
| Independently tracked contour offsets | 13.42° | 88.80% | 151 |
| Attenuate distal changes | 15.19° | 88.25% | 0 |
| Fit a rigid transform per terminal pad and nail | 12.68° | 89.84% | 0 |

Keep the last. The 44 and 151 contacts occurred near the nail folds and tips. Good angular residuals hid flattened knuckles. Contour tracking is useful for locating the fine palmar lines, where displacing a whole finger would be a poor trade. It reduced the local median edge residuals from 0.50–0.67 mm to 0.20–0.22 mm at the fourth iteration. These are image-plane estimates.

## What the smaller forms mean

- The metacarpal lines, pads and joint volumes are restrained anatomy priors scaled by the joint graph. The original additive offset along the unfiltered surface normal folded the skin near the index and middle finger webs. In the first third-level trial there were 62 left and 187 right contacts. Move the pads in the plane-normal direction and suppress lateral expansion around the webs. The local fourth-level patches then had zero detected contacts.
- The [crease filter](../../pipeline/harness/furrows.py) tests narrow directional brightness troughs, chroma, orientation coherence, visibility, incidence and agreement with the camera normals. Transfer front palm and rear finger creases only. A naive high-pass filter turned freckles into pits and jaw shadows into ridges, so the face does not inherit this hand layer. The deepest hand candidates are near 0.31 mm. Amplitudes are estimates. No photocopied shading, and no claim of measured pore geometry.
- Check every patch weld using child face order. Return the geometry to one complete surface and recalculate the Blender Multires displacement. The original low-poly controls remain. The three-level Blender file had 856,194 skin vertices and a maximum pre-save Multires reshape error of 0.00030 mm. Four levels give 3,424,770 skin vertices. At the six test frames the remaining intersections on level one are in the eyelids. Check whole animations before promotion.

## Offline replay

Start with [the first body](MOTION.md) and its shell variables. Require the same local MediaPipe models checked by study 83 and the harness. All cached crops and generated geometry stay in the private study directory. No external calls, US$0 incremental spend.

```sh
$p $s/details.py
$p $s/hands.py
for m in grip rigid track guard cap
do
  $p $s/palms.py --mode "$m" --label "$m"
done
$p $s/hand_folds.py --label crease3 --level 3 --mode raw
$p $s/hand_folds.py --label crease4 --level 4
$p $s/finish.py --label fingers3 --levels 3
$p $s/finish.py --label fingers4 --levels 4 --amount 1.18
$p $s/master.py --source fingers3 --label palmar --levels 3 --sigma 30 --correctives 95
$p $s/master.py --source fingers4 --label palmar4 --levels 4 --sigma 30 --correctives 95
for v in palmar palmar4
do
  $p $s/quality.py --label "$v"
  $p $s/hand_compare.py joints2 "$v"
done
$p -m unittest tests/test_sculpt_patches.py
```

Read `.cache/sculpt98/E/` beneath the repository. Review `cap/alignment.jpg` alongside `review/hands.jpg`, the reloaded `palmar4/palm.jpg` and `palmar4/gesture.jpg`, and the per-method `palms.json` and `digits.jpg`. Local timings after loading observations were 10–16 s for each fit, 17.5 s for the two fourth-level probes, 10.5 s for whole-body assembly and 16.7 s for the four-level Blender master with reload. The repeatable layers permit changing the integration strength without regenerating the images.
