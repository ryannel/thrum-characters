# Which folds persist in motion?

24 December 2026. Follow [overlapping normal and depth observations](TILES.md) on the same Orla E design. Use the private `.cache/sculpt98/E` tree. No further imagery, rental or charge.

## Restrict relief inferred from colour

I treated the distinction between static detail and motion-dependent detail in [HiFace](https://arxiv.org/abs/2303.11225) and [facial appearance acquisition](https://disneyresearch.s3.amazonaws.com/wp-content/uploads/20181201220821/Practical-Dynamic-Facial-Appearance-Modeling-and-Acquisition-Paper1.pdf) as a useful starting point. The E cameras see different generated images in different lighting, without the controlled illumination and fixed albedo of a capture rig. Distinguishing pigment, occlusion and a surface fold is ambiguous.

Fit a nine-term quadratic light to log intensity on exposed surfaces per view. Remove broad shading and isolate residuals between 1.9 and 14 mm filter scales. Suppress colour differences, coverage, occlusions and grazing angles. Fit height along the local normal with a one-ring physical gradient and a small cavity term. For each pair of cameras, compare the light gradients in the local tangent plane. A brighter patch under opposing lights is weak support if both maps indicate the same sign. Gate the fit with the local average of this agreement.

For each of the six fitting cameras refit the incremental step on the other five, including recomputing consensus, then predict the missing log intensity residual. The common geometry and calibration already use those six. This measures generalisation of the additional shading term within the development views. The four independent camera checks and the human holdouts do not enter these comparisons.

| Variant | Knee ratio | Elbow ratio | Seconds |
| --- | ---: | ---: | ---: |
| photo1, direct | 1.0719 | 1.0761 | 15.34 |
| photo2, larger offsets | 1.4410 | 1.3244 | 6.17 |
| photo3, prefer head-on | 1.0991 | 1.1354 | 6.16 |
| photo4, wider support | 1.2235 | 1.1942 | 4.79 |
| photo5, consensus | .9756 | 1.0043 | 3.21 |
| photo6, softer incidence test | .9726 | .9918 | 3.28 |
| photo7, increased tension | .9712 | .9849 | 3.23 |

Mean across cameras of weighted mean absolute residual after / before. Lower is better. The aggressive settings looked dramatic in side light but predicted the other cameras badly. Keep `photo7` with .034 mm median and .435 mm maximum displacement. The effect is small. The largest common improvement comes from suppressing unsupported detail. These are multi-parameter trials, so they cannot isolate a single causal parameter.

## Abdominal landmark

Use the strongest displacement of the pinned CC0 abdominal target to locate the search window. Fit a transverse arc to contrast in the native frontal image. Infer a shallow pocket, upper fold and raised rim with bounded deformation on the continuous skin. The original, deeper proposal left only .055 of the oriented triangle area locally. The retained arc has radius 8.33 mm, rise 2.67 mm, maximum surface movement 2.54 mm and minimum area ratio .514. No local intersections detected.

Inspect `abdomen/arch.jpg`. Correlation after translation increased for all three crops, from .895 to .968, .860 to .956 and .870 to .890. At the original coordinates the front improved from .661 to .970, the left oblique **fell from .700 to .117** and the right rose from .279 to .296. The two obliques disagree vertically. The left has a 4.15 mm residual. Keep the improvement in relief as provisional. Three recentering steps reduced the alignment objective from 1.73 to 1.63 mm. There is no basis for a precise depth claim.

## Separate lines from motion

A multiscale Hessian, chroma and boundary veto, subpixel ridge localisation and half-edge linking find long transverse lines in the native front and rear views. The early version capped contrast before finding local maxima and split even an artificial smooth arc into fragments. Moving the cap after localisation reduced 41 traces to 33. Several weak traces may be shadows. The upper patellar lines are particularly clear in `peaks/registration.jpg`. A sharp, 1.65× trial (`flex4`) left cuts. Retain the gentler profile, softened ends and bounded depth.

Project into eight small charts on the continuous reference cage and pack a signed 16-bit image in Blender. `SurfaceUV` remains the active material UV set. The user can set `Depth` and `Response` under `Master → Joint traces`. Setting depth to zero removes this layer. Response varies its relief with local area under the skeleton. Each quad keeps its design-time reference area. Geometry Nodes sums current subface areas by parent to produce a ratio independent of the number of subdivisions. The underlying idea of varying detail with strain is informed by [Skin Microstructure Deformation With Displacement Map Convolution](https://vgl.ict.usc.edu/Research/SkinStretch/). This scalar response approximates compression and lacks directional stretch and material mechanics.

The first version, `bends4`, sampled on either side of the Armature modifier after Multires. The layer measured correctly, but there were regular bands at the back of the knee even with it turned off. Reordering the same file to deform the cage first removed the bands. The table gives the 99th percentile change in absolute dihedral angle across the original control edges at frame 97, measured by matching a temporary quad UV grid. This is a grid artifact diagnostic, not an anatomical target.

| Master | Level | Knee | Elbow | Shoulder |
| --- | ---: | ---: | ---: | ---: |
| anatomy4 | 3 | 14.99° | 3.17° | 8.29° |
| cagefirst | 3 | 4.37° | 1.15° | 2.58° |
| anatomy4 | 4 | 17.35° | 3.89° | 8.84° |
| woven4 with traces | 4 | 2.01° | .55° | 1.36° |

Inspect `review/motion-grid.jpg` and `review/motion-grid4.jpg`. Local diagnostic crops truncate surrounding geometry at their outer edges. See `woven4/body.jpg` and `woven4/poses.jpg` for the uninterrupted surface. The change in modifier order also changes deformation near the shoulder and fingers. Earlier correctives were optimised with the opposite order and need reevaluation before reuse on another performance. The portable export uses a different evaluation order again.

After reloading `woven4/Orla-E.blend` at level four, the depth control changed the rest skin by up to .134 mm. No observed displacement exceeded .0002 mm beyond 125 mm from the four joints. In the deepest bend the two rear knee regions increased relief by 35% and 37% while the fronts lost 10% and 9%. These are median ratios on samples with neutral relief greater than .007 mm. No local contacts in the rest, reach or bend probes. The asymmetric elbow response was smaller. Measured line placement, inferred depths and a procedural response all remain distinct from true dynamic reference measurements. The earlier `cagefirst` passed 64 facial states and 145 frames at level one. `response4`, before the ridge correction, passed the 145 frames at level two and all 64 facial states at level three. The first `woven4` level-one sweep passed all 145 frames in 40.47 s. See `woven4/motion.mp4` and `woven4/frames.jpg` for the level-two relit orbit (63.40 s to render). Nineteen focused tests passed.

## Local replay

Set `p`, `s` and the offline environment as in [the main study](README.md). Replay through `gradient4` and the hand measurements first. The first shading pass caches six observations in 9.19 s. The two camera comparisons took 5.37 and 6.86 s. The abdominal solve took 5.04 s, the hand and level assembly 11.56 s, Blender assembly 20.02 s, reordering 1.36 s, peak detection 4.27 s, installing the layer 3.96 s and the three-frame readback with paired controls 21.46 s.

```sh
$p $s/shading.py --label photo1 --cache strata --show
$p $s/shading.py --label photo2 --cache strata --reuse --show --scale 1.86 --cavity 34 --radius 18 --tension .018 --bend .006 --cap 2.45
$p $s/shading.py --label photo3 --cache strata --reuse --show --scale 1.2 --cavity 13 --tension .012 --bend .002 --power 6 --cap 2.5
$p $s/shading.py --label photo4 --cache strata --reuse --area blended --scale 1.5 --cavity 20 --radius 15 --tension .019 --bend .005 --cap 2.15
$p $s/lighting_check.py photo1 photo2 photo3 photo4 --label leave-one-out
$p $s/shading.py --label photo5 --cache strata --reuse --scale .74 --cavity 34 --area joints --consensus .99
$p $s/shading.py --label photo6 --cache strata --reuse --scale .7 --cavity 60 --area joints --power 1.65 --consensus 1
$p $s/shading.py --label photo7 --cache strata --reuse --scale .55 --cavity 51 --area joints --power 1.65 --consensus .84 --tension .052
$p $s/lighting_check.py photo5 photo6 photo7 --label cross-light
$p $s/navel.py --label abdomen --source photo7 --depth .65 --rim .68 --pinch .14 --mix .87
$p $s/finish.py --source abdomen --label levelled --levels 4 --amount 1.18
$p $s/master.py --source levelled --label anatomy4 --levels 4 --sigma 30 --correctives 95 --strain 38
$p $s/hinges.py --label kinks --measure --early-clip
$p $s/hinges.py --label flex4 --source gradient4 --observed kinks --scale 1.65
$p $s/fold_layer.py --label bends4
$p $s/order.py --label cagefirst
$p $s/banding.py anatomy4 cagefirst --name motion-grid --level 3
$p $s/fold_layer.py --label response4 --master cagefirst --resolution 1.01 --gain .82 --response 1.24
$p $s/hinges.py --label peaks --measure
$p $s/fold_layer.py --label woven4 --master cagefirst --observed peaks --resolution .9 --gain .82 --response 1.24
$p $s/fold_check.py --label woven4
$p $s/banding.py anatomy4 woven4 --name motion-grid4 --level 4
$p $s/inspect_master.py --label woven4
$p $s/inspect_master.py --label woven4 --movie --level 2
$p $s/sweep.py --label woven4 --level 1
$p $s/sweep.py --label woven4 --level 2
$p $s/quality.py --label woven4 --level 4 --frames 1 43 97
$p -m unittest tests/test_sculpt_radiance.py tests/test_sculpt_relief.py tests/test_sculpt_tiles.py
```
