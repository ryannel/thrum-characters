# Orla E · transferring the rig with four weights per vertex

24 December 2026. Preserve the editable cage and the modifier order that won on the [moving joints](SECONDARY.md). Fit a portable approximation to it. The input is [fixed4](FEET.md). The working export is `pressed1/Orla-E.glb`. Its companion Blender file has the same digest as the source. It contains the original controls and the 3,424,770-point fourth-level skin.

The first check used the [browser samples](EXPORT.md) and found a peak of 7.752 mm near the shoulder. Reading all the skin vertices in Three.js raised that to 10.974 mm. Rest agreement and the clean validator result missed it.

## Where the error comes from

The cage poses before subdivision. A standard portable skin moves each refined vertex with its own single set of weights. The two operations need not commute. For background see [the SIGGRAPH skinning notes](https://skinning.org/direct-methods.pdf) and [Le and Deng on sparse convex skinning weights](https://graphics.cs.uh.edu/wp-content/papers/2012/2012_SA_SSDR_preprint.pdf). The latter fits example poses and bone transforms. Here the skeleton, control skin, topology and rest shape are known. Retain the hierarchy. No frames of the performance enter the coefficients.

Use the same temporary face coordinates as the master reshape to match the evaluated vertices exactly. On the true Catmull–Clark limit stencil S, the response of a vertex to a joint's rotation depends on S[f(v − p)] for joint pivot p, control point v and total weight f of that joint's subtree. There is also detail carried by the mean rotation. Match the radial vector to the comparable lever on the portable mesh. Penalise deviations from the interpolated probabilities with a 5 mm regularisation radius. Preserve non-negativity and the unit sum. Remove negative weights first. If more than four remain, drop the entry with the least predicted increase in the quadratic objective and solve again. This pruning is greedy.

Then exercise twelve canonical swings already defined by the joint rig, independently at 36%, 67% and 100% amplitude. Re-evaluate the high resolution detail at the selected export level. Invert the blended rotation with damping on the residual. Fit those corrections to the **existing** twelve corrective shape channels with the original driver coefficients. Bake the new morph geometry into the runtime copy only. No extra bones, morph channels or per-frame vertex caches. The exported clip has baked driver values. A new performance still needs the drivers reapplied.

| Offline ablation, subdivision one | Reach max, mm | Squat max, mm |
| --- | ---: | ---: |
| Blender interpolated weights, unlimited | 4.088 | 4.305 |
| Largest four | 10.975 | 6.848 |
| Limit surface weights, unlimited | 3.814 | 4.303 |
| Limit surface, largest four | 11.493 | 7.190 |
| Joint lever fit | 4.159 | 4.309 |
| Fit and full canonical swings | 1.644 | .933 |
| Fit and three swing amplitudes | 1.618 | .925 |

These ablations use the actual unposed morph mixture in Blender, before serialization. Increasing the radius to 25 mm gave a 1.728 mm reach peak with the one-amplitude correction. At 1 mm it was 1.642. With the fit alone the large residuals at the knees still involved just *two* influences. Driver transfer matters more than adding more bones at those vertices.

## Actual reloaded results

[Current local viewer](http://127.0.0.1:5298/?play&orbit&light). See `review/transfer-rig.jpg` in the study cache and the smaller `review/transfer-chat.jpg`. The comparison was drawn from the final decoded vertices, with the same camera and colour scale per pair. Warmer hues mean larger errors.

| GLB | Frame | 99th percentile, mm | Peak, mm | Exported skin positions over 1 mm |
| --- | ---: | ---: | ---: | ---: |
| fixed4 | 17 | .303 | 2.704 | 38 |
| pressed1 | 17 | .140 | .916 | 0 |
| fixed4 | 43 | .981 | 10.974 | 722 |
| pressed1 | 43 | .313 | 1.623 | 30 |
| fixed4 | 97 | 1.620 | 6.847 | 1888 |
| pressed1 | 97 | .268 | .939 | 0 |

Sample all primitives after Three.js skinning, using actual morph and bone animation. Match all 89,895 file positions within their own components to all 67,470 master positions at bind. Retain the correspondence for every frame. The skin has 75,592 file positions and 53,514 unique vertices. The percentiles and counts include duplicates at UV boundaries. The two packages used the same layout. Use welded IDs with the exported triangulation in the non-adjacent contact test. The internal part exclusions are the [same as Blender's](interior.py).

For `pressed1` the largest 99th percentile was .313 mm over all 145 whole frames. The peak was 1.623 mm. Seam copies stayed coincident, no detected contacts, minimum floor height .009 mm. The independent Chromium readback showed a sampled peak of .986 mm. Its 9,637 samples per frame miss the outlier. The new file is 36,813,600 bytes. The validator reported zero errors, zero warnings and five informational notices for unused attributes. The asset still needs independent motions and other engines. The OpenGL view displays the first subdivision and omits most fourth-level relief.

## Offline replay

Use the [study shell variables](README.md) and the existing [foot assembly](FEET.md). The pose collection took 4.71 s. Weight solve .14 s, full three-amplitude test 11.96 s. Export with those shapes took 43.45 s. Browser exercise 3.68 s. The full dense comparison took 41.36 s. Twenty-five focused tests passed. No provider work or cost.

```sh
$p $s/bind_study.py --source fixed4 --label moment1 --collect --modes raw raw_4 limit limit_4 1 5 10 20 40 80
$p $s/rig_shapes.py --source fixed4 --label moment1 --record
$p $s/rig_shapes.py --source fixed4 --label moment1 --record --fractions .36 .67 1.0
$p $s/runtime.py --label fixed4
$p $s/runtime.py --label fixed4 --target pressed1 --method arcs
node $s/validate.mjs pressed1
$p $s/dense.py --label fixed4
$p $s/dense.py --label pressed1 --all
$p $s/transfer_review.py fixed4 pressed1
$p $s/serve.py --select --label pressed1
$p $s/browser.py --gpu --label pressed1
$p $s/equivalence.py --label pressed1
$p -m unittest tests/test_sculpt_reduction.py tests/test_sculpt_plant.py tests/test_sculpt_transfer.py
```

Start `serve.py --label pressed1` instead of selecting if there is no listener. This uses the private E cache and loopback. Keep the master and all derivatives outside git.
