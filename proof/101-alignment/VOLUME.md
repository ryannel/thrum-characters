# Follow the missing volume

24 December 2026. CPU experiment on two reopened development masters. Follow the [alignment environment](README.md) with `s` and `p` from there. Use new labels to repeat the run. No downloads or workers.

```sh
$p $s/ablation.py vd8a nvolume
THRUM_SCULPT_SET=E $p $s/ablation.py woven4 evolume
$p $s/volumes.py bendcompare nvolume evolume
$p -m unittest tests/test_inspection_body.py
```

Read `.cache/review101/bendcompare.png`, `ablation.json` and `bands100.jpg` in each run. The first recordings are `cuts1`, `cutse1` and `firstvol.png`. Nessa took 6.78 seconds. Orla-E took 5.66 seconds. No additional spend. Original files are read-only to the experiment. Only the shader-free anatomical study layer is drawn.

## What escaped the contact check

Use the original 24 fps reach and bend. At frame 100 the left knee of Nessa has flexed to 82.55° between the directed long axes of the two leg bones. Her whole volume on subdivision one falls from 67.441 L to 61.851 L. The pelvis band includes the upper thighs. It loses 2.742 L. The torso, including the shoulder roots, loses 1.788 L. The knee bands lose 0.434 L on the left and 0.455 L on the right. At frame 43 the whole volume is 66.797 L. Maximum principal stretch near the raised arm reaches 3.319 times the reference length. At frame 145 the rest coordinates return exactly. No skin intersections were detected at any of the four sampled frames on the existing Nessa file.

The following table concerns frame 100 only, with each mode relative to its own rest. The correctives are the existing pose-driven channels prefixed `Corrective `. Each run compares the same file with four in-memory choices. No animation timings or bind poses were changed. Counts are intersecting pairs of non-adjacent triangles. These are sensitive to tessellation.

| Skinning | Correctives | Nessa loss | Pairs | Orla-E loss | Pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| Linear | On | 8.29% | 0 | 8.10% | 0 |
| Linear | Off | 5.24% | 163 | 5.04% | 186 |
| Dual quaternion | On | 4.77% | 0 | 4.47% | 0 |
| Dual quaternion | Off | 1.66% | 164 | 1.35% | 182 |

The corrective solve smooths edge gradients and avoids contact but drives substantial net compression. Changes to joint skinning also matter. Dual quaternion skinning alone does not solve the problem. It changes the rest surface locally and does not reproduce standard glTF skinning. The closest overall volume can coincide with intersections and opposing regional errors. Neither this single frame nor two similar adult builds demonstrate transfer.

## Method and failure conditions

On a closed consistently wound skin compute signed volume by tetrahedral summation. Keep every material triangle assigned to one band for all frames and variants. Pair half edges, trace each boundary loop separately and use its deformed mean as a shared fan centre. Each cap appears twice with opposite winding. The code checks that the contributions sum to the original signed volume. The tests include perfectly cancelling errors in two parts, disconnected loops, a large translation and rotation, an open mesh, duplicate sheets and a triple junction. An early geometric cut also included the outer hip in the elbow. The loop check rejected it. The arm cut now requires proximity to the actual limb. The limit between bands is an algorithmic choice. It does not delimit tissue or stop material crossing a section in real life. A folded surface can hide inverted volume. Check contacts and strain alongside these proxies.

[SOMA](https://vcai.mpi-inf.mpg.de/projects/SOMA/) illustrates how ambiguous muscle recovery is even with much stronger motion observations and subject-specific supervision. Use the external surface to evaluate the effect of internal controls. Preserve the uncertainties of those observations. [Knee skin measurements](https://www.jstage.jst.go.jp/article/jsmemecj/2012/0/2012__J022031-1/_article/-char/en) in a small human cohort motivate following both the front and back of the knee and the adjacent calf and thigh. Those experiments do not establish numeric tolerances for a fictional character. No external weights, models or athlete records were imported for the volume comparison.
