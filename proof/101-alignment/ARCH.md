# Which teeth are we looking at?

24 December 2026. Development on Nessa. Local, no charge. Start with the [environment](README.md) and [mouth measurements](ORAL.md). All model evidence, images, masters and generated reports stay in ignored caches. Use fresh labels for replays.

## The dental frame

A limitation of the first fit was that it could hide a poor match by moving the lips over the teeth. In this experiment we kept the registered camera and measured the same upper crowns from five actions. A weak front-only tooth registration exists in the older portrait work. It was absent from our newer whole-body fit. Separate a shared rest fit from a pose fit. Recover the arch frame, then form the individual teeth, then check whether the expression shows them correctly.

[Model-Based Teeth Reconstruction](https://vcai.mpi-inf.mpg.de/projects/MZ/Papers/SGASIA2016_TR/paper.pdf) uses a tooth model and incomplete observations. [Zheng, Han and Xu](https://xufeng.site/publications/2026/zwx%203D%20Teeth%20Shape.pdf) use a learned dental shape prior and individual tooth identities. Both motivate testing a shared mouth with explicit instance boundaries and an anatomical prior. We did not import their datasets, model weights or implementations. Here the prior is the same editable rig already in the character. Keep the existing licensing restrictions on this private research asset.

`dental_fit` fits three translations and a transverse rotation with a robust camera error, excluding weak labels and accounting for lip occlusion. No reference projection is moved. 15 of 22 fit views contributed. The translation was (+0.180, −1.584, +0.825) mm, pitch −0.094 radian. Transfer the resulting rest transform to teeth, gum, jaw joint, tongue, inner mouth and the transition to skin across all shape keys. A too abrupt transition left 61 skin intersections in AA and 54 in smile. The smoother version `seatclean2` took 36.86 s. The largest discrepancy in reopened oral poses from the intended rigid transformation was 0.0102 mm. All 209 sampled poses passed at both levels 0 and 1 (24.36 and 80.18 s). These tests exclude the intended gum–tooth insertions. Inspect the opposite arch separately.

```sh
$p proof/101-alignment/dental_fit.py bound1 seatclean2
$p proof/100-cast/articulation100.py --label seatclean2 --level 0 --extra
$p proof/100-cast/articulation100.py --label seatclean2 --level 1 --extra
$p proof/101-alignment/bulk.py seatclean2 rimclean1 --n 5 --jaw .103 --lower .94 --ap .62 --kshape 4 --bend 4 --limit .59 --flank 6.5 --edge 3.4
$p proof/101-alignment/lineup.py progressreplay vd8a bound1 rimclean1 --titles Earlier Combined Trial --states smile/right45 aa/front --pixels 370 --width 216
```

The lip trials re-solve the moving walls and add optional dry lip and exterior profile terms. The jaw controls are development ablations, shared within a run. At smile jaw 0.104 and aperture gain 0.63 with five iterations (`wallsoft7`), upper enamel Dice improved in all five measured smile views relative to `bound1`. Front 0.78 → 0.84, left 0.62 → 0.77, right 0.69 → 0.72, right three-quarter 0.62 → 0.70, low 0.74 → 0.85. The lips still distort and visible lower teeth in the vowel get worse. AA 0.91 failed a tongue transition. The profile trial (`wallsoft10`, replay `rimclean1`) at AA 0.94 and smile 0.103 took 58.58 s and cleared 209 level-zero poses. AA front lower enamel Dice fell from 0.54 to 0.28. The scripted replay took 51.01 s and matched both reopened level-one surfaces within 0.000123 mm. This is a comparator for controlled ablations only. Keep `bound1` as the prior integrated master.

## A projected miss can be an unrelated surface

```sh
$p proof/101-alignment/tooth_layers.py bound1 fronts1a --actions smile aa bite ee labial
$p proof/101-alignment/tooth_layers.py wallsoft10 fronts1b --actions smile aa bite ee labial
$p proof/101-alignment/history.py publish witnesses1 fronts1b --before fronts1a
```

[Right profile](http://127.0.0.1:5301/?study=witnesses1&case=smile%2Fright&region=upper&metric=opposite_gum). For each ray retain the first occluder, the hidden crown by connected arch component, its material side and the depth gap. In this smile profile, of 50.7 mm² apparently hidden by gum, 27.6 project to teeth on the other side. 30.3 lie more than 5 mm behind the blocker. Those sets overlap. Cutting away gum to match the total footprint would be a mistake. The comparison took 15.86 and 20.12 s for 22 views per run. It recorded 70 regressions, 52 improvements, 193 stable and 81 weak readings. Prioritize a correct common sculpt over any one of these numbers.
