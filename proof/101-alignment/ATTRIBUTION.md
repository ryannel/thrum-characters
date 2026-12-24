# Follow a disputed patch through the original solver

A camera change can rename a tooth while every source pixel, mesh vertex and image boundary remains identical. The archived assignments were reproducible. Reproducibility alone did not make them correct. This check is separate from the [free-point test](GEOMETRY.md).

## Replay

Use the [local study environment](README.md) with `teeth2`, `slots2`, `crowncache1`, `seedarc5`, `precam2` and `fixedcam1`. Select a fresh tag. The optional localized intervention records an observation under investigation. Neither a manual correction nor an updated master is produced.

```sh
$p $s/constraint_trace.py teeth2 traceagain --refit --probe smile_right45 4 --seed seedarc5
```

Without `--refit`, omit the probe and seed. The first stage reopens the exact prior, renders level-one crown IDs with and without the rest of the head, runs the original matching and multi-view filters, and checks equality against the archived labels. Then change **only the camera**, starting from the same raw segment fingerprints each time. Write the proposed numbers, confidence, disagreement reasons and whether the target builder took them. Test each accepted patch's actual contribution by removing it from the initial system and differencing row counts and gradients. The projection-based matching and the rank from [visible seams](GEOMETRY.md) have different failure modes.

Inspect `identity.jpg` and `labels.json` in the new private folder. The green labels were used. A question mark means the proposal was rejected. The book orders slots on the person. For example UL3 denotes the third upper tooth on the person's left.

| Source patch | Recorded | Neutral search | Second camera | Initial rows removed |
| --- | --- | --- | --- | ---: |
| Smile left 1 | UL5 | UL3? | UL4? | 354 |
| Smile left 2 | UL4 | UL1? | UL3? | 352 |
| Smile right 1 | UR4 | UL5? | UR4? | 271 |
| Bite left 3 | UL5 | UL3? | UL3? | 398 |
| Bite left 5 | UL4 | UL1? | UL2? | 340 |
| Bite left 6 | LL4 | LR1? | LL2? | 207 |

The original profile matcher correctly treated the first three slots as vulnerable to overlap. A projection displaced by one or two tooth widths can instead call an anterior patch a premolar. Its score can exceed the old threshold and a separate view can support the **slot** while showing a different tooth. The observation thus passed both filters. These six contributions had nonzero initial gradients. Simply changing to the second camera would give new rejected hypotheses. It would not certify a replacement identity.

## Controlled interventions

Use the exact original ordering of evidence, pose constraints, shape prior, nonlinear iterations and contact solver from the receipt. Replay to within 0.003 mm of the reopened stored shape or abort. Preserve all original views and their aggregate outlines. Remove only the specified individual patches in memory. Evaluate all 209 existing test states for new dental contacts. The last experiment removes a suspected misclassified area only from the aggregate lower mask. It has no individual constraint. The per-intervention JPEGs show the coarse original skin in each intervention under two lights. These are endpoint diagnostics, not publishable masters or a complete animation clearance test.

| Intervention in `trace2` | Peak change anywhere in dental assembly | Peak on a crown | Additional failing poses | Solve and contact time |
| --- | ---: | ---: | ---: | ---: |
| Unmodified replay | 0 | 0 | 0 | 15.64 s |
| Omit three unstable smile labels | 0.9673 mm | 0.9524 mm, UR4 | 2 | 14.60 s |
| Omit all six unstable profile labels | 1.4873 mm | 1.3756 mm, UL4 | 2 | 14.35 s |
| Suspected arch error in three-quarter smile | 0.00055 mm | <0.001 mm | 0 | 15.43 s |

The replay matched the stored mesh to within 0.00017 mm. The affected motion states in both label-removal tests were the 75% transition between AA and bite and the mouth-funnel control. The original constraint set was intentionally frozen for causal attribution. Adding new collision constraints in the intervention would confound this comparison. Both interventions fail the original clearance gate.

The suspected posterior patch overlaps 82% with the estimated lower region. Removing it changes the three-quarter jaw overlap peak from 0.445 to 0.567 with the split reliability frozen. The area-based jaw estimate stays at 0.10 and the subsequent incisor-based estimate at 0.05 across all three camera choices. Its arch is questionable by eye. Neither its influence on the estimated jaw state nor its influence on the dental sculpt explains the observed profile miss.

The diagnostic `trace1` took 101.4 s. `trace2` independently reproduced the shape interventions and added the plates and jaw check in 118.9 s. No production mesh was written. No image acquisition, external spend, blind evaluation or GPU rental. This isolates an upstream source of roughly millimetre-scale changes. It cannot explain every lip and cheek error, prove the alternative cameras correct, or choose a replacement set of teeth.
