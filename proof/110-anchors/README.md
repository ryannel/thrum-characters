# Which photograph is moving the teeth?

25 December 2026. **A smile from the target camera helps preserve the upper edge across expressions.** Changing the frontal portrait alone did little on this set. None of the 24 angled images in the crossed comparison passed all the existing checks. This study changes no approved inputs. Three development identities, one seed per case, no blind transfer claim.

[Controlled comparison](http://127.0.0.1:5301/?study=screenfirst4&case=ee%2Fnessa_right45) · [Frontal check](http://127.0.0.1:5301/?study=screenfirst5&case=ee%2Fnessa_front) · [Paired effect sizes](../../.cache/review110/effects1/effects.jpg) · [Full plate from below](../../.cache/review110/cross3/nessa_ee_low.jpg)

## Question

We have [evidence of disagreement before the fitter](../102-bearings/ENAMEL.md) at the same camera across expressions. That result does **not** show that one unchanged smile is impossible to reconstruct from its different angles. A [three-picture trial](../102-bearings/VOWELS.md) differed in wording and inputs. Which source makes the difference? Keep the reference smile, camera registration, edge finder and thresholds fixed. Measure the input before fitting any mesh.

1. Reproduce the original frontal edit graph byte for byte. `seen` changes only the neutral input to the smile. `fixed` adds an instruction to release the smile, articulate the requested vowel and retain upper teeth. `neutral` uses a neutral primary, smile secondary and separate instructions. This part is exploratory. The code checks the prior graph before constructing a new plan.
2. Keep the angled graph, seed, resolution, prompt, number and order of inputs fixed. Picture 1 is the same neutral anchor. Picture 2 is the prior frontal vowel or its `seen` counterpart. Picture 3 is a real closed-mouth exposure at that angle (lip press for Nessa, brow action for A and B) or the smile. `closed` changes neither from those control conditions, `info` changes picture 3, `recast` changes picture 2, `both` changes the two. Reuse six cached `info` trials. The two-input `prior` is displayed as context and never enters the factorial calculation. The content of the whole photograph changes. This cannot isolate a single facial feature.
3. Align once by upper-head evidence. Compare the lower boundary of the upper enamel at identical columns in a 600 × 400 crop at a 2048 px parent width. The native widths were 2048 (Nessa) and 1536 (A and B). No dental offset or per-method camera adjustment. Require 24 shared columns. Show the independent edge measurement, shared pair and four-arm intersection separately. The last uses mean absolute vertical error. Each effect is the average of the two differences obtained with the other input held fixed. No independence assumption over pixels.
4. Keep every failure from [the prior screen](../102-bearings/vowel_matrix.py), including weak camera, poor support on detector perturbation, edge p90 above 6 px, cavity conflict or weak test, expression leakage and upper-head band-contrast change. Texture here is a warning about contrast. It cannot certify pore geometry. A missing edge earns no pass. Open both the crop and wider portrait even on a clear result.

| Case | Columns | Closed | Smile | New front | Both | Smile effect | Front effect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nessa AA below | 147 | 23.81 | 19.12 | 22.48 | 16.46 | −5.36 | −2.00 |
| Nessa AA turn | 61 | 12.38 | 3.54 | 12.31 | 4.16 | −8.49 | +0.28 |
| Nessa EE below | 186 | 22.97 | 9.04 | 19.29 | 8.87 | −12.18 | −1.92 |
| Nessa EE turn | 56 | 11.82 | 0.36 | 11.07 | 0.36 | −11.09 | −0.38 |
| A AA turn | 139 | 14.11 | 11.53 | 16.31 | 11.88 | −3.50 | +1.28 |
| B AA turn | 0 | — | — | — | — | — | — |

Five measurable comparisons improved with the same-angle smile at **both** frontal settings. In the remaining one, B's `both` hides the edge. For B with the original front, the median shift on 138 common columns went from +8 px to −4 px. For EE below, the paired median shift was −24 to −9 over 186 columns. All are registered pixels. In EE turn both input changes almost duplicate the smile edge, but the edit retains laughter and changes contrast. The low views still show a discrepancy several times the detection uncertainty. Do not select or mix the most convenient teeth across trials.

The frontal test cleared 4/12 new edits. All three of Nessa's new EE edits passed the coarse screen. The median visible gap narrowed from 18 px to 8, 9 and 11 px. The two-picture variant retained a visible smile. The AA upper edge switched from −9 to +7, +7 or −6 px, with weak cavity evidence in every variant. Only A with explicit motion guidance cleared on AA. Lower rows can reach the crop boundary. No full lower-height conclusion follows. These controls demonstrate a source contribution even when the mesh, pose solver and camera estimator are absent from generation. They do not tell us the true position of a hidden tooth.

## Replay

Start in the [offline environment](../108-evidence/README.md#offline-replay) with the private [cast](../100-cast/README.md#rights) and `readout2`. Choose unused result tags for new outputs. The two plan commands print only. `--stage` prepares local graphs for separate acquisition and never submits them.

```sh
h=proof/110-anchors
export PYTHONPATH=$h:proof/109-mandible:$PYTHONPATH
$p $h/acquire110.py
$p $h/cross110.py
$p $h/inspect110.py matched3 --methods prior seen fixed neutral
$p $h/inspect110.py cross3 --cross --methods prior closed info recast both
$p $h/factor110.py effects1 cross3
$p $h/publish110.py bench110d cross3
$p $a/history.py publish screenfirst4 bench110d
$p $h/publish110.py bench110e matched3
$p $a/history.py publish screenfirst5 bench110e
$p proof/100-cast/replay.py --closed
```

Inspect `.cache/review110/{matched3,cross3}/edits.json`, `effects1/effects.json`, both sets of actual plates and the inspection desk. The two final screens took 13.17 and 42.46 s, the factorial read 0.80 s and the two publications 2.18 and 5.20 s locally. The repeated frontal run reproduced all four earlier images byte for byte and all measurement records exactly. Visual inspection included the originals, crops, material evidence, action portraits and browser reload.

**Spend.** Sixth Canadian A40, 2,961.62 s from creation through verified deletion. Estimate $0.50366 including the 160 GB disk, $3.95489 across these six study leases. Thirty new H3 portraits took 458.177 s frontal plus 1,463.873 s angled recorded worker time. The 18 larger and 12 smaller portraits have individual pinned graphs, histories, hashes and output receipts. Each was downloaded before the next job. Installed versions saved privately. The worker reported a torch/torchaudio version warning. All jobs finished and all six deletion receipts verified. Check the private model and provider restrictions before reuse or publication. No rights determination here.
