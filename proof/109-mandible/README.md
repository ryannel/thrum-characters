# Which movement can expose the missing teeth?

25 December 2026. **A jaw-only correction cannot reproduce the frontal EE on this rig.** Even allowing any lower-tooth position and the *largest* supported lip opening in each column, the original upper edge leaves too little room across 16.80 of 17.76 comparable projected mm. Median shortage 1.44 mm. On the alternate image from below the shortage disappears, but the measured gap changes too. Do not bend the teeth per expression. This is a diagnostic on Nessa. It cannot certify the correct position of a tooth or the true lens.

[EE isolation](../../.cache/review109/jaw1/ee.jpg) · [AA isolation](../../.cache/review109/jaw2/aa.jpg) · [EE annotated](../../.cache/review109/budget1/ee.png) · [AA](../../.cache/review109/budget1/aa.png) · [Smile](../../.cache/review109/budget1/smile.png) · [Alternate EE](../../.cache/review109/recrop3/ee.png) · [Alternate AA](../../.cache/review109/recrop3/aa.png). Private, clickable on the study machine.

## Separate motion from visibility

Use the reopened `fair2` development file, including its [known regressions](../108-evidence/ACCEPT.md). It provides a controlled comparison with the same five expressive targets. Read each jaw control through Blender at intervals of 0.025 within ±0.30 of the actual value and at that value. Rigidly register the lower vertices with a proper rotation, checking that the residual and upper motion stay under 0.003 mm. Intervene on the row only, the row with the live tongue, a tongue moved by the same rigid change as the jaw, the skin, and the complete live response. The hybrids are for causal isolation. They do not represent a new anatomical rig.

Project through the [fixed cameras](../108-evidence/README.md) with the surrounding geometry in place. At level one, look up the best average of the observed opening, lip band, enamel, lower enamel and tongue overlaps across supported views. Check contacts separately. Reproduce the choices at level two. Detect the lower edge of the upper enamel and upper edge of lower enamel on *the same columns* in a ±9 mm window anchored to the observed upper enamel. Use the longest contiguous runs, at least 0.4 mm each. Record the shared width as well as the distance. Blank is unmeasured.

| Front EE | Jaw control | Opening Dice | Lower teeth Dice | Median gap | Width seeing both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Photograph | unknown | | | 2.56 | 17.92 |
| Previous | 0.246 | 0.910 | 0.078 | 2.88 | 3.52 |
| Change live control | 0.050 | 0.400 | 0 | | 0 |
| Change interior only | 0.050 | 0.910 | 0.728 | 0 | 17.60 |
| Interior only | 0.150 | 0.910 | 0.56 | 1.12 | 17.12 |
| Interior only | 0.200 | 0.910 | 0.32 | 2.24 | 16.00 |

The live 0.05 trial has 92 skin-to-upper-gum pairs at level two. The interior-only one has zero. From below that latter candidate reveals the lower row, yet keeps just 0.64 of the 3.20 mm gap. At 0.20 the row disappears again from below. On AA moving the interior from 0.94 to 0.85 raises lower-tooth Dice from 0.619 to 0.829 from below, but worsens the gap from 20.64 to 18.56 against 21.60. The live tongue clips 33 times against the lower teeth. Transporting the tongue with the lower arch avoids those pairs at this pose. Neither result earns a new jaw recipe. A [separate uncertain turn](../108-evidence/BEARINGS.md) remains in the report.

## A necessary test, independent of the lower jaw

In each column with at least 0.4 mm certain support on both arches in the right order, form the most generous bounds from the original and mirrored detector. Use the deepest *possible* upper pixel boundary and shallowest *possible* lower boundary for the smallest nonnegative gap. Count the *certain* lower pixels for a lower bound on exposed enamel height. These relaxed extrema need not be jointly attainable. The maximum possible aperture depth minus those two requirements gives the latest possible upper edge on the image. [Implementation](../../pipeline/inspection/arch_window.py) and [tests](../../tests/test_arch_window.py). This uses any sufficient pixel count, unlike the longest-run measurement above.

Gold on the diagnostic plate is the sculpt's actual visible upper edge. Teal is the limit. The red strip marks a shortage. With the visible upper edge held fixed, even an arbitrarily positioned lower row cannot supply the specified visible height and gap in that space. A different occluder, lip, calibration, source reading or arch might change that conclusion. Unseen upper edges and crossed ordering are reported. Do not connect separate segments or silently count an occluded tooth as a zero gap.

| Action | View | Comparable width | Insufficient width | Still insufficient with 0.64 mm extra |
| --- | --- | ---: | ---: | ---: |
| EE | front | 17.76 | 16.80 | 13.92 |
| EE | below | 17.60 | 16.64 | 14.40 |
| EE | turn | 14.56 | 11.36 | 3.20 |
| AA | front | 13.44 | 12.32 | 8.64 |
| AA | below | 17.92 | 16.64 | 14.88 |
| Smile | front | 9.28 | 3.84 | 0.16 |
| Smile | below | 17.92 | 0 | 0 |
| Smile | turn | 10.88 | 0 | 0 |

All distances are projected at 0.16 nominal mm per sample. These are geometric image measurements. The rows have correlated pixels. Self-comparison produced zero shortages. Extending the measured upper edge 2.56 mm down revealed shortages everywhere that control had both rows. EE from below had no visible lower row and gives no such control.

## Change the source and keep the rig fixed

Repeat on the [matched edits](../102-bearings/VOWELS.md). Transform all evidence with the upper-head registration and original fixed camera. The first implementation omitted the surrounding mesh and the script stopped when the labels changed. Restoring that depth layer made the material arrays identical on every image. Reprojecting the cached 600-pixel native detector output still changed lower AA overlap to 0.72 against the original detector from below. That pass measured only 7.52 mm of supported AA. For the main comparison sample the original image on exactly the physical grid, then run the same pinned local classifier on the photograph and its reflection. This restores **identical RGB and six identical material masks** for all four original actions and views. Keep both trials. The other acquisitions include known failed camera, expression and contrast checks. They do not replace the target.

In the two edits from below that passed the earlier source screen, no width was short of space against 16.64 mm for each original. AA gap fell from 21.60 to 17.44 and EE from 3.20 to 0.80 mm. EE lip-opening overlap dropped from 0.823 to 0.598, indicating an actual change in the target. Preserve those poses separately. This isolates an acquisition dependency and does not settle the consistency of the five smiles.

## Offline replay

Start with [the setup and pinned inputs](../108-evidence/README.md#offline-replay), [the installed comparison](../108-evidence/ACCEPT.md), local `readout2` and `exposure4`. Use fresh output tags. All evidence is private research under the existing [licence and provider conditions](../100-cast/README.md#rights). No acquisition or rental. External cost $0.

```sh
export PYTHONPATH="proof/109-mandible:$PYTHONPATH"
j=proof/109-mandible
$p -m unittest tests/test_arch_window.py tests/test_incisor_gap.py
$p $j/poses109.py live1
$p $j/poses109.py live0 --level 0
$p $j/poses109.py live2 --level 2
$p $j/separate109.py split1 live1
$p $j/proof109.py jaw1 live2 split1 --mode inside
$p $j/proof109.py jaw2 live2 split1 --mode rigid --light -62
$p $j/window109.py space1 live2
$p $j/overlay109.py budget1 space1
$p $j/alternate109.py recrop2 live2
$p $j/alternate109.py recrop3 live2 --physical
```

Wall seconds in order after the tests were 45.89, 11.56, 94.22, 116.67, 25.66, 27.15, 38.11, 5.62, 15.33 and 100.46. Inspect the JSON alongside both light directions. The original sensor weights and captures are still required. Sanaa and Lev remain reserved.
