# Frozen motion measurement test

24 December 2026. **Protocol `locked1`, SHA-256 `4fd3ec88ae4b0f7084a8e07aee5ff4b2f9a7001d890375a731d075fcdbfacb41`.** The private seal at `.cache/review101/seallocked1/protocol.json` records verified observations, the two complete development outputs, settings, environment and the files used by the experiment. Recorded before opening the third character. [Acquisition and split](ACQUISITION.md) and [frequency test](DETAIL.md) apply. Sanaa and Lev stay reserved. This tests a measurement and deformation procedure on new geometry. Identity fidelity and oral mechanics are independent gates, already failing on the stock fixtures.

## Replay the test

Use the [offline environment](README.md#reproduce-the-first-comparison). The original development set is `dev1`. The following illustrates a fresh set of labels. Do not retry a held subject, adjust its pose, pick another camera or tune thresholds after seeing it. Reruns on the same actor are replication. Use another unseen actor for a new blind test.

```sh
$p -m unittest tests/test_timing.py tests/test_cohort.py tests/test_motion_detail.py
$p $s/benchmark.py develop devnext
$p $s/cohort.py nextsignals fixtureadevnextlayer fixturebdevnextlayer
$p $s/desk_check.py checknext --study nextsignals --sample cohort
$p $s/benchmark.py seal nextlock --development devnext
# Before opening the held inputs record the printed digest with the experiment.
$p $s/benchmark.py transfer nextlock --development devnext --seal "$digest"
```

`benchmark.py` refuses changed receipts, model hashes, environment and source files. A start marker is written exclusively before the held run, even if the build fails. A local file is a reproducibility guard, not an access boundary. The primary evidence is kept in the original fixture directories and private series records. For each actor the experiment builds `stock`, `broad`, `folds` and `refined` copies, reopens each, measures two cameras for each of three gestures, projects pairs of views to a fixed rest chart, keyframes four transitions on the final editable copy and reopens it again. A paired registration rejection stays visible. Both neutral cameras are used. Only frontal actions are fitted. See [the development comparison](http://127.0.0.1:5301/?study=signals1&instruments=detail840&motions=brow&find=forehead). Follow a cell to its individual comparison, then use Across the cast to return. The per-actor comparison suffixes are `whole` (stock to refined), `coarse` (stock to broad), `layer` (broad to refined) and `feedback` (first map to refined).

## What the two development cases demonstrate

The build took 192.46 s locally with $0 provider cost. Both front and oblique neutral portraits were used. A’s oblique actions were all measurable at camera level. B’s oblique smile was rejected for registration. Inspect the map of actual measurements, which contains many weak individual regions. The `layer` comparison flagged 10 regressions and one loss on A, seven regressions on B. There were 89 individual improvements on each. These include effects outside the fine band. In the 0.84 mm channel alone, the two fitted cameras yield 114 improvements, zero regressions. The excluded obliques yield 19 improvements, 13 regressions and one loss. That difference is a warning against treating frontal agreement as success.

The [cohort ledger](cohort.py) pairs each actor with their own baseline under the same evidence, split, camera and measurement identity. It checks common measurement code and units across actors. It keeps missing tests, currently failing regions, coverage losses, rejections and the distinction between the held actor and the excluded camera. `--gate` exits 2 after publishing if any pair regressed or lost evidence. The multiple-view filter includes affected regions and their other observations. It does not assert that every camera agrees, or that counts are independent.

## Motion rather than only stops

Open `.cache/review101/fixtureadev1/refinedplay/sequence.blend` or `orbit.mp4` in that folder. Repeat for B. Every 24 fps take has 57 samples with moving light and camera. Each vertex is measured twice per frame with the same keys and subdivision, once with the packed detail stage and once without it. Material area weights keep dense topology from dominating a patch. Transfer of a known exposure is tested by projection onto that region’s endpoint difference, deviations orthogonal to the path, half-response timing, unexplained movement in quiet areas, peak movement, acceleration and triangle strain. The timing test assumes this specific eased sequence. Nonlinear anatomy can have a different expected path. Independent frame-by-frame observations are needed to judge real timing.

All static endpoints replayed with zero measured vertex error. The spatial displacement of the wrinkle layer left its straight path on four regions of A and six of B. The wrinkles rotate with the changing cheek normals. Keeping signed height separate from the spatial vector gave 92 measurable responses per subject, all following the control. A counterfactual constant height returned 92 missing responses on each, with the other 44 below the measurement floor per actor. These are control tests on the evaluated geometry. They do not prove matched reference timing. Forehead lines in the moving-light close-ups are much easier to see during a brow raise than in the smile.

**Both stock setups fail contact checks on all 57 frames.** Eye/skin and oral intersections are visible in the ledgers. Stock teeth do not supply a separate gum material, so some within-plate contacts include crown seating. Treat raw counts as topology-dependent alarms. Broad identity is too template-like, lips and mouth interior fail clearances and eyes are poorly seated. Keep these tests distinct from the separate [blink and contact](PASSAGE.md) and [vowel](VOWEL.md) evaluations on the hero. An engine reimport is still outstanding for these fixtures.

## First held result

Ran once after pushing [the freeze](https://github.com/ryannel/thrum-characters/commit/9163bec), using `transfer locked1 --development dev1 --seal 4fd3ec88ae4b0f7084a8e07aee5ff4b2f9a7001d890375a731d075fcdbfacb41`. Read [the cast and view matrix](http://127.0.0.1:5301/?study=signals2&instruments=detail840&motions=brow&find=forehead), [all stages against stock](http://127.0.0.1:5301/?study=reach2&concern=risk), and the [excluded outer eye](http://127.0.0.1:5301/?study=fixtureclocked1layer&case=brow%2Fturn&plate=detail&metric=detail840&region=outer_eye.R). Series receipt `5f541c98ac2213a619bfc0e9b234feb837a2d6fb89aa39a7cde42c4349335d32`. No change of code or settings. The held character and all six observations are now seen. The build took 102.36 s including the clip, $0 additional spend.

* Frontal fine band, 57 improvements and zero regressions. Excluded oblique actions, 15 improved, four worse, 38 stable and 42 unmeasured. The right forehead on brow raise improved from 3.26° to 1.30° in front and 2.46° to 1.51° in the excluded view. The left went from 3.09° to 1.30° and 4.16° to 2.07°. All four still warrant inspection. Compare `honest1.jpg`. Visible relief in both views is softer than the photograph.
* The oblique right lower lid on brow raise worsened from 2.02° to 3.26°, the outer eye from 4.17° to 4.68°. The other two fine regressions were the left lower lid and right nasolabial region during AA. There was another failure of the resting lid angle. On smile, there are isolated lumps near the outer eye where the photo has distinct radiating lines. The measured plate and rotating clay show a substantial mismatch in the shape of the opening too. Inspect `honest2.jpg` and `honest3.jpg`. Do not use the success on forehead folds to certify the rest of the face.
* All 57 frames decoded and were inspected. The 89 detectable height responses and 113 surface responses in this clip followed the controls. Three spatial relief paths deviated. Endpoints matched. All 57 frames had contacts. The face is still template-like and the open vowel is especially poor. This experiment demonstrated a transferable observation and wrinkle response on some regions. It failed the anatomy, likeness and unrestricted camera-transfer bars.

```sh
$p $s/cohort.py nextpanel fixtureadev1layer fixturebdev1layer fixtureclocked1layer --gate
$p $s/windows.py heldbrow broad refined --actors fixtureclocked1 --region forehead --action brow --views front turn --names 'Before relief' 'Recovered motion' --pixels 408 --light -61
$p $s/windows.py heldsmile broad refined --actors fixtureclocked1 --region right_eye --action smile --views front turn --names 'Before relief' 'Recovered motion' --pixels 360 --light 47
$p $s/windows.py heldeye broad refined --actors fixtureclocked1 --region right_eye --action brow --views front turn --names 'Before relief' 'Recovered motion' --pixels 360 --light -51
```
