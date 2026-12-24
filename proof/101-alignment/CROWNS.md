# Follow identifiable teeth through multiple actions

24 December 2026. **A weak coverage test can hide a tooth swap.** Check [the frozen labels on Nessa](http://127.0.0.1:5301/?study=individual2&case=smile%2Ffront&region=UL1&metric=overlap) after [placing the arch](ARCH.md). Same private captures, template, models and study restrictions as [the mouth probe](ORAL.md). Everything in this study ran locally on CPU. Zero new paid calls. Raw private masks, scores, screenshots and label arrays stay outside git.

## Reproduce

Use the [offline interpreter and environment](README.md#reproduce-the-first-comparison) and unused labels. Reuse an existing `capture.json` if available. `crowncache1` has 50 direct and mirror measurements, 25 originals. No image, mask or mesh is read from the network. The direct and mirror images are correlated.

```sh
$p -m unittest tests/test_crown_labels.py tests/test_tooth_depth.py tests/test_crowns.py
$p $s/tooth_capture.py crowncache1
$p $s/tooth_address.py rimclean1 slots2 --capture crowncache1
$p $s/crown_review.py rimclean1 crownbase2 --slots slots2
$p $s/crown_review.py teeth1 crownv2 --slots slots2
$p $s/history.py publish individual2 crownv2 --before crownbase2 --gate
$p $s/oral_plate.py toothdemo rimclean1 teeth1 --titles Placement Sculpted --states smile/front smile/left smile/right45 smile/low --pixels 345 --aspect .51
```

1. Place an automatic prompt grid using only the source image, its calibrated pixel scale and a coarse estimate of possible enamel. The old centred crops use an independent chroma rule. The pinned local SAM 2.1 Hiera small decoder returns three candidates per prompt. Cache packed masks, quality estimates, threshold stability, positions and input identities immediately. 76.39 s for all 25 crops. Keep only the component under the seed. Failing to do this lost a canine because a second, disconnected island expanded its box across the mouth.
2. Reject tiny, fused and implausible islands. Group repeats. Independently segment a flipped image, undo the flip, solve an assignment and retain the high-agreement core, working outline and possible border. Before reading old labels on the centred legacy plates, name the three upper teeth nearest the image centre on each side. Against six old weak labels per actor, Dice was 0.974 Mara, 0.977 Ivar and 0.974 Ren. Each of the 18 exceeded 0.96. This is a label check on familiar front photographs. It confers no 3D or blind-identity result.
3. For the new multi-angle views, use only a fixed earlier mesh to address the hypotheses. Project each connected component by camera, both with and without other occluders. Assign unique slots or abstain. Check jaw, screen order, margin over the next candidate, repeat support, mirror agreement, area, material conflicts, profile overlap and support from another bearing. The profile's apparent first tooth covered more than one front tooth. An impressive overlap with the template canine was unreliable. Mark those frontal profile patches ambiguous. Numbers refer to the template. The detector cannot certify real-world tooth identity or dental health.
4. Save the original photo hash, label array fingerprints and per-observation reasons. Reusing the same slots, compare every new stage with the original exposures, including disappearing teeth. The orange marks on the local address sheets mean uncertain. Out of 135 hypotheses, 84 earned slots across 22 views of five actions. Replaying `slots1` as `slots2` gave identical assignments and legacy scores in 25.32 s. Both sets of 22 re-rendered plates were byte identical to the earlier measurement. The crop pairs with no reliable match remain weak even when the image looks attractive.
5. The comparison report includes observed and projected area, centroid, width and height errors, boundary distance and visibility. Compare the isolated arch with the one behind the lip. Check both sides, the tongue and all enamel in [the whole-mouth report](http://127.0.0.1:5301/?study=wholearch1&case=aa%2Fright45). The original 84-assignment evaluation took 29.51 and 27.02 s. The first fit improved 98 rows, regressed 28, left 537 stable and returned 6 new readings with 25 unmeasured. The gate must return 2. Do not select a winner by counting correlated rows.

A limitation remains. At a three-quarter view the far central incisor can merge with its neighbour. At some bearings individual upper and lower teeth change appearance between images. A regressor can place enamel on the wrong arch. Keep the disagreements visible and separated from pooled enamel. A usable angle for one region may still be weak for another. These are development results. No held identities were opened.
