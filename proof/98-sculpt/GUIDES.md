# Which joint details belong to E?

24 December 2026. A second body prior can add convincing anatomy while moving the sculpt away from the character. Test that on one fixed topology, with the six fitting images only. No person holdout result is implied.

## Priors

The public [Blender Studio v1.4.1 archive](https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip) has a README in its blend file identifying the v1.4 human assets as CC0. The Rain rig mentioned separately is excluded. Read only the two realistic body objects with their existing modifiers. At subdivision 3 each has 677,442 vertices. Keep the two separate. An average that cancels both sets of structures is unhelpful.

[Meta MHR](https://github.com/facebookresearch/MHR) and [NVIDIA SOMA-X](https://huggingface.co/nvidia/SOMA-X) supplied neutral comparison shapes only. The first is a useful shape and pose space with a large corrective matrix. The second offers an alternative unified anatomical model. Neither model, rig nor output enters this stage of the private character. Keep the releases, conditions and original receipts with the local library. No claim about redistribution follows from the comparison. The hashes in `library.py` pin all the files. A separate online recovery with `--fetch` and offline mode unset is only needed on a cold machine.

## What was measured

Scale to 1,710 mm. Map axes from the neutral guide bones to E, then do broad correspondence at 66, 38 and 23 mm. The only manual coordinates describe the **unchanged public meshes**. One preparation included fingers in the forearm field by mistake. Restrict the field before extracting differences. The second bank uses 61,876 sites of which 38,572 are active.

- Directly transferring the first female sample marginally reduced ankle normal disagreement (0.4%) but raised collar illumination error by 10.9%. With the stronger second filter the kneecaps looked sharper and the collar residual grew by 44.2% on the female guide and 113.2% on the male. Rejected.
- Instead, estimate local nonnegative weights on four possible changes, two scales of the fitted E surface and two public relief fields. Fit band-limited log luminance between 1.6 and 16 mm. Omit each camera’s lighting observation in turn, apply the actual subdivision limit and test five gains. Cross-check the gradient directions against Sapiens and depth. The starting geometry uses all six views. The omissions help **select** a mixture and an amplitude. They cannot establish generalization.
- On `spectrum7` the best relative absolute light residuals were 0.982 knee, 1.002 ankle, 1.014 shin, 0.958 elbow, 0.949 arm, 0.944 collar, 1.002 back and 0.846 neck. This leaves ankle, shin and back with zero direct gain. Blend the boundaries and gently cap changes at 1.55 mm. The resulting 90th percentile / maximum displacement at the knee was 0.104 / 0.379 mm, elbow 0.380 / 0.733, arm 0.409 / 0.787, collar 0.196 / 0.476 and neck 0.331 / 0.539. Small bleed into adjacent zones is expected.
- Compared the three angles and four regions in `review/anatomy-lit-*.jpg`. Changes are subtle at body scale. The collar and elbow read a little more clearly under side light. Mean normal disagreement changes by under 1% in most zones, **including** a 0.8% regression at the elbow. Do not equate lighting agreement with correct shape. Texture, shadows and the character generator can all bias it. The saved `indicated` hierarchy retains the modest result for further checks. No detected new crossings in the hierarchy pass.

## Offline replay

Use the environment in [the study index](README.md) with the public library present. Do not reuse labels for changed experiments.

```sh
$p $s/library.py
$p $s/probe.py
$p $s/compare.py
$p $s/anatomical_detail.py
$p $s/anatomical_bank.py --label public2
$p $s/anatomical_evidence.py --label litinput
$p $s/anatomical_trial.py --label anatomy-delta1
$p $s/anatomical_trial.py --label anatomy-delta2 --width 18 --scale 1.25 --denoise 2.8 --cap 2.6
$p $s/anatomical_blend.py --label spectrum6
$p $s/anatomical_blend.py --label spectrum7 --width 18 --radius 26 --noise .008 --power 1.65 --bias .17 --upper 1.2 --cavity 58
$p $s/patch_stack.py --label indicated --patch spectrum7 --key supported --index trial
$p $s/anatomy_review.py fairshape indicated --labels Incoming Supported --parts knees elbow_r collar calves --views front left45 rear --tag anatomy-lit --level 2 --lights -52 --width 1590
$p -m unittest tests/test_sculpt_anatomical.py tests/test_sculpt_fair.py tests/test_sculpt_infill.py
```

Local timings were 8.86 s for correspondence, 10.28 s for observations, 14.15 and 14.04 s for the two final mixtures, 12.51 s for the hierarchy. Fifteen focused tests passed. No provider inference, rental or charge.
