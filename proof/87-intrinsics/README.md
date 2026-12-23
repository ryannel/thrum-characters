# 87 · Broad colour correction from two intrinsic-image estimators

[Compare the experimental material](http://127.0.0.1:5288/?asset=hero&room&person=mara) with the [unchanged control](http://127.0.0.1:5288/?asset=packed&room&person=mara). Both are the fully animated study 88 Blender export. The viewer's asset query parameter is just a filename alias. These faces fail the hero bar.

[Marigold appearance](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1) produces sRGB albedo and a material stack. [Marigold lighting](https://huggingface.co/prs-eth/marigold-iid-lighting-v1-1) predicts linear albedo, shading and a residual. Use the [Diffusers intrinsic pipeline](https://huggingface.co/docs/diffusers/en/api/pipelines/marigold) and read the channel order from the pinned model configuration. This study keeps weights and derivatives out of git. Record the model cards and OpenRAIL++ conditions for subsequent review. See also [provider notes](../../docs/provider-terms.md). Nothing is cleared for open release here.

## Measurement before mesh projection

Apply the same synthetic warm side light and a localized additive forehead reflection to every original portrait in linear RGB. Run inference separately on the original and the modified image using the same noise seed. Score absolute sRGB difference, mean absolute log-luminance difference in stops after subtracting one median offset, and the gain and correlation of the original portrait's sub-millimetre contrast. Luminance uses a .012 floor. The central ellipse excludes eyes and lips, with additional nose and lower face exclusions for contrast. This is a stability test. The changes do not undo existing illumination or supply true albedo. Copying shading into fine detail is still possible. The control approximates the broad study 84 correction at the measurement resolution.

On Mara, Ivar, Orla, Arun and Ren at the native 768 px model grid the control measured .2957 stops. Raw appearance and lighting albedos improved to .0517 and .0834 at a cost of retaining only .136 and .158 of the original high-band contrast by linear regression. Transferring their smoothed log gain to the portrait reached .0421 with gain 1.052. Combining 76% of that corrected portrait with 24% of a 63/37 appearance/lighting blend reached .0414 stops with gain .828 and correlation .977. Freeze this hybrid for both held-out subjects.

## What goes into the file

The bake uses 1536 px working images, a 3072 px repacked atlas and more pixels per millimetre on the head. Extend neighbouring skin pigment across the measured eye openings before projecting. Feather the foreground hull into inferred skin colour on the sides. The rest of the body has an inferred base colour under the clothes. The oral chart has a uniform lining. Vary roughness relative to the model's cheek estimate, with an inferred glossier T-zone. A faint high-frequency UV gradient supplies a test normal map. These extras change together in the GLB comparison. They cannot establish a calibrated BRDF or a causal role for any individual texture. Both GLBs reload with the same shape, gaze, walk, camera and lighting.

I inspected all five measurements, raw estimates and reopened runtime comparisons. Forehead glints and temple boundaries recede. The result also looks overly matte and loses definition on Ivar. The side of Arun's beard fades into skin. Lids still show narrow dark lines during closure. There is no subsurface transport. Evaluate a separate geometry-derived relief pass.

## Offline replay in bash

Provision weights once with `.venv/bin/python proof/87-intrinsics/fetch.py` in a network-enabled shell. The two model revisions are pinned and LFS SHA-256 values checked. A cache hit at inference must match the input hash, model and settings. Local stack here uses torch 2.12.0, diffusers 0.38.0, transformers 5.8.1 and Apple Metal. No remote inference. Study 84, 85 and 88 inputs required.

```sh
export THRUM_OFFLINE=1
people="mara ivar orla arun ren"
.venv/bin/python proof/87-intrinsics/challenge.py $people
CHALLENGE=1 .venv/bin/python proof/87-intrinsics/predict.py $people
.venv/bin/python proof/87-intrinsics/sheet.py dev.jpg $people
.venv/bin/python proof/87-intrinsics/evaluate.py $people
RES=1536 .venv/bin/python proof/87-intrinsics/evaluate.py $people
.venv/bin/python proof/87-intrinsics/bake.py $people
.venv/bin/python proof/88-eyes/publish.py light87 $people
STUDY=87 node proof/84-take/check.mjs $people
.venv/bin/python proof/88-eyes/playback.py light87 $people
.venv/bin/python proof/88-eyes/view.py
# Separate shell, same people variable
.venv/bin/python proof/87-intrinsics/review.py $people
```

For held-out Sanaa and Lev use the same commands with "sanaa lev" and held.jpg. Review .cache/light87/NAME/compare.jpg (original, modified, signed error), sensitivity.json, corrected.png, packed-hero.jpg, audit.json, playback.json, take.blend and roundtrip.glb. Per person, two portraits × two models × roughly 9–12 s at four steps. Direct bake 3.5–4 s, master plus export about 5 s. Incremental external cost $0.
