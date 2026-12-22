# Orla • what reaches the surface?

22 December 2026. Start with the [signed face beside the revised front](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=fa3b274e5c3db58582bd3cef605395619958aca44d2a7896db6c0984cdabb3c2&u=Front&v=Front&region=Face&faces=b6a6c58215bdfa95ba9964f1ee481f462de551e963b430a1a9e904434b0d8fcb), then [inspect the eye in the first hollow](http://127.0.0.1:5204/sculpt/?walk=877f57db9e531b0e5f691d948f8b06db09e548ffe9793190e1e7d079dd5e4203&run=joint&region=head&x=0.001776&y=-0.394886&z=6.5&mode=clay). No second camera has been accepted. All photographs, predictions and exported surfaces stay in the local private banks.

## Change wording without changing inputs

[Compare the exact prompts and all inputs](http://127.0.0.1:5204/references/?person=orla&a=6d7e7d5b32db2bc5c8ddada75eecdff94e138b7955ae713e616e13f715c9645e&b=fa3b274e5c3db58582bd3cef605395619958aca44d2a7896db6c0984cdabb3c2&u=Front&v=Front&region=Face&faces=b6a6c58215bdfa95ba9964f1ee481f462de551e963b430a1a9e904434b0d8fcb&prompts=1). Both captures start directly from the signed four-view design, the joint drawing and the native 256 × 256 face from the same sheet. Studio corrects five spelling errors and uses opaque swim covers. Revised covers uses the saved user edit verbatim. Each is a single 5,632 × 8,448 exposure. No previous generation, auxiliary portrait or LoRA enters either graph. Adding an explicit reference to freckles restores some colour variation. The earlier prompt and [crop alone](POSE.md#does-a-face-crop-help) did poorly here. Wording, coverage and eyes changed together so these two pictures cannot isolate each cause.

The signed front has 49.9 px between pupils. The two outputs have about 296 and 302. Higher contrast and additional small marks cannot establish the location of actual freckles, pores or folds below the source resolution. Inspect the lashes, smile and jaw at equal pupil scale. On both, fine upper lashes remain and there is about 0.58 stop of cheek bias and 1.18 stops under the chin. Exclude these from approval as flat skin texture.

## Inspect cover edges

[Across the waist](http://127.0.0.1:5204/references/?person=orla&a=8b35aab7039bad311d47d81225177f25e3e17f8c7df0abd86b86c067abcd94cd&b=8ebf13e13d3a86b5be6fef1c222792b6ad9ec3997e7b3f51af75c4e9dd1f8d22&u=Front&v=Front&region=Waist&l=nearNormal&r=nearNormal) · [Upper covers](http://127.0.0.1:5204/references/?person=orla&a=8b35aab7039bad311d47d81225177f25e3e17f8c7df0abd86b86c067abcd94cd&b=8ebf13e13d3a86b5be6fef1c222792b6ad9ec3997e7b3f51af75c4e9dd1f8d22&u=Front&v=Front&region=Neckline&l=nearNormal&r=nearNormal) · [Extra colour control on intact skin](http://127.0.0.1:5204/references/?person=orla&a=8ebf13e13d3a86b5be6fef1c222792b6ad9ec3997e7b3f51af75c4e9dd1f8d22&b=8ebf13e13d3a86b5be6fef1c222792b6ad9ec3997e7b3f51af75c4e9dd1f8d22&u=Front&v=Front&region=Waist&l=controlZ&r=control). The viewer opens the same camera and crop on both sides. Slopes show adjacent raw depth differences at fixed display gain. Do not infer thickness from the false colour.

Each cell gives the median turn in degrees across the visible boundary / on the two adjacent strips. Read the underlying unit vectors across a four-pixel span and place the flanks eight pixels away on each side. The mask distance gives the sampling direction. The script never blurs either measured field. On the lower cover, **waist** is the uppermost pixel in each column, **lower** is the remaining sampled perimeter. Different coverage puts these tests on different skin.

| Registered prediction | Image left | Image right | Waist | Lower |
| --- | ---: | ---: | ---: | ---: |
| Studio, torso crop | 8.54 / 2.36 | 5.56 / 3.37 | 22.67 / 3.06 | 13.77 / 4.95 |
| Revised, torso crop | 6.00 / 2.24 | 3.78 / 2.88 | 0.49 / 1.00 | 6.62 / 6.30 |
| Revised, full frame | 7.95 / 4.53 | 7.87 / 3.79 | 1.17 / 2.42 | 14.45 / 4.21 |

The revised waist is much cleaner. A ring still shows on the upper patches. The lower perimeter touches leg creases, and the wide and tight measurements tell different stories. On the revised crop none of the four median depth steps exceed the neighbouring median. The absolute truth under each cover remains unknown. Adding a flat blue mark on an otherwise unchanged abdomen shifts the revised predicted normal by 3.77° at its edge and 0.28° at distance. Colour can make the predictor report shape even without a physical change. Keep the covered region out of skin evidence. Treat unexpected rim relief as a question for an independent view.

The [map record](cover-evidence.json) contains both grids, counts, median excess, upper tail, point map ratios and the paired control. The whole predictor returns 682 × 1,023 usable image samples. The torso is 768 × 1,024 on a different physical footprint. Neither map is an 8K scan.

## Test the first hollow

[Compare the two reloaded meshes](http://127.0.0.1:5204/sculpt/?walk=877f57db9e531b0e5f691d948f8b06db09e548ffe9793190e1e7d079dd5e4203&run=joint&before=1&versus=previous&region=head&x=0.001776&y=-0.394886&z=6.5&mode=clay) · [Read the strict errors](http://127.0.0.1:5204/sculpt/?walk=877f57db9e531b0e5f691d948f8b06db09e548ffe9793190e1e7d079dd5e4203&run=joint&region=head&x=0.001776&y=-0.394886&z=6.5&panel=quality&band=0&qa=8e1b4487e836ea6410f1279c6776e083fca9b954b24ccd3dc2dbcb92bdef325b). Use the original `sculpt.sequence.stamp` at 1,364 × 2,046. Its 1.71 m scale is a design convention. Only this front defines the first camera. The two controls differ only in fitted heights. Both preserve the outline, project the solved range exactly after GLB reload and remain single open surfaces with no folds or transverse intersections.

An [earlier exact silhouette match](http://127.0.0.1:5204/sculpt/?walk=3c4f38d70e1ff9b5c0d602f8fa8f7a5e0a0dff8f16932bcdb8a8ee19cc04f7fe&run=joint&before=1&versus=previous&region=head&x=0.001776&y=-0.394886&z=6.5&mode=clay) still lost 39 pixels from one eye. The warm-colour mask excluded the white. The repair admits an enclosed island only inside an eye when **all** the original depth samples support it. Every other original depth and normal value is unchanged. Check open limb gaps separately.

On the revised source, forcing the original point map through every measured ray matches 100% within 1 mm and only 6.16% of triangle directions within 5°. Screened integration gives 65.44% and 89.52%. Inspect the streaks near the temples and the soft eyelids. A perfect replay of fitted heights can coexist with poor observations or a poor fit. **Do not lock either.**

## Panel and dedicated head

[Inspect the proposed head against the signed front](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=e4f67dbe4bf13046afe32a90eddd5dde2896df8e3d406fa01ed77ddacec72e48&u=Front&v=Front&region=Face) and [check its transfer](http://127.0.0.1:5204/references/?person=orla&a=e4f67dbe4bf13046afe32a90eddd5dde2896df8e3d406fa01ed77ddacec72e48&b=a56e00f081d234e21e4cb0db162323adb5835f9d7e63fd34ad78e504ba71afd9&u=Front&v=Front&region=Face). Panel used the native first view and a 256 px crop. The eyes disappeared. Flush restored the open-eye instruction and used the proposed 1,530 × 2,624 face panel. It recovered open eyes and repeated the hair, brows and lashes. Freckles weakened. Two changes mean this comparison cannot isolate the effect of resolution. Neither image qualifies for the hollow.

[Check the lower border in the near normals](http://127.0.0.1:5204/references/?person=orla&a=8ebf13e13d3a86b5be6fef1c222792b6ad9ec3997e7b3f51af75c4e9dd1f8d22&b=381deef3d3aa27aa1b4199e7ae5f22858e892d60944324e2244040186312e0cf&u=Front&v=Front&region=Waist&l=nearNormal&r=nearNormal). The median turn increased from 0.49° on Revised to 21.74° on Flush. The diffuse upper border also makes edge placement uncertain. Keep colour and surface review separate.

Panel took 290.217 s and Flush took 318.763 s. Each had seven predictions. Another 21 measurements used the existing Revised front. No automatic retries. Verified deletion of the Montréal A40 brings the RunPod estimate to $6.894 of $10, including $0.318 for this session. The proposed face sheet was a separate Nano call.


## Offline replay

Start with the exact private capture folders under `.cache/body83/realism`, their `observations`, the earlier comparison banks and the current viewer. The scripts reject changed inputs. No private art is in Git. For a fresh draft use a text file and `h3_revision.py NAME --draft PATH`. The untracked `h3_studio.py` is a local scratch copy. The script reads only its literal `STUDIO` text. [Submitted Studio](h3_studio_sent.py), [Revised](orla-feather.json) and [Panel](orla-panel.json) stay separate.

```sh
export THRUM_OFFLINE=1
for take in studio feather panel flush
do
  .venv/bin/python proof/83-body/h3_framed_review.py --take "$take" --check
  .venv/bin/python proof/83-body/h3_source_fields.py check --take "$take"
done
.venv/bin/python proof/83-body/h3_face_fidelity.py --check
.venv/bin/python proof/83-body/h3_cover_review.py --check
.venv/bin/python proof/83-body/h3_capture_review.py --take feather --check
.venv/bin/python proof/83-body/h3_sample_job.py check
```

Studio took 303.787 s and Revised took 318.68 s. Each had seven geometry predictions and no retries. The single Montréal A40 for both was deleted after 27.1 minutes, about $0.278 with disk. [RunPod accounting](../../.agents/skills/thrum-runpod/SKILL.md) includes setup, transfers and idle time.
