# Upper ear and temple

[Same head and lighting](profile.jpg) · [Both ears and five cameras per side](profile.json) · [Map digests](profile-digests.json)

The distorted lobe, the missing dip above the ear and the line across the upper rim had different causes. In profile, the early projected material gave the ear a second lobe. From the front, part of the free edge was too close to the temple. Fixing those problems exposed a shorter diagonal on the rim. It survives without scalp hair.

## Which view owns a fold

The [earlier frontal comparison](../diagnostics/ear-update.jpg) and [temple study](../diagnostics/temple.jpg) show the geometry work. A profile normal field can place the prominent rolls if the corresponding folds agree at both ends and on separate spatial samples. A weak, displaced or already aligned response does not trigger a new registration. A full capture with calibrated ear macros retains its own detail path. A compact capture has no per-pixel depth on either profile.

The frontal fit follows the top edge of the ear below the temple. The frontal portrait and the separately generated scan must agree on the direction of the correction after accounting for a common shift at the free rim. The fitting step keeps the free rim in the solve. It can also change the adjacent temple when both images show it covering the ear. An accepted movement has to lower the error in both views. The support width is tied to the image mask operation. A small isolated nick or an absent second observation leaves the previous geometry alone.

## A camera boundary on the cartilage

I held Arun’s head, expression and material inputs fixed and replayed the last part of the skin bake. The [stages before](profile-transfer-old.png) and [stages after](profile-transfer-new.png) show the projected surface and the camera weights. The word “Join” in the images denotes the surrounding scalp repair. It did not cause this line.

At one visible crossing in the 668 px right 10° crop, the red channel jumped as the profile stopped contributing. The source values below are nearest chart samples for x = 308 and 311 at y = 185. The points are about half a model millimetre apart. This location was used during development. None of the solver inputs include these coordinates.

| Stage | Earlier pair | Revised pair |
| --- | --- | --- |
| Before the ear study | 188.31, 190.41 | 188.31, 190.41 |
| After the profile | 163.61, 190.41 | 185.32, 190.41 |
| After frontal detail | 154.78, 165.08 | 166.86, 165.05 |

[Earlier trace](profile-old.log) · [Revised trace](profile-new.log) · [Applied to the rebuild](profile-application.json)

The revised [profile transfer](../../../pipeline/profile_ear.py) bounds the camera weight near a loss of visibility. It uses twice the 0.9 mm scale already used to register folds. Distance includes the local normal, so two oppositely facing sides of a tight fold cannot suppress each other. The operation can only lower existing support. Leaving out the side contribution in the front-facing bowl caused a pale patch. A wider trial affected more of the bowl without resolving a separate failure.

The profile limit affected 5,562 texels on the right and 4,332 on the left. The same test on Orla left all three maps byte-identical. Ivar, Mara and Ren have dedicated ear studies. The new fallback is not used on those sides. The [tests](transfer-tests.log) cover sampling density, reflection, opposing surfaces, weak and absent support and the choice of photograph shown in review.

**Residuals.** The short dark edge fades in the colour view. The whole region still has a strong normal turn. The maximum measured normal response in the right upper attachment changed from 31.99 to 31.76 at 10° and 31.97 to 31.78 at 20°. Both still trigger inspection. The corresponding peak colour contrast increased slightly from 11.43 to 11.62 and 11.48 to 11.57. The 0° right peak also increased from 11.64 to 11.88. All ten clay frames were unchanged. This test isolates material transfer on intermediate geometry. Use the complete rebuild comparison to judge the silhouette.

## Trusting the preview

When a packed material image is decoded with transparency, the browser can multiply the roughness and occlusion by the facial hair coverage channel. That changed 129,676 rendered pixels in a three-view comparison even though the same map was supplied. The colour and tangent views alone missed the problem. The [test](../../../tests/verify_surface_preview.py) loads the original head, replaces the packed map alone, then reloads the three skin maps together. It compares all rendered pixels. Disabling alpha premultiplication when previewing maps made the images identical to the normal GLB renderer. See the [failure](preview-before.json) and [isolated fix](preview-trial.json). All the before and after comparisons used to assess the complete builds load the exported assets directly.

```sh
python -m unittest tests.test_profile_transfer tests.test_pinna_span tests.test_pinna_join
python tests/verify_surface_preview.py arun orla ren ivar mara --out .cache/surface-preview.json
```
