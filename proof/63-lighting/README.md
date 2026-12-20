# 63 · What Flat lighting revealed

**Working preview, 18 December 2026.** [Watch the 30-second comparison](review.mp4) · [Inspect all five faces in Flat](flat.jpg) · [Reproduce the checks](reproduction.md)

Ren's nose shadow stays in the same pixels when the key light moves. The same bias is visible in the source and survives the skin bake. On the three heads with expression atlases it also comes back around the lips during speech. Orla's nostril and ear have a different failure. Dark details in separate views land in different places on the mesh. The live comparison changes the maps on a fixed head so it is possible to judge these effects separately from a refit.

[Drag the divider on Ren](http://127.0.0.1:5196/?c=ren&shot=Face&hair=0&view=Flat&surface=baseline&split=1) · [Orla with hair](http://127.0.0.1:5196/?c=orla&shot=Portrait&hair=1&view=Beauty) · [Arun in profile](http://127.0.0.1:5196/?c=arun&shot=Profile&hair=1&view=Beauty)

The viewer on 5196 uses the previous heads with local comparison maps, the revised Arun groom and current viewer code. The comparison slider switches surface maps only. Use the [movie](review.mp4) for earlier versus current hair, lighting and playback. The published cast, captured plates and portable exports are unchanged. The fit work below is an isolated replay. It takes effect with a future rebuild.

![Matched frames, earlier on the left of each pair](review.jpg)

## Inspecting a head

The bottom row now controls **Lit**, **Flat**, **Clay**, **Normals**, **Hair**, **Strands** and **Beard** where available. Choose the shot from Camera. Switching inspection modes keeps the camera in place. Use Flat with hair off for the skin, Clay for shape and Normals for surface direction. Hair removes the scalp groom. Strands isolates the contribution of the fine fibres over the cards. Beard controls generated geometry. Pigment captured in the skin remains visible.

[Desktop split](toolbar-ren-preview/comparison.jpg) · [Phone layout](toolbar-arun/390.jpg) · [Viewer check](toolbar-ren-preview/report.json). At seven widths from 320 to 1,420 pixels the controls stayed inside the viewport. Swinging the key from −70° to +70° changed 182,746 pixels in Lit on Ren and zero in Flat. Flat reveals whatever illumination is already in colour. It cannot remove it.

## Capture and texture

New colour prompts request uniformly exposed diffuse colour, with no cast shadows, ambient occlusion, directional gradients or specular highlights. The [screen](../../pipeline/capture_light.py) compares paired regions in linear exposure stops, checks vertical falloff and samples both nasal walls at several heights. It uses coherent changes over multiple samples to reduce sensitivity to natural marks. A third of a stop across broad paired areas and half a stop on the more curved nose are working tolerances. There is no skin tone or character lookup.

An eligible new response has to pass before entering the cache. A rejection gets the original references and a targeted reason on retry. The default allows one extra attempt per rejected image, with a choice of zero to two. Exhaustion stops that capture. Budget the additional images separately. The [compact plan](compact-plan.json) lists 34 primary images, three Studio jobs and up to 11 extra images at one retry. [Zero retries](no-retries.json) and [offline reuse](offline.json) are separate options. No API jobs or re-rolls were purchased in this study. Tests exercised the response and retry paths with fixtures.

The [development cases](capture-development.json) flagged 5 of 17 legacy plates on Ren and 7 of 11 on Orla. The [held cases](capture-held.json) flagged 8 of 11 on Arun, 16 of 46 on Mara and 18 of 46 on Ivar. All five older fronts triggered the check. Ren's front had a −0.776 stop side bias while his later scan had −0.181. The 54 flags in 131 plates are review candidates, without a human-labelled error rate. Existing plates are retained. The test can miss local highlights and symmetric lighting. Angled heads get a coarser scalp check. Crops and UV sheets have prompt coverage only. Geometry maps, masks and the chosen identity portrait keep their own contracts.

### Saved-input repair

The shared skin bake estimates a smooth exposure field from registered sources and surface orientation. It leaves local colour and fine surface detail in place. At displaced alar edges the normal and diffuse evidence have to support a correction. For ears, two sources must agree before the posterior fill is suppressed. The working preview stages the same class of correction on fixed UVs with mesh checks, including a full-detail normal study. The earlier intervention in the production bake still needs validation in a complete export.

| Head | Bridge imbalance in the atlas, stops | Larger nose-wall reading in Flat, stops | Peak smile width, mm | Visible upper/lower enamel projection, mm² |
| --- | ---: | ---: | ---: | ---: |
| Ren | 0.445 → 0.176 | 0.573 → 0.053 | 57.37 → 56.47 | 407.81 → 386.88 |
| Orla | 0.634 → 0.276 | 0.615 → 0.152 | 57.33 → 56.25 | 361.41 → 338.74 |
| Arun | 0.671 → 0.286 | 0.428 → 0.050 | 59.62 → 59.19 | 333.47 → 309.60 |
| Mara | 0.326 → 0.209 | 0.245 → 0.211 | 57.77 → 55.79 | 403.13 → 353.56 |
| Ivar | 0.707 → 0.312 | 0.626 → 0.107 | 60.39 → 59.10 | 386.19 → 354.64 |

[Atlas measurements](live-grade.json) · [Matched Flat measurements](flat-renders.json) · [Nose, nostril and ear](skin.jpg) · [Ear with and without hair](ear.jpg) · [Cheeks](malar.jpg)

The screen flagged Ren, Orla and Ivar in the old Flat renders. None of the five new images triggered it. The comparison renders the skin's Albedo mode, which is the same skin pass as Flat with the scalp and beard geometry hidden. Both images use the first frame's landmarks, the same mesh, camera, scale and pose. The two atlas runs on separate working copies gave identical reports. High-frequency RMS stayed within 1.2% on the measured skin. That aggregate cannot certify individual pores. One forehead-to-cheek difference grew from 0.180 to 0.374 stops on Mara and from 0.249 to 0.273 on Arun. Orla's left ear qualified for repair. Her other ear and both ears on Arun and Ivar stayed outside that correction. Some shading remains near the eyes. [An angular source places the eyelid incorrectly](eyes.jpg), so projecting that detail back onto the face would risk a second edge.

[Expression textures](mouth.jpg) use a separate adjustment at the edge of each tile. A core lip correction requires agreement with surrounding skin and across poses. It applies a shared linear gain to RGB and preserves coverage. The side mismatch on the outer skin fell in all 24 tiles, and inside the lips in 21. Ren's pucker and Ivar's jaw and pucker stayed unchanged in the core. Neutral lip mismatch fell from 0.662 to 0.082 stops on Ren, 0.605 to 0.050 on Mara and 0.853 to 0.175 on Ivar. Orla and Arun's compact captures have no equivalent atlas.

## Likeness and movement

[Orla against her portrait](render-orla/registered.jpg) · [Arun against his portrait](render-arun/registered.jpg) · [Smile comparison](smiles.jpg) · [Landmark measurements](landmarks/orla.json)

Orla's neutral mouth was already narrower relative to pupil distance than her chosen image, 0.817 versus 0.851. The revised Soft smile measures 0.860. The lip-to-chin measure still differs, 0.593 versus 0.667. Some of that difference is already present in the generated front at 0.629. Expression, camera and the placement of landmarks all affect those ratios. These comparisons support changing playback first and keeping the neutral anatomy and tooth size.

Soft now uses closed lips. Smile blends one quarter of the strong pose with three quarters of the gentler one at its peak, down from half strong. This is a shared performance choice. Full expressions, speech, laughter and the underlying controls remain available. On Orla, the aperture fell from 10.20 to 9.36 mm and projected gum area from 44.51 to 26.32 mm². Soft showed no projected teeth on any head. [Earlier playback](smile-before.json) · [Current playback](smile-after.json) · [Contact sweep](contacts.json). Across 3,300 sampled intervals at 30 Hz for levels 0 and 1 and 15 Hz for level 2, the tongue, face against dental arch and inner cheek checks recorded no contacts. The original lining checks still run.

The [outline replay](outline.json) isolated a separate fitting error. The earlier segmentation dropped much of Orla's head against a background gradient. The fallback uses local background colour evidence when the primary mask loses substantial area. A low-confidence opposite side now contributes less to a paired contour adjustment. [Before](outline-before.json) and after, Orla's unlabelled overlap improved from 0.513 to 0.994. The other four masks were identical. The contour stage reduced her mean jaw residual from 0.551 to 0.178 mm and temple residual from 1.247 to 0.416 mm. Three other heads retained identical positions at this stage.

The isolated downstream fit had mixed results. On [Orla's two held obliques](fitted-orla.json), mean contour error changed from 1.440 to 1.419 mm and 1.386 to 1.414 mm. Normal errors grew by 0.013° and 0.061°. [Arun's held errors](fitted-arun.json) grew by less than 0.001 mm. The fix recovers missing evidence. These small mixed changes do not demonstrate recovered likeness.

## Hair and beard

[Before and after](hair.jpg) · [Rotating the light](lighting.jpg) · [Temple with cards and strands separated](temple.jpg) · [Chin and stubble](facial-hair.jpg)

The viewer derives shadowing from local groom density and the light direction. Neighbouring fibres share a direction for the broad highlight, while individual fibres retain variation. Cards receive light and shadow with the fibres. The density field follows the roots and accounts for the cut setting. It does not recompute the entire volume for each gust. The web lighting and fine beard strands require the viewer. Portable meshes and Blender do not acquire that shader. Lower detail levels rely on their available cards and skin colour.

| Head | Front interior background transmission | Individual check |
| --- | ---: | --- |
| Orla | 6.66% → 5.60% | Within portrait-supported hair, 2.10% → 1.52%. A direction change remains at the temple. |
| Arun | 0.34% → 0.22% | Upper locks follow observed flow more closely. The low front hairline ruled against lowering the entire groom. |
| Ren | 22.70% → 21.69% | Large openings remain between separated locks. No aligned portrait mask for this measurement. |
| Mara | 1.63% → 1.28% | The largest side opening moved. Check the same pixels before interpreting the maximum. |
| Ivar | 1.15% → 0.26% | Light stubble stays on the short-hair path. |

[Interior transmission](transmission.json) fell in all 21 views. The [saved-frame replay](checks/63-replay-doc.log) reproduced both the transmission and card reports byte for byte. A low value alone does not establish a good hairstyle. On Arun at −1.15 radians the new largest opening grew from 6.99% to 7.63% at that location. A rear opening rose from 5.63% to 5.69%. On Mara at −1.5 radians the reported peak rose from 17.86% to 42.42% as the surrounding ring crossed the measurement threshold. At the new location the earlier value was 42.79%.

[Orla's portrait fit](render-orla/fit.json) improved in colour distance from 3.53 to 2.05. Mask overlap slipped from 0.8229 to 0.8216 and the 90th percentile edge distance grew from 7.96 to 8.22 mm. [Arun's fit](render-arun/fit.json) improved from 0.8572 to 0.8747 overlap and from 6.77 to 4.34 colour distance. Median direction error fell from 16.96° to 16.73° but the mean rose from 22.98° to 23.05°. The chosen portraits were used during fitting.

The shared comb adjustment requires a compact cut, exposed upper locks and observed direction support. It protects the part and measured guides. It moved 70 of 2,600 guides on Arun. [With the shader held fixed](direction-fit/fit.json), median error fell from 18.24° to 16.92°. The [strict motion check](hair-motion.json) sampled 12 poses at each detail level, including 62,547 individual fibres at full detail. No head crossings were reported at those samples.

An [additional temple adjustment](part-trial.jpg) was rejected. It increased median angle error on both Orla and Mara and exposed a low-detail collision on Orla at Speech frame 49. The retained card-width guard uses posed scalp attachment and narrows only intersecting spans. It touched a single card out of 675 in the failed trial and left all cards in the five current heads unchanged. [Failure](turn-motion.json) · [Guarded replay](guarded-motion.json) · [Additional poses and gusts](guarded-more.json) · [Current cast](card-width.json)

Dense, longer beards now get more continuous coverage along existing shafts. The same geometry was tested in [turn](runtime-turn.json), [speech](runtime-speech.json) and [smile](runtime-smile.json). Across 423 frames of Arun's 36,539 roots the runtime check found no contacts. Total variation fell at the three measured angles. The strands-only residual at 57° rose from 1.506 to 1.533 and the −30° peak grew from 108 to 112. [Before](beard-before.json) · [After](beard-after.json)

## Scope of verification

[Python unit checks](checks/tests-63-wrap.log) · [JavaScript unit checks](checks/js-63-wrap.log) · [Viewer build](checks/63-build.log) · [Film settings and hashes](review.json) · [Cross-check of live maps, frozen meshes and motion](checks/63-evidence.log) · [Commands](reproduction.md)

The film pairs Orla Soft and Smile, Arun Speech, Ren Flat speech, Mara Smile and Ivar Flat speech. Both sides use the same time, framing, light trajectory and wind. It samples 456 frames at 15 fps. The last three heads provide comparisons outside the main grooming subjects. Previous studies and interim trials are preserved. Use the linked evidence above for the delivered version.

This was an offline development pass on saved assets with targeted fit and groom replays. The next publication must still run the normal build, motion, export and publication checks. An acceptance rate for new generation prompts, exact likeness and artifact-free motion at untested angles remain open.
