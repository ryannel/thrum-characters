# What a reference can establish

21 December 2026 · [Inspect](http://127.0.0.1:5204/references/?study=contour&areas=1) · [Replay](HANDOFF.md) · [Pinned inputs](sources.json) · [Attempts](attempts.json)

## Recommendation

[Reviewed cast](http://127.0.0.1:5204/references/?batch=approved) · [Walk through the decisions](http://127.0.0.1:5204/references/?batch=approved&guide=1) · [Five development sets](http://127.0.0.1:5204/references/?batch=development) · [First test results](http://127.0.0.1:5204/references/?batch=first) · [Replay](HANDOFF.md#selected-sets)

Use the ten original hairless head views, eight level full-body views in a low A-pose and six close views of the right hand and foot. Preserve 8K colour on the two turns. Align body fields on a half-size 4K grid. Use 4K for every hand and foot sheet. An eight-tile head guide keeps the full figure recognisable from more angles. All later requests take the corresponding colour as input. Each new body starts a new set. Keep the approved body, even when a redraw looks plausible.

The most useful new skin is on the upper back, shoulders and hip sides. Use opaque V-shaped colour masks and smooth technical fields, with low confidence beneath the material. For the rough fit, use the four primary and two rear obliques as a starting comparison, keeping the other two out of that score. Retain all eight for colour and diagnosis. Inspect the wrists, projected fingers and actual yaw. A strict eight-view intersection cuts away more of the outer arms on every development character.

## Coverage

**Use opaque colour coverage and exclude garment edges from shape evidence.** The biggest gain comes from uncovering the upper legs, upper back and shoulders. No clothing test establishes the shape or pigment under it. A stylised blue region can still cause the generator to draw tension, buckles and lift.

[Inspect the backs](http://127.0.0.1:5204/references/?a=145b509bcfa7718c6455bbb42a05091142e39acca1ee87deb601ec683e191048&b=794edf90d038cfb97040696604894b2bb06991c8de0a607190772b3f71ccf229&person=orla&study=skin&u=Rear&v=Rear). The proxy selects warm pixels within the main connected silhouette. These are shares of image pixels. Repeated visibility and foreshortening preclude a body area interpretation. Inspect the skin channel beside the colour to judge the mask.

| Orla · four-view 4K | Front | Rear | Forward extent* | Peak down from crown |
| --- | ---: | ---: | ---: | ---: |
| Sports control, same build brief | 71.4% | 70.0% | 18.3 mm | 27.8% |
| Continuous shell | 55.4% | 54.5% | 20.8 mm | 28.6% |
| Flat panels | 66.2% | 63.8% | 25.2 mm | 28.8% |
| Shaded panels | 65.2% | 62.4% | 19.8 mm | 28.9% |
| Standard swimwear | 85.9% | 85.9% | 18.8 mm | 29.2% |
| Digital swimwear | 85.6% | 85.7% | 21.3 mm | 28.4% |

*The [left-facing profiles](http://127.0.0.1:5204/references/?study=coverage) use the frontmost contour at 38% of height as the reference for the chest maximum from 24 to 33.5%. The [script](measure.py) median filters over 0.4% of stature. Scale assumes 1.71 m. A changed abdomen, posture or camera can move this number independently of breast shape. One generation per condition cannot separate sampling variation from the clothing effect. The measurement distinguishes a lower contour from a larger one. The widest result has [little front shading](http://127.0.0.1:5204/references/?study=material). The sports band cuts across the turn into the ribcage. The single shell bridges that turn and hides the waist. The digital swimwear still has a visible clasp. Mask the band and strap boundaries even if the maps look smooth.

### Neckline and hip coverage

Human scan protocols support the goal of a soft, non-forming fit. A [scanwear comparison](https://link.springer.com/article/10.1186/s40691-023-00343-x) discusses seamless garments and compression, a [repeatability study](https://www.tandfonline.com/doi/abs/10.1080/00140139.2021.1931473) uses unpadded coverage and the [SizeGERMANY proceedings](https://www.3dbody.tech/cap/papers/2018/18092klepser.pdf) discuss non-forming and laser-cut garments. An optical scanner still sees the outer surface. Here we can specify opaque colour masks and ask for an independent smooth measurement pass. The probe tests the result, including where a band still changes the form.

[Compare the coverage windows](http://127.0.0.1:5204/references/?a=6969c7fce4cd24e276e5e2405c04bab44aad013d6a964a08fac477496c82579c&areas=1&b=28d1fcbc1510abab89f634c4674131cacf795e19649329dc4c77b99b537b9169&person=orla&study=contour) · [Back](http://127.0.0.1:5204/references/?study=back) · [Side](http://127.0.0.1:5204/references/?study=contours) · [Colour and fields](coverage.json)

| Eight-view Orla | Neckline | Front hip sides | Rear hip sides | Upper back strip | Mean whole view | Left / right forward extent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Swimwear | 40% | 66% | 34% | 82% | 87.2% | 19 / 18 mm |
| Soft scanwear | 40% | 51% | 22% | 69% | 84.9% | 17 / 16 mm |
| Broad masks | 32% | 46% | 16% | 100% | 86.8% | 28 / 21 mm |
| V-neck swimwear | 84% | 74% | 52% | 61% | 86.9% | 18 / 18 mm |
| Redraw of broad masks | 75% | 71% | 43% | 81% | 88.2% | 24 / 13 mm |
| V-shaped masks | 72% | 68% | 44% | 100% | **89.3%** | 25 / 24 mm |

The V-shaped masks balance the two requested clothing openings with a clear back and little difference between the two profiles. The V-neck swimsuit leaves more room at the centre front but restores thick straps, a wide back panel and lift. Actual skin coverage remains unknown. Select **Coverage** to see the windows. The centre window is ±2% of stature across the midline, 23–30% down. The hip windows are 5.5–11.1% to each side, 43–53.5% down. The waist window spans ±8%, 43–49% down. The table's upper back uses a larger central strip, ±7.5% at 15.5–34.5% down. The whole figure score averages the eight projected shares equally. Clothing colour, pose and shadows can confound the proxy. Use these windows for this comparison only.

[Change only the cut](http://127.0.0.1:5204/references/?study=revised&areas=1) and inspect [the face](http://127.0.0.1:5204/references/?study=revisedface). Conditioning on the full broad-mask image gives mean silhouette IoU .995 against the original without alignment, versus .896 from fresh head conditioning with the same coverage brief. The edit reveals 3.2 points of the common interior and loses 1.9. Only 0.11% of shared warm pixels are unchanged in every channel. Fine cheek correlation is .282, versus −.002 on the fresh body. [Measurements](revision.json) cover every angle. A union mask is an upper bound on complementarity. New colour has no previous observation to confirm it. Do not mix the bodies or treat an edit as exact registration.

[V-mask depth](http://127.0.0.1:5204/references/?study=vdepth) follows both outer contours. Google blocked the normal request for unspecified reasons. Retain the failed slot. [Local slopes](http://127.0.0.1:5204/references/?study=rawslopes) computed from 8-bit depth in a 6 mm radius amplify quantisation and structured noise. Their overlap with the original depth mask follows by construction. Treat these as a diagnostic only. On the broad mask the front central upper edge still gives a 14.4° median change of predicted normal over 0.4% of stature, despite [99% mask agreement](http://127.0.0.1:5204/references/?study=masknormal). Inspect the internal edges separately.

### Testing a proposed opening

The amount of skin above an opening can hide a gap exactly where the extra colour matters. Move the tips in [Orla’s neckline test](http://127.0.0.1:5204/references/?study=selected&person=orla&l=eight&r=eight&region=Neckline&opening=v&drop=26&dropB=31). At 26% down her projected height the entire triangle has at least two eligible samples. At 31%, 78% still has a sample, but **the third closest to the tip has none**. Even the [edited swimwear](http://127.0.0.1:5204/references/?study=cutsurface&opening=v&region=Neckline&drop=31) loses 95.5% there. These projections do not support transferring a deep neckline without additional inference.

The same risk applies at the hips. At 44% down, the [broad mask and V mask](http://127.0.0.1:5204/references/?study=broadsurface&region=Hips&opening=hip&drop=44) leave 95% and 54% of Orla’s rear test area without colour respectively. The [lower opening](http://127.0.0.1:5204/references/?study=selected&person=orla&u=Rear&v=Rear&l=eight&r=eight&region=Hips&opening=hip&drop=49&dropB=44) still leaves 18%. On [Sanaa](http://127.0.0.1:5204/references/?study=selected&person=sanaa&u=Rear&v=Rear&l=eight&r=eight&region=Hips&opening=hip&drop=49&dropB=44) the gap exceeds 99% at both heights. Use the blue and pink regions as exclusions. A projected gap does not license a second body generation as a matching texture.

| Unusable share of each projected opening | Front V 26% | Front V 31% | Tip of V 31% | Hip 44% front | Hip 44% rear |
| --- | ---: | ---: | ---: | ---: | ---: |
| Orla | 0% | 22% | 100% | 16% | 54% |
| Arun | 77% | 85% | 90% | 72% | 93% |
| Mara | 0% | 16% | 100% | 55% | 56% |
| Ivar | 78% | 86% | 93% | 36% | 81% |
| Ren | 0% | 14% | 100% | 81% | 81% |
| Sanaa | 0% | 24% | 100% | 87% | 100% |
| Lev | 15% | 47% | 100% | 69% | 92% |

These are supplementary tests on the frozen results. [Counts](openings.json) retain the exact denominators. Measure pixel centres on the eight-colour projection of each relaxed six-view fit. Set the horizontal origin halfway across the projected bounding box and the vertical origin at its top. Use projected height for both axes. The V starts at ±5% at 19% down and ends at the selected depth on the centre line. Each hip triangle spans 4–11% to the side at 53.5% down. Its outer tip rises vertically. The short line separates the third of the vertical span closest to the tip. Exclude pixels outside the surface and head. Count blue, contradictions and missing colour as gaps. A sample can still have lighting, occlusion or registration errors. The fractions are sensitive to framing, especially for narrow bodies. Only 59 pixels of Lev’s front hip tips intersect his projection at 44%. Use these windows to check risk, never as garment patterns or skin area measurements. The [independent integer calculation](openings.py) and the [interactive scanline calculation](state.js) use the same half-open pixel convention.

## Anchors and scope

The text-only Phase 1 body never established Orla’s identity. An initial approval check also prevented a Phase 2 image submission. After explicit permission, the guided trials used the first tile of the reviewed fictional hairless sheet at up to 1,200 pixels on its long side. [Compare to the text pilot](http://127.0.0.1:5204/references/?study=likeness). The target is a consistent person across views and scales. The concept can suggest a design without requiring the final face to copy a past head. The [wide image](http://127.0.0.1:5204/references/?study=close) cannot certify the fine markings in the close-up.

[One or eight guides](http://127.0.0.1:5204/references/?study=anchors&person=ivar) · [Body and matching head](http://127.0.0.1:5204/references/?study=angled&person=ivar) · [Scores](identity.json) · [Method](likeness.py)

Reuse the same eight hairless head angles in a 4 × 2 grid of 640 × 686 pixel guides. On all five development characters the body prompt and design stay the same between the single-guide and eight-guide trials. Register each front and both front obliques by the pupil line. Compare a central ellipse at 96 pixels per eye separation to all five guides at that angle. Rank Pearson correlation after subtracting Gaussian blurs with standard deviations 2 and 19. With one guide, the intended face ranks first in all five fronts and seven of ten obliques. With eight it ranks first in all fifteen. Ivar's right oblique rises from .595 to .848, while Ren's front drops from .947 to .931. Landmark error alone can favour the wrong person. This is a relative screen against four alternatives under similar lighting, with no blind identities, repeated draws or biometric threshold. It cannot certify skin correspondence.

### Ignore clothing in the fields

[Compare the same rear pixels](http://127.0.0.1:5204/references/?a=242594431340972c308ef91c82cd00a7dc7e4342039464da00bbe4ee9ab0f1f4&b=4171cf87f922f9ae7dd35876ebf0bbad581e005988e73e44013032705546eb09&l=normal&person=orla&r=normal&region=Torso&study=maps&u=Rear&v=Rear). Asking only for smooth close-fitting clothing still reconstructs a clasp and straps. Asking for a continuous featureless mannequin surface across those regions removes them. Across ten-pixel vertical pairs crossing the blue boundaries in the central trunk, median normal changes fall from 17.2° to 1.8° behind, 28.2° to 2.3° in front. Median rear interior change moves from 2.0° to 2.2°. Rear raw depth jumps fall from 1.67 to 1 grey level. The [99th percentile](garment.json) on the front still shows sharp slope changes. Genuine folds and artefacts can both contribute. The smooth fields also move the outline slightly. Rear normal mask overlap drops from 99.3% to 99.1%.

The smooth trial reversed its red normal channel on all four cameras. Fewer than 1.5% of eligible horizontal directions at outer edges agree with the requested convention. The depth slopes independently vote for the same reversal, though both maps derive from one image. [Check both axes](fields.py) before fitting. Inspect **Normal** for the raw prediction and **Decoded normals** for the corrected copy. With the same rough solver, fixing this sign reduces the left-facing chest contour error from 10.26 to 8.51 mm against that input. The original clothed prediction gives 8.07 mm. Choose the smooth pass for its lower seam contamination. Mask the region for texture and treat concealed geometry as inference.

## Cameras

The [control](control.json) fits two dressed template bodies at 9 mm grid spacing. Exact first hits and normals come from the same analytic mesh, with no template supplied to the fitter. The two test cameras, yaw/pitch 23°/12° and 151°/−20°, enter **no fit**. Each cell below averages the two independent checks on the reloaded depth and normal fit. Counts add opposing 45° and 225° obliques, the other two obliques, then ±35° elevation. [Compare four and eight](http://127.0.0.1:5204/sculpt/?a=dd50a6319ca09d9ce61f9160b9b6b14e51d38812433cd50e5612cf60cad4fd18&b=fd6c4e19e4eb6765257439fa0d758e58f2ecba088178f373a07f7e5d460dc1e9&v=10&mode=errors&source=mask) and [eight and ten](http://127.0.0.1:5204/sculpt/?a=58ba929c145b294d0c85aa0a7135917842d3ad0b61f6bc13e5e6b645cea75e7c&b=922a583b131f063da8cec72d8c0b35f212170fe3d6e358c7e500cdc61f630a0a&v=11&mode=depth&source=depth).

| Level and elevated views | Outline IoU A / B | Within 15 mm A / B |
| --- | ---: | ---: |
| 4 | 79.7 / 78.1% | 60.6 / 56.2% |
| 6 | 87.4 / 86.4% | 70.2 / 65.9% |
| 8 | 93.6 / 93.5% | 79.0 / 75.1% |
| 8 + 2 | 95.4 / 95.4% | 83.3 / 79.0% |

Coverage measures the share of mesh area with a sampled hit within 70° of head-on. The denominator includes surfaces covered by boots and clothes. Inspect the foot region in particular. A level ring misses the soles even with exact cameras. The control isolates view selection for these shapes and this solver. It cannot establish the quality of skin or generated distances.

For the [shaded Orla sheet](orbit.json) all fits are rescored in the same nominal 600-pixel cameras without a depth offset. [Two views omitted from both fits](http://127.0.0.1:5204/sculpt/?a=ffcf1e85067dd0a87595a55079c214bb48010cc3c4f9f38e082376bb1d9aa9e9&b=8aad634176f06f9132ae60159144a7e79b3ac45282dba1e6fe3e47bdf14cb1d9&v=7&mode=errors&source=mask) have mean silhouette overlap 71.1% with four and 70.6% with six. Depth within 30 mm rises from 32.0% to 37.5% and normals within 25° from 45.1% to 47.7%. All cells originate on one generated sheet. The masks supply framing even when excluded. Treat this as cross-view agreement. Relative depth offsets and inconsistent cameras make absolute distance unreliable.

[The wrist failure](http://127.0.0.1:5204/sculpt/?a=90ce1f0816ecf4264708fc096eed221791228eacce1c5b066abf2e593370e57d&b=b1163492851a40802bb519860661c44228900e49d5b502914e96b3a679b0fa55&mode=errors&source=mask) is easy to miss in a whole-body score. Eight strict views lose 2,975 of 3,476 front samples in the outer arm band. Allowing one miss and refitting loses 741 and adds 651 outside. It leaves seven components. The solver is rough on purpose. Four views alone also leave a large [bridge between arms and torso](http://127.0.0.1:5204/sculpt/?a=5585f86218608a39f083dc4e88907f24209be2a4b31a8b1a4ca0f0c96c7302fc&b=c8c85d46bd248ea074c16a17e06088b4a5882e2a87794e0202263af53ccd0eda&v=7&mode=errors&source=mask).

## Subscription pilot

[Compare the same text](http://127.0.0.1:5204/references/?study=budget). A single Antigravity built-in image request through the relay, no extra credits, no retries and no API key, returned a 1,344 × 756 JPEG. The tool reported 21 seconds. This counts separately from the API ledger. It contains 696 pixels in height on the figure and about 22 across the mouth. Front / reflected rear mask overlap is 79.2%. The API text pilot has 2,353, 75 and 96.4% respectively. The tool chose 16∶9, the API used 21∶9. This one observation does not establish a subscription resolution ceiling. Use it for composition ideas. There is no evidence here of a repeatable high-resolution registered field route through the subscription.

### Check another generation

[New cameras](http://127.0.0.1:5204/references/?study=extra) come from another generation conditioned on the 8K sheet. Save the meshes first. Use one bounded mask search against the eight-view relaxed hull for each extra camera. Share that solution across all fits. This uses held silhouettes for registration and can favour the relaxed proxy. The generator saw the original sheet. The checks are independent of geometry fitting, with less independence than the dressed controls. The 155° request favours the opposite direction. Its solution reaches the 228° search limit. The high and low views fit at 29° and −27.5°, against ±35° requested. These are effective camera estimates, never ground truth.

| Reprojected rough body | Mean silhouette IoU with 4K fields | With 8K fields |
| --- | ---: | ---: |
| 4 cardinal | 83.21% | 83.17% |
| + opposed obliques | 86.13% | 86.23% |
| + both front obliques instead | 85.85% | 85.71% |
| + both rear obliques instead | **87.29%** | **87.32%** |
| 8 strict, then fit | 85.23% | 85.13% |
| 8 allow one miss, then fit | 86.40% | 86.30% |

[Inspect the rear](http://127.0.0.1:5204/sculpt/?a=50193e9360c94cef79e87bf1a3e77aa4c539d71b3ad2dd366bee1d4933d48e26&b=cbc53201092d1ecf32aafd7878737b31f58c1c20784ac991fd6659debb491e18&v=1&mode=errors&source=mask) · [Low camera](http://127.0.0.1:5204/sculpt/?a=52e006d4ceb2063be5ddc65e7b86783699acd6bd021c275f621c58bf96624f66&b=eb0a67b5920313a2c3eaacd4e54fc8201ce0b530acf5e7452c27ffb4a780c493&v=3&mode=errors&source=mask) · [Map resolution](http://127.0.0.1:5204/sculpt/?a=06e11f99e4b2716d50e26a49b31c74a6fe6cc4c541ee5e2b335527166510576f&b=cbc53201092d1ecf32aafd7878737b31f58c1c20784ac991fd6659debb491e18&v=3&mode=errors&source=mask) · [All scores](challenge.json)

The two field pairs received the same 8K conditioning bytes and prompts. They are separate draws. Downsample the approved colour by exact 2×2 boxes for the smaller pair. Compute masks separately at each resolution. Small differences even between the two strict seeds come from resampling. At a 600-pixel fit and 9 mm grid the largest difference in this table is 0.14 percentage points. Preserve the 8K colour for skin and close inspection. A finer sculpt might benefit from better maps.

[Wider stance](http://127.0.0.1:5204/references/?study=stance) asked for 45° instead of 26°. The arm slope between 26% and 44% down the body measured 33° instead of 27°. The wider 16∶9 framing cost 256 vertical pixels compared with 5∶4. Hands still turn inward. The eight-view relaxed fit missed 1,219/3,376 samples at the wrists versus 355/3,498 on the narrower 4K sheet. Leave space under the arm with a low A-pose. Protect the fingers with close views. Width, actual pose and framing all varied in this experiment.

## Texture samples

[Compare the cheeks](http://127.0.0.1:5204/references/?study=texture&person=orla) · [Samples and controls](samples.json) · [Calculation](texture.py)

Align the two pupil centres and sample each cheek at 512 pixels per pupil separation. Use a central 184-pixel patch in a 256-pixel window. Match broad greyscale structure with up to 23 pixels of translation in each direction. Score the finer bands with that translation fixed. The difference-of-Gaussian scales in comparison pixels are 10/32, 3/10 and 0.8/3. Average Pearson correlation over the two cheeks. Exposure, shadows, expression, registration and sampling all contribute. The coarsest band optimises its own alignment and its score is optimistic.

| Orla versus original hairless head | Mouth px | Broad | Middle | Fine | Fine, opposite cheek | Fine, same patch resampled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text-only body | 75 | .35 | .15 | .011 | .034 | .751 |
| Single face guide, four views | 81 | .69 | .20 | .019 | .022 | .733 |
| 4K eight views | 58 | .65 | .15 | .009 | .007 | .589 |
| 8K eight views | 119 | .70 | .17 | .012 | −.005 | .864 |
| Shoulder close-up from a body | 261 | .68 | .22 | −.020 | −.014 | .979 |
| Head compared with itself | 492 | 1 | 1 | 1 | −.003 | 1 |

The two controls flip the opposite cheek, or reduce the very same registered sample to the available pixel count and enlarge it again. The latter is an optimistic bound on *this filtered signal* with no pose or alignment error. High correlation there does not count actual pores. An individual dark dot can be a freckle, shadow, compression edge or generated noise. The shoulder redraw has more fine contrast than the original head, yet its fine correspondence is no better than the opposite cheek. Keep the approved head and visible body texture. Use the extra hand and foot views for creases, digits and surfaces with little coverage elsewhere. No test establishes individual pore locations, covered pigment, intrinsic albedo or true relief.

[Explicit thumb and toe directions](http://127.0.0.1:5204/references/?study=detail) fix a common left/right confusion. The first request returns a left palm despite naming the right hand. The revised palm points the thumb towards image left, dorsal view toward image right, and the sole has its big toe on image left. Preserve the actual side. A nail or crease drawn on a new close-up is still a hypothesis.

## Normal evidence

[Direct vs derived](http://127.0.0.1:5204/references/?study=controlslopes) · [V-mask fallback](http://127.0.0.1:5204/references/?study=smoothv) · [Camera test](http://127.0.0.1:5204/sculpt/?a=a316f22c3ea79eac02c61c665071fc105ea5db5c13d3f7ef40d9fa2277162dec&b=7162f35137a8fe1b4668343dbf042112e4d25797daffe9bca51ee9bcd6ccaf92&v=1&mode=errors&source=mask) · [Known shape](http://127.0.0.1:5204/sculpt/?a=831717675b307525476b143938bd6a360328c9c0927db50fbbdd6ba1a2c6dc9c&b=bdc3350146b60c9aeef801447f5541dcc4e0088614db3d9e7aacbf510aa3f570&v=11&mode=normal&source=normal)

Orla's preferred mask received colour and depth. The body normals were blocked. For a registered fallback, compute the local plane on valid ranges with Gaussian weights at a nominal 6 mm standard deviation. At each pixel measure weighted horizontal and vertical offsets, solve the two-variable covariance system with an intercept, then orient towards the camera. Background and the outermost silhouette samples do not participate. [The width sweep](normal_study.json) compares front, left, rear and a front oblique. On the broad masks and edited swimwear, agreement with separate predicted normals within 25° improves from 74.3 / 71.6% with short line fits to 81.9 / 79.5% with these planes. Wider filters obscure thin features. The single-anchor sheet reaches only 71.6% at this width. This is agreement between predictions with common inputs.

| Reprojection on two unseen cameras per known figure | Silhouette A / B | Depth within 15 mm A / B | Direction within 25° A / B |
| --- | ---: | ---: | ---: |
| Silhouettes alone | 92.1 / 91.9% | 74.1 / 69.6% | 73.9 / 71.5% |
| Rounded range alone after silhouettes | 95.4 / 95.5% | 89.3 / 87.0% | 81.1 / 79.0% |
| Range and exact directions | 93.6 / 93.5% | 79.0 / 75.0% | 80.9 / 78.9% |
| Range and computed directions | 93.6 / 93.4% | 78.9 / 74.8% | 79.8 / 77.5% |

[Two calibrated figures](normal_control.json) use exact cameras and first hits rounded to 1/224 metre for eight level views. Check A and Check B retain their exact range and directions. Even exact direction inputs hurt the solver's range score versus pure range under these conditions. On the [generated extra views](challenge.json), the order reverses. For four cardinal plus both rear obliques, depth alone gives mean outline IoU 83.79%, with separate normals 87.29%, with local slopes 87.23%. The extra views have no measured range. Do not select a solver weight from silhouette scores alone.

Keep separate predicted fields where available. Their lower apparent noise is useful for review and they can contradict erroneous depth. Flag a computed direction everywhere as a derivative. Use it for broad shape only. At a finger gap, an occlusion or a garment edge, the fit can mix unrelated surfaces. Neither source establishes skin relief.

## Orla's working set

[Entire set](http://127.0.0.1:5204/references/?set=2b7f55e07ae73c67b333b9ad75b8817ff8621a42d977e0fbd3007c4b63a076f4) · [Native detail](http://127.0.0.1:5204/references/?set=2b7f55e07ae73c67b333b9ad75b8817ff8621a42d977e0fbd3007c4b63a076f4&tab=skin) · [Coverage mask](http://127.0.0.1:5204/references/?set=2b7f55e07ae73c67b333b9ad75b8817ff8621a42d977e0fbd3007c4b63a076f4&tab=transfer) · [Wrist tradeoff](http://127.0.0.1:5204/sculpt/?a=0d54c6da67cbd8e66ae4dbb75c9a346bec1d25853748cfec9723b3b01f80c0d6&b=08fa12047869f3d02778f4d5caa9ff393cc92a0ce40050ace8643a90af915356&mode=errors&source=mask)

Use the original 10-cell hairless head for face colour. Obtain an eight-cell full figure from the eight level head angles. Retain the 9,088 × 7,268 original for pigment. On the aligned 4,544 × 3,634 grid, ask for near-bright range and camera-space normals independently from that same colour parent. Ask for six close views of the right hand and foot on one 4,992 × 3,328 sheet, then its range and normals. Maintain an opaque continuous blue material with a clear back and a V neckline. The standing pose is a low A with bare feet and open hands. The prompt requests 26°. The measured arms are about 23° and the two front obliques fit shallower than requested. Record the camera search before blaming missing surface.

The mouth spans 117 pixels versus 492 on the head. Front and both oblique facial structure scores are .914, .831 and .808. Cheek correlations are .701, .168 and .009 from coarse to fine. The [ear mark](http://127.0.0.1:5204/references/?a=28d1fcbc1510abab89f634c4674131cacf795e19649329dc4c77b99b537b9169&b=8bac2d98f021787642e6de28dc345b2ab3b6f5759acb971d31dcf6f1fe7746f5&person=orla&region=Cheek&on=a&mx=1291&my=480&x=0.48&X=0.48&y=0.1&Y=0.1&note=Bright+stud-like+dot+on+the+body+view+only&cause=A+new+accessory+or+specular+highlight.+Use+the+head+sheet+for+this+region.) appears on the full figure only. Exclude the upper 14% of body height, saturated blue regions, the silhouette and a 0.5% margin from body colour candidates. These masks do not classify by complexion. Nails, wrinkles and shadows still need review. The hand outline overlaps 86.5% after wrist registration, the foot 79.9% after length alignment. The projected thumb-edge width is about 55 mm versus a 36 mm nominal palm depth range. The observed skin creases and upright sole have no independent high-resolution check.

The strict six-view fit misses 61.8% of the outer arm probe on its front input. Allow one miss and this falls to 11.3%, with added silhouette and a drop from 77.5 to 70.9% on two unused front obliques. The left chest outline is within 2.6 / 3.5 mm on its input at assumed height. It would be premature to call either a correct body.

Six requests with zero retries were budgeted at $1.75. Five outputs with usage data total $1.157, with unknown cost for the failed body normal. Total API time was 400 seconds. This excludes the earlier head work and exploratory variants. [Isolated replay](replay.json) reproduced the assessment digest on a cold run, three cached runs and a recovery run. It took about 69 s cold and 1.3 s cached on this Mac, with a cold peak of about 1.6 GiB. Restore missing originals. Recreate intermediate grids locally. Approval covers these specific inputs, limitations and study use only.

## Colour on the rough surface

[Compare the cuts](http://127.0.0.1:5204/references/?a=b5adb190894e143eb5de815fdaf7c784d9c7ac605a7f1bdacd5d2e6661bd2f3a&b=35e8e0fcbbba1472ff05125dd177ba90a2629b4e0f3dba038ec370dcf7e3ee6e&l=eight&person=orla&r=eight&study=cutsurface) · [Four vs eight](http://127.0.0.1:5204/references/?a=35e8e0fcbbba1472ff05125dd177ba90a2629b4e0f3dba038ec370dcf7e3ee6e&b=35e8e0fcbbba1472ff05125dd177ba90a2629b4e0f3dba038ec370dcf7e3ee6e&l=four&person=orla&r=eight&study=footprint) · [Original and coverage](http://127.0.0.1:5204/references/?study=visibility) · [Hip openings](http://127.0.0.1:5204/references/?study=broadsurface) · [Measurements](footprint.json)

We need to know where a second image could check the first. [Project](footprint.py) the centroid of every triangle below the head into each native image. Weight by surface area. Exclude triangles more than 70° from frontal, hidden behind another surface at the nearest pixel, or outside the image. Allow a depth difference of two pixel widths at the assumed scale to accommodate rounding on steep slopes. Check the original colours and margins with the same selector as the body export. If one camera sees eligible colour and another sees blue at that point, exclude the point as a conflict. Rank the remaining projections by viewing cosine. Compare the best two with no exposure correction.

The following percentages use each colour candidate's own relaxed six-view fit, using filtered slopes in all three cases and the camera estimates from all eight views. Hold geometry and registration fixed when varying the number of colour cameras. All coverage below uses the area below the upper 14% of stature. A regional percentage uses just the named patch of that surface. These are proxies for potential colour sources on a rough shape.

| Eight colour views | Eligible | Seen at least twice | Conflict | Blue only | No sample | Central neckline eligible | Upper back eligible | Hip sides eligible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Broad masks | 62.0% | 42.0% | 4.7% | 11.2% | 22.1% | 32% | 93% | 10% |
| Edited swimwear | 61.1% | 39.6% | 6.7% | 8.8% | 23.4% | **52%** | 66% | 21% |
| V masks | **69.5%** | **44.8%** | **2.8%** | 9.1% | 18.5% | 38% | 89% | **39%** |

The V option gains most at the hip sides and leaves the back clear. The central front strip remains a real limitation. **Trace a conflict** opens two native images. For example, the V-mask fit projects triangle 41503 to (1147, 1116) on the front and (1067, 1150) on the first oblique. One sees skin, the other blue. A few centimetres of error in camera, pose or the assumed chest can explain this. Other pink areas at wrists and underarms reveal unrelated parts of the body projected onto each other. Do not copy colour across those boundaries.

On the V fit, four, six and eight colour cameras cover 51.8%, 60.9% and 69.5%. Only 1.3%, 26.9% and 44.8% have a second usable observation. The exceptionally low first value depends on the faceted rough outline and conservative margins. A known cylinder in the unit test gives the expected 55.6% repeated with four views when all facing pixels qualify. On the strict Orla fit eight cameras reach 74.4% with 59.0% repeated, but the missing wrists change the denominator. The V option still leads on the hips and trails at the centre front on that fit. Remaining colour differences on the relaxed fit are about 7 levels out of 255 at the median and 19 at the 90th percentile, measured as the mean absolute difference over RGB channels. This includes illumination and correspondence errors. Neither score certifies matching pigment or independent observations.

### Which colour cameras matter

[Toggle Orla’s cameras](http://127.0.0.1:5204/references/?study=angles&person=orla&chooseA=125&chooseB=187) · [Sanaa’s hip conflicts](http://127.0.0.1:5204/references/?study=angles&person=sanaa&chooseA=85&chooseB=255&region=Hips) · [Lev’s rear](http://127.0.0.1:5204/references/?study=angles&person=lev&chooseA=187&chooseB=255&u=Rear&v=Rear) · [Contributions](subsets.json)

In this retrospective [sweep](angle_cost.py), hold the relaxed six-view geometry and eight-camera registration fixed. Record two eight-bit masks per triangle, one for eligible pixels and one for blue. Group the area by these two masks. For each of the 255 nonempty subsets, count the chosen eligible bits unless any chosen camera sees blue. Score area with one or more eligible sources and with two or more. Choose subsets on the equal-weight mean of the development five. No view is removed from the original generation or pose estimate. The two test results describe the same subsets on their existing first attempts.

| Colour sources | Five · eligible / repeated | Sanaa | Lev |
| --- | ---: | ---: | ---: |
| Four main | 50.5 / 0.7% | 49.6 / 0.1% | 49.7 / 0.6% |
| Four diagonals | 60.4 / 19.9% | 53.0 / 20.7% | 59.8 / 17.0% |
| Main plus both rear obliques | 58.7 / 26.0% | 53.8 / 26.3% | 58.5 / 22.7% |
| Main plus both front obliques | 60.0 / 21.5% | 54.1 / 22.5% | 62.0 / 17.6% |
| Front, rear and four diagonals | 64.3 / 33.5% | 55.2 / 34.4% | 64.4 / 29.3% |
| Eight | 67.0 / 43.3% | 57.7 / 39.8% | 69.2 / 40.7% |

**Use all eight for colour.** Removing any single camera reduced whole-body eligibility by 0.62–5.35 percentage points and repeat coverage by 2.34–8.97 across the seven. The front diagonals contribute the most new area on average. The rear view has a small marginal effect on eligibility but a large effect on redundancy. Locally a new angle can reveal a contradiction. Orla’s centre front falls from 65.5% eligible on the six fitting cameras to 38.0% with all eight. Earlier it had zero repeat coverage. Sanaa’s hip sides go from 29.9% on four main views to 11.1% with eight, including 31.0% of the region in conflict. Omitting the conflicting view would hide that uncertainty.

If limited to six colour sources, the four diagonals with front and rear maximise repeated coverage averaged over the five. The best six for any eligible sample favour a slightly asymmetric selection (64.5%). The fit itself still needs profiles. All eight belong to one paid sheet, so dropping images now saves no API calls. Changing the original layout could alter scale, pose and quality. This sweep estimates the value of keeping observations already on hand.

### How much colour depends on precise registration

[Compare all seven](http://127.0.0.1:5204/references/?batch=approved&tab=surface) · [Allow a 1% shift](http://127.0.0.1:5204/references/?batch=approved&tab=shift) · [Choose offsets on Orla](http://127.0.0.1:5204/references/?study=tolerance&person=orla) · [Inspect Sanaa’s hips](http://127.0.0.1:5204/references/?study=tolerance&person=sanaa&region=Hips&opening=hip) · [All regions](tolerance.json)

The nominal colour estimate is fragile. Fix the rough mesh and its eight fitted cameras. Keep visibility and the ordinary 0.5% silhouette and material margin fixed. Test a further displacement in each image axis of up to a fraction of projected height. Count a source only if every pixel in that square is eligible. Reject the point if any visible view could sample blue. This is a conservative test of material boundaries. It does not estimate actual error or verify the alignment of pigment. A shifted ray could also change occlusion or land on another piece of skin.

| Extra displacement in X and Y | Below head | Repeated | Upper back | Hip sides | Outer wrist region | Ankle and foot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 67.0% | 43.3% | 94.4% | 34.3% | 42.8% | 63.2% |
| ±0.25% | 62.2% | 37.3% | 94.1% | 27.7% | 34.5% | 55.5% |
| ±0.5% | 57.1% | 31.1% | 93.8% | 21.8% | 26.7% | 46.1% |
| ±1% | 46.6% | 20.5% | 92.1% | 12.5% | 14.4% | 24.6% |
| ±2% | 26.9% | 7.7% | 83.9% | 2.3% | 6.3% | 1.4% |

These are means over the development five. Repeated is a share of the same area below the head. Other columns measure eligibility in each region. At ±1%, Sanaa retains 41.0% below the head and 2.6% of the hip sides. Lev retains 43.8% and 10.6% respectively. The open back is the most dependable gain. Expect greater sensitivity near narrow limbs and openings. Use the actual source pixels and camera checks before transferring pigment.

The [calculation](tolerance.py) uses a distance transform equivalent to testing every integer displacement in the square, with the radius rounded per camera at native resolution. On Orla, ±1% means 34 pixels on the full size grid. A unit test compares every displacement against direct enumeration on a grid with a hole, a colour boundary and a cropped edge. With zero extra shift, both area totals and every rendered map must match the earlier study. This supplementary check leaves the approvals unchanged.

## The cut at the neck

[Original warning](http://127.0.0.1:5204/references/?set=89cff8d145988383f212dd5d8a85ba0a3c62f57fb2dbaf7d47690622a2627783&evidence=1) · [Arun’s underside](http://127.0.0.1:5204/references/?set=2162fdbcd05b8bf45897cd2746cb62c4c591ad3c2b1c022aa7d1b5a85a99e233&tab=guide) · [All development views](necks.json)

A visible outline should agree with the predicted normal where a surface turns away. The artificial edge at the bottom of the head sheet cuts across the neck. Its outward image direction can be opposite to the normal within the neck. Four of the five head sheets failed the original vertical sign check. The depth slopes agreed. We excluded only the lowest 10% of the head box from the boundary test on the eight level views and the underside. Keep the high view whole. The weakest edge vote per person rose from 98.8, 49.3, 50.9, 59.3 and 53.7% to 98.8, 77.2, 85.1, 76.0 and 81.8% in roadmap order. All interior votes were unchanged. The sign still needs agreement above 70% between both tests in each view with at least 60 votes. A synthetic cap with a deliberately inverted green channel is identified as inverted, and disagreement between views still fails. No field was redrawn.

[Arun and Orla](http://127.0.0.1:5204/references/?batch=2162fdbcd05b8bf45897cd2746cb62c4c591ad3c2b1c022aa7d1b5a85a99e233.2b7f55e07ae73c67b333b9ad75b8817ff8621a42d977e0fbd3007c4b63a076f4&tab=face) show why approval has exclusions. For the male frame the same V material covers the chest and pectorals, with a high-leg swim brief. [Arun’s vest comparison](http://127.0.0.1:5204/references/?study=transfercut&person=arun) shows a change in abdomen and stance as well as clothing. The [chest map](http://127.0.0.1:5204/references/?set=2162fdbcd05b8bf45897cd2746cb62c4c591ad3c2b1c022aa7d1b5a85a99e233&tab=slopes) smooths away the V but predicts details behind it. The [irises and skin marks](http://127.0.0.1:5204/references/?set=2162fdbcd05b8bf45897cd2746cb62c4c591ad3c2b1c022aa7d1b5a85a99e233&tab=skin) drift. The body colour selection excludes the head, so high facial similarity cannot cause an automatic mixture of those samples.

## Framing error on unused views

[Arun](http://127.0.0.1:5204/references/?a=ed6f8eb24728dcbe65dd88ad0b9b9aa0553e6141f327987e2ab6b444c4e43341&b=ed6f8eb24728dcbe65dd88ad0b9b9aa0553e6141f327987e2ab6b444c4e43341&l=nominal&person=arun&r=shift&study=offset&u=L+45&v=L+45) · [Orla](http://127.0.0.1:5204/references/?a=cefae8bf9bac26a20967ea589bddf6226a6252bd42160af3af95fdf83bd55ae8&b=cefae8bf9bac26a20967ea589bddf6226a6252bd42160af3af95fdf83bd55ae8&l=nominal&person=orla&r=shift&study=offset&u=L+45&v=L+45)

The projected hands can move the midpoint of the full silhouette away from the character axis. [Keep the original mesh](framing.py), project the four-cardinal fit into each unused front oblique, then compare the median horizontal midpoint of the upper skull with the same strip in the target. Use rows 3–8% down the body and apply one horizontal translation to all three exports. Retain the nominal orientation and scale. Begin the score at 16% to separate measurement from framing. These views supplied image centre and height and share a generator with the fit. Select **Full mask search** to see a camera fitted to the entire target and the same cardinal proxy used by Phase 1. That last score uses its own target for alignment.

Arun’s offsets of +16 and −14 pixels on a 600-pixel grid move the average below-head outline overlap of the strict six-view fit from 67.2 to 84.3%. Orla gains from 77.0 to 82.9% at +8.5 and −5.5 pixels. The full search reaches 87.8 and 80.6% respectively. The simpler rule can win when pitch or yaw absorbs some silhouette error. This test does not recover the true camera or fix the missing wrists.

[Ivar’s left oblique](http://127.0.0.1:5204/references/?a=79bc7f8116dbded89bc5893afc2b43cf5a9a92b8023a1ceac3a697f58e7ec389&b=79bc7f8116dbded89bc5893afc2b43cf5a9a92b8023a1ceac3a697f58e7ec389&l=nominal&person=ivar&r=shift&study=offset&u=L+45&v=L+45) moves 19 px. Overlap goes from 62.6 to 77.2%, then 88.6% with full search. The [right oblique on Mara](http://127.0.0.1:5204/references/?a=87e6a80d52bd8ce46773eb6f7200026787787577be2711ed144e5c949149feab&b=87e6a80d52bd8ce46773eb6f7200026787787577be2711ed144e5c949149feab&l=nominal&person=mara&r=shift&study=offset&u=R+45&v=R+45) loses agreement, 85.4 to 83.8%. Keep the original nominal checks and use both alternatives to isolate why a fit looks poor.

## Development transfer

[Gallery](http://127.0.0.1:5204/references/?batch=development) · [Head guides](http://127.0.0.1:5204/references/?batch=development&tab=head) · [Body faces](http://127.0.0.1:5204/references/?batch=development&tab=face) · [All measurements and replay checks](development.json)

| Approved inputs | Mouth px | Palm / lateral foot overlap | Eligible 4 / 6 / 8 | Two or more of 8 | Unused outline 6 | Missed outer band 6 / relaxed 6 / 8 | Priced USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | 117 | 87 / 80% | 52 / 61 / 70% | 45% | 77.5% | 62 / 11 / 77% | 1.16 + unknown |
| Arun | 115 | 84 / 86% | 49 / 57 / 65% | 42% | 66.9% | 53 / 3 / 68% | 1.27 |
| Mara | 120 | 81 / 82% | 51 / 58 / 66% | 43% | 81.2% | 28 / 3 / 60% | 1.27 |
| Ivar | 110 | 87 / 91% | 50 / 59 / 70% | 42% | 61.8% | 17 / 2 / 41% | 1.29 |
| Ren | 119 | 84 / 72% | 51 / 58 / 64% | 44% | 73.4% | 45 / 4 / 64% | 1.38 |

Each **Surface coverage** link uses that approval’s actual rough GLBs. Four, six and eight count colour sources on the same relaxed six-view geometry. [Changing only the normal source](http://127.0.0.1:5204/references/?study=dependency&person=arun) changes eligible area by less than 0.2 percentage points on all five. With the common filtered normals, switching from the earlier eight-guide clothing to the V masks increases the estimate from 58.2 to 65.2% on Arun, 64.0 to 65.8% on Mara and 59.7 to 70.0% on Ivar. The cuts are separate draws. Ren has no paired eight-guide baseline with depth. For the approved sets the centre front on the two male frames is only 0.9–2.9% eligible. On the other three the range is 38.0–52.2%. The upper back is 89.0–99.5% eligible. An opaque coverage rule leaves a real cost for open necklines and swimwear even when seams disappear.

The unused outline column compares the strict six-view rough fit to both front obliques. The outer band uses the **front input**. Allowing one miss reduces wrist loss, increases excess shape to 6–13% of that band’s target area and lowers unused outline agreement on four of five. Ivar gains 0.8 percentage points. [Ren’s double foot](http://127.0.0.1:5204/references/?set=4cbaa77d123f6ff7494308f91a23b14461fe29daf0d96fefa6d0fd25884cef35&tab=feet) partly explains a poor lateral score. The mask includes a far foot. The palm check permits rotation and scale, the foot check permits scale and placement on a common floor. These comparisons cannot establish true dimensions. Treat scale, wrist twist and projected overlap separately.

**Field support** uses the actual [reloaded NPZ arrays](validate_views.py). A raw blue normal channel above 96 contributes to registration. Values through 127 still point away from the camera under the declared encoding. We exclude these first hits from both exported measurements, retaining raw observations and silhouette. The [worst rejection](http://127.0.0.1:5204/references/?study=headtrust&person=mara) is Mara’s low head view at 5.8% of registered samples. Her body also requires a [horizontal sign inversion](http://127.0.0.1:5204/references/?set=a7814a214b2f889cf538a171663d152e06080af01fe497ea819a86e2f01b6163&tab=slopes). None of these corrections changes the Phase 1 solver or the original images.

### What survives a change of scale or camera

The selected set’s own guide ranks first in all 15 comparisons among five characters. The smallest correlation margin is .026 on Orla’s right oblique. The score uses identity and presentation together. Frontal body sampling is about 0.50–0.55 nominal mm per pixel, fields 1.01–1.10, heads 0.11–0.14, palms 0.13–0.17 and lateral feet 0.16–0.19. These figures project the assumed height through the body box, pupil spacing, wrist length or foot span. They ignore perspective and foreshortening. They describe the grid, with actual resolving power unknown. Reducing the **same body colour** to 4K retains more than .94 middle-band correlation but only .53–.59 fine correlation. Head to body fine correlation stays between −.001 and .035. The smaller field grid is adequate for these rough fits. Keep the source colours at their original sizes.

[Two head angles](http://127.0.0.1:5204/references/?study=cheekturn&person=ivar) show Ivar’s crossed scar in both, even though its crossing lines fade on the body. [Orla’s finer band](http://127.0.0.1:5204/references/?study=cheekturn&person=orla&l=fine&r=fine) repeats a few prominent marks. [Mara’s finest residual](http://127.0.0.1:5204/references/?study=cheekturn&person=mara&l=micro&r=micro) is much less convincing. In [this comparison](patches.py) fit the nearest 16 facial landmarks around each front cheek to the corresponding oblique, then refine only translation on the broad structures. Supply neither texture nor landmarks from one person to another. The broad score is therefore optimistic. The median landmark residual per patch spans 3.6–6.9 native pixels. One translation reaches the search limit.

Over ten cheek pairs the median broad, middle and fine correlations are .831, .514 and .130. A flipped opposite cheek gives .675, .202 and .017. Subtract a Gaussian blur of 0.8 pixel standard deviation and sample the 60% of the front window with the least middle-band energy to suppress the edges of strong marks. Median correlation there is −.002 across the two views and −.006 on the opposite cheek. [Passing the identical patch through the other pixel grid and back](http://127.0.0.1:5204/references/?study=cheektest&person=orla) scores .977 at the known transform but just .088 after a one-pixel error. A registration error alone could remove most agreement. Treat the finest variations as single-image appearance, with no validated per-pore transfer.

### Development cost

By the development checkpoint we had made 120 API submissions. The 116 priced responses total about $25.21 including two successful retries after a cap increase. Two earlier quota responses and two HTTP 400 failures have unknown cost. The single subscription pilot is separate. Within that total the chosen sets account for 30 requests, no retries, 29 responses with usage for $6.37, one failure without usage and 1,967 seconds of API waiting. This is $1.27 per accepted result in marginal priced calls, or $5.04 per character if all exploratory API cost is assigned to these five. The existing head references and local computation are outside these prices. No provider invoice or open distribution right is assumed.

Each selected set needed one visual decision. Arun also needed an investigation of the cut neck. Earlier exploration required inspecting many failed or superseded variants. No timed human labour estimate was collected. The [isolated replays](development.json) used 66–71 seconds cold per character, about 1.5–1.6 GiB peak process memory, 1.28–1.40 seconds for each subject’s median cached replay and 2.31–2.48 seconds to repair a damaged intermediate. No provider modules or credentials were present in those copies. A missing or changed original stopped the affected replay. For production iteration, cache and reuse the receipt, crops, surface and evidence. Network waits dominate a new set. This experiment provides no reason for a solver rewrite.

## First holdout attempts

[Open both originals](http://127.0.0.1:5204/references/?batch=first) · [Body faces](http://127.0.0.1:5204/references/?batch=first&tab=face) · [Normal sources](http://127.0.0.1:5204/references/?batch=first&tab=slopes) · [Scores before decision](first.json) · [Criteria](freeze.md)

The [contract](freeze.json) was committed in `a42e04d` before either test. Both runs used six first submissions with a $1.75 forecast apiece. Both cleared the technical gates on their original inputs. Sanaa returned all six images in 389 seconds for an estimated $1.31. On Lev, Google blocked the normal request for the body with HTTP 400 and no usage. The other five responses cost about $1.08. His six requests took 344 seconds. The frozen fallback computes a normal map from his depth with the same 6 mm plane fit as Orla. Only Sanaa supplies all three separately generated images in every group. No retry, repair or change to a threshold, prompt, source or solver. Costs for the unpriced refusal remain unknown.

[Sanaa's reference and field](http://127.0.0.1:5204/references/?set=50f1642b8dbb4f9d2e226628c0d755b61f6f73a9bd38a9f6c25d914859ee37cf&tab=slopes) show wider straps without a matching ridge in the normal image. [Lev’s cheek](http://127.0.0.1:5204/references/?set=fced494debd8da8bc016bc0ab45121cb1c68d4789157a29c346d6f9c7741e502&tab=skin) loses small marks and the iris colour changes. The [rough profile](http://127.0.0.1:5204/sculpt/?a=acfc8641df5f8845093400da8b6765cfcf565d2205170d643177c439a5db8c53&b=6230cff57a3802b57d3b4369ecd5a21f68f2d3112d5a85f43861614ab4fad8bf&v=2) shows streaks and a false shelf where his hand projects onto the hip. The nominal six-view fit scores only 72.4% on Sanaa and 67.0% on Lev over their two unused outlines. Holding geometry fixed and using just skull position for centring raises the average overlap **below the head** from 72.6 to 77.4% for [Sanaa](http://127.0.0.1:5204/references/?study=offset&person=sanaa) and from 67.7 to 77.7% for [Lev](http://127.0.0.1:5204/references/?study=offset&person=lev). A full camera fit to the same target can raise those numbers further. The fitted front obliques for Lev are nearer ±28° than ±45°.

## Holdout transfer

[Reviewed cast](http://127.0.0.1:5204/references/?batch=approved) · [Original pair](http://127.0.0.1:5204/references/?batch=first) · [Measurements and replay](cast.json)

**Two usable sets, one with all six images.** The [first records](first.json) were committed in `f86bac3` before either decision. Both visual approvals point to those same reports. Each was one review of the saved images, the close details, field maps and reloaded rough comparisons. Neither needed a second submission or a method change. Both older head designs were already familiar. The test addresses transfer to those two builds with their own guides. A single draw on each cannot estimate the success rate on a new population.

| Holdout | Body mouth | Palm / lateral foot overlap | Eligible 4 / 6 / 8 | Two or more of 8 | Unused outline 6 | Missed outer band 6 / relaxed 6 / 8 | Cold / cached median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Sanaa](http://127.0.0.1:5204/references/?set=397e5f818bc40b09ec805f6761c313f6ede512db89f443140f499050160f88d5) | 131 px | 91 / 86% | 50 / 54 / 58% | 40% | 72.4% | 5.8 / 0.6 / 30% | 72 / 2.1 s |
| [Lev](http://127.0.0.1:5204/references/?set=c9919b157bd0045c73dd5cfa38a6ba1c6eda90c2e934c4b9b25d9fbf759e8ff6) | 102 px | 84 / 91% | 50 / 59 / 69% | 41% | 67.0% | 17 / 1.8 / 36% | 73 / 1.4 s |

- [Sanaa's upper back](http://127.0.0.1:5204/references/?study=selected&person=sanaa&u=Rear&v=Rear) is 99.6% eligible. Her hip sides and central front are only 11.1% and 33.8%. Conflicts between blue and eligible projections consume 7.8% of the rough surface, the largest loss of this kind. Both profiles have a similar lower chest turn, with the peak at 30.1% and 30.5% down the body. Stance, abdomen and the material itself still confound this comparison. The skin marks and far foot require review.
- [Lev](http://127.0.0.1:5204/references/?study=selected&person=lev) has good coverage of the upper back (98.1%) and hip sides (35.8%). Only 5.7% of the centre front qualifies. The [right oblique](http://127.0.0.1:5204/references/?study=offset&person=lev&u=R+45&v=R+45) improves from 64.0% to 80.8% below the head on a 14.5 px translation. The [underside head field](http://127.0.0.1:5204/references/?study=headtrust&person=lev) loses 9.0% to back-facing directions. This pre-existing input produced the largest rejection in the seven. Exclude these samples. The separate [thumb-edge check](http://127.0.0.1:5204/references/?study=parttrust&person=sanaa) rejects 1.6% on Sanaa.
- Repeating the identity ranking against **all seven** retains the top match for 21/21 faces. [Lev's left oblique](http://127.0.0.1:5204/references/?set=c9919b157bd0045c73dd5cfa38a6ba1c6eda90c2e934c4b9b25d9fbf759e8ff6&tab=face&u=L+45&v=L+45) beats Ivar by only .0105. The minimum gap for Sanaa is .1524. The score uses registered luminance structure. It can reward similar lighting, expression or camera. Median fine correlation between the two head angles is .105 over 14 pairs, falling to −.0025 on the finest quiet residual. The exact registration control yields .979, dropping to .088 one pixel away.

### Identity within a turn

[Closest selected pair](http://127.0.0.1:5204/references/?study=contourmatch&person=ren&u=R+45&v=R+45) · [Other person at the same angle](http://127.0.0.1:5204/references/?study=contourpeer&person=ren&u=R+45&v=R+45) · [Scores](turns.json) · [Script](turns.py)

The earlier head is a useful anchor. The production need is for the body to depict a stable person across views. As a supplementary check, ignore the guide and compare each forward oblique on the same body sheet to a horizontal reflection from the other side. Compare that same query to every other person's reflected opposite view in the trial. Use the same registered central ellipse and filtered luminance as the guide screen. Reverse the query direction too. These two rankings share the same face pair. Shared lighting, asymmetry and differing yaw can all move the scores.

| Test | Candidates per query | Own face ranked highest | Smallest gap over a different face |
| --- | ---: | ---: | ---: |
| [One tile · original experiment](http://127.0.0.1:5204/references/?study=finematch&person=orla&u=R+45&v=R+45) | 5 | 9 / 10 | −.0347 |
| [Eight tiles · original experiment](http://127.0.0.1:5204/references/?study=multimatch&person=orla&u=R+45&v=R+45) | 5 | 9 / 10 | −.0593 |
| Selected bodies | 7 | 14 / 14 | +.0249 |
| [Original head turns](http://127.0.0.1:5204/references/?study=headmatch&person=lev) | 7 | 13 / 14 | −.0057 |
| [Selected bodies against their actual head guides](http://127.0.0.1:5204/references/?study=guidematch&person=lev) | 7 | 21 / 21 | +.0105 |

The final row repeats the frozen same-angle guide comparison, including the front. It agrees with the full cast report. Only the four rows above it compare opposite views. The original one- and eight-tile conditions both put Mara ahead of Orla in one direction, even though eight tiles improved the guide score. The final sheets involve fresh draws and a new coverage brief. Keep eight anchors because they cost no extra request and improved correspondence with the design. This comparison alone gives no evidence that they improve consistency within a turn. In the [head control](http://127.0.0.1:5204/references/?study=headpeer&person=lev), Ivar narrowly beats Lev despite obvious visual differences. Use the rank as a prompt to inspect the two images. Avoid automatic rejection or transferring marks between sides.

### Body samples

[Upper back](http://127.0.0.1:5204/references/?study=bodyskin&person=orla) · [Reduction control](http://127.0.0.1:5204/references/?study=bodycontrol&person=orla) · [Sanaa’s forearm](http://127.0.0.1:5204/references/?study=bodyskin&person=sanaa&u=Forearm&v=Forearm) · [Measurements](skin_overlaps.json) · [Script](body_samples.py)

This supplementary check uses the approved six-view mesh with one allowed miss. It has no role in the frozen decisions. At five fixed sites seek the nearest eligible window in a 352 px square, first in a front or rear view, then at the same surface points in an oblique. Require a facing cosine of at least .42, agreement with the foremost intersection within two target pixel widths in depth, and a colour candidate at both nearest pixels. Require this across 96 × 96 rays to compare a 64 × 64 centre. Select on geometry before looking at colour. The other camera contributed to registration. A rough mesh or a different light can spoil an otherwise good match.

Twenty-nine of 35 windows qualify. Only Sanaa has a forearm window large enough. Her nearest centre is 68 px from the target. For the other six the largest odd square there spans 23–79 px. Across all qualifying pairs, the median of patch median absolute channel gaps is 6.7 out of 255. Median broad, middle and fine correlations are .045, −.008 and −.002. Choosing a translation of up to ten pixels per axis on broad structure brings fine agreement to .012. Nineteen shifts reach the search limit. Reducing the same primary image on the actual 4K grid and enlarging it gives .999, .966 and .545. A small colour gap does not demonstrate that freckles or pores are interchangeable. Use one original for a detailed patch, choose the second view to check gross colour and boundaries, and flag interpolated regions.

### Residual colour edges

[Orla’s V](http://127.0.0.1:5204/references/?study=edges&person=orla) · [Ivar’s waist](http://127.0.0.1:5204/references/?study=edges&person=ivar&region=Waist) · [Sanaa’s hips](http://127.0.0.1:5204/references/?study=edges&person=sanaa&region=Hips) · [Sanaa’s back](http://127.0.0.1:5204/references/?study=edges&person=sanaa&u=Rear&v=Rear&region=Hips) · [Measurements](edges.json)

The [fixed-input trial](#ignore-clothing-in-the-fields) shows a benefit from asking for a smooth measurement pass. Do the selected maps actually look continuous at the boundaries? This supplementary [check](seam_review.py) measures changes in normal and relative depth across seven vertical pixels (0.4% of stature) centred on the first pixel after crossing into or out of saturated blue. Use the central ±6% of stature at the chest and ±7% at the hips. Require a single crossing in the given direction per column in each window and valid samples in a seven-pixel neighbourhood. Repeat the measurement in the same column at offsets −14, −7, +7 and +14. The controls at ±14 must each stay on their own side of the edge. For each column subtract the mean of those two controls from the crossing, then take the median. The heat map shows absolute change. Black means missing. The links underneath mark the strongest median excess over 11 consecutive columns. The analytic test resolves a 60° step and ignores an unchanged surface.

| Front · median normal turn at the edge | Neckline | Lower edge of top | Waistband | Leg opening |
| --- | ---: | ---: | ---: | ---: |
| Orla · derived | 3.3° | 7.3° | 4.0° | 18.4° |
| Arun | 2.5° | 7.0° | 6.0° | 6.2° |
| Mara | 2.9° | 2.7° | 1.4° | 17.0° |
| Ivar | 4.4° | 7.6° | 9.0° | 2.7° |
| Ren | 1.9° | 1.7° | 2.0° | 10.5° |
| Sanaa | 2.6° | 36.3° | 11.6° | 94.5° |
| Lev · derived | 4.3° | 2.7° | 4.3° | 2.9° |

All 8,470 accepted pairs had both endpoints flagged as low confidence by the frozen reader. The central neckline usually has little excess. [Sanaa’s lower edge](http://127.0.0.1:5204/references/?study=edges&person=sanaa) exceeds the matched controls by 27.8° and her front leg openings by 84.2°. The corresponding relative depth excesses are about +0.7 and −0.7 nominal mm. Under the chest, the strongest turn can be displaced from the edge. On Orla the median is 38° fourteen pixels above the lower edge but only 7° at the edge. On Sanaa it is 39° seven pixels above and 36° at the edge. Folds and the leg junction can closely follow a material boundary. A large response is a warning. A small response cannot establish lack of compression. Exclude covered colour, keep the low-confidence band and inspect the adjacent area too. Two of the seven direction maps are filtered range derivatives.

### Total cost and replay

[Attempts through the frozen test](attempts.json) records 132 API submissions including experiments, two successful retries after quota failures, three HTTP 400s and two HTTP 429s. The 127 priced responses total **$27.60**. Aggregate API waiting was 8,081 seconds. The 42 selected submissions contributed **$8.75** for 40 priced responses and two failures without usage, about $1.25 in priced calls per approved set. The all-in exploration figure is about $3.94 per character when amortised over seven. The subscription pilot, past head work, labour and local computation are separate. No invoice or charge for the five failures was available. API time for the seven selected attempts was 2,700 seconds in total. Each required one visual decision. No human labour timer was run.

All seven decisions and pre-decision links survived clean offline replay, three cache reuses and a recovery after an intentionally damaged intermediate. Missing and altered originals stopped with specific paths in isolated copies. Peak memory was 1.49–1.57 GiB per cold process. The seven cold times sum to 489 seconds, their individual warm medians to 10 seconds. Concurrent diagnostics may affect timing. All 168 registered exports reopened and all 35 rough GLBs passed structural validation. The separate camera checks test projections. This approves a reference pack for visible colour and coarse measurements. Silhouette accuracy, concealed anatomy, close-up correspondence and inferred microrelief still need separate evidence before relying on them.

The [full offline rebuild](pack_replay.json) restored the [original seven](http://127.0.0.1:5204/references/?batch=approved), their pre-decision records and every selected diagnostic from 61 private images and a landmark detector. The temporary workspace had no credentials, generator, receipt directory or prebuilt review data. Python network attempts raise an error. Rebuilding the cast and all seven diagnostic studies took 918.6 s. Checking the cache took 12.4 s, including 2,225 diagnostic images. After a temporary comparison was damaged, only Orla’s edge comparison was regenerated in a 10.2 s pass. See [the handoff](HANDOFF.md#one-command-review-replay).

## Men’s swimwear revision

The first recipe explicitly requested an upper mask on men. [Arun’s new turn](http://127.0.0.1:5204/references/?study=men&person=arun&areas=1) changes just the clothing paragraph, using the same eight head guides, build, pose and cameras. His projected warm-pixel fraction rises from 83.0 to 92.9% in front. The centre-front window goes from 7.7 to 100%, the hips from 57.9 to 50.4%, and the waist from 57.0 to 44.1%. The waist edge is higher. His stance, shape and skin also vary between draws. Keep this study separate from the original frozen test and judge the net gain on the surface.

[On his own fit](http://127.0.0.1:5204/references/?study=mensurface&person=arun) eligible colour increases from 65.3 to 71.0%, with the centre front up from 2.9 to 100%. The [candidate](swimmer-arun-preview.json) stays unapproved. The [instep normal](http://127.0.0.1:5204/references/?set=0cf13eea2a2bef4fe04bd49cb301f733436f5b4b92be24f8662677d219df893d&tab=part&u=Instep&v=Instep&l=colour&r=normal) adds a cap at the ankle cut. Mask overlap is 92.7% against the required 95% and the vertical direction check is weak. Keep the exposed chest in the next male brief and check the atlas independently. The six draws cost an estimated $1.34. No other character received that revision.

## Orla after the frozen trial

[Compare the edits](http://127.0.0.1:5204/references/?study=outfits). The halter and painted panels start from the approved colour sheet. The [hip edit](http://127.0.0.1:5204/references/?study=hipcolour) starts from the painted version. Use the same cameras and original rough fit to isolate the change in [projected colour](cuts.json). Eligible area below the head goes from 69.5% to 68.7% for the halter, 70.8% for paint and 73.7% with the sides cleared. The [rear opening at 44%](http://127.0.0.1:5204/references/?study=hiparea&opening=hip&drop=44) loses 80.2% with the connecting band and 21.7% without it. The second edit retains 99.4% silhouette overlap with the original, yet only 0.014% of shared warm pixels are byte-identical. An edit redraws skin.

[Adding only repeated, uncontradicted colour](http://127.0.0.1:5204/references/?study=hipgain&opening=hip&drop=44) where the original saw blue alone gets to 70.1%, or 69.7% with another half percent of stature in registration uncertainty. The deeper V tip stays unresolved. These are sample counts, without colour blending or invented fill.

[Refit each edit](http://127.0.0.1:5204/references/?study=hipfit&opening=hip&drop=44) using its own 4K predicted depth and normals. [Connected sides](cut-fields.json) give 71.3% eligible, 47.3% repeated. [Clear sides](hip-fields.json) give 74.05% and 48.29%. Mean unused outline overlap on the strict fits falls from 78.0 to 77.2%. The first normal needs its horizontal axis reversed. The [front waist](http://127.0.0.1:5204/references/?study=hipedge&u=Front&v=Front) shows little median excess bend, while the [right lower boundary](http://127.0.0.1:5204/references/?study=hipedge&u=Right&v=Right&region=Torso) still has about 24° excess. A material transition, actual fold or both can explain it. Inspect [depth](http://127.0.0.1:5204/references/?study=hipdepth) and [normals](http://127.0.0.1:5204/references/?study=hipnormal) before using any slope. A smooth prediction cannot prove the true contour.

## Starting from words

[The new text-only draw](http://127.0.0.1:5204/references/?study=fresh) receives no body, face or coverage image. It separates the two upper panels and restores the unwanted bands at the hips. Its reflected oblique face correlation is .58 versus .91 on the approved sheet. Identity within a turn matters even when the original face is disposable. Angle, expression and lighting affect this measure. The same request with only eight head tiles returned HTTP 400 with an unspecified block. No retry. This pair cannot establish a causal effect of adding head tiles.

[The second text-only trial](http://127.0.0.1:5204/references/?study=regions) replaces only the coverage paragraph. It specifies a continuous clear strip down the outer hip in each profile and omits clothing terminology. The sternum, shoulders and back above the seat are clear. [The oblique](http://127.0.0.1:5204/references/?study=regions&region=Hips&u=L+45&v=L+45) shows even wider blue sides. Warm pixels averaged across eight views fall from 89.34 to 87.79%. The reflected face score stays low at .57. One draw per wording cannot isolate a prompt effect. Reject this draw for the requested hip coverage before any field calls. One 8K request, no attachments or retries, $0.50 forecast, $0.402 estimated, 67.7 seconds.

### Preferred text-only colour study

[This round-mask turn](http://127.0.0.1:5204/references/?a=a1e2857d29279ca49a768f45b5f9cd29b06483b14840b2f380f908a816b93959&b=7cfe9019b8490b19fd946c7308deff29c3a2d0086cfd2404bf8229ead5b82dae&person=orla&study=minimal) on A is the artist’s preferred colour example. Its source SHA-256 starts with `13b11724d244`. B uses the same design and camera prompt and leaves the shape to Nano. “Use fully opaque blue to cover only intimate areas and nothing else” produces a bandeau [across the back](http://127.0.0.1:5204/references/?study=minimal&u=Rear&v=Rear) and broad briefs. The round version gives 90.95% warm pixels versus 85.66% on B. The [upper peaks](http://127.0.0.1:5204/references/?study=round&region=Torso) sit within 1% of each patch centre after asking for circular arcs. Previously each was about 19% of a patch width displaced towards the shoulder. This measures the mean horizontal position of the top 3% of each connected blue component against its bounding box. [Rear blue area](http://127.0.0.1:5204/references/?study=round&u=Rear&v=Rear&region=Hips) falls from 272,524 to 189,471 pixels. Poses and scale can vary. The hips are still connected. The round turn scores .56 for reflected face agreement. The V-mask set retains its original approval. No depth or normal quality is inferred from this colour comparison.

[The final hip adjustment](http://127.0.0.1:5204/references/?study=gap&region=Hips&u=L+45&v=L+45) changes just the lower mask paragraph of the preferred prompt. Even with an explicit request for disconnected painted shapes and a wide gap, a blue band continues over each outer hip. Three separate single draws (round, unspecified, revised hip) cost an estimated $1.22 against $1.50 forecast. All three are text-only Orla colour sheets, with no retries or field requests. The large change in upper coverage with unspecified shapes and persistence of connected sides support keeping the detailed round prompt as the comparison baseline.

[A single edit of the preferred sheet](http://127.0.0.1:5204/references/?study=sides) clears both outer hips and preserves the circular design. Inspect the [front oblique](http://127.0.0.1:5204/references/?study=sides&region=Hips&u=L+45&v=L+45) and [opposite rear oblique](http://127.0.0.1:5204/references/?study=sides&region=Hips&u=R+135&v=R+135). Projected warm pixels rise from 90.95 to 92.60%. Mean outline overlap is 99.52%. On shared warm pixels the mean absolute channel change is 3.40/255 and just 0.18% remain byte-identical. [Face detail](http://127.0.0.1:5204/references/?study=sides&region=Face) softens. The front cheek correlation is .932 for broad structure, .175 for fine detail against .977 on the resampling control. Keep the original as the colour master. The new hip samples are inferred and need registration before use. One additional 8K edit ($0.39 estimated, 59 seconds) uses only the first draw as an image input, for a two-call path costing about $0.80. No field or sculpt claim for this pair.

### One-call photographic colour

[Compare the earlier edit with the new text-only result](http://127.0.0.1:5204/references/?study=pigmentedit). For Orla, prefer the `pigment` wording when starting fresh. Both new prompts specify four separate shapes, the front triangle occupying the middle two thirds of the hip width and its corners ending inside the outline. Both keep the [outer hips clear](http://127.0.0.1:5204/references/?study=pigmentedit&u=R+45&v=R+45&region=Hips). Neither receives images. The edits and fresh draws differ in stance, build and face. One sample of each cannot establish a repeat rate. Two 8K trials, zero retries, $1 forecast and $0.79 estimated, 117 seconds combined. Both are colour studies only.

[Inspect shading](http://127.0.0.1:5204/references/?study=pigment) and [the side view](http://127.0.0.1:5204/references/?study=pigment&u=Right&v=Right&region=Torso). The flat overlay prompt leaves only 3.63 levels between the 10th and 90th percentiles of front upper mask brightness. The matte pigment prompt gives 37.46, against 47.23 on the edited reference. This uses native 8-bit greyscale, a 3 px Gaussian blur and a 12 px interior margin. It measures shading variation. There are no matching depth and normal fields to show how accurately the contours can be recovered. The reflected face score falls from .875 to .745 between the two fresh draws.

[Inspect the unedited faces at native size](http://127.0.0.1:5204/references/?study=pigmentface&native=1&region=Face). Using the existing pupil-registered cheek samples, fine band contrast is 1.58 on the original, 1.09 on its hip edit, 1.85 on the flat draw and 1.84 with pigment. Pupil distances span 139–142 px. More fine variation may include noise or invented freckles. Warm pixels average 93.33% for pigment versus 92.60% for the edit. These are projected image shares. Keep the approved sets unchanged.

### Illustration control

[The illustrated mannequin](http://127.0.0.1:5204/references/?study=shell) is a second independent text-only draw. The finish is continuous. The warm pixel proxy reads 99.98% on this synthetic resin, an example of why it cannot measure recovered skin. Both deliberately large triangles survive the front and two obliques. Compare [sternum](http://127.0.0.1:5204/references/?study=dots&v=L+45&region=Neckline&native=1&free=1&y=-.16&X=-.035&Y=-.16) and [hip](http://127.0.0.1:5204/references/?study=dots&region=Hips&v=L+45&native=1&free=1&x=.22&y=-.15&X=.14&Y=-.15). Only the hip triangle continues into the left profile. [Detected centres](direct.json) give tile x, y and component area. The detector was tuned on this illustration. These marks are about 18 pixels wide, equivalent to about 9 mm at the requested height. They say little about pore positions. The design, shading and silhouette all change with style. Neither independent draw supplies registered colour for another body.

[Register the illustration by the painted triangles](paint-marks.json). The three centres determine a local affine warp. Within 80 front pixels of their centroid, compare greyscale differences between Gaussian blurs of 1 and 4 px. Remove a 27 px radius around each marker and require a 32 px margin inside each silhouette. Without that margin the far hip outline enters the comparison. With markers excluded, correlation with the two obliques is −.03 to −.01 at the sternum and .12 to .17 at the hip. The half-size front resampled back scores .95 and .97. This is a weak signal even on the original, under one grey level of standard deviation. The dots are useful anchors but agreement on the dots is built into this test. Perspective and curvature could misalign the remaining paint.

[Post-test costs](followup_cost.json) cover 23 additional requests, no retries, 1,572 seconds waiting, $9.25 forecast and $6.84 estimated from 22 priced responses. Including the first study gives 155 requests and $34.44 estimated plus six failures without usage. The original seven approvals and costs stay unchanged. Keep later candidates outside the approved review pack.
