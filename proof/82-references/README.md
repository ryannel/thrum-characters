# What a reference can establish

21 December 2026 · [Inspect](http://127.0.0.1:5204/references/?study=contour&areas=1) · [Replay](HANDOFF.md) · [Pinned inputs](sources.json) · [Attempts](attempts.json)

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
