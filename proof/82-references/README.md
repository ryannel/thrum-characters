# What a reference can establish

21 December 2026 · [Inspect](http://127.0.0.1:5204/references/?study=skin) · [Replay](HANDOFF.md) · [Pinned inputs](sources.json) · [Attempts](attempts.json)

## Coverage

**Use fully opaque, open-back digital swimwear with full-seat briefs for colour. Exclude garment edges from shape evidence.** The biggest gain comes from uncovering the upper legs, upper back and shoulders. No clothing test establishes the shape or pigment under it. A stylised blue region can still cause the generator to draw tension, buckles and lift.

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

## Anchors and scope

The text-only Phase 1 body never established Orla’s identity. An initial approval check also prevented a Phase 2 image submission. After explicit permission, the guided trials used the first tile of the reviewed fictional hairless sheet at up to 1,200 pixels on its long side. [Compare to the text pilot](http://127.0.0.1:5204/references/?study=likeness). The target is a consistent person across views and scales. The concept can suggest a design without requiring the final face to copy a past head. The [wide image](http://127.0.0.1:5204/references/?study=close) cannot certify the fine markings in the close-up.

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
