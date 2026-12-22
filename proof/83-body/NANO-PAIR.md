# Can one 8K Nano Banana call replace two 4K calls?

22 December 2026 · Orla · **Reject the returned geometry.** The single sheet gave more plausible normal lengths on the blue covers. It still turned them into flat discs with sharp rims. At a common resolution, just 6.10% of clear interior samples agreed to within 5° between the depth slope and the supplied normal. The earlier pair reached 5.63%. The new call took less time than the two earlier calls combined and cost slightly more at the project’s estimated rates.

[One sheet](http://127.0.0.1:5204/references/?person=orla&a=676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5&b=676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5&u=Front&v=Front&l=depth&r=normal&region=Fit) · [Face at native scale](http://127.0.0.1:5204/references/?person=orla&a=676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5&b=676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5&u=Front&v=Front&l=depth&r=normal&region=Face&native=1&z=0.8295454545454546&Z=0.8295454545454546) · [Slopes vs normals](http://127.0.0.1:5204/references/?person=orla&a=676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5&b=676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5&u=Front&v=Front&l=slope&r=normal&region=Face&native=1&z=0.8295454545454546&Z=0.8295454545454546) · [Marked cover edge](http://127.0.0.1:5204/references/?person=orla&a=676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5&b=676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5&u=Front&v=Front&l=colour&r=normal&region=Torso&native=1&z=0.8295454545454546&Z=0.8295454545454546&x=-0.15&X=-0.15&y=-0.19&Y=-0.19&on=b&mx=2520&my=2475&note=The+cover+edge+interrupts+the+normal+field.) · [Fingers](http://127.0.0.1:5204/references/?person=orla&a=676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5&b=676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5&u=Front&v=Front&l=colour&r=normal&region=Hand&native=1&z=0.8295454545454546&Z=0.8295454545454546) · [Previous pair](http://127.0.0.1:5204/sculpt/?walk=5649d4544bf48ccff2a0b46fb584088d231139a5602598b18d6f583ac7d4f16e&run=balanced&page=inputs&sensor=nano&field=normal&peer=depth)

The face looks smooth in grayscale. Switch to **Slopes** to see ridges and speckle around the eyelids and forehead. The normal pane shows distinct lids and fingernails, yet the depth samples disagree with those directions. On the marked upper cover, the normal field is almost constant inside a crisp ring. The mark is at (2520, 2475) in photo coordinates. Depth and normal panels in the close links show one map pixel per display pixel. The photo keeps the same framing at 0.83×.

## What changed?

Both experiments used Nano Banana 3, high thinking, seed 12345, the same stated depth scale and the same camera-space normal convention. The [earlier two requests](FRONT.md#can-nano-banana-recover-the-fields) used `blend48`. The new [sheet prompt](h3_nano_pair.py) specified a shared surface in two equal panels and used `feather48`, the same covered fictional adult front as the URGT study. The poses, cover boundaries, prompt and per-map resolution changed. These observations cannot isolate the effect of combining requests. No design, camera or sculpt was approved here.

| Measurement | Two 4K calls · blend48 | One 8K call · feather48 |
| --- | ---: | ---: |
| Native pixels per field | 3,328 × 4,992 | 4,672 × 7,008 |
| Requests / retries | 2 / 0 | 1 / 0 |
| Total provider time | 152.948 s | 105.379 s |
| Estimated usage | $0.4082 | $0.4360 |
| Depth / photo outline IoU | 99.62% | 99.35% |
| Normal / photo outline IoU | 99.60% | 99.25% |
| Depth / normal outline IoU | 99.88% | 99.69% |
| Covered median vector length on the photo grid | 1.528 | 0.947 |
| Covered length within 10% of one | 0 / 33,830 | 27,466 / 28,691 |
| Native clear median, centred slope | 48.24° | 55.85° |
| Native clear median, adjacent triangle | 61.87° | 66.95° |
| Native clear median, ~16 mm span | 14.23° | 13.13° |
| 682 × 1,023 clear median / 95th percentile | 16.97° / 37.58° | 15.89° / 33.60° |
| 682 × 1,023 clear median, adjacent triangle | 19.29° | 18.12° |
| 682 × 1,023 clear centred slope within 5° | 6,843 / 121,577 | 7,377 / 120,988 |
| 682 × 1,023 covered median, centred slope | 56.22° | 20.86° |

Both columns use the [same measurement code](h3_nano_pair_maps.py). The original [4K report](front-fields.json) used a mask that also depended on stored model support. It gave 49.61° over clear pixels and 34,140 covered samples. The offline [control](h3_nano_pair_control.py) remeasures the unchanged returns using the same photo-only mask procedure as the new sheet.

## Reading the numbers

* **Registration.** Split the sheet at column 4,672. Preserve both RGB halves, including errors. Find the [colour silhouette](h3_outline.py) on a 1,364 × 2,046 LANCZOS copy of the original PNG. Map masks use maximum channel above 12 for depth and 32 for normals. Compare by nearest pixel centre, with no fitted warp. On the new sheet the 90th percentile symmetric outline distance is one pixel at this registration scale for each of the three comparisons.
* **Support.** Exclude an eight-pixel photo margin inside the silhouette. Score [blue regions](h3_colour.py) separately. Clear samples exclude the blue and a further 1% of image height around it. The length test uses bilinear components on the photo grid before normalization. At native scale, 96.30% of supported covered vectors also pass the length check. The flat discs show why length alone cannot establish shape.
* **Camera and slopes.** A projected height of 1.71 m and the requested 448 gray levels per metre set the scale. RGB decodes to normals pointing right, up and toward the lens after reversing red. Take mean RGB for depth. On 82.47% of new clear samples the channels differ, usually slightly, with a 95th percentile spread of two levels. Compare centred differences, a triangle using the right and lower neighbours, and longer chords with radii of 22 old pixels or 30 new pixels. Use the same supported rays for all three tests. All neighbours inside each radius must belong to both maps. The 60-pixel chord still differs by a median 13.13°. None of these angles establishes physical accuracy.
* **Quantization.** One full gray step would be 2.23 mm. A pixel on the new figure spans about 0.26 mm. Adjacent slopes amplify small fluctuations. For a common 682 × 1,023 grid, take area means of depth and normal components before comparing directions. Drop cells with any background contribution and require four pixels of support around each sample. This changes the sampling scale without fitting an offset, gain or rotation to either result.
* **Cover check.** At the common grid, [four-pixel chords](h3_cover_review.py) crossing the left and right upper rims give median turns of 33.54° and 33.56°, versus 3.87° and 3.12° for the neighbouring controls. Corresponding nominal depth changes are 14.10 and 16.74 mm at the rims, versus 4.79 and 4.73 mm nearby. The soft lower boundary is less precisely localized. These are predicted differences across visible markings, with no independent measurement of the surface underneath.

## Provenance and replay

The preflight forecast was $0.50 against existing Google quota. The [project ledger](../82-references/ledger.py) estimates $0.4360245 from 1,518 input tokens, 11,340 image tokens and 12,473 other tokens. This is a usage estimate. The provider returned one RGB PNG in the first attempt. The Orla-only scope restored the previous `paused` bytes on exit.

| Private item | SHA-256 |
| --- | --- |
| [Signed sheet](../82-references/designs.json) behind the [front](feather-evidence.json) | `3c8622bf14b54809f9d9483509be5e12c8d2370d6d4f61f18c66c8ddb229d471` |
| `.cache/body83/realism/feather48/image.png` | `cab98380570fc4e2b96a481164346e77a50deb68ae6db98db2aec7c31c751e45` |
| `.cache/body83/nano-pair/reference.bin` | `a019364b30a7771c0ce51312f1f893aa7d32d276ba2bb14d4a39653f5d6b0d2a` |
| Plan digest, including the exact prompt | `0b12e2b7056c1553e8f4284637d97aada6fe22714ce1a9c5acdd0a19941c11ec` |
| `.cache/body83/nano-pair/sheet/image.png`, 9,344 × 7,008 | `445de2fa7f31254c07f8e2b11dc4bfb1f61670ccc31c768ad498bb09a3df6ac5` |
| Shared reference manifest | `676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5` |

The source PNG was 42,185,685 bytes. The [transfer helper](../82-references/capture.py) produced an 8,421,969-byte JPEG at quality 96, 4:4:4, with no crop or resize. Both keep 5,632 × 8,448 pixels. URGT reads the original PNG. JPEG encoding changes pixel values. Only the transfer JPEG and prompt went to Google. The private bank retains `plan.json`, `sheet/submission.json`, `sheet/outcome.json` and the response. The checked viewer copies reproduce the two panel arrays exactly.

Run from the root with the archived source PNG, its adjacent receipt and the private Nano pair bank. The first two commands verify the receipt and rebuild the immutable viewer assets in about 15 seconds on the development Mac. The browser check needs the [local review host](../81-sculpt/HANDOFF.md) on port 5204.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_nano_pair.py --check
.venv/bin/python proof/83-body/h3_nano_pair_maps.py --check
.venv/bin/python proof/83-body/h3_nano_pair_browser.py
.venv/bin/python -m unittest tests/test_body_nano_pair.py tests/test_body_front_maps.py
```

The map replay writes `.cache/body83/nano-pair/review.json` with the measurements and links. The browser check verifies the 1.00× readouts and the mark after a reload. Screenshots land in `.cache/body83/sequence/review/nano-pair-*.png`. Missing or changed inputs stop replay without requesting a replacement.

The historical comparison runs separately in about seven seconds. It only needs `.cache/body83/turn/blend48/image.png` and the two archived requests in `.cache/body83/front-fields/google/`. It verifies their [original receipts](front-fields.json) and writes `.cache/body83/nano-pair-control/1aa944a64738624c251b88109a42f2e33b72a5d8197159b8e67c67c50be6b8ff.json`.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_nano_pair_control.py --check
```
