# Depth and direction on the same point

[Inspect the quality table](http://127.0.0.1:5204/sculpt/?walk=9abb7df74b1685ed555132e42531ff55f15512871aef67c18d86d52c4231d500&run=balance&qa=f9f4af913f75ddb65970222d7518f7a3ca5f419162acfae47700ebd9ca4212d0&mode=clay&band=0&panel=quality&region=head&x=0.001776&y=-0.394886&z=6.5) · [Compare errors on the head](http://127.0.0.1:5204/sculpt/?walk=9abb7df74b1685ed555132e42531ff55f15512871aef67c18d86d52c4231d500&run=balance&qa=f9f4af913f75ddb65970222d7518f7a3ca5f419162acfae47700ebd9ca4212d0&mode=errors&err=both&band=0&before=1&versus=confirm&region=head&x=0.001776&y=-0.394886&z=6.5)

**Keep the front open.** Use **Two depths** for the first check on the revised range. Click **Quality** and any percentage under **Both**. Red misses depth, gold misses direction, purple misses both, muted teal passes both. Use **Mark** and **Copy link** to share a particular pixel. The whole-front table stays fixed as you zoom. The numbers under the panes use the named region when selected.

## How much of the front matches both measurements?

All rows use the same Revised photograph, camera, scale, support and original targets. The first figure in each test counts all 624,446 valid rays. The repeated estimate averages the registered predictions of that exposure at four decoder offsets. This includes the unshifted prediction. **All three** requires one ray to pass both depths within 1 mm and the original face normal within 5°. These are correlated measurements.

| Reloaded trial | Original depth | Normal | Both | Repeated depth | All three | Misses over 20 mm / 25° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth and normals | 65.44% | 89.52% | 61.43% | 61.76% | 44.40% | 65 / 2,131 |
| Supported turns | 51.30% | 88.46% | 47.67% | 80.22% | 43.81% | 131 / 1,693 |
| Triangle fit | 54.87% | 87.27% | 51.06% | 86.26% | 48.87% | 7 / 821 |
| Two depths | 64.86% | 87.26% | 60.46% | 80.92% | 54.51% | 5 / 813 |

The first combined baseline still leads on the two original targets. The extra detail changes real triangle directions around the lids. It also brings back smaller false turns at some colour boundaries. A cleaner error map can hide a worse sculpt. At 81,273 points the two depths differ by more than 2 mm. Even an arbitrary height at every point could pass both depth checks on at most 86.98% of this grid. The original targets remain unchanged.

## Keeping folds without copying the decoder pattern

The [triangle fit](../../pipeline/depth/integration/angular.py) starts from the existing screened integration. On each complete cell it fits the two real triangle directions using the dot product with the corresponding measured directions. Both slopes share one angular residual. Steeper disagreements have more influence and the influence is bounded. An extra cost for large range errors limits drift. Both new trials use the same [head and hand detail](REVISED-FRONT.md#one-photograph-six-exports) and the original head stamp.

**Triangle fit** uses just the four-offset depth as the anchor. **Two depths** also [estimates the shift](h3_range_balance.py) between the original and repeated depth. It splits the signed difference over a complete decoder cycle. This step averages only the disagreement in a fully measured patch. Any fold shared by the depths cancels before that estimate. No filter touches a saved measurement or the final geometry.

The diagonal signal in the mixed difference at the period of the decoder is 380.72 µm RMS on raw depth, 2.72 on the original combined baseline, 0.50 on Supported turns and 0.50 on Two depths. This statistic isolates a narrow frequency band on an eroded interior. It clips large differences for the diagnostic only and can include real structure. In the [known-shape control](../../tests/test_body_balance.py), a real fold at that frequency survives while a superimposed diagonal disturbance is suppressed.

The four eyelid turns stay within 0.2° of Supported turns. Both fits show 13 negative relief readings at the same 26 forehead spots, versus 24 using local directions alone. The reserved head crop goes from 10.31% to 11.60% within 5° before rigid alignment and from 75.97% to 75.13% after. The unaligned value matters. The wider prediction uses the same model on the same exposure. It cannot certify physical shape or skin pores.

Two depths still leaves a 24.17 mm error near a toe and a 35.40 mm step touching inferred support. The left cover still turns 8.44° at the colour edge. Neither the outline nor the headline score justifies a lock.

## Replay

Run from the root with the [existing Revised evidence](REVISED-FRONT.md) restored. No new generation, model inference, GPU rental or other view is involved.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_balance_review.py --check
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_body_balance.py
npm test
```

[Measured records](balance-fit.json) include the GLB and observation digests. The replay verifies the input and camera, reconstructs the new candidates through the existing head pipeline, checks their open topology and exact fitted heights after export, then opens the wider predictions. The shared viewer reads a sealed local report. Private images, arrays and meshes stay in the local cache.

## The outline and the largest depth errors

[Check the lids](http://127.0.0.1:5204/sculpt/?walk=ab52e1e07894017033ddf19f333d1ae5500af7cee02d4f4ff6d27a70c255831e&run=reach&qa=b61201c5d8f087fd67ced9e398d04361c5096e5a50eb3ecbb28547236233f93f&mode=clay&band=0&panel=quality&region=head&x=-0.0250355&y=-0.397017&z=23) · [Compare floor contact](http://127.0.0.1:5204/sculpt/?walk=ab52e1e07894017033ddf19f333d1ae5500af7cee02d4f4ff6d27a70c255831e&run=floor&mode=clay&before=1&versus=reach&region=foot0&x=0.212&y=0.430&z=21)

The largest depth residual and the largest change between neighbours answer different questions. A miss compares to the original measured range on the same ray. A step compares adjacent surface heights, including the strip **outside** measured support. A real occlusion can have a large step. A flat patch of floor can also introduce one.

The [range fit](h3_supported_fit.py) now penalises large excursions from the original depth as well as the repeated depth. It fits steep slopes and extends directions across gaps at the silhouette, holding every measured height fixed during that [extension](../../pipeline/depth/integration/fringe.py). A [colour check below the ankles](h3_balance_contour.py) uses the known foreground and nearby background to identify likely floor shadow. It abstains for weak colour separation. This is a local test on one photograph. Skin colour, flooring and lighting may prevent transfer.

| Reloaded trial | Both | All three | Worst measured miss | Largest step in inferred strip | Fails 20 mm / 25° | Measured rays absent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Supported turns | 47.67% | 43.81% | 42.00 mm | 34.22 mm | 131 / 1,693 | 0 |
| Fitted margin | 59.99% | 53.18% | 16.96 mm | 12.43 mm | 0 / 948 | 0 |
| Five regions | 60.00% | 53.26% | 19.78 mm | 13.20 mm | 0 / 756 | 0 |
| Floor check | 60.00% | 53.26% | 19.78 mm | 13.20 mm | 77 / 830 | 77 |

**Keep Five regions as the complete measured control.** It adds tight foot predictions and carries supported slopes up to the silhouette on the head, hands and feet. The 1,576 pixels omitted from the original outline have no valid depth. The lid turns measure 17.73°, 20.14°, 19.96° and 30.84° against 17.50°, 19.97°, 20.35° and 31.07° on Supported turns. The wider head check reaches 11.56% within 5° before alignment and 75.48% after a 9.67° rotation. This is a check on scale consistency within one predictor.

**Floor check** rejects two small disconnected components with floor colour and upward normals. It omits 1,686 pixels of the original outline in total. The 77 disputed measurements count against both limits, at every tolerance. Worst miss refers only to the rays that hit. The change cleans up a spur on the heel, but the photo cannot settle its exact depth.

Replay [these records](support-fit.json) with the same private inputs. The wider checks open only after export.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_balance_review.py --study support --check
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_body_fringe.py tests/test_body_balance.py
```
