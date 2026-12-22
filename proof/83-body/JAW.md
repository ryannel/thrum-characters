# Follow the depth step below the chin

[Compare the front](http://127.0.0.1:5204/sculpt/?walk=de67f3df90243fd77f0d2f78069c6a81b205a549321fb1283cc62ccddda9b9a7&run=follow&mode=clay&region=head&x=0.00403226&y=-0.33069922&z=13&before=1&versus=paired) · [Rotate both joins](http://127.0.0.1:5204/sculpt/?walk=de67f3df90243fd77f0d2f78069c6a81b205a549321fb1283cc62ccddda9b9a7&run=follow&mode=clay&region=head&x=0.00403226&y=-0.33069922&z=13&yaw=35&before=1&versus=strip) · [Check directions](http://127.0.0.1:5204/sculpt/?walk=de67f3df90243fd77f0d2f78069c6a81b205a549321fb1283cc62ccddda9b9a7&run=follow&mode=normal&source=normal&region=head&x=0.00403226&y=-0.33069922&z=13) · [Open the scores](http://127.0.0.1:5204/sculpt/?walk=de67f3df90243fd77f0d2f78069c6a81b205a549321fb1283cc62ccddda9b9a7&run=follow&qa=8fc7888ecfe703745b303e2f650392cb92b7deddfdace2bfd9b80e6ef4624362&mode=clay&region=head&x=0.00403226&y=-0.33069922&z=13&band=0&panel=quality)

**Keep Traced fold as the working jaw.** It gives the best local and whole-front joint score of the four versions. The underside is still unknown. A small stepped edge remains in clay, especially at the sides. In the viewer, choose **Quality → Under the chin** and use **Compare jaw** or **Rotate jaw**. The second button puts the jagged trial on the left. All tests reuse the covered Revised front and [fitted camera](PLANES.md).

## What the camera saw

The full-frame range falls by more than 25 mm in six grid intervals along a continuous arc. The tight head range places the step independently, with its own scale and origin. [Find the arc](h3_jaw_fit.py) in a search region defined by the head crop. Use only its location from the tight range. A degree-five curve follows the local jumps to within 0.55 grid pixels at the 90th percentile. Several whole-frame directions are absent directly on the arc. Interpolating through them stretches the chin into a band. A complete cut would detach the head from this hollow.

The [connector](../../pipeline/depth/integration/crease.py) splits the triangles along the arc. Each side keeps its own heights and directions. A thin strip connects them. Its 574 new vertices have zero measured support. Its 572 triangles carry no direction or depth observation. The solved height difference across the strip is positive after export and has a median of 20.71 mm. A second camera would be needed to see the underside.

- **Continuous** uses head and whole-frame directions on the existing triangles. The local fit alone reduces large errors.
- **Jaw fold** uses 22% of each crossed edge to join the two slopes. Edge length and orientation vary. Rotating this choice exposes a sawtooth along the underside.
- **Traced fold** uses two level sets of the fitted curve, with a small margin around existing vertices. The transition back to the prior surface constrains both range and direction. It changes the weighting and the connector together. The 95th percentile of the angle between a connector face and the plane tangent to the traced curve along the camera ray falls from 39.29° to 0.47°. That checks construction quality only.

## Measurements on the reloaded mesh

The first five columns count the same 2,264 original measurements within ten grid intervals of the arc. Both requires 1 mm and 5° together. The last column covers 3,970 measurements within sixteen intervals, including the outer edge of the repair.

| Trial | Depth ≤1 mm | Direction ≤5° | Both | Depth >5 mm | Direction >25° | Both including edge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Closer range | 522 | 861 | 243 | 267 | 55 | 881 |
| Continuous | 548 | 1,129 | 291 | 269 | 31 | 741 |
| Jaw fold | 533 | 1,301 | 299 | 269 | 15 | 763 |
| Traced fold | 532 | 1,689 | 420 | 279 | 26 | 1,023 |

The separate wider head prediction gives 4,661 test directions near this arc. The number within 5° first goes from 426 to 517 in the raw comparison. With the same head rotation applied it goes from 1,590 to 3,298. Jaw fold scores 887 raw and 2,568 after rotation. All are estimates on the same exposure. Absolute tilt and the shape under the chin remain unresolved. Twelve more points miss depth by over 5 mm with Traced fold than with Closer range.

All 47,579,136 native silhouette decisions and all 1,215,035 vertices outside the local chart stay unchanged. Across 624,446 original measurement rays, Traced fold reaches 64.99% for both and 59.54% when the repeat depth is also required. The downward step is local. It cannot resolve the broader disagreement between range readings.

## Offline replay

Start with the same private inputs as [the triangle comparison](PLANES.md#replay). Rebuild [the trials](jaw-fit.json), run [the independent checks](jaw-checks.json) and verify [the viewer entry](jaw-study.json).

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_jaw_review.py --check
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_jaw_checks.py --check
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_body_crease.py tests/test_body_projective.py
```
