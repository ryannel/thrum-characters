# Which combination retains the fine turns?

[Open the scores](http://127.0.0.1:5204/sculpt/?walk=4bbc776d31bdc378465fde06c254250d0d9a35f9432ebab94c815fd30724ea45&run=paired&qa=06daf948aeae5a5e4a92e1043b3982abaaa82b14ce539321251b1b28723b2faf&panel=quality&band=0&mode=clay&region=head&x=0.001776&y=-0.394886&z=6.5) · [Compare the lid](http://127.0.0.1:5204/sculpt/?walk=4bbc776d31bdc378465fde06c254250d0d9a35f9432ebab94c815fd30724ea45&run=paired&mode=clay&before=1&versus=body&region=head&x=-0.0250355&y=-0.397017&z=23) · [See the failures](http://127.0.0.1:5204/sculpt/?walk=4bbc776d31bdc378465fde06c254250d0d9a35f9432ebab94c815fd30724ea45&run=paired&qa=06daf948aeae5a5e4a92e1043b3982abaaa82b14ce539321251b1b28723b2faf&mode=errors&err=both&band=0&before=1&versus=narrow&region=head&x=0.001776&y=-0.394886&z=6.5) · [Orbit the chin](http://127.0.0.1:5204/sculpt/?walk=4bbc776d31bdc378465fde06c254250d0d9a35f9432ebab94c815fd30724ea45&run=paired&mode=clay&region=head&x=0.001&y=-0.34&z=13&yaw=35)

The **Closer range** hollow gives the best joint score of these six trials. Keep the **Short reach** and **Long reach** exports for detail checks. Leave the first view unlocked. All six share one fitted camera, the same [toe outline](CONTACT.md) and the same covered Revised front. No new generation.

## Camera and two depths

The earlier [lens study](LENS.md) treated the inverse camera distance as a fraction of the value suggested by the predicted XYZ points. [Fit this fraction](h3_coupled_fit.py) to the agreement between measured normals and gradients of the four-offset axial depth. Use the same 267,942 interior training samples in alternating 96 × 96 blocks. Keep scale and principal point fixed. Estimate one number for the entire frame.

The resulting inverse distance is 0.337 per metre, 74.19% of the XYZ estimate. On the other 260,215 samples the median direction mismatch goes from 2.94° in parallel projection to 2.71°. At the toes it falls from 15.10° to 3.64°. Only 181 measured directions need limiting at grazing incidence, down from 891 at full perspective. Independent fits inside the training subset suggest 0.276 for the trunk and 0.426 for the head. This camera is a compromise between predicted fields. The lens of the generated photograph remains unknown.

The [triangle solver](../../pipeline/depth/integration/projective.py) uses the actual slope of each of the two faces of every parent cell. For an axial height `z`, scale `s` and inverse distance `k`, fit `w = sz / (1 − kz)` at fixed screen positions. When `w = ax + by + c` in coordinates relative to the principal point, the plane normal is proportional to `(−a, b, 1 + kc/s)`. Solve for all heights together. Calculate range penalties in axial metres. Increase the penalty again when the original depth differs by more than 4 mm. The prior uses the repeated depth plus a fraction of the [local difference between depths](BALANCE.md). The measured normal field retains its fine changes.

| Trial | Fraction | Depth reach | Direction knee in 1 − cosine | Gain |
| --- | ---: | ---: | ---: | ---: |
| Triangle planes | 0.50 | 5 mm | 0.002 | 22 |
| Closer range | 0.55 | 3.2 mm | 0.005 | 96 |

After this solve, reuse the 3 mm correction from the five same-photo windows, the [finger splits](DIGITS.md) and the toe treatment. The measurements below include these edits and float32 export. The base objective alone does not measure the finished hollow.

## What survives export?

The denominator stays at 624,446 for every column except the lid. Both counts the same ray within 1 mm of the original depth and 5° of its direction. All three adds 1 mm against the mean over four registered offsets. This mean includes the original. The 555 measurements excluded at the floor remain misses.

| Trial | Original depth | Normal | Both | Repeat depth | All three | Left upper lid margin turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Carried depths | 65.01% | 94.05% | 62.84% | 83.08% | 56.48% | 21.81° |
| Body only | 65.18% | 94.85% | 63.30% | 84.00% | 57.19% | 0.75° |
| Short reach | 65.14% | 94.34% | 63.09% | 83.82% | 56.97% | 21.52° |
| Long reach | 64.99% | 92.77% | 62.24% | 82.71% | 56.01% | 22.71° |
| Triangle planes | 65.12% | 94.59% | 63.18% | 84.24% | 57.26% | 21.41° |
| Closer range | 67.37% | 93.64% | 64.97% | 85.54% | 59.53% | 21.41° |

All four eyelid turns stay within 0.26° of Short reach. In the reserved wider head prediction only 6.88% agree at 5° before the fixed 9.67° correction, up from 5.76%. After correction the result drops from 74.47% to 70.89%. Long reach gives 77.43% after correction. The change in fine direction over a short distance has cosine 0.894 for Closer range and 0.915 for Long reach. These tests use the same model on the same exposure. They cannot establish true skin pore relief.

[Inspect the band under the chin](http://127.0.0.1:5204/sculpt/?walk=4bbc776d31bdc378465fde06c254250d0d9a35f9432ebab94c815fd30724ea45&run=paired&mode=clay&region=head&x=0.001&y=-0.34&z=13) · [Inspect the hand](http://127.0.0.1:5204/sculpt/?walk=4bbc776d31bdc378465fde06c254250d0d9a35f9432ebab94c815fd30724ea45&run=paired&mode=clay&region=hand1&x=0.3974&y=-0.09&z=7) · [Inspect the toe](http://127.0.0.1:5204/sculpt/?walk=4bbc776d31bdc378465fde06c254250d0d9a35f9432ebab94c815fd30724ea45&run=paired&mode=clay&region=foot0&x=0.196&y=0.449&z=12)

Look for a wide, stretched bridge from the jaw to the neck. At column 680, rows 343 and 350 differ by 42.2 mm in original depth. Rows 344 and 345 lack valid measurements. The largest measured depth miss anywhere in Closer range is 16.28 mm. Another 290 retained samples miss direction by more than 25°. Neither the high silhouette overlap nor a clean export is a lock.

## Replay

Start with the private inputs and [toe check](CONTACT.md). Validate [the six pinned results](coupled-fit.json) in a fresh process. The [tests](../../tests/test_body_projective.py) compare plane directions with triangle cross products, differentiate the joint objective numerically and separate a known fine wave from a diagonal depth error of the same frequency.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_coupled_review.py --check
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_body_projective.py
```
