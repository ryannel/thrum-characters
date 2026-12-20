# 68 · Orla in ten views

[Full 8K sheet](orla/sheet.jpg) · [Ten PNG crops](orla/cells.zip) · [Request](prompt.txt) · [Provider receipt](orla/sheet.json) · [Lighting and crop measurements](orla/review.json)

![Orla, ten-view facial reference](orla/preview.jpg)

**Keep for geometry experiments. Hold for texture use.** One Nano Banana 3 colour generation used the original hairless Orla front capture as its only input. The original JPEG is 12,244 × 5,248. No Tripo-guided shots, depth or normal generations, retries or character rebuilds were used in this experiment.

The two rows visually follow the planned order. From the front, the top row turns toward picture left through a three-quarter view and profile to rear three-quarter and back. The lower row returns on the opposite side, then shows the crown and underside. The low camera reveals the nostrils but gives only a shallow view of the jaw underside. Gaze and expression shift slightly. Requested angles are approximate until calibrated.

Every panel has one main silhouette. The five lower neck or shoulder bases reach the bottom edge. The skulls and ears fit. Gutter positions differ by row. The individual PNG crops preserve the decoded pixels of the JPEG, verified by comparison with the source rectangles. Use those rectangles when registering any future full-sheet maps, after checking pixel alignment.

The existing lighting screen flagged the front for a 1.05 EV side difference and a 1.35 EV nasal shadow. Cells 4–10 flagged scalp lighting. Only cells 2 and 3 passed the limited off-axis screen. Keep the known frontal capture as the appearance anchor. This sheet does not establish ten independent calibrated cameras or usable dense fields.

The receipt records 1,650 input, 11,340 image output and 1,593 thinking tokens. At the [standard Gemini Nano Banana 3 rates](https://ai.google.dev/gemini-api/docs/pricing#gemini-nano-banana-3) used for the experiment, the estimated charge is USD 0.355 before tax.

## Offline checks

~~~sh
THRUM_OFFLINE=1 .venv/bin/python proof/68-ten-view/capture.py orla
THRUM_OFFLINE=1 .venv/bin/python proof/68-ten-view/review.py orla
~~~

Capture defaults to planning. An existing matching receipt reuses the saved output. The review runs locally. No new files are installed in the production viewer.

## Second trial · unlit base colour

[Full 8K sheet](flat/orla/sheet.jpg) · [Ten PNG crops](flat/orla/cells.zip) · [Lighting prompt](flat/prompt.txt) · [Measurements](flat/orla/review.json) · [Comparison](flat/orla/comparison.json)

![Orla, unlit base-colour trial](flat/orla/preview.jpg)

**Prefer this sheet for texture trials.** The same front capture, model, aspect ratio and size were used for one fresh generation. The revised prompt asked for an unlit material pass with intrinsic pigment and explicitly named where to remove shading. There was no image correction after generation.

| Existing lighting check | First trial | Second trial |
| --- | ---: | ---: |
| Views flagged | 8 of 10 | 0 of 10 |
| Frontal side difference | 1.0506 EV | 0.1777 EV |
| Stronger nasal side shadow | 1.3540 EV | 0.2786 EV |

One head per panel, the expected sequence and visibly reduced shading on the nose and neck. Mild shading remains around the eyes and ears. The off-axis test samples the scalp only. Passing it cannot establish that the entire skin is shadow-free. The bottom row still ends at the neck or shoulders and the last two views show a shallower angle than the requested elevation suggests. The framing, landmarks and freckles vary between trials. Use the second sheet's own crop rectangles and repeat registration before projecting textures. No depth, normals or model rebuild was requested for this trial.

~~~sh
THRUM_OFFLINE=1 .venv/bin/python proof/68-ten-view/capture.py orla --flat
THRUM_OFFLINE=1 .venv/bin/python proof/68-ten-view/review.py orla --flat
THRUM_OFFLINE=1 .venv/bin/python proof/68-ten-view/compare.py orla
~~~
