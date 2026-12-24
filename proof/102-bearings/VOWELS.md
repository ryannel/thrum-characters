# Can we fix the source of a moving upper row?

24 December 2026. **Giving the editor a visible arch helps. It can copy the smile along with the teeth.** Only two of 22 new panels passed the combined screen. Both are from below on the same actor. Keep the existing design and the earlier observations. No method earned promotion or a transfer run.

[AA from below](http://127.0.0.1:5301/?study=expressiontest4&case=aa%2Flow) · [AA turn](http://127.0.0.1:5301/?study=expressiontest4&case=aa%2Fright45) · [EE from below](http://127.0.0.1:5301/?study=expressiontest4&case=ee%2Flow) · [EE turn](http://127.0.0.1:5301/?study=expressiontest4&case=ee%2Fright45) · [Development subject A](http://127.0.0.1:5301/?study=expressiontest4&case=aa%2Ffixturea&plate=detail) · [Subject B](http://127.0.0.1:5301/?study=expressiontest4&case=aa%2Ffixtureb&plate=detail). Select Detail for faces and material classifications. Local only.

The [original contradiction](ENAMEL.md) was between the smile and speaking **at the same angle**. We can test that observation directly by changing the acquisition inputs. We cannot infer which frame has the right dentition, or whether the five views of one smile are mutually inconsistent, from this trial. The latter is a separate [camera and identifiability problem](BEARINGS.md). We made no new single-expression smile sheet.

## Design

Three fictional development subjects. Nessa, two actions and two angles, plus an open vowel in a turn for each of two other subjects. All were previously seen. No held-out subject. The [plan](vowels102.py) reconstructs the original H3 graph from its cache and checks the requested inputs, resolution and seed 12345. Each new job was pinned and downloaded immediately. The exact prompt differences are in that file.

1. `prior` uses a neutral angle and the frontal action.
2. `seen` changes **only** the neutral camera source to a smile from the same angle with visible crowns. Other settings, text and frontal source stay fixed. Only this pair isolates the source switch.
3. `still` also instructs the model to hold the upper arch of picture 1 still, using picture 2 for the action. It removes the original tooth-shape instruction when present.
4. `pair` puts two angular smile sources and the frontal action into one generation. Split the 3072 × 1920 image in half and return the panels to the same grid. The smaller panel size, layout, instructions and joint generation all change, so this is a practical test of one recipe.
5. `info` is a follow-up after observing retained laughter. The inputs are a neutral camera anchor, the frontal vowel and a same-camera smile as separate dental evidence. Text also changes. This test is exploratory.

## Read the native pixels before crediting a fit

After an upper-head similarity, compare identical columns of a 600 × 400 mouth crop at the 2048 px parent width. The two other subjects' native width is 1536 px. A pixel here is a **registered** pixel. No image-space alignment of the mouth or separate correction for the teeth. Values below are signed median edge motion in those columns the smile and that trial can both measure. Positive points down. “—” means missing support.

| Repeated camera | Prior | Smile first | Jaw instruction | Third reference | Two-angle sheet |
| --- | ---: | ---: | ---: | ---: | ---: |
| AA below | −26 | −12 | 0 | −19 | registration failed |
| EE below | −25 | −7 | 0 | −9 | −1 |
| AA right turn | −23 | −3 | 0 | −4 | +4 |
| EE right turn | −12 | +1 | +1 | 0 | +5 |
| A, AA turn | — | 0 | −2 | −12 | — |
| B, AA turn | — | — | −1 | −4 | — |

The selective visibility of a tooth edge matters. Compare the prior to the jaw instruction again on exactly the **same three-way support**. In the first four rows the prior → new medians remain −26 → 0 (120 columns), −25 → 0 (182), −23 → 0 (60) and −12 → +1 (54). The two other subjects have just six and zero common columns. Their new numbers describe their new visible surfaces and cannot establish improvement over the originals.

* The [edge reader](../../pipeline/inspection/incisal_edge.py) uses a darkening edge near classified enamel. Check bright and dark sides, an opening below, at least 24 shared columns and nine blur and search-radius settings. We flag absolute p90 above 6 px or hold a median spread above 3 px. These are exploratory screening thresholds. No claim of subpixel accuracy or individual tooth identity.
* A previous test found zero cavity overlap for a poorly reproduced angle. The injected displacement was also missed. Require the [cavity test](ENAMEL.md) to detect the 25 px control with a margin of at least 4 px and have at least 12 eligible columns. Then check for a measured conflict of at least 4 px. It measures another failure mode, not a proof of 3D compatibility.
* The [expression check](../../pipeline/inspection/expression_guard.py) compares mouth corners and width, lid narrowing and cheek position relative to the neutral-to-smile shift of each camera. Subtract the same fraction measured for the actual frontal vowel. Two groups more than half a smile above target or a grossly missed opening flag the edit. Weak channels abstain. These are 2D motion proxies. They cannot establish muscle activation. The alert was developed after seeing A laugh. B is a second example, not a blind test.
* The 3 px band on the upper head should retain comparable contrast. Inspect ratios outside 0.67–1.5 separately from the edge and action. This can respond to sharpness, exposure, grain or pose. It is not a pore detector. In the two turns on Nessa the jaw instruction roughly doubled contrast versus the smile while maintaining about 0.92 correlation. From below the ratios were 0.96–0.97.
* [The matrix](vowel_matrix.py) records **all** flags, and displays the first reason for each hold. The low-angle jaw trials had p90 errors of 2 and 1 px. The right AA turn retained cheek and eyelid activity. Both other jaw trials visibly laughed. The AA sheet kept the smile in the turn and lost enough correspondence to hold the low camera. Both EE sheet panels kept the smile. The three-input trial screened clear of the laughter check in all six cases, while the two low angles recovered only part of the dental displacement. An action can clear a coarse check and still differ from the target.

## Offline replay

Use the [environment](README.md) at the repository root with the approved private caches, local models and `readout2`. Choose unused result tags. `vowels102.py` prints the manifest only. `--stage` writes local plans for separate supervised acquisition, never submits a job.

```sh
$p $s/vowels102.py
$p $s/vowel_check.py exposure4 --gate     # expected 2, records all failures
$p $s/vowel_matrix.py matrix1 --source exposure4
$p proof/101-alignment/history.py publish expressiontest4 exposure4
$p -m unittest tests/test_incisal_edge.py tests/test_expression_guard.py
```

`.cache/review101/exposure4/edits.json` stores the camera fits, source pins, sensitivity, same-column offsets, action response and texture. `.cache/review102/matrix1/overview.png` and `matrix.json` give the joint outcome. Check both plates of every case. The combined replay took 35.09 s. The 18 individual edits and two sheets used 1,380.256 s of recorded render time. They share the fifth Canadian A40 lease with the sensor experiment. Count its wall charge once. These observations remain private under the [licence and provider conditions](../100-cast/README.md#rights). No weights, captures or release clearance included.

Next isolate the effect of the third image from the text change. Compare the actual articulating skin and the rigid arch against separate evidence, and require a common camera to work before accepting a new sculpt. Never choose a different reference for each tooth.
