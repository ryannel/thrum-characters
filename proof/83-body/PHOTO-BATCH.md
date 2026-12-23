# Orla’s front measurements

23 December 2026 · [First paired maps](http://127.0.0.1:5204/references/?person=orla&geometry=aa0834a11772804e222ea73c7924c858c8036e02bbd63d0e80b9f54253d1eee2&a=e957274a2c24abeecbd2e5b91ed9182ae33b382f0bc174ed578168943f0bb9aa&b=e957274a2c24abeecbd2e5b91ed9182ae33b382f0bc174ed578168943f0bb9aa&region=Fit&l=normal&r=depth) · [Check the gaps](http://127.0.0.1:5204/references/?person=orla&geometry=b59299c5ad6726c029bebc09c978d4ac67fb703639294f9770a136cbc333c634&a=b7d6fa67a599c3fbbe8e3e48735e7982598615fff239ea42cedaf38417f6872c&b=0903aadb9a5fa129730c5985f612e22076858fedbdbd7da962aa0a711f6b38ff&region=Fit&l=normal&r=normal&native=1&x=0.28411909&X=0.28411909&y=-0.09541489&Y=-0.09541489&z=2.4&Z=2.4) · [Depth on the face](http://127.0.0.1:5204/references/?person=orla&geometry=a67cb17c4d7402f2dd0f617c1415fc9edbf4b50d44dfe3cdf335a2e650a0baaf&a=e957274a2c24abeecbd2e5b91ed9182ae33b382f0bc174ed578168943f0bb9aa&b=cadb7562bf5acb8bfe85bf0e3881351fbe9f8b0c93453fbbe3fe0dbfffd089e4&region=Fit&l=slope&r=slope&native=1&x=0.00165323&X=0.00165323&y=-0.39901845&Y=-0.39901845&z=1.15&Z=1.15)

Use [the saved receipt](photo-observations.json). The only new model input was
the covered 5,632 × 8,448 **Revised** exposure. This is a technical study. It
does not approve a new character, confirm any hidden shape, lock a view or
promote the maps to sculpt inputs.

## Acquire once

The [planner](h3_tile_plan.py) uses the 63 existing landmarks and five original
local boxes. All crops use half-open image coordinates in the same source.
Sapiens2 5B sees 768 × 1,024 at a time. Both predictors received the same
source tensor for every unreflected window. Keep the 5,632 × 8,448 output
size distinct from independent sampling density.

| Windows | Purpose | Normal reads | Depth reads |
| --- | --- | ---: | ---: |
| 17 regions | Broad overlap plus reflection for each normal | 34 | 68 |
| 5 original close-ups | Repeat a normal after shifting two columns. Sample depth in both axes | 5 | 80 |
| 6 tighter views | Head, face, fingers and toes | 6 | 24 |
| 5 wider checks | Both arms, both legs and torso. Exclude from the fit | 5 | 20 |
| Total | No new image generation or retries | 50 | 192 |

A reflection reverses image columns and camera X. Align translated readings
with integer indexing. Never wrap the replicated border into the field.
Shift by 0, 1, −1 and 2 pixels on X. At the five original close-ups also
use those four shifts on Y. A repeated ray measures predictor stability.
It gives no independent camera, likeness or scan.

**Cost.** Forecast 25–50 minutes, $0.26–0.51. The dedicated A40 in CA-MTL-1
ran 11:50:06–12:13:12 UTC. At $0.615/h including disk, that is an estimated
$0.237 from creation to verified deletion, bringing the Orla ledger to
$8.403 of $10. The two-hour stop was confirmed before transfer. Totals for
prediction, array packing and hashing were 164.64 s for normals and 687.44 s
for ranges. Setup, model loading, observation checks and transfers also cost
time. The base image reported an unused torchaudio dependency mismatch.
The two vision imports, float32 inference and file verification succeeded.

## Replay offline

Keep the original image, fields, [earlier measurements](REVISED-FRONT.md),
and `mosaic/{normal,pointmap}/` with their manifests together inside
`.cache/body83/turn/feather48/`. Only the redacted summary belongs in git.
Run from the root with the project environment.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest tests/test_body_photo_batch.py tests/test_h3_active.py
.venv/bin/python proof/83-body/h3_tile_job.py plan
.venv/bin/python proof/83-body/h3_tile_audit.py --check
```

The [audit](h3_tile_audit.py) recomputes the crop plan and code digests,
checks every array, byte digest, reflection and offset, and compares actual
input-tensor hashes between the models. Missing files are an error.
Neither offline command contacts a provider. The pinned scripts are part of
the recipe. Version a new worker separately.

For a **new, priced** acquisition the [controller](h3_tile_job.py) follows
the [RunPod skill](../../.agents/skills/thrum-runpod/SKILL.md) with one
dedicated session. The live actions in order were `quote`, `create`,
`status`, `setup`, `logs` until ready, `run` once, `logs` until verification,
`fetch normal`, `fetch pointmap`, and `terminate`. Retrieve normals as soon
as the worker verifies them. Allow the depth queue to finish and local
verification to succeed before deleting the instance. Use the existing
receipt to recover a lost connection. Keep the stop inside the allowance
and verify the ledger with `pod_spend.py --closed`. Do not repeat this
completed session to review or recomposite the results.
