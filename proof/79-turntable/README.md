# How far did the head turn?

**Use the [hybrid prompt](../../templates/head-turntable-hybrid.txt) as the next test candidate. Keep measuring each camera.** It gave more repeatable silhouette widths on both people. It did not reliably deliver 45° diagonals, and all eight Arun sheets in the paired test failed lighting review. Neither method is ready for automatic capture.

[Every sheet, result and receipt](measurements.md) · [Test design](protocol.md) · [Per-view data](views.csv) · [Seed comparisons](pairs.csv) · [Cost ledger](ledger.json)

## The camera labels are optimistic

The distance between the eyes gives a simple independent check. At 45°, a level turn should reduce that distance to 70.7% of the front width if the scale stays fixed and both eyes are the same distance from the front camera. All 32 front diagonals were wider, at 78.6–89.4%. This disagrees with the requested geometry even before fitting a head. The image alone cannot separate rotation, magnification and changes in facial shape. The [measured angles](measurements.md) also put most of these turns near 35°.

![Orla and Arun, eye spacing on the first hybrid sheet compared with the projection at 45 degrees](eye-spacing.jpg)

## What repeated

The first [Orla pilot](pilot-orla-137-sheet.jpg) failed seven lighting checks. Then each prompt ran on Orla first and Arun second using seed 137. The table uses **only the three fresh seeds** 2801, 4919 and 8179 for each person. Each request sent one original front portrait. The same seed numbers were requested for both prompts. The provider accepted them, but its receipts do not certify deterministic sampling.

| Person | Method | Front diagonals, mean | Mean yaw error on the ring | Largest yaw spread at a stop | Width difference, median / P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Orla | [Fixed camera](orla-fixed.jpg) | 34.5° | 5.17° | 3.19° | 2.53 / 8.40 mm |
| Orla | [Hybrid](orla-hybrid.jpg) | 36.1° | 4.94° | 1.81° | 1.52 / 6.66 mm |
| Arun | [Fixed camera](arun-fixed.jpg) | 32.7° | 4.58° | 4.16° | 4.78 / 15.79 mm |
| Arun | [Hybrid](arun-hybrid.jpg) | 32.0° | 5.05° | 3.72° | 2.55 / 7.63 mm |

The [fixed camera](../../templates/head-turntable.txt) watched the mount turn and then tip. The hybrid moved two cameras above and below the upright subject and gave more specific occlusion cues on the diagonals. These two changes were tested together. The hybrid narrowed the worst spread for both people but made Arun's average yaw error worse. No consistent winner emerged for yaw alone.

Spread is the population standard deviation across three seeds, shown at the least stable of seven non-front stops. Yaw error excludes front, which is the zero reference. Width compares horizontal silhouette spans at matching distances from the top of each head, with one pupil scale per sheet. All 4,512 row pairs per table entry were present. These are model-scale estimates. Changes in pose, cropping, visible ears, facial hair and scale can alter them. Three repeats cannot predict reliability on a new person.

## Which surfaces are usable?

- **Crown.** Both prompts gave broad views from forehead to occiput. In fresh hybrid runs the estimated angles were 77–81° overhead. The fixed comparison surface predicts full crown visibility across all ten views. This is potential coverage before checking any depth signal.
- **Underside.** All runs expose part of the underside but leave the nose or more of the face visible. Orla’s hybrid seed 4919 shows a hard cut across the lower neck. The fixed Orla shot with the same seed shows a round cap despite an estimated 85° elevation magnitude. Exclude the cut surface from anatomical evidence. Arun’s beard hides the actual skin. On the fixed Arun sheet with seed 2801, the outline fit gives 23° below while front-relative face landmarks give 53°. Treat that image as uncertain. The hybrid added a mean 2,950 mm² of potential underside coverage for Orla and 1,537 mm² for Arun over the level ring. Roughly 440 mm² remained blind on each reference mesh.
- **Level views.** All sheets show the eight expected directions with no visually repeated slot. In the 16 paired sheets, 43 of 160 cells touch the bottom edge at the neck or shoulders. No cell touches the sides or top. Frontal landmark drift varies by seed. The 22-point median ranges from 0.31 to 1.52 model mm after pupil alignment on the common reduced calibration images. The separate colour-review detector uses a different image resolution, so its numbers can differ. The rear has no independent identity measurement.
- **Lighting.** Orla passed the colour meter on 8/8 paired sheets. Arun passed 0/8, with shadow beside the nose on every front. His sheets here are diagnostic examples only. The previous restriction on Arun’s saved geometry sheet stands. No new depth or normal requests were made. Neither the published characters nor the ordinary capture path changed.

The next discriminating test is to change the diagonal framing alone while holding the hybrid pole wording fixed. Compare the projected eye spacing before committing to maps. Test the nasal lighting issue separately with the portrait-only exposure correction already evaluated for Arun. Keep pose and exposure failures separate.

## Reproduce

Run from the repository root with the private source images, cache and frozen calibration assets available. The [ledger](ledger.json) records 17 colour attempts, including the first failed pilot. The same usage estimator as the earlier study gives $6.28 extra and $15.92 cumulative. These are usage estimates. They do not measure the provider's balance. Billing was unchanged.

```sh
export THRUM_OFFLINE=1
export MPLCONFIGDIR="$PWD/.cache/mpl"
set -- orla/137 arun/137 orla/2801 arun/2801 orla/4919 arun/4919 orla/8179 arun/8179 \
  hybrid/orla/137 hybrid/arun/137 hybrid/orla/2801 hybrid/arun/2801 \
  hybrid/orla/4919 hybrid/arun/4919 hybrid/orla/8179 hybrid/arun/8179
.venv/bin/python proof/79-turntable/measure.py orla/pilot "$@"
.venv/bin/python proof/79-turntable/spacing.py "$@"
.venv/bin/python proof/79-turntable/report.py
```

The [trial script](trial.py) prints the exact request on an empty cache without `--paid`. For each method the paid run used `trial.py orla 137`, `trial.py arun 137`, then `repeat.py`, with `--paid` appended to each and `--hybrid` before it on the second method. The superseded [pilot](pilot.txt) and [receipt](pilot/orla/137/receipt.json) are preserved separately. The offline report check returned `Verified 17 receipts, 170 views, 240 pairs`. No frame was chosen by best score.
