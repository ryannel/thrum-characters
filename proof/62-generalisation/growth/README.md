# Facial hair evidence

[Operator guide and export support](../../../docs/facial-hair.md) · [Test split](../design.md) · [Motion detail](renderer/recheck.jpg)

The previous detector needed a large, dark, contiguous patch. That missed Ivar's fine whiskers. Using front colour alone also spread Arun's cheek hair across steeply turning skin, left little evidence near the sideburns and stretched his beard below the jaw. The detector now checks the photographed signal before projecting it. The short and dense paths use the same local tests for misleading texture. Adjacent bare skin supplies the noise estimate. Front, profile and underside evidence then have different weights according to view and surface direction.

## Real observations

Compare the same neutral inputs [before](people-before/support.json) and [after](people/support.json). The diagnostic overlays show the support for a proposal, before attachment or collision checks. An isolated mark can be visible on a rejected plate.

| Face | Front evidence and change | Geometry on the preview used for the motion tests |
|---|---|---|
| [Arun](people/arun.jpg) | One continuous region. Compare [the old mask](people-before/arun.jpg) at the chin and moustache. | 36,885 proposed roots, 551 shortened, 346 removed, 36,539 retained. The candidate sources were 11,298 front, 9,881 west, 6,994 east and 8,712 below. |
| [Ivar](people/ivar.jpg) | 13 patches of fine stubble. [The old detector](people-before/ivar.jpg) rejected the face. The sparse signal keeps the existing skin colour and roughness. | 8,442 proposed, 39 shortened, 51 removed, 8,391 retained. The proposed roots include 1,655 front, 2,941 west, 2,573 east and 1,273 below. No unsupported extension at the tips. |
| [Mara](people/mara.jpg), [Orla](people/orla.jpg), [Ren](people/ren.jpg) | All three remained inactive, including around freckles and expression creases. | No generated strands. |

The binding simulates actual tapered ribbons. On these two builds it considered 458 paths and 5,869 intervals per face, including coarse transitions. It acts on a shaft that enters a surface, even where the root stays attached. The count from a source view is a count of **candidates**. It cannot measure likeness, hair density in a real beard or accuracy of growth under the jaw.

## Controlled cases

A schematic face with known painted regions tests detection and placement. Each row has an input hash covering colour, landmarks and the label. All versions see the same inputs. `active` counts detections and `attached` counts cases with roots. Recall and precision use pooled pixels at the original 0.14 mask cutoff. Root precision counts actual barycentric placements on a flat mesh, rounded to the source pixel. The lip guard is the original 2.8 model mm. The surface and the subjects here are synthetic.

| Set | Starting point | Intermediate result | Final |
|---|---|---|---|
| 80 development images, 20261217 | [5/45 positives, 0/35 false](control.json) | [45/45, one false glare with 442 roots](after.json) | [45/45, 0/35 false](protected-dev.json) |
| 144 images, 920371, reopened for development | [9/81, 0/63 false](extra-before.json) | [81/81, one false glare with 165 roots](extra-after.json) | [81/81, 0/63 false](protected-extra.json) |
| 180 lighting stress cases, 101010 | [0 false](light-original.json) | [46 false, 19,066 roots](light-unfiltered.json) | [0 false](light-filtered.json) |
| **192 reserved images**, 120712 | [12/108, 0/84 false](reserved-before.json) | [108/108, two false stipples, 90 roots](reserved-unfiltered.json) | [107/108, 0/84 false](reserved-confirmed.json) |
| **120 reserved lighting cases**, 491921 | [0 false](light-reserved-original.json) | [48 false, 21,153 roots](light-reserved-before.json) | [0 false](light-reserved-confirmed.json) |

The two lighting rows isolate a regression introduced during development. The original dark-beard detector already rejected the bare cheeks. The intermediate column there is the general detector before filtering directional grain. The [lighting panel](light-reserved-before.jpg) shows that intermediate result. [The matched panel](light-reserved-after.jpg) uses the final filter.

The signal checks directional ridges against their surroundings at both native and registered sampling scales. The additional contrast check runs before intensity normalization, which can make a shadow look like growth. It compares sparse responses with widespread texture. Adjacent eligible cores can share the test when their half-height fields connect. The gap stays unfilled. These are heuristics for image structure. Correlated image samples do not provide a statistical guarantee.

[Before](reserved-before.jpg) and [after](reserved-after.jpg) show the hardest example in each family. Selection is by lowest overlap independently for each version, so consult the JSON hashes for exact pairs.

| Reserved family | Detected / 12 | Recall | Precision | Roots inside region |
|---|---:|---:|---:|---:|
| Moustache | 12 | 74.89% | 93.23% | 96.22% |
| Goatee | 12 | 90.46% | 95.39% | 97.49% |
| Patch | 12 | 98.26% | 97.34% | 98.63% |
| Sideburn | 12 | 98.58% | 94.73% | 97.29% |
| Silver | 12 | 94.79% | 98.85% | 99.37% |
| Pale | 11 | 70.45% | 98.83% | 99.10% |
| Two-tone | 12 | 94.41% | 96.07% | 97.92% |
| Stubble | 12 | 68.73% | 98.83% | 98.55% |
| Full | 12 | 95.21% | 96.35% | 98.10% |

**Failures and costs.** The filter lost all 183 candidate roots for a pale case, seed 203520704. Stubble and pale patches remain incomplete. On full beards the original 94.21% recall rose, but 96.41% mask precision and 98.72% root precision both fell. The final masks placed 1,918 full-beard roots outside the label. No reserved root entered the lip guard. New seeds vary illumination, sampling and stroke placement within the same families. These tests do not represent a sixth person or long facial hair. Both reserved sets were rerun twice with [identical JSON](repeat.log). The extra speech audit changed only the implementation digest relative to the first final evaluation.

## Attachment and flicker

Each early test used the revised control resolver and the same two fitted heads. [Arun](renderer/arun-early-mix.json) and [Ivar](renderer/ivar-early-mix.json) each ran 122 mixed frames, 127 smile frames ([Arun](renderer/arun-early-smile.json), [Ivar](renderer/ivar-early-smile.json)) and 175 speech frames ([Arun](renderer/arun-early-speech.json), [Ivar](renderer/ivar-early-speech.json)). No swept shaft hit the five checked surfaces. Maximum attachment error stayed below 0.000008 model mm. The first 0.01 mm is exempt at the root. The [rotation trace](renderer/rotation.log) and [source](renderer/rotation.py.txt) show Ivar's largest step, 37.08° between mix frames 103 and 104. A 1.107 mm whisker turned with its support triangle. Its tip changed by 0.704 mm relative to its root. Across 12 subintervals the largest turn was 4.79°. [The paired frames](renderer/recheck.jpg) show no abrupt flip. [Arun's](renderer/arun-early-mix-pixels.json) and [Ivar's](renderer/ivar-early-mix-pixels.json) paired pixel measurements include the movement of the skin.

For the shading test I kept the head, beard, controls, camera path and exposure fixed per pair. I rendered skin alone and with the strand layer on each of nine frames. The RMS of the second temporal difference of their difference measures fluctuations in 8-bit display levels. A lower value can also mean less contrast. The test compares renderer versions on the same development mesh `094ed2c42ebd` with 36,524 hairs. Neither the final geometry nor the mixed turn participated in this choice.

| Camera motion | 0° | −50° | −88° | +88° |
|---|---:|---:|---:|---:|
| [One-pixel slide](renderer/light-base.json) on light background [after](renderer/light-finish.json) | −6.9% | −8.2% | −4.1% | −6.5% |
| [1.65° orbit](renderer/dark-base.json) on dark background [after](renderer/dark-finish.json) | −12.6% | −26.3% | −19.6% | −20.5% |

Both passes together with antialiasing reduced average fluctuation. The largest single change at −88° on light rose from 110 to 112. Compare [light](renderer/light-current.json) and [dark](renderer/dark-current.json) without the final edge treatment. Local shimmer remains possible. These four yaws describe the camera tests, independent of the attachment tests.

## Reproduce

Run from the checkout using the project environment. `--pipeline` in the detector test selects a saved implementation. Use the same current fixtures for both versions. The [guide](../../../docs/facial-hair.md#verify-a-replay) includes the four animation modes, the automatically selected peak-step render and the export limitations.

```sh
python scripts/beard_study.py arun orla ren ivar mara --out .cache/people
python scripts/inspect_growth.py --seed 120712 --count 12 --out .cache/reserved.json --panel .cache/reserved.jpg
python scripts/inspect_growth.py --seed 491921 --count 120 --oblique-light --out .cache/light.json
python scripts/inspect_growth.py --pipeline .cache/frozen-62/pipeline --seed 120712 --count 12 --out .cache/control.json
python -m unittest tests/test_beard_frames.py tests/test_beard_motion.py tests/test_beard.py tests/test_beard_outline.py
node --test tests/beard.test.mjs
```
