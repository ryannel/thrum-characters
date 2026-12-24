# New evidence for motion

24 December 2026. A fourth, time-limited Canadian A40. This block produced 43 pictures with corresponding normal and point-map pairs. Nineteen full figures also have articulated pose readings. All were downloaded as soon as the relevant stage finished and verified against the request, model pins and original picture. The budget for offline replay is zero. Keep images and weights private.

## Split and sources

* Nessa in a fitted opaque athletic suit, including the complete torso and upper thighs. Use `clear` for the chosen portrait, `oneturn` for the creator’s preferred build and the joint-only [diagrams](body_guides.py) from the supplied `vd8a` motion. Model, prompts, dimensions, reference order and seeds are specified in [capture101.py](capture101.py). No posed character surface was passed into the diagram. A generated photograph conditioned on the requested skeleton can challenge a deformation. It cannot certify the skeleton independently. Measurements include the suit.
* Four development views of standing, reaching and bending, four retry attempts, plus a separate left oblique series (`check`, three images). Incorrect pose estimates, swapped arms or a bad image remain in the record. Do not select a retry by how well a sculpt fits it.
* Three new, synthetic adult test subjects. Krea 2 produced the neutral fronts from a single prompt each. H3 produced a neutral oblique, smile, open vowel and brow raise, with the three expressions at both bearings. In the obliques the expression and neutral camera have separate inputs. No seed selection. Two development subjects (`fixturea` and `fixtureb`) and one reserved transfer subject (`fixturec`). These are measurement fixtures, not extra cast approvals. Sanaa and Lev remain untouched.
* Before freezing the protocol, `audit101.py` verifies the byte receipts, names, model digests, tensor shapes and finiteness of the withheld subset without drawing it or computing scores for it. Never use `fixturec` or the `check` photographs to choose parameters. The other 32 photo / normal / reversed normal / range / reversed range groups have been reviewed in the private sheets. In those sheets a 108 × 144 thumbnail is a gross check, not a calibrated view.

## Replay

From the repository root with [the offline environment](README.md) and local cache in place. Pick fresh output names. The study receipt is `.cache/review101/verification1/acquisition.json`.

```sh
$p $s/audit101.py acquisitioncheck
$p proof/100-cast/replay.py --closed
$p -m unittest tests/test_cast_wire.py
```

The historical acquisition order was `originals base`, `faces`, `bearings`, `profile`, `perform`, `plant`, `rotations`, `plantrear` and `reverse`, overlapping eligible batches on an already loaded worker. `capture101.py` is only an offline planner. Planning new renders is separate from replay. For this acquisition the worker’s `fields100.py` used `motion` for the 19 bodies, `portrait` for the 24 portraits. The full command was `instruments.py fourth measure` with the requested motion keys and `--kind motion --portraits` before the portrait keys. The point map and normal passes use a direct and mirrored image, undo the mirror and reverse the horizontal vector component. Do not merge these with a one-pass crop. `tests/test_cast_wire.py` exercises the separate modes without making network calls.

## Time, cost and rights

Receipt totals were 162.772 s for 3 Krea images, 1,768.068 s for 40 H3 images, 24.532 s for pose, 279.002 s for normals and 328.337 s for point maps. These exclude startup, transfers and final checks. The A40 started at 10:16:19 UTC. Confirmed deleted just after 11:09 UTC. At $0.59/h plus ephemeral storage, 3,166.70 s to verification gives an estimate of **$0.53854** for the block. The [first three](../100-cast/ACQUISITION.md) and this block total $2.98522 estimated. All four leases report deleted. The inventory includes 73 Krea and 142 H3 verified frames across the four leases, plus the same six abandoned submissions without completed renders.

These are private research observations under the same [provider review](../100-cast/README.md#rights) and [licence notes](../../docs/provider-terms.md). Acknowledgement to Meta for [Sapiens2](https://github.com/facebookresearch/sapiens2), including its [pose](https://huggingface.co/facebook/sapiens2-pose-1b), [normal](https://huggingface.co/facebook/sapiens2-normal-5b) and [point-map](https://huggingface.co/facebook/sapiens2-pointmap-5b) estimators. Use the [pinned revisions](../83-body/h3-turn-models.json) and review the [current Sapiens2 agreement](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md) before further use or distribution. It has use restrictions including on biometric processing, surveillance and deceptive content, as well as publication and redistribution conditions. These measurements concern the animated geometry of fictional characters. No real-person identification, models, image outputs or commercial clearance are included in this repository change.
