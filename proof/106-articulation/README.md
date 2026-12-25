# Subframe motion and exported geometry

25 December 2026. **A straight interpolation of two valid meshes crosses the gum.** The skin surface on the live rig travels on a slightly different path. In the [full take](../105-eyes/MASTERS.md) the only failure in 645 swept intervals was the coarse cage between frames 55 and 56, starting at zero. It is far too small to explain the visible profile mismatch.

[Reopen the rigs and reproduce the sweep](trajectory106.py). Evaluate at 33 evenly spaced control settings. Compare them to the same fractions between the two endpoint meshes with a fixed triangulation. Trace the twelve flagged skin and upper gum triangle pairs by evaluating their separating axes on a finer grid of 4,097 points.

* On both `slip3` and `corneas2`, the straight path registers an intersection between samples 16 and 17. Even all 33 static checks miss the event. The independent grid detects 74 negative values from 0.51245 to 0.53027. The worst separation is −0.000379 mm. This is a numerical witness along a separating axis on these meshes. It is not a measurement of physical compression.
* Maximum separation between rig and linear motion on the inspected oral region is 0.02531 mm, or 0.00824 mm for vertices of the suspect triangles. All 32 shorter sweeps through the rig samples pass. Using just one extra evaluated midpoint suffices in this case. On `travel1` all tested paths pass even without that point.
* Subdivision cannot resolve a bad endpoint. Reject a bad rig state directly. For a clear rig with bad interpolation, check subdivision against the **decoded file** before claiming resolution. The comparison above only simulates the interpolation.

Use the [local replay environment](../105-eyes/README.md#reproduce) with the same private inputs. No service cost. The first 32-step run took 23.19 s. A 16-step localization took 16.64 s and the full 32-step rerun with fine localization took 23.35 s.

```sh
export PYTHONPATH=proof/106-articulation:$PYTHONPATH
mkdir -p .cache/review106
$p proof/106-articulation/trajectory106.py gum3 corneas2 slip3 travel1
```

## Decoded geometry

**Both real importers reproduced the crossing. One new evaluation cleared it.** The largest movement error was elsewhere. [Inspect it locally](http://127.0.0.1:5302/?frame=102.5&map=1&region=eye&yaw=-8). Drag to turn, choose a beat, move the light or click the error map. The two imported GLBs are on the same clock. The graph shows the largest displacement error at each sample. The map uses the Three.js CPU result per vertex, rounded to 0.00125 mm, coloured up to 0.25 mm, interpolated and lit in the browser. The worst site can be inside tissue.

[Sample](samples106.py) the reopened `corneas2` master at 24 fps and quarter frames, with settings interpolated on the live controls. Use the fixed neutral triangles. This is a separate export experiment at level zero. It includes 18,356 vertices and 36,104 triangles with seven materials, four bones and one 130-frame facial take. Centre at the rest lip seam. The upper teeth and gum stay on the head. [Recover rigid movement](../../pipeline/harness/articulated_clip.py) for the mandible and both eyes, using the original pivots. Refuse non-rigid fits, undefined rotation and incorrect upper attachment. Lower arch maximum rigid residual was 0.000181 mm. Deforming tissue uses sampled relative shape keys with normals. Tongue travel includes jaw motion. The opaque eye fallback omits the posterior optics. This is a private diagnostic package under [the master conditions](../105-eyes/MASTERS.md), not a portable release candidate.

[Export](export106.py) each variation. Validate with gltf-validator and play the binary in [Three.js r184](decode106.mjs) using GLTFLoader, AnimationMixer and getVertexPosition. Independently use the [clean Blender 5.3.1 importer](decode106.py) with its default animation and no vertex merging. Check identical oriented triangles, material counts, duplicated seam positions and topology through the exported `_SITE` attribute. Record actual world positions in mm as float32. [Test](check106.py) 517 poses and 516 short linear sweeps per reader. Exclude only the established same-arch crown and gum insertions. The recorded topology includes all three eye material zones. Test the decoded states to 0.002 mm at keys and 0.0401 mm everywhere. These tolerances are development settings, independent of any visible likeness test. A chord between decoder samples cannot prove the path at every mathematical instant.

| File | Soft times | Joint times | Peak error in mm, Three / Blender | Sweeps with contact per reader |
| --- | ---: | ---: | ---: | ---: |
| `straight1` | 130 | 130 | 0.267243 / 0.267238 | 1 |
| `single1` | 131 | 131 | 0.267243 / 0.267238 | 0 |
| `adapt1` | 256 | 256 | 0.074253 / 0.074262 | 0 |
| `adapt2` | 256 | 517 | 0.039534 / 0.039534 | 0 |

* All 517 instantaneous states pass the contact test even in the first export. In the 55.50–55.75 chord, both readers give the same 12 suspect pairs. A second 4,097-position check on that chord measured a worst signed gap around −0.000382 mm. Inserting a live midpoint at 55.5 fixes that case. Both first exports still exceed 0.1 mm at 88 instants. The worst is at an inner lid vertex at 102.5, going from a sad expression into closure.
* [Adaptive subdivision](../../pipeline/harness/articulated_clip.py) keeps every authored frame and adds a live midpoint on either contact or a soft sample deviation over 0.04 mm. Half-rate checks alone miss the worst mandibular error at 6.25, where the clock chosen for the soft part omits a bend in the joint track. Giving joint channels their own 96 Hz clock costs 24,140 bytes. Final RMS is 0.000557 mm. Worst errors on keys are 0.000180 and 0.000187 mm. The independent re-export `replicate1` is byte-identical.
* All four files validate without errors or warnings. The final file is 28,284,576 bytes, with 247 skin and 85 tongue targets. This establishes a reference for compression. A quick singular-value test fitting only position residuals at the 256 selected times still had 0.148 mm worst skin error at rank 32 and 0.060 mm at rank 64. A low average alone can hide a large miss at the lids. Keep the uncompressed result for testing.
* Inspect `stage2/page0.jpg` and `page1.jpg` and `stagefilm1/motion.mp4` under `.cache/review106`. The 130 relit comparisons use half frames between the two endpoints. The neck ends abruptly at the portrait boundary. The jaw, smile and vowel shapes track their coarse originals including the obvious shortcomings. The first still test `stage1` retained the master's default **high** render resolution despite a cage label. Discard its labels. `stage2` explicitly sets the render level. Comparing the high output reveals much less brow and lateral smile detail in the cage. A playback pass says nothing about recovering those folds. Full-body imports, additional actors, exact shader equivalence, other engines and blind transfer remain open.

## Offline replay of the files

Use the environment above, the local npm dependencies and the [pinned master](../105-eyes/MASTERS.md). The labels below are the recorded ones. Change to fresh labels when repeating any build and keep dependencies aligned. The checks intentionally fail with `--gate` on all but the last file. The scripts use private data locally. No new models, captures, service calls or GPU rentals.

```sh
f=proof/106-articulation
$p -m unittest tests/test_articulated_clip.py tests/test_contact_sites.py
$p $f/samples106.py take1 --steps 4
$p $f/export106.py straight1 --mode linear
$p $f/export106.py single1 --mode contact
$p $f/export106.py adapt1
$p $f/export106.py adapt2 --joint-samples
for v in straight1 single1 adapt1 adapt2
do
  node $f/decode106.mjs "$v"
  $p $f/decode106.py "$v"
  $p $f/check106.py "$v" three
  $p $f/check106.py "$v" blender
done
$p $f/film106.py stage2 --compare
$p $f/film106.py stagefilm1 --compare --movie --pixels 320 --samples 5
$p $f/view106.py --before straight1 --after adapt2
# In another terminal using the same environment
$p $f/browser106.py glance2
```

Capture 47.31 s. Exports 0.37–3.61 s, Three 3.29–3.74 s, Blender 1.20–1.47 s, each independent geometry check 22.20–23.58 s. First high-vs-low renders 75.87 s, like-for-like stills 11.69 s, movie 82.94 s. Chromium took 10.37 s across the two GLBs, control changes, playback and a mobile viewport. The first browser probe stopped when its evaluation helper violated the page's script policy. Changed the wait to use an element selector and kept the policy. Blink screenshots before and after reload are byte-identical. Local data occupy roughly 1.3 GB including the separate decoder captures.
