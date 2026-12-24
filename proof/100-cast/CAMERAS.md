# Nessa · selected references and the camera tests

24 December 2026. Private synthetic subjects, original adult design. All images, plan files, derived fields and meshes reside under `.cache/take100`. Only the scripts and measurements belong in git. This study follows [the initial casting trials](CASTING.md) and [the graph work](WIRING.md). The request to resume shooting superseded the earlier wiring-only checkpoint.

## Selection

The creator chose **hero** (original close-up) and **clear** (its hairless H3 edit) with **oneturn**, the right side of the original versus new wording comparison. Both supplied screenshots matched the private review sheets pixel for pixel in RGB. Use the original PNGs, never the screenshots. `one100.py` contains the revised full-length prompt verbatim. `onefront`, `oneside` and `oneback` change the camera instruction only. The rear oblique `onebackturn` clips her head. A previous edit to proportions is excluded from all inputs. It ran once, before the creator specified direct casting only. Two queued dependent jobs were removed.

The [official Krea 2 settings](https://github.com/krea-ai/krea-2/blob/main/README.md) and [prompt guide](https://github.com/krea-ai/krea-2/blob/main/docs/prompting.md) support eight distilled steps, guidance off, and natural language specifying concrete photographic characteristics. [Media Lab's Krea 2 skill](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/.agents/skills/krea-2/SKILL.md) and [camera blocks](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/.agents/skills/synthetic-character/references/prompt-blocks.md) informed the camera test. Its full-length example uses 35 mm. Our single additional camera pass moved to a level hip-height camera nearly five metres away and 85 mm on a full frame with f/8, natural colours and explicit skin variation. With the long sensor dimension vertical, the ideal projected field at 4.9 m would be about 2.08 m high. This is a framing intention. It does not calibrate an AI-generated image. [Perspective and distance](https://files.canon-europe.com/files/webcontent/rf-lens-world/knowledge/perspective/index.html) and [depth of field](https://www.nikonusa.com/learn-and-explore/c/tips-and-techniques/what-is-aperture) motivate the choice.

We kept Krea 2 Turbo FP8, Euler/simple, 8 steps, CFG 1, the Wan 2.1 decoder, 1,344 × 2,112 and seed 707. `lens` appends only the camera tail. The eight seeds in `one100.sweep` produced small differences in features and appreciable differences in stance. `faces100.py` takes a native 280 × 320 face box with no generative enlarging. Distances between pupils in the first four full-body comparisons ranged from 45.6 to 57.7 pixels. The selected original Krea portrait has 404. Use the selected close-up for detail and the selected body for proportions. Do not mix the later seed sweep into this character.

## Portrait and figure

- `hero` to `clear` had a median 0.96 mm landmark change and a 1.92 mm 90th percentile after levelling and aligning pupils at an assumed 63 mm separation. These are image-plane estimates. Local contrast correlations at fine, intermediate and broad scales were .154, .557 and .831. Fine contrast amplitude was .724 of the source. Relighting the same edit (`flat`) gave .162, .508 and .811. H3 reproduced the broader face much better than the pattern of individual pores. A synthetic portrait is not a measurement of actual pore depth.
- `character100.sheet` builds the picked portrait and four angles with the backend’s own resize and assembly operations. The exact original three-quarter and full-resolution hairless portrait also go into H3 as individual references. `settle` uses the sheet, clear and original turn, in that order. The subject wears opaque adhesive swimwear throughout. The front photograph took 167.22 s on the worker. Arms measured 31.63° and 32.50° from vertical with 180 pixels between pupils. The feet were very close and the top retained a raised band. `bonded` returns to the same original sources and seed, changing the requested stance and the finish. Its arms measured 31.28° and 31.19° with better leg separation but harder side lighting. `nright` made the profile too narrow. At 1.71 m projected height, the source chest, waist and hips measured 286, 204 and 260 mm in side view. The rotated estimate gave 253, 187 and 250 mm. Keep a direct side control.
- The same-pose wardrobe finish edit `skinfilm` took 84.9 s. It flattened some stitching and added a mottled pattern across the entire frame. It is an experiment only. We measure the actual images with no garment mask, no softening under coloured areas and no material-specific fitting weights. Foreground extraction still separates the silhouette from the background for camera registration and mesh framing.
- The [Sapiens2 local models](../98-sculpt/TILES.md) saw the same rectangular region in each exposure, mirrored and unmirrored. Orthographic depth here is relative to the median along a central strip. Scale the model's lateral point span to the projected subject height. Raw camera distance differed by almost a metre. After removing that arbitrary offset and scale, the two predicted upper-torso surfaces differ by 1.10 mm median, 2.86 mm at p90 and 4.59 mm at p99. Normal differences were 1.87°, 5.47° and 11.91°. Mirroring a single image and undoing the flip changed depth by about 1.7 mm median. This is sensitivity, not accuracy. The test does not recover the surface underneath swimwear.
- For the prior E rig, the separation along the local normal from the central 16-vertex patch to its neighbouring ring on one side decreased from 2.35 mm in `plated` to 0.92 mm in `fairshape`. That was a downstream effect. It cannot establish how the original depth estimator responded to clothing. The current pipeline skips that garment-specific filter.
- `close_views.py` makes registered windows for face, hands, knees, elbows and feet. `acting.py` independently conditions every state on `clear`. The smile shows cheek lift, creasing at the eye corners and teeth. The sad pose has pronounced glabellar folds. Both still require registration. Interpupil scale remained within 1% but apparent pitch changed by up to 3°.

## Verification without generation

```sh
export THRUM_OFFLINE=1 THRUM_SCULPT_SET=nessa HF_HUB_OFFLINE=1
p=.venv/bin/python
s=proof/100-cast
w=.cache/take100/interfaces
export PYTHONPATH="$PWD/pipeline"
$p -m unittest discover -s tests -p 'test_cast*.py'
$p $s/replay.py hero clear oneturn onefront oneside oneback settle bonded skinfilm
$p $s/faces100.py finalseeds lens lens1472 lens9551 lens1328 lens3209 lens280 lens7098 lens3482
$p $s/portraits.py headfirst hero clear settle --full settle
$p $s/frequency.py fidelity hero clear flat
$p $s/close_views.py bonded
$p $s/sensitivity.py settle skinfilm
$p $s/profiles100.py settle skinfilm depthscan
PYTHONPATH="$w/ext:$w/comfy:$s" $p $s/character100.py --preview
```

For the first local 1B measurement use `PYTHONPATH="$PWD/.cache/sculpt98/tools/tf527:$PWD/pipeline"` and run `sensitivity.py settle skinfilm --run normal` followed by `--run pointmap`. The recorded local runs took about 43 s for normals and 36 s for point maps. These commands do not call a provider. The early local volume study runs through `earlyvolume.py bonded settle skinfilm` with the environment of study 98. It shares the same whole-image framing and stage implementation as the late rigged solve. The input digest belongs to the source plate so it can start before the other views are ready.

A fresh headless capture has a `--source sheet` option using the six named input PNGs. The full graph has 46 nodes and passed Comfy's validator, with three output paths. The actual photography session ran the same reference graph and H3 pass, then measured cached RGB separately so acceptance could happen between steps. Keep the distinction between an executed subgraph and untested combined model loading. All images and provider receipts stay private. See [rights](README.md#rights) and [study 98's shape model notes](../98-sculpt/FUSION.md) before considering redistribution.
