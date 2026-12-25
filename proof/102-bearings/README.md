# Cross-view evidence before sculpt changes

24 December 2026. Can a matcher tell us where one small detail belongs over a large camera turn? The [earlier diagnosis](../101-alignment/SHARED.md) saw the wrong tooth number win on a known arch after camera fitting. [Antigravity](../101-alignment/REVIEW.md) suggested calibrating from a rigid part of the upper head. Conventional features gave [four or fewer matches](../101-alignment/PUPILS.md) between angles. This study tests a denser alternative on exactly known geometry before trusting any photographic discrepancy.

## What survives independent checks

* [Known motion and relighting](INSTRUMENT.md) measures which surface changes come from moving the light on a fixed face. Includes fifth rental receipts and sensor provenance.
* [Recovering tooth depth](SENSOR.md) tests masks, individual tooth labels, estimated directions and camera errors separately on a known head and the original smiles.

* [Camera calibration](BEARINGS.md) tests whether an apparent improvement on the upper head predicts the teeth correctly on a known rigid head.
* [Rays across motion](MOTION.md) shows a large disagreement around the lower face across four or more states. Sparse independent texture confirmation keeps this as a warning.
* [Visible upper teeth](ENAMEL.md) tests the fixed upper arch against exposed oral space in the original frames. It identifies incompatible observations at **two angles** between the smile and two vowels. Which exposure is wrong and whether the smile alone is inconsistent across bearings are separate questions.
* [Vowel edits](VOWELS.md) retests the source contradiction in three subjects, including a two-angle sheet and an explicit upper-jaw instruction. It exposes a trade between arch placement and copying the wrong expression.
* [Optical closure](SEAL.md) traces a leak through seven reopened Blender files and adds closed expressions and early transitions to the contact checks.
* [Rolling the lip margin](ROLL.md) measures actual section gaps and tests a two-key correction under steep oblique views and on moving geometry. A denser movement check exposes two earlier regressions.
* [Jaw and lip travel](PATH.md) isolates the layers responsible for both, then tests the corrected master between poses after reopening.

## Put known teeth through the same procedure

Reopen [the saved trial](../101-alignment/CONTOUR.md), evaluate level two at rest and at the smile, hold each mesh still, move the camera and change the illumination. Render at 1024 × 1280. Work in native 2048 × 2560 image coordinates throughout. Six rig views including both obliques. Five existing fit views of the approved smile. The sixth **photographic smile** remains reserved. The neutral sixth angle has already been used for camera calibration. Nessa development only. No rental, new provider job or new reference. $0 additional spend.

[RoMa v2](https://arxiv.org/abs/2511.15706) predicts a location, overlap score and precision for an input pixel. [The runner](correspond.py) archives both directions, including the precision matrix. The base setting uses a 640 × 640 grid. Save every second lattice sample in each dimension and restore the exact half-pixel origin. Horizontal reflection is applied to both inputs before matching. Undo it on the full predictions before subsampling. A disabled network is sufficient for all experiments after staging the pins.

[The control](truth102.py) follows pixels in the starting view through one or two pairs. Require estimated overlap at least 0.5 in both directions and round-trip error at most 3 native pixels on every hop. This check uses those two criteria alone. [The camera experiments](../../pipeline/inspection/dense_match.py) additionally reject local folds and extreme warp derivatives and thin samples in both images. Neighbouring samples remain correlated.

Find a covering triangle in the four nearby raster hits and do perspective-correct interpolation. Reproject that same 3D point in the destination and check the frontmost surface within 0.01 mm. Misses, unreliable transfers and nonvisible destinations are excluded from positional error. Count the accepted and visible populations separately. A prediction has to land on the correct rigid tooth in the destination ID raster to get credit. The intermediary is matched using pixels alone. No perfect visibility or material labels are provided to the matcher. The clay has less texture than a photograph. Counts below describe the control, not expected photographic accuracy.

| Upper enamel from front | Supported and visible | Same tooth | Median miss in px |
| --- | ---: | ---: | ---: |
| Right direct | 10 | 2 | 54.71 |
| Right through right oblique | 52 | 50 | 4.54 |
| Right direct on shared support | 8 | 1 | 55.35 |
| Right through oblique on shared support | 8 | 8 | 4.09 |
| Left direct | 56 | 12 | 31.26 |
| Left through left oblique | 0 | — | — |
| Low direct on shared support | 211 | 204 | 3.56 |
| Low through right oblique on shared support | 211 | 204 | 3.42 |

Reflection changes the direct right result to 36/36 at 3.93 px, but the left to 1/32 at 43.38 px. On the reflected right shared support, direct scores 33/33 and through scores 32/33. There is no universal best path. The left oblique can be matched to the left profile but fails against the front in this render. Do not equate path closure, a high match score or an apparently stable gap with a physical point on the enamel. At rest no upper crown is visible on the front-to-profile tests. A missing measurement must stay missing.

Open the local `.cache/review102/exact1/front_right.jpg` and `fliptest1/front_right.jpg`. The example uses the upper middle direct error on shared support, so for eight samples it differs slightly from the tabulated median. The marker can miss by a whole tooth width yet still hit the edge of the correct tooth. Inspect all generated contact sheets and both directions, and read the complete `control.json` including coverage.

## Staging and licence

The research uses [RoMa v2 code](https://github.com/Parskatt/RoMaV2/tree/95c9968145c8906b7b59383258e9f73b02853d89) and [the v2.0.1 release](https://github.com/Parskatt/RoMaV2/releases/tag/v2.0.1). We acknowledge Meta's DINOv3, used within this matcher. The repository states MIT for its code except DINOv3. [Meta's separate terms](https://github.com/facebookresearch/dinov3/blob/adc254450203739c8149213a7a69d8d905b4fcfa/LICENSE.md) include use and redistribution conditions. No standalone gated backbone download. Load the published matcher with the local architecture and `pretrained=False`. Keep code archives, model weights, captures and predictions out of git. Record weight rights and confirm all downstream terms before distribution. This study does not clear a production release.

The matcher checks the SHA-256 pins in [matcher102.py](matcher102.py) and the extracted Python sources, then supplies only local code and weight data to Torch. With permission to use those dependencies, populate `.cache/review101/.roma` once using these exact filenames. Skip existing, matching files. The replay has no fetching branch.

| File | Origin |
| --- | --- |
| `roma.zip` | [Code archive](https://codeload.github.com/Parskatt/RoMaV2/zip/95c9968145c8906b7b59383258e9f73b02853d89) |
| `dino.zip` | [Code archive](https://codeload.github.com/facebookresearch/dinov3/zip/adc254450203739c8149213a7a69d8d905b4fcfa) |
| `romav2.0.1.pt` | [Release weight](https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt) |

## Offline replay

Start with the approved captures and the `angles`, `origin2`, `skullcheck3` and `contour3` records from the [prior study](../101-alignment/README.md). Extract the two archives into the directory above with `unzip -nq`. Torch 2.12 and torchvision 0.27 here. Use new names for new renders and control reports. The correspondence runner resumes complete verified pairs in place and refuses mismatched receipts. The last three commands need only the cached fields, original images and masters.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 THRUM_SCULPT_SET=nessa PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONPATH=proof/102-bearings:proof/101-alignment:proof/100-cast:proof/83-body:proof/98-sculpt:pipeline
s=proof/102-bearings
p=.venv/bin/python
mkdir -p .cache/review102
$p -m unittest tests/test_dense_match.py
$p $s/known.py clay2
$p $s/known.py calm2 --neutral
$p $s/correspond.py field1 clay2 neutral calm2 --setting base --stride 2 --extra
$p $s/correspond.py field1 smile --setting base --stride 2
$p $s/correspond.py flip1 clay2 neutral calm2 --setting base --stride 2 --extra --reflect
$p $s/correspond.py flip1 smile --setting base --stride 2 --reflect
$p $s/truth102.py exact1
$p $s/truth102.py exact2 --master calm2
$p $s/truth102.py fliptest1 --tag flip1
```

The render runs used 8.79 and 8.78 s. Original matching was about 151 s total, reflected about 152 s, including distinct launches. The first five control frames were byte-identical to the pilot and reused from checked receipts. Control replays took 9.73, 9.65 and 10.86 s. The earlier precise 800/1280 setting exhausted memory after two pairs. A bounded retry hit the allocation cap. Keep the 0.42 Metal memory fraction, base resolution, per-pair release and 24-row local correlation stripes. The second feature image always stays whole. The optional test compares the striped and unstriped operations on an awkward shape for both sampling modes. This keeps local runs viable without assuming numerical parity across different device backends.
