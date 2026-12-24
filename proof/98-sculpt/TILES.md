# Do local depth and normal fields add body geometry?

24 December 2026. Comparison on the same six development cameras as [the whole body](README.md). Materials, hair, lighting textures and reshot views stay out of the fit. Diagnostic blue indicates masked pixels. All numerical errors are between correlated model estimates. No scan or calibrated ground truth.

## Measuring the same frame at two scales

The original 5B observation spans 1,023 rows for a full 8,448-row frame. The orbit also contains higher-density face, hand, foot and upper-body regions. The elbow, knee and calf were still soft under grazing light. Test [Sapiens2 normal 1B](https://huggingface.co/facebook/sapiens2-normal-1b) and [pointmap 1B](https://huggingface.co/facebook/sapiens2-pointmap-1b) locally on the original camera pixels. Use the same [licence constraints](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md) as the archived observations. Keep the models, images, predictions, and all rendered results out of version control.

1. Locate seven overlapping rectangles from the skeleton keypoints and bounding height. Run both orientations. Mirror predictions back, including reversing X. Every file gets the image digest, model digest, view, pixel rectangle, orientation, precision, inference time, package versions and an output digest. Repeat invocations check the inputs and existing result before starting an inference model. Both prediction programs load weights only from local disk.
2. On the identical upper body crop the front 1B normal differs from the original 5B by median 1.785°. Reversing the original input and reversing its output changes the new measurement by 1.034°. On a tighter front elbow crop the two differences are 6.557° and 2.476°. For the two knees they are 2.327° and 1.069°. Mirror agreement alone cannot verify a local shape. The narrow three-line arcs visible above the knees are largely absent in both models.
3. Reject silhouettes, coverage, high angular discrepancies, unreliable flips and crop borders. Remove local tilt from the crop-minus-broad slope using a 16 mm weighted Gaussian. Blend overlapping estimates into one gradient per edge per camera. Let each camera vote by incidence and occlusion on the welded quad mesh. Solve a screened sparse displacement field using physical edge lengths. Lock the face, hands and feet. Update the level two shape and propagate its edits through level three with [the face detail](RELIEF.md) intact. A separate assembly check added the [hand layer](HANDS.md). The maximum change above 1.45 m was exactly zero.
4. Estimate relative depth separately with robust scale, distance and tilt for each orientation of the point map. On the front knee crop, the two predicted median ranges were 1.431 m and 1.521 m. After a scale and offset fit the median absolute disagreement was 0.851 mm. Test geometry against the same gauge fixed on the input master. Reject unsupported and discontinuous depths. Compare mean absolute error after subtracting a local average with a 16 mm radius. Underlying depth offsets and global scale should stay with the broad fit.

## Evidence at level two

| Variant | Mean local depth difference over 42 tiles | Mean projected normal difference | Triangle area minimum |
|---|---:|---:|---:|
| Incoming `planes` | 1.0172 mm | 4.596° | — |
| Broad slopes, first setting | 1.0013 mm | 4.380° | .749 |
| With local slopes, first setting | .9977 mm | 4.403° | .746 |
| Broad slopes, stronger | .9946 mm | 4.273° | .574 |
| With local slopes, stronger | .9890 mm | 4.308° | .573 |

The normal column averages the median errors on three regions (knees, left elbow and waist) in the front, back and left front oblique. The measured comparison is to the existing full-frame normal field so these scores favour the broad fit. On the separate depth channel the stronger local version improves 39 of 42 regions relative to the incoming fit and 29 of 42 relative to the stronger broad fit. The overlapping regions are correlated. Mean local silhouette overlap in the same nine projections moves from .97308 to .97249. The chosen stronger local fit `gradient4` moves active vertices by median .120 mm and maximum 2.281 mm. No crossings in the local patch. Keep the small change in secondary shape and test it in motion. It adds little visible definition on its own. Under the E cache inspect `tiles/checks/float16`, `review/grad-controls-*.jpg`, `review/grad6-*.jpg`, and `review/ranges-*.jpg`. All six views, both orientations and the comparison grids were inspected.

## Precision control

The signed depth images showed bands. In the front knee region, restricted to frontal pixels away from the boundary, the 16-bit decoder gave only 156 distinct depth values over 231,399 samples. Consecutive levels differ by .977 mm. In 32-bit mode there were 202,964 distinct values. The median disagreement between orientations after scale and offset correction fell from .765 mm to .604 mm over those same pixels. The elbow changed from 1.158 to 1.118 mm, the waist from 1.382 to 1.317 mm. The 1.2-pixel high-pass maps show quantisation and structured decoder noise, including at the higher precision. Use the crops as cross-channel checks. Do not copy pointmap gradients to make wrinkles. See `review/numeric.jpg` and `numeric.json`.

## Local setup

One explicit public download step for a fresh machine. The two weight files are pinned by commit, byte length and SHA-256. The downloader refuses `THRUM_OFFLINE=1`. The pinned Transformers packages were isolated from the repository environment. Use the same Python 3.13 environment with PyTorch 2.12 and torchvision 0.27 as the local study.

```sh
p=.venv/bin/python
s=proof/98-sculpt
dest=.cache/sculpt98/tools/tf527
$p -m pip install --only-binary=:all: --target "$dest" --no-deps transformers==5.27.1 huggingface-hub==2.4.0 tokenizers==0.23.1 safetensors==0.8.0 kernels==0.19.1
$p -m pip install --only-binary=:all: --target "$dest" httpx2==2.0.0 click==8.4.2 tomlkit==0.13.3 hf-xet==1.6.0
$p $s/local_models.py normal --fetch
$p $s/local_models.py pointmap --fetch
```

## Reproduction from the saved frames

Start after [the fitted face](RELIEF.md). Verify the cached observations without inference using these commands. On a first offline build on a Mac with Metal, add `--run` to the `tiles.py` lines to measure missing inputs. No operator credentials or external GPU are required. The geometry stage does not import the models.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_VERBOSITY=error
p=.venv/bin/python
s=proof/98-sculpt
export PYTHONPATH="$PWD/.cache/sculpt98/tools/tf527:$PWD/pipeline"
$p $s/tiles.py normal --views front --parts knees control elbow_l waist patella_l collar calves upperlegs leg
$p $s/tiles.py normal --views front rear left45 right45 left right
$p $s/tiles.py pointmap --views front rear left45 right45 left right --parts knees elbow_l waist calves collar elbow_r upperlegs
$p $s/tiles.py pointmap --precision float32 --views front --parts knees waist elbow_l
export PYTHONPATH="$PWD/pipeline"
$p $s/precision.py
$p $s/tile_check.py --parts control knees elbow_l waist patella_l collar calves upperlegs leg
$p $s/tile_check.py --parts collar waist elbow_l elbow_r knees calves upperlegs --views left rear right left45 right45 front --depth
$p $s/contour_layers.py --label gradient0 --parts
$p $s/contour_layers.py --label gradient1 --views front rear --cache double --weight 1.65 --scale 1.9
$p $s/contour_layers.py --label gradient2 --cache six
$p $s/contour_layers.py --label gradient4 --cache six --reuse --weight 1.25 --radius 10 --scale 1.68 --membrane .017 --bend .003 --cap 2.8
$p $s/contour_layers.py --label gradient4b --cache six --reuse --weight 0 --radius 10 --scale 1.68 --membrane .017 --bend .003 --cap 2.8
$p $s/anatomy_review.py planes gradient4b gradient4 --tag grad-controls --views front rear left45 --parts knees elbow_l waist --labels Previous Standard Crops --width 1800 --lights 61
$p $s/anatomy_review.py planes gradient0 gradient2 gradient4 --tag grad6 --views front rear left45 --parts knees elbow_l waist --labels Previous Broad Crops Stronger --width 2140 --lights -65
$p $s/range_check.py planes gradient0 gradient2 gradient4b gradient4 --tag ranges
$p $s/finish.py --source planes --label inherited --levels 3 --amount 1.18
$p -m unittest tests/test_sculpt_tiles.py tests/test_sculpt_relief.py tests/test_sculpt_patches.py
```

The rejected `gradient3` test used `--cache six --reuse --weight 1.65 --radius 12 --scale 1.96 --membrane .017 --bend .003 --cap 3.9`. It left only .379 of the original oriented area at the worst triangle. No contacts, but too aggressive. The script records `reject.json` and exits before writing any inherited shape.

## Time and cost

Parallel public weight downloads and verification took 498.60 s and 618.59 s. With Metal on the original Mac the 18-prediction pilot took 104.47 s. The remaining 72 normal observations took 379.40 s including 12 cache checks. The 84 depth predictions took 479.89 s. The extra six 32-bit depth checks took 56.96 s. The six-camera edge pass with cached image measurements took 10.43 s. Reusing the edge fields for the stronger setting took 3.55 s. Evaluating five variants on all 42 regions took 32.5 s. Rechecking the four observation commands found zero new predictions. The level two and three NPZ digests matched on replay. Seventeen focused tests passed. No provider inference, GPU rentals, or incremental charges. No image upload.
