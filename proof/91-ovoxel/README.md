# 91 · Can a generative solid recover a better head?

The test is shape first. [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) generates a spatial support and then a structured latent from image features. Its [pipeline configuration](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/pipeline.json) also defines separate texture generation. This study stops at the raw surface because a textured likeness would confound the silhouette and plain-clay test. An inferred cranium has potential value as an observation for a continuous cage. The input is one frontal portrait. Ears in depth, rear skull and neck are underdetermined.

This is an isolated research path. The default [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) licence is noncommercial and [DINOv3 ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) has its own terms. Repository access does not settle release rights to assets. Do not mix the benchmark outputs into the open character chain. Authentication was required only for initial model downloads. The Hugging Face login on the Mac worked for both encoders. No credentials, source images, generated shapes or gated code are committed.

## Experiment

* Mara, Ivar, Orla, Arun and Ren are the development people. Compare the automatic RMBG bounding box, which retains varying shoulder area, with a square physical field of 250 mm based on the input pupils at 62.5 mm. Trim the lower neck at 126 mm below the pupil line in the latter crop. This tests whether removing arbitrary shoulders concentrates enough resolution on facial structure. Both variants use the exact same cached matte. Check the crop visually before attributing a failure to geometry.
* Match all other choices. 512 conditioning, DINO 1029 tokens, official model and sampler configuration, 12 sparse and 12 shape steps, seed 842. Local [Apple Silicon port](https://github.com/shivampkumar/trellis-mac) in a private, freshly extracted tree, pinned in setup.py alongside Microsoft's code and [utils3d](https://github.com/EasternJournalist/utils3d). Strict parameter load. The sparse structure module computes deterministic RoPE phases at construction. The checkpoint omits this buffer, so keep its constructed value and still require all learned weights.
* The Mac fallback sparse convolution is replaced by a sorted integer coordinate lookup and bounded gather/matrix multiply. Test the reference, dense conv3d and the new implementation on two batches of random occupancy, strides of one, kernels 1 and 3, dilation 1 and 2, fresh and cached neighbour tables. Validate on CPU and Metal. The tests passed within 0.000001 absolute in float32. Mixed-precision inference, sparse attention and the extraction backend are separate potential sources of divergence. No CUDA equivalence claim.
* Save and hash every stage as soon as it completes. On cache hit check the parent and output, then skip the stage. Use separate cache paths for the two crops. The structure RNG state is carried into the latent stage. For this single-host test the device backend must also be held constant. The scripts do not promise bit-exact replay across platforms. Provisioning is the sole network stage. No external API or paid GPU for this experiment.
* Register the clay automatically using common frontal landmarks against the input. Fit only scale and translation with a robust reweighting pass. Preserve yaw, pitch and aspect. Report frontal detector failure as missing. Never consult the two unused profile crops for scale. Compare separately to each of the generated profile observations from study 80 after nose translation using study 85's 0.5 mm sampling. This is correlated generated evidence, not scan accuracy. Compare to the uncorrected 84 cage. Count disconnected components and open or non-manifold edges. Inspect frontal, sub-orbital, oblique, rear and raking-light views, and compare to the independent portraits. No topology repairs before scoring.

## One-time local preparation

Use a compatible Mac with the repository .venv, a working Hugging Face CLI login, access to both gated models and about 15 GB free for the geometry benchmark. Versions here include Python 3.13, torch 2.12, torchvision 0.27, scipy 1.17, numpy 2.4 and mediapipe 1.4. Use the private transformers installation shared with study 89. From repository root in bash, with network access only for this block, skip existing pinned repositories.

```sh
c=.cache/trellis91
s=proof/91-ovoxel
mkdir -p "$c" .cache/shape85
test -d "$c/apple/.git" || git clone https://github.com/shivampkumar/trellis-mac.git "$c/apple"
test -d .cache/shape85/trellis/.git || git clone https://github.com/microsoft/TRELLIS.2.git .cache/shape85/trellis
test -d "$c/utils/.git" || git clone https://github.com/EasternJournalist/utils3d.git "$c/utils"
.venv/bin/python -m pip install --no-deps --only-binary=:all: --target "$c/lib" timm==1.0.22 easydict==1.13
test -d .cache/marcus89/lib/transformers || .venv/bin/python -m pip install --no-deps --only-binary=:all: --target .cache/marcus89/lib transformers==4.57.1 huggingface_hub==0.36.0
.venv/bin/python "$s/provision.py"
```

## Offline replay

Obtain the private take84 input, matching front points and surface80 profile caches first. setup.py reads pinned Git objects without modifying their checkouts. It may be skipped once the stamped native directory is present.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 MPLCONFIGDIR="$PWD/.cache/take84/mpl"
s=proof/91-ovoxel
p=.venv/bin/python
dev="mara ivar orla arun ren"
$p $s/setup.py
$p $s/native.py cpu
$p $s/native.py mps
$p $s/geometry.py matte $dev --device cpu
for stage in cond coarse latent; do
  for flag in '' '--gauge'; do
    $p $s/geometry.py "$stage" $dev --size 512 $flag
  done
done
for flag in '' '--gauge'; do
  $p $s/geometry.py mesh $dev --size 512 --device cpu $flag
done
$p $s/score.py $dev --branches auto gauge --size 512
```

The costliest paths are restartable one subject at a time. Never use the private images to trigger new paid generation on a missing cache entry.

## Reading the files

All stages land in .cache/trellis91/NAME. The gauge subdirectory holds the second crop. input.png, cond512.safetensors, coarse512.safetensors, latent512.safetensors and mesh512.npz each have a sibling provenance JSON. The RGB matte source is retained separately as matte.png with alpha. Keep the two original comparison branches. The final images and numbers are exterior512-auto-gauge.jpg and .json. The score stage reads the saved meshes back. metric512/registered.npz holds millimetre positions in a right-handed space with Y up, Z forward, approximate eye midpoint XY origin, most anterior point Z = 32. Its faces have the display winding pass below. Orientations are unreliable inside and near open surfaces.

[Microsoft's full extraction and cleanup](https://github.com/microsoft/TRELLIS.2/blob/75fbf0183001ed9876c8dbb35de6b68552ee08bd/o-voxel/o_voxel/postprocess.py) is a different test. Here each incident voxel quad has its predicted diagonal, but no guaranteed outward winding. On Mara more than half a million shared edges had the same direction. A first parity forest propagated some wrong signs across the forehead. It also exposed dark inversion bands. The final pass votes from the foremost hit at 15 directions, then propagates compatible edge parity across two-face edges and accounts for conflicts. This improves the clay display and the landmark detector. It cannot change a single vertex or remove a hole. The component count now includes only components containing a face. Isolated unused vertices inflated the early counts. For example, Ivar's automatic crop has one connected triangle mesh and 355 unused vertices.

## Development decision before transfer

Mean absolute error in mm across corresponding generated profile rows, nose aligned. L and R use two views, both withheld from generation and registration. The beard in Arun's input is absent from both comparison profiles. Treat his apparent score as a comparison of different surfaces.

| Development | HM08 L / R | Automatic L / R | Fixed L / R | Open edges auto / fixed |
| --- | --- | --- | --- | --- |
| Mara | 1.696 / 1.749 | 2.721 / 3.032 | 3.411 / 3.801 | 23,391 / 13,369 |
| Ivar | 1.476 / 1.338 | 2.279 / 1.669 | 1.001 / 1.575 | 13,883 / 14,161 |
| Orla | 3.516 / 3.241 | 2.282 / 2.411 | 1.579 / 1.934 | 30,039 / 28,503 |
| Arun | 3.956 / 3.319 | 2.683 / 2.282 | 3.197 / 2.987 | 59,965 / 263,818 |
| Ren | 1.840 / 1.858 | 1.898 / 1.577 | 1.756 / 2.073 | 10,116 / 12,603 |
| Both sides, mean | 2.399 | 2.283 | 2.331 | |

Visually assessed the input crops and all ten raw reconstructions against the control, including the back of the head, above and below the eye line, and both signs of the key light. Ivar's pouch under the eye, the nose wing and his jaw have much more definition. The mouth on Orla's fixed crop resembles the portrait better than the inflated upper lip of the cage. On Mara the jaw and nose shift, the cheek has a grid pattern and the ear becomes a simplified cup. The skull in Ren's fixed crop is especially ribbed. Eyebrows and the beard are geometry. Arun's tighter crop has 9,117 face-bearing components, with debris throughout the beard. These are solid reasons to keep them out of the moving characters.

The small average gain does not establish a general likeness win. Freeze the automatic crop as primary by mean error and topology, with the fixed crop retained as an ablation. Repeat both unchanged on Sanaa and Lev by setting dev="sanaa lev" in the replay after this freeze. No per-person branch selection. Use the raw shape as an isolated research observation for subsequent experiments in transferring secondary facial detail.

On the M2 Pro, the five mattes took 35 seconds together. Across ten 512 runs the conditioning passes took 3.9 s, sparse structure 1,457 s, shape latent 1,149 s and CPU decoding 1,009 s. These sum to 60.9 minutes of timed stage work excluding startup, weight verification, score and visual inspection. Stages overlapped with Blender and browser renders. This is a local feasibility result. The run did not benchmark dedicated throughput. Paid calls, uploads and rented hours were all zero.
