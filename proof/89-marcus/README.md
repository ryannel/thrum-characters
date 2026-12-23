# 89 · Parametric shape and UV diffusion as independent proposals

[Li et al., MARCUS](https://luh1124.github.io/MARCUS-Avatar-Projectpage/) separate fitted geometry, texture completion and cross-channel prediction. Start from the [released implementation](https://github.com/Luh1124/MARCUS-Avatar) and [model files](https://huggingface.co/luh0502/MARCUS-Avatar). Keep the entire exercise in a private benchmark. MIT for the authors' source and an Apache label on the repository of weights do not settle the bundled topology, third-party network and training-data terms. See the [HIFI3D++ project](https://realy3dface.com/), the authors' [data notes](https://github.com/Luh1124/MARCUS-Avatar#training-data) and [LongCat](https://huggingface.co/meituan-longcat/LongCat-Image-Edit). No source mesh, derivatives or models enter the release tree.

## Change one question at a time

1. Compare the neutral template, inferred identity and inferred expression from the published head model. Use five MediaPipe correspondences from study 84 for scaled orthographic alignment, then predict the camera and shape with the original 224 px network on CPU. Score the same translated-nose central contours as study 85 in an approximate 62.5 mm eye gauge derived from the canthi. Use a simple facial hull, aperture masks, normal visibility and the model's 1024 px unwrap to prepare geometry-conditioned observations. This deliberately excludes the original TensorFlow, parsing and super-resolution branches.
2. Run the fixed image-only inpainting adapter for 31 steps, then the joint DAlign adapter directly for 40 steps. Keep seed 842, identical text and 1/2 guidance for all subjects. No image captioning or portrait conditioning at this stage. Inspect the completed chart, albedo, normal and packed roughness/specular/displacement. Check both shape and markers before using any learned result on an editable human. A plausible new freckle does not recover the one in the design.

Mara, Ivar, Orla, Arun and Ren developed the shape and input construction. Identity improved mean right-profile error over template from 2.203 to 1.542 mm. Ivar improved from 3.600 to .803. Arun regressed from 1.602 to 2.553. The observed coarse fit leaves openings for the eyes, little orbital definition and little beard or age relief. Five-point reprojection errors were 1.73–2.33 mm. Local inference plus unwrap and comparisons took .77–.98 s per subject once loaded. Freeze the method and the common worker before Sanaa and Lev. Within the GPU batch, process the five development items first. Compare held-out outputs with the same code and settings.

## Replay

For provisioning, clone the public repo into .cache/marcus89/upstream at e84b60e6666eb2161227fed46ff3f47cecb832e7. Run `.venv/bin/python proof/89-marcus/deps.py` once for the pinned model and lookup data. The local program checks digests and requires weights-only loading. Same private inputs as studies 84 and 85. Run in bash from repository root.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/89-marcus/param.py mara ivar orla arun ren
# After freeze
.venv/bin/python proof/89-marcus/param.py sanaa lev
# Read local receipts only
.venv/bin/python proof/89-marcus/pod.py verify
```

Open .cache/marcus89/NAME/param.jpg, metrics.json, param.npz and masked.png. The opt-in network command `.venv/bin/python proof/89-marcus/pod.py rent h100` needs THRUM_OFFLINE unset. It uses a fresh SSH key, pushes a git archive of the public network modules, the worker and numbered cropped UV observations only. An isolated secure RunPod fetches the pinned public base and adapter weights with no account token. The controller checks hashes, writes outputs to the private cache, skips complete subjects, and terminates the specific pod in a finally block. Automatic provider stop is a backup. If interrupted externally, use the matching lease directory name with `pod.py close NAME` and check deleted.json. No rental happens in offline replay.
