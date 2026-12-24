# Headless capture

The casting and camera experiments use Python to direct a warm, loopback-only worker. For a smaller production worker, `headless.py` calls the pinned Comfy **Python execution engine directly**. It starts no HTTP server, browser, queue manager or history poller. `--smoke` runs the real executor on CPU, saves a colour ramp through the actual camera node and checks every byte on disk. `--verify` checks cached results with no Comfy or model import. `--run` is explicit and refuses to reuse a run directory. There is no downloader in that script. A failed run leaves the plates already completed in its own output directory.

## Contracts

- The creator's revised body description is one positive Krea prompt. `one100.py` uses seed 707, 1,344 × 2,112 and eight steps by default. Change only the view sentence for another angle. Pick one version before turning it. No body resizing or proportion editing. Keep the independent 2,048 × 2,560 portrait to avoid using a tiny head on a full-length frame as the only evidence for fine lines.
- `wire.py` uses Krea's own text encoder, latent and Wan VAE. RGB after decode and one canonical byte conversion passes to H3. A body and portrait are mandatory in the default path. A profile is optional. H3 uses its own text encoder, VAE and conditioning latent, then its first sampler output and the same H3 VAE. No latent, decoder or noise crosses families. All dependent views read the front directly.
- `ThrumPlate` stores an immutable PNG, graph and digest at each camera, and returns both RGB and its camera record. `ThrumFields` consumes those exact pixels in the original full camera. All views share one pose model load, one normal model load and one point-map model load. It releases each before loading the next. Save full-frame plus torso, head, both hands, both feet, the knee pair and each knee separately with source boxes. A second sensor pass can skip verified files. A separate portrait option observes both ordinary and mirrored input.
- The [Comfy TRELLIS.2 tutorial](https://docs.comfy.org/tutorials/3d/trellis2) and [official graph](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/3d_pixal3d_trellis2_image_to_model.json) informed the shape branch. Only this branch uses a square crop. Apply BiRefNet and the foreground bounds, encode with DINOv3 ViT-L, sample sparse structure, decode a 32 grid, condition and sample shape, and decode using the TRELLIS shape VAE. Keep the GLB as a volume observation. Preserve deformable topology and distinct digits on the anatomical rig. The field branch needs the original pixel geometry. No mesh texturing here.
- `geometry-pins.json` lists repository revisions and hashes. The reference graph inspected had SHA-256 `ed0b007ecafa60d090c70fbd2b6532b1d778ad61ac555318a7b053c33d3e0af5`. The pins are for research and reproducibility. Check licences separately before any distribution.

## Offline checks from repository root

Use Comfy at `1d52500c4fc7e10521c0dca67363dacf8f90a913` as in `worker.py`. In this checkout the backend is at `.cache/take100/interfaces/comfy` with dependencies in `interfaces/ext` plus the project venv. The small extra wheels used locally were comfy-aimdo 0.6.2, comfy-kitchen 0.2.44, comfy-angle 0.1.1 and comfyui-frontend-package 1.62.3. The last is for checking older editor workflows only.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1
d=proof/100-cast
w=.cache/take100/interfaces
.venv/bin/python -m unittest discover -s tests -p 'test_cast*.py'
.venv/bin/python "$d"/wire.py --source references --profile --turn --out .cache/take100/compiled
export PYTHONPATH="$w/ext:$w/comfy:$d"
.venv/bin/python "$d"/schema_check.py --dump "$w/registry.json"
.venv/bin/python "$d"/headless.py --smoke
```

`--source prompts` begins at Krea. `references` expects body.png and portrait.png with optional profile.png. `replay` starts from existing saved_front.png and optionally nine more saved_VIEW.png cameras, skipping both image generators. This latter mode **computes** 3D and fields when actually run. Pure verification is `headless.py --root DIR --verify NAME`. For a new acquisition on an already provisioned GPU worker set up DIR/input and DIR/models (including the three pinned Sapiens2 directories under models/sapiens2), keep HF offline, unset THRUM_OFFLINE and use `headless.py --root DIR --run NAME` with the desired source options. Keep DIR outside git. That command is unnecessary when replaying the recorded study.

All ten graph combinations passed the backend validator with filename fixtures. The optional editor check in `ui_check.py` uncovered a lost first reference socket on import. The compiled flow now starts the dynamic socket names at image_0. The backend maps the first connected slot to Picture 1. The ten initial layouts round-tripped after this change. Editor files play no role in execution. No inference speed or VRAM advantage is established by wiring alone. The smoke check covers local RGB execution only. The actual study measures the Python-directed batch worker and uses the separately tested shape estimator in study 98.
