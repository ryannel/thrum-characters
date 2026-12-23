# Which signal improves the body?

23 December 2026. All trials in [the E study](README.md) use the identical front. These scores are on the six fitting cameras. No camera-specific vertex edits. No claims of subject transfer. The four check cameras remain outside development.

## Shape from one picture

Use the [local geometry port](../91-ovoxel/README.md) of [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) with the archived colour silhouette as alpha. Skip RMBG. Condition one whole figure and a separate head on the E front only. Cache each input, conditioning tensor, occupancy, shape latent and decoded surface with parent and output checksums. Orient connected patches using their own multi-angle visibility. Register one similarity by robust, area-weighted point-to-plane alignment to the cage. A generated prior measures the signed distance along the skin normal, rejects oblique, noisy and implausibly distant pairs, then smooths over approximately 17 mm.

[Microsoft’s code licence](https://github.com/microsoft/TRELLIS.2/blob/main/LICENSE) and [DINOv3 encoder terms](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) are separate. See also [the upstream postprocessor](https://github.com/microsoft/TRELLIS.2/blob/75fbf0183001ed9876c8dbb35de6b68552ee08bd/o-voxel/o_voxel/postprocess.py). Raw local dual-grid extraction is only a comparison and does not replicate the full CUDA cleanup. No model code or weights are distributed here.

| Front input | Vertices | Triangles | Boundary edges | Non-manifold edges | MPS structure / shape, s | CPU decode, s |
|---|---:|---:|---:|---:|---:|---:|
| Body 512 | 242,178 | 495,908 | 7,702 | 15,098 | 181.6 / 52.1 | 23.2 |
| Body 1024 | 854,445 | 1,713,970 | 20,410 | 22,708 | 212.8 / 156.0 | 60.5 |
| Head 512 | 873,792 | 1,729,802 | 94,600 | 63,472 | 154.6 / 105.0 | 58.5 |

The first worker at each size includes loading. Conditioning took 22.1 and 0.4 seconds for the pair, 7.5 for the large body. The 512 body has a persuasive front and distinct navel, with rough hands, unreliable toes and pinholes around the back. At 1024 the torso is narrower and the palm orientation diverges. The head crop has a crisp front, but ridges across the back of the cranium. Keep the candidate geometry separate from the rig. The 512 and 1024 comparison changes conditioning, occupancy and flow, not simply the number of tessellated faces.

## Derive shape on the connected skin

Estimate the nearest rotation of every blended joint transform. Integrate the rotated rest edges on the quads to correct twist-related shrinkage. Bound each camera contribution by visibility against the current mesh, incidence, input reliability, covered regions and multi-camera agreement. Fit a robust affine depth gauge per camera at each step. Relative depth is reliable over a limited neighbourhood. One sample per site per original camera, including tiles.

The gradient solve uses a scalar offset on slowly varying reference normals. Penalise deviations from the observed tangent changes along edges, displacement drift, rapid curvature change, depth error and silhouette offsets. The silhouette uses a perspective derivative and barycentric support. A free vertex near a tight concavity can move through its neighbour. Backtrack local regions of excessive oriented area loss and check non-adjacent triangles separately. Preserve topology across UV islands.

| Variant | Mean silhouette IoU | Mean of per-view median normal errors | Core error |
|---|---:|---:|---:|
| Articulated cage after twist repair | .95358 | 8.453° | 8.438° |
| Depth + outlines | .95954 | 7.780° | 7.707° |
| Normals + outlines | .96227 | 6.395° | 6.072° |
| Depth + normals + outlines | .96183 | 6.277° | 5.988° |
| Raw TRELLIS.2 512 | .91898 | 9.789° | 9.457° |
| Raw TRELLIS.2 1024 | .87722 | 12.617° | 11.666° |
| Maps + 512 at 0.24 | .96152 | 6.337° | 6.047° |
| Maps + 512 at 1.3 | .95731 | 6.722° | 6.442° |
| Maps + 1024 at 0.24 | .96065 | 6.371° | 6.069° |
| Maps + 1024 at 1.3 | .95407 | 6.818° | 6.542° |
| Two more levels before contact pass | .96058 | 5.498° | 5.158° |
| Contact-resolved, two more levels | .95989 | 5.590° | 5.250° |

Normals are compared on visible valid overlapping pixels. The core is the middle 17.5–83% of the image height. Camera, silhouette and normal targets are correlated. The narrow lead of normals alone on the outline does not establish a perceptual advantage. Use the connected two-map fit. Unconditional attraction to a solid hurt both scores. This says nothing conclusive about isolated missing regions. Rejecting that particular mix protects the actual deliverable.

## Reproduce

After [the controls](README.md) and [91's local dependencies](../91-ovoxel/README.md), from the repository root, offline. The two `solid.py` commands can take several minutes on a first local run. Skip all solid and volume commands for the map-only master.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/pipeline"
p=.venv/bin/python
s=proof/98-sculpt
$p $s/solid.py body head
$p $s/solid.py body --size 1024
$p $s/prior.py body head
$p $s/prior.py body --size 1024
$p $s/relief.py rest maps normals depth
$p $s/volume.py --size 512
$p $s/volume.py --size 1024
$p $s/layers.py
$p $s/continuous.py
$p -m unittest tests/test_sculpt_transfer.py tests/test_open_turn.py tests/test_harness.py
```

Under `.cache/sculpt98/E` inspect `solid/body512/audit.jpg`, `solid/body1024/result.json`, `safe/maps.jpg`, `layers/maps/level2.jpg` and `surface/surface.json`. All previews visually inspected, including both strengths under different lights. The two prior comparison passes took 7.06 s and 9.51 s once generated. Contact-aware surface stages took 1.57, 3.27 and 9.56 seconds. 13 focused tests passed. No additional fees or rentals.
