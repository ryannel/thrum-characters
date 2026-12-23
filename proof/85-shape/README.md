# 85 · Which representation carries which evidence?

The test for a new representation is the marginal improvement to a clothed human in motion under an unfamiliar light. Separate the observations, the editable rest surface, articulation and appearance. A plausible image is useful evidence only to the extent that another view or motion can test it. No method is selected on the basis of its paper's demo.

## Research and experiment order

* [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) generates shape and PBR fields using O-Voxel. Test the shape decoder independently on masked portraits, starting with unseen silhouette, ear connectivity and clay lighting before buying texture cost. Variable topology is useful where a fitted prior lacks real structure. It provides no guarantee of eyelid loops, interchangeable garments or oral parts. Official [pipeline configuration](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/pipeline.json) uses DINOv3 and BRIA. Both public weight probes returned HTTP 401 GatedRepo. Local foreground masks can replace the latter. No measured ranking for this method yet.
* [Hunyuan3D-Omni](https://github.com/Tencent-Hunyuan/Hunyuan3D-Omni) adds skeletal, point and box controls to shape generation. Controlled pose is valuable for generating competing garment or silhouette proposals. A skeleton condition by itself does not establish a deformation rig. [Hunyuan3D 2.1 terms](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/hy3dshape/LICENSE) have territory restrictions. Keep it outside a universal release dependency. No inference claimed.
* [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), [MHR](https://github.com/facebookresearch/MHR) and [SOMA-X](https://github.com/NVlabs/SOMA-X) suggest decoupling skeletal proportions from surface offsets and mapping heterogeneous sources into a shared animation space. An arbitrary body behind a portrait cannot be recovered from face features. Obtain signed full-length references before claiming body accuracy. Score joints, skin displacement and garment clearance separately. [MeshLAM](https://meshlam.github.io/) separates deformable shape and UV appearance for heads. FLAME-based weights and assets require their own provenance checks.
* [LHM](https://github.com/aigc3d/LHM), [Tavatar](https://openaccess.thecvf.com/content/CVPR2026/papers/Luo_Tavatar_Topology-Aware_Gaussian_Attribute_Derivation_for_Animatable_Human_Avatars_CVPR_2026_paper.pdf) and [HRAvatar](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_HRAvatar_High-Quality_and_Relightable_Gaussian_Head_Avatar_CVPR_2025_paper.pdf) motivate testing surface-attached splats as a view-dependent companion. Derive local frame and footprint from deformed triangles. Test stretches, closure and relighting against a textured mesh with the same observations. View-dependent radiance can conceal wrong shape and baked light.
* [MoGe-3](https://microsoft.github.io/MoGe-3/) refines coarse point maps in a sparse volume. Compare the same frontal pixels through MoGe-2 and 3 first, before importing any rig assumption. [Large Steps](https://github.com/rgl-epfl/large-steps-pytorch) motivates controlling surface derivatives instead of independently moving vertices. Here we solve a screened Poisson residual on the image and a separate graph-regularized depth offset on a cage. This is a new CPU experiment, not a reproduction of that optimizer.

## Protocol

Mara, Ivar, Orla, Arun and Ren are development. The first commit of this folder freezes code before inference for Sanaa and Lev. Only the motion control has seen those two in this session. Earlier experiments in the repository used all seven. Treat right profiles as unseen by the fitting function, with correlated generation and prior camera calibration. The sheets were conditioned on the same portrait. No scan or true physical scale is available.

1. Save each neural prediction immediately in .cache/shape85/NAME. Use only a 896-pixel-wide front. Set the horizontal eye gauge to 62.5 mm. The models' metric predictions are unreliable at this scale. Use weak perspective for the visible face.
2. Compare only the central facial envelope within 43 mm each side. Rasterize the triangles at 0.5 mm row pitch and register by translation at the nose. Compare from 65 mm above through 57.5 mm below against the nonwhite outline of each profile using its prior camera scale. This intentionally discounts nose location. A preliminary vertex-only comparison unfairly penalized sparse meshes through holes between vertex rows. Discarded it. Also corrected a camera sign error in normal integration. Never infer a winner from unregistered views or heterogeneous point density.
3. For the cage, test no change, local slope relief, a left-only envelope constraint and their combination. Freeze all four. Primary comparison is right contour MAE of the left-only fit against the same subdivided cage. Secondary question is whether MoGe helps beyond that. Keep eye and oral interfaces anchored. Check the clay views separately for defects. Report failures per subject.

## Local replay in bash

Use the repository Python environment with torch 2.12 and huggingface_hub. The extracted checkpoints and repositories are private local dependencies. Microsoft [MoGe licence notes](https://github.com/microsoft/MoGe#%EF%B8%8F-license) distinguish code and noncommercial weights. Keep neural measurements and all derivatives as isolated research only. Never publish captures or outputs with these scripts. See [provider notes](../../docs/provider-terms.md).

Under .cache/shape85 place a Microsoft/MoGe checkout named MoGe at 7ff472ddecc2f05fa2efc5396337b3e0de5f7247, EasternJournalist/utils3d-moge named utils at 62f09d58509485564e24d5d9f6aac9ee9ebc0c37, microsoft/moge-2-vitl-normal model.pt at 645fabb53d03bef4aba84af20855c47b5dc0fe50 as moge2.pt and microsoft/moge-3-vitl model.pt at cad1078e31a8f138e2d36af43f456832294eb814 as moge3.pt. The loader checks SHA-256 and uses the upstream weights-only path. The local CPU substitute only implements the sparse operations used by this model. It passed a random dense convolution and occupied-mean pooling / upsampling comparison. No numerical parity claim against CUDA.

```sh
export THRUM_OFFLINE=1
people="mara ivar orla arun ren"
# First replay study 84 and retain the private study 80 colour sheets and verified cameras
.venv/bin/python proof/85-shape/sparse_cpu.py
.venv/bin/python proof/85-shape/infer.py 2 $people
.venv/bin/python proof/85-shape/infer.py 3 $people
.venv/bin/python proof/85-shape/compare.py $people
.venv/bin/python proof/85-shape/transfer.py $people
```

Open compare.jpg and fit.jpg in each subject directory. The corresponding records are metrics.json and fit.json. A warm CPU took about 3 s for v2, 9 s for v3 and 2.4–2.8 s for the cage comparison. No paid calls. GPU price query only.
