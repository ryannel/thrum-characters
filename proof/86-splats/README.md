# 86 · What does the footprint alone buy?

[Topology-driven Gaussian attributes](https://openaccess.thecvf.com/content/CVPR2026/papers/Luo_Tavatar_Topology-Aware_Gaussian_Attribute_Derivation_for_Animatable_Human_Avatars_CVPR_2026_paper.pdf) suggest deriving projected footprint from changing triangles. Test this in isolation. Same rest surface, colour samples and Lambertian lighting in three renderers. Only the skin is present. The pale cavities at eyes and mouth expose internal geometry, with no globe or dental passes. Compare edge quality and pigment transfer on the skin only.

The new CPU renderer binds 212,206 centres to UV samples on a subdivided moving surface. Carry each centre by triangle barycentrics. Compare circular disks of equal projected area with oriented elliptical Gaussian disks from the animated UV Jacobian. Composite depth-sorted premultiplied samples with a 0.4 px minimum standard deviation. This is a deterministic splatting ablation, without optimization, learned radiance or view-dependent colour. It cannot rank trained Gaussian avatar systems.

Use the same three stations on five development subjects, freeze, then run Sanaa and Lev. Inspect neutral, open mouth and blink under changing yaw, elevation and light. Compare linear RGB MAE on triangle-covered pixels, coverage above 95% opacity, and spill beyond triangle boundaries at 50% opacity. A triangle target measures rasterizer fidelity only. Never count that as independent likeness.

```sh
# Study 84 input cache, local C++17 compiler and Python environment
.venv/bin/python proof/86-splats/surface.py mara ivar orla arun ren
# Only after the freeze
.venv/bin/python proof/86-splats/surface.py sanaa lev
```

Inspect .cache/splats86/NAME/comparison.jpg, anchors.npz and stats.json. Local CPU only. No API cost. Same research-only inputs and provenance as study 84.
