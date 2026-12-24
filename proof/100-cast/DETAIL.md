# Nessa · recoverable folds and inferred pore relief

24 December. Local. No rental or new capture. Use the approved Krea portrait and the corresponding MiniMax hairless front. A finer mesh cannot recover texture the edit no longer contains. On Nessa the fitted interpupillary distance is 62.42 mm. A native pixel at the pupils covers about 0.15 mm. The median spacing of the final vertices near the cheek, forehead, nose and lips is about 0.42, 0.46, 0.28 and 0.17 mm. These are working units on a provisional design. Fine pores cannot be identified one for one.

[High-Fidelity Single-Image Head Modeling](https://arxiv.org/abs/2605.04524) motivates combining a rig-compatible mesh with local surface constraints. [SAMT](https://proceedings.mlr.press/v306/wang26bf.html) is also relevant to separating topology and detail. [Disney Research on skin micro wrinkles](https://studios.disneyresearch.com/2023/07/03/graph-based-synthesis-for-skin-micro-wrinkles/) describes a graph of skin features. [USC ICT's study of microstructure deformation](https://vgl.ict.usc.edu/Research/SkinStretch/) shows that strain can change fine shading as well as coordinates. Those are precedents. The code here uses a simpler independent prior, no borrowed images, training data or model weights. Only the joint folds have explicit compression response so far.

## What was measured

Map both images to a material chart with 400 pixels between eye centres. Use smooth landmark registration and two-way coarse optical flow. A second grid of reversible Lucas–Kanade measurements, using a window about 6 mm across, helps on some pairs and hurts others. Use it only when the middle-band correlation on eligible skin improves by more than .002. Compare three bands defined by subtracting Gaussian smoothings with sigma 0.55, 1.65, 4.95 and 14.85 chart pixels. Neither fine-band correlation nor a shift by 20 pixels is an input to registration. The middle band participates in selection. Paired edits share a parent. This tests repeatability of image features and cannot establish real surface depth.

| Development pair | Fine | Mid | Broad | Pore sites | Pore RMS in µm |
|---|---:|---:|---:|---:|---:|
| Nessa | .170 | .568 | .793 | 31,250 | 5.27 |
| Orla | .133 | .442 | .602 | 31,123 | 4.62 |
| Mara | .251 | .777 | .821 | 30,681 | 6.80 |
| Ren | .414 | .837 | .892 | 34,125 | 6.44 |
| Arun | .566 | .852 | .918 | 39,927 | 6.96 |
| Ivar | .373 | .759 | .933 | 37,303 | 7.64 |

Nessa's fine-band comparison after shifting was .008. Many apparent individual dots fail the dual-view check. Preserve supported achromatic troughs separately from non-repeating relief. A weak directional prior estimates crease locations in the edit and the original. The pore layer mixes local achromatic minima with synthetic sites, anisotropic depressions and a sparse network of connecting grooves. Only 16,329 of 31,250 sites on Nessa originate at local minima. All sizes and depths are estimates. Stubble can trigger the detector. This is most visible near the lower lip in the Arun trial. The local dermis maps represent only a frontal patch.

## What is editable

`dermal` was the first pass. The lip detail continued down off the lower lip. `fibres` registers the dry lip to the actual lip loops and tapers inside the observed border. Compare `review/lipc-sheet.jpg`, `review/eyetwo-sheet.jpg` and `review/fibreProof-sheet.jpg` in `.cache/sculpt98/nessa`. I prefer the second registration on both sides of the lighting change. Lip relief is more legible than forehead lines. The eye corners and the smile contours still need work.

* In the Blender file the two sliders on `Facial creases` change vertex positions. The first is based on repeated positions and the other on plausible lines. Their depth is inferred. The modifier is after Multires and travels with the skin. A 0.265 mm separation scale keeps the finer component off the coarse triangles.
* `Fine creases` and `Pore relief` in the Clay material control residual shading. The pore field has a 0.078 mm sample pitch. These are bump heights. They do not change the silhouette or the collision surface. Four 16-bit non-colour textures are packed in the file. No photographic light or skin colour is applied.
* Reopened at level 4, 255,822 points change by more than 0.2 µm. Among them the median change is 1.56 µm, p99 20.88 µm and maximum 74.02 µm. It took about 1.7 s to derive the maps on this subject, 9.0 s to build, save, reopen and measure the master and 11–15 s per 775–795 px Cycles view. The build remains local.
* The baseline portable export described in [MOTION.md](MOTION.md) predates the new detail. Shading must be translated into a supported normal map for a portable comparison.

## Replay and transfer boundary

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 THRUM_SCULPT_SET=nessa
export PYTHONPATH="$PWD/pipeline:$PWD/proof/98-sculpt"
p=.venv/bin/python
s=proof/100-cast
u=proof/98-sculpt
$p $s/micro100.py dev --label dermis3 --detail
$p $s/build100.py detail --run
$p $u/atelier.py --label fibres --part mouth --size 775 --samples 22 --level 4 --light -62 --tag moutha62
$p $u/atelier.py --label fibres --part eye --size 795 --samples 29 --level 4 --light 57 --tag eyeb57
$p -m unittest tests/test_cast_detail.py
```

View records and local comparisons under `.cache/take100/review/dermis3`. The private development pairs are concept and front from each corresponding archive. Keep the rigged result separate from the chart-only transfer. Freeze registration, regions, scales, heights and seed 723 before `$p $s/micro100.py test --label dermis3 --detail`. The two reserved people may be evaluated only, without choosing variants from their results.

## Additional input adapter frozen after development

The loose-plate test stopped before measuring either reserved person. Only a front portrait and a recipe are present in each corresponding source directory. Use the reviewed frontal cell of the older study 80 turnaround together with the original archive front. Verify sheet and input hashes, any illumination parent, the exact review region and one accepted unclipped head. Cache the pinned local landmarks separately. Never silently score an image against itself. The paired method is unchanged from 681989d. A separate single-image control runs without a paired term. Coordinates in the single-image comparison are local to the original.

Use `$p $s/atlas100.py dev --label detail80` and, after freezing this adapter, `$p $s/atlas100.py test --label detail80`. Development fine-band correlation in the five sheets runs from .007 to .081 even with 400 px between pupils on the common chart. The strong lip lines survive in the priors. Most wrinkles fade, especially around Ivar's eyes. The face is re-imagined across the older sheets. Results on holdouts from that pipeline cannot demonstrate fidelity transfer of the Krea to H3 edit.

## Frozen outcome

Adapter d782463. Both source images were different from the turnaround cells. I inspected the six crops under opposite raking lights for each of the seven subjects. On the reserved pair there were no per-person settings, new image calls or uploads.

| Name | Fine / mid / broad correlation | Fine after 20 px shift | Pore RMS single / paired in µm | Supported groove RMS near eye corner in µm | Local seconds |
|---|---|---|---|---:|---:|
| Sanaa | .158 / .723 / .957 | .001 | 7.24 / 7.01 | 6.56 | 2.94 |
| Lev | .040 / .491 / .919 | .006 | 5.32 / 5.01 | 1.45 | 2.39 |

The two-view prior shows Sanaa's deeper creases under the eyes more clearly and less lid relief on Lev. Sanaa's fine lip cross-hatching is poorly recovered. The isolated pores look plausible at a distance but the repeated geometry is much sparser than the photographs. Neither the placement nor the absolute depth of the small structures has passed a ground-truth check. See `.cache/take100/review/detail80/{sanaa,lev}.jpg`. These are relit chart crops, not complete holdout character rebuilds.

The `fibres` master passed 66 facial samples at each of levels 0 through 4 after the new layers were installed. Times in seconds were 9.39, 18.51, 34.46, 74.31 and 258.66. From below and three quarters, the clay still has a weak inner eye corner, a thin lip edge and differences around the nose. See `fibres/raised.png` and `review/rot-sheet.jpg`.
