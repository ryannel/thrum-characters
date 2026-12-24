# Recover the missing creases without losing a working blink

24 December 2026. Reopened the [low-strain body](JOINTS.md) and rendered orthographic and fitted cameras under area lighting in Blender Cycles. The result is a continuous clay surface on the original character rig. No source albedo, bump textures, alternate head or new views enter the geometry. All fits use E. The four reserved directions and both holdout people stay outside the solve.

## Measured and inferred

1. Recover local height by requiring the displaced edges of the welded face to be perpendicular to the observed normal at their midpoint. Weight by visibility, aspect, agreement and local mobility. Use a screened least-squares solve and check both possible triangulations for excessive loss of oriented area. A naive fit produced 34 pairs of intersecting triangles on the limit surface. Damping cleared neutral, but jaw and funnel motions caught 307 pairs in a mouth corner. Taper around the corner, wet line, eye and nostril. Registration to sparse feature landmarks over-displaced the lip. The preferred version uses the calibrated image without that extra warp and gives each oblique 11% of the front coefficient.
2. On eligible pixels at the front the median / p90 angular error dropped from 5.020° / 11.790° to 4.523° / 9.282°. At the two front obliques it went from 6.572° / 11.540° and 7.699° / 14.142° to 6.523° / 10.936° and 7.709° / 13.926°. These are in-sample changes at the normal-fit step only. There was still too little separation under grazing light.
3. Trace the eyelid and lower fold, lip seal, vermilion boundaries and cheek dimples in the 1,536 × 2,048 native crop. Score the jump in the cross-curve slope and the elongated contrast across the observation. Use chroma only to locate a lip edge. Follow a continuous minimum-cost path through a restricted anatomical strip. The first detector jumped onto the eye opening near the outer corners. A smooth arch conditioned on eye width and opening height stopped that. Compare `streak1/register.png` with `traces/register.png`. Position and local support are measured. The signed profiles and amplitude are inferred, including the roll below the upper eyelid. They live on the geometry.
4. Reuse the [nasal aperture solver](../../pipeline/nostril_fit.py) on the connected 1.71 m body in E's own cameras. The observed dark area is a proxy for the opening. Its error fell in six of six measurements. Left and right frontal residual norms went from 4.75 and 3.89 to 3.16 and 2.43. Both profile residuals remain nonzero. The 3.4 mm displacement cap was active. Fit a small turn of the existing socket lining, restore the original blink target at full closure and widen the closed mouth as a volume. Apply the same smooth map to every facial target. Keep the more subtle lower-lid roll. No new shell or alternate topology.
5. The final trace pass at level three moved at most 1.019 mm. The minimum oriented area ratio was .776. The 55-bone Blender master `shape3` passed all 64 tested states at level two and again at level three. At level three the probe still sees 0.1235 and 0.0864 square mm of globe at full blink. The open aperture measures 9.22 mm vertically. Contact-free does not imply a perfect seal or physically correct gaze. The dark nasal eye corner is smaller and the lip contour reads better. Cheek ridges are still too regular. Ears, eyes, nostril depth and corners of the smile remain less natural than the target. Skin relief and hand fine detail need a later assembly pass.

## Inspection

Inspect `review/lens-volumes.jpg` beneath `.cache/sculpt98/E` at full size. It pairs each native reference crop with the old `combined` master and the new `shape3` master. A single physical camera in Blender is reconstructed from each calibrated frame. Check five projected points using Blender's own projection before rendering. The largest numerical discrepancy on these five views was under .004 pixels. This only tests projection arithmetic. It says nothing about likeness error. Framing is fixed to `vent9` for both variants. A previous crop followed the changing tip of the nose and failed the identical-image digest check. For lateral views the native crop can extend beyond the observation window. Read those pixels from the same raw frame. Also inspect `shape3/exercise3.jpg` and move the light or rotate the view. Keep the reference pixels and all model data private per [study provenance](README.md).

## Reproduce from the joint study

Start with the same environment as [the joint tests](JOINTS.md). `tone`, `arch`, `aperture`, `planes` replayed the trial layers `tonal10`, `rim1`, `con2`, `line3` with zero maximum vertex difference and identical expression archives.

```sh
$p $s/guides.py --label traces
$p $s/meso.py --source vent9 --label tone --no-warp --axis .84 --other .11 --scale 1.12 --membrane .017 --radius 5.6 --bend .002
$p $s/nares.py --source tone --label arch
$p $s/corners.py --source arch --label aperture --curves traces --medial .56 --open-mm .48 --width .84 --bow .79 --fullness .31
$p $s/carve.py --source aperture --curves traces --label planes --lids 1.16 --lower .57 --lips .78 --smile 1.08 --levels 3
$p $s/master.py --source planes --label shape3 --levels 3 --sigma 30 --correctives 95 --strain 38
$p $s/perform.py --label shape3 --level 2 --full
$p $s/perform.py --label shape3 --level 3 --full
for key in front left45 right45 left right
do
  for label in combined shape3
  do
    src=planes
    if [ "$label" = combined ]; then src=ensemble; fi
    $p $s/atelier.py --label "$label" --source "$src" --tag "frame-$key" --camera-key "$key" --level 3 --size 690 --samples 18 --light -33
  done
done
$p $s/portrait_review.py combined shape3 --name lens-volumes --tags frame-front frame-left45 frame-right45 frame-left frame-right --titles "Initial rig" "Relief and aperture fit"
$p -m unittest tests/test_sculpt_relief.py tests/test_sculpt_articulation.py tests/test_sculpt_patches.py
```

Local measurements were 4.36 s for the gradient field, 7.83 s for nose fitting, 3.46 s for the eye and lip volumes, 6.45 s for the line pass, 9.69 s for the master, 24.81 s and 66.32 s for the two expression suites. CPU Cycles took about 5–8 s per registered render, including loading and registration. US$0 incremental fees, no rentals.
