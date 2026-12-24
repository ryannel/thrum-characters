# Separate portrait cameras and full-figure solids

The native head is a different exposure than the face on a turn. In the new recipe, lock eight individual portraits next to ten body cameras, all with hashes. The close portrait has an independent pixel scale, projective centre, yaw, pitch, roll, perspective and foreground. The separate right and left body cameras still measure the torso, hands, knees and feet. The rear head comes from the full rear photograph. Keep high and low portrait views out of fitting. The source Krea face is retained for comparison and detail. The hairless edit owns gross head geometry.

For a new study, the calibrated body-front eye distance sets the physical scale of the portrait. Each new view initializes from its own landmark and crown heights. Restore the source aspect ratio before projecting observations. The flipped and unflipped normal readings supply direction and a local agreement signal. Keep the two depth gauges separate. Use the same camera and correct source in the head differential solve, eyelid and lip traces, nasal aperture fit and Blender camera check. In E, which has no dedicated portrait set, these paths use their original full-body crops.

## Camera-only control

Fit a common HM08 adult template to the front landmarks and calibrate the other perspectives using only the outline and landmarks. Use 63 mm between pupils for this isolated test. Coordinates past the far side of the nose often reflect a tracker prior. A strict profile has a strong yaw prior and weak weight on those landmarks in the second method. These are fitted angle estimates. No focal length or extrinsics are known.

| Intended bearing | Control yaw | Guarded yaw | Mean edge distance before / after | Silhouette overlap before / after |
| --- | ---: | ---: | ---: | ---: |
| Left profile | 62.9° | 86.6° | 2.46 / 1.96 mm | .9713 / .9775 |
| Right profile | −70.4° | −84.7° | 2.44 / 2.33 mm | .9714 / .9727 |

Rows from the crown to the measured chin with both outlines present contribute the distance between the outside edges. All pixels above the chin contribute to overlap. The median all-landmark residual actually **increased**, 3.40 to 10.1 mm and 5.77 to 10.57 mm respectively. This experiment favours contour fidelity at the expense of points that include invisible features. The two obliques calibrated at 25.2° and −41.1°. Upper-body shape, asymmetric projection and camera error are confounded. Check against the independent normal fields and unfamiliar angles before preferring a sculpt.

## First volume comparison

Local Metal TRELLIS.2, 512 grid, seed 842, CPU dual-grid decode. The complete foreground RGB goes to the model. Only the background is removed. No marks or seams are vetoed. The output includes whatever clothing, implicit accessories or geometry errors the model predicts. These are the [local extractor](../91-ovoxel/README.md) results, without upstream GPU cleanup.

| Plate | Vertices | Triangles | Open edges | Edges shared by over two faces | Structure / shape / decode, seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| bonded | 281,302 | 607,674 | 11,802 | 36,510 | 174.88 / 50.92 / 25.04 |
| settle | 268,701 | 589,474 | 12,250 | 49,262 | 166.68 / 44.34 / 17.57 |
| skinfilm | 263,037 | 553,372 | 11,701 | 27,711 | 166.38 / 44.37 / 17.93 |

The first result had a ponytail behind a bare scalp. Inspect `.cache/take100/review/falseprior.jpg`. The next two views had different hip contours, extra volumes at the sides of the waist and uncertain hands. None can replace the rig. The broad placement of a feature remains a testable hypothesis in the calibrated cameras. Cost is local only. Single CPU/MPS batch with stages separated by process, approximately 12 min including load and review. Use `--reuse` for identical foreground images after establishing a lock. It checks every input and output digest back to the source before copying the stages. It never replaces the final receipt.

The full-figure side control `originalright` extended both arms behind the torso. Its 321 mm automatic reading ran through the arm and is invalid. The single-subject ellipsoid guide for `nhigh` did not raise the camera. The two-subject version `phigh` using an oblique starting photo did. It changes both prompt and source so we cannot separate their effects. The backless adhesive edit removed the blue horizontal line across the shoulder blades. A single frontal photo was insufficient guidance to preserve this change in every other angle.

## Background and close-up checks

The archived foreground routine expands around blue. In this application it admitted a grey strip of wall next to the hips. Compare `review/errantoutline.jpg`. Use the source-resolution person outline from `harness.observe`, sampled at the 682 × 1023 measured camera grid. Pin the source outline and its receipt. Keep both versions of the solids. The full RGB is measured from the unmodified photo. This changes only the background separation for camera contours and TRELLIS.2, with no garment selection. The old colour-based routine is available for reproducing the control.

The close-up hypothesis is that individual native windows from the same high-resolution frame are a stronger identity and anatomy anchor than an unconstrained edit. Keep the 864–950 px inputs as the baseline. Request 2048 px H3 supplements using each exact window, with no hand-drawn adjustments. Measure correspondence by quarter-size optical flow before looking at higher frequencies. Require a consistent forward/backward mapping within a pixel and displacements below 24 source pixels for an interior sample. Use the actual subject outline for these statistics. Lens scale is approximate, using full image height and a 1.71 m adult. Report projected motion in the image plane, **not** depth or true anatomical error.

| Trial | Interior consistent | Median / p90 projected shift in mm | Fine / mid / broad contrast correlation after coarse alignment |
|---|---:|---:|---:|
| Right hand | 98.2% | 0.29 / 0.55 | .833 / .968 / .994 |
| Right knee | 98.9% | 0.12 / 0.75 | .194 / .654 / .950 |
| Right foot, named | 36.2% | 4.44 / 32.51 | .009 / .039 / .122 |
| Right foot, restore the photo | 99.9% | 0.18 / 0.56 | .628 / .932 / .986 |

The first foot reversed laterality, raised the heel and dropped the partly visible neighbouring foot. Reject it. Asking H3 to retain both contacts, the partial foot at the image boundary and every toe position fixed the composition in this case. Multiple wording changes and one comparison do not isolate the cause. The hand preserved the lines best. The knee edit exaggerated small-scale folds even with a very stable contour. None of this establishes exact pore recovery. See `review/allparts.jpg` and `review/regions2.jpg`.

## Replay

```sh
export THRUM_OFFLINE=1 THRUM_SCULPT_SET=nessa HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/pipeline"
p=.venv/bin/python
s=proof/100-cast
$p $s/close_check.py bonded allparts handR=extrahandr kneeR=extrakneer footR=extrafootr
$p $s/close_check.py bonded regions2 handR=extrahandr kneeR=extrakneer footR=plantfootr
$p $s/lens_check.py marksblind --control
$p $s/lens_check.py marksguard
$p $s/earlyvolume.py --legacy bonded settle skinfilm
$p $s/earlyvolume.py bonded settle skinfilm
$p $s/earlyvolume.py --head clear actsmile actsad
$p -m unittest discover -s tests -p 'test_cast*.py'
```

Review the two JPEGs and metrics in `.cache/take100/review` and each `runs/<plate>/solid/<part>512/audit.jpg` in `.cache/take100`. The corrected control is in `runs/<plate>/person/solid/body512`. Portrait fusion uses the full study environment and requires the private lock. The initial local head pass hit a same-name import collision between two sheet modules. Explicit path order resolved it before any sampling.
