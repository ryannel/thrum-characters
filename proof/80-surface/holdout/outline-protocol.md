# Cross-view outlines before meshing

This development check uses the original sheet masks from the private viewer. Every camera is fixed across all surfaces in a comparison. Never register the references to the candidate.

* Fit one rigid pose and global image scale per camera. The front fixes both. Keep the depth scale and physical units in the same gauge for the first experiment. Never use a candidate mesh, fitted vertex IDs or a character label in this fit.
* For each boundary sample, find its best position along its own ray using only other silhouettes. Minimize its worst spill. The [probe](../outline_probe.py) reports both a sampled search and [bounds from whole pixel squares](../ray_support.py). These are different tests. Only the latter can certify an empty interval for the original pixel centre in the current camera model. Frame edges and disagreements about where to cut the neck count.
* Use Lev and Arun for development. Keep the other five out of camera parameter selection. They have been seen in prior work and are regression cases. None is a new human holdout.
* Report fresh contour measurements at the same coordinates before and after each camera fit. Additional contour samples share masks with the training samples. Check spatial blocks of interior depth and normal evidence left out of the incremental adjustment, including gained and lost overlap. If this gets worse, do not claim a calibration win from a better silhouette.
* Test synthetic known cameras and shifted labels first. Keep both camera sets, both shape exports and the original evaluation frame if the camera experiment advances to a build. Hold pixel thresholds unchanged. Include both projections for each shape.

Baseline data are in [Lev](lev-bound161.csv) and [Arun](arun-bound161.csv). Columns beginning with “at” describe sampled spill at the recorded image scale in model mm. Rows named `emptyConvex` give counts of boundary rays for which even the outer convex supports have no common point. The cameras here are estimated and this says nothing unconditional about the real shape.

## Results of the alignment experiment

The camera experiments were run only on Lev and Arun. They are **not used in the sculpt recipe**. The first experiment minimized the measured spill of each contour ray into other views. This improved the outline count and worsened median depth agreement between the images in all 20 views. The second experiment retained the interior depth and normal terms, with a matched control that left out the extra contour constraint.

| Case and experiment | Empty convex intervals before → after | Cameras with smaller median depth error | Smaller median normal error | Interior matches gained less lost |
|---|---:|---:|---:|---:|
| [Arun, outlines](arun-witness163.csv) | 5,725 → 3,909 | 0/10 | 2/10 | −67 |
| [Arun, interior control](arun-control164.csv) | 5,725 → 5,532 | 7/10 | 6/10 | −49 |
| [Arun, joint](arun-joint164.csv) | 5,725 → 4,804 | 4/10 | 7/10 | +116 |
| [Lev, outlines](lev-witness163.csv) | 5,048 → 3,074 | 0/10 | 3/10 | −250 |
| [Lev, interior control](lev-control164.csv) | 5,048 → 4,875 | 7/10 | 8/10 | −73 |
| [Lev, joint](lev-joint164.csv) | 5,048 → 3,958 | 5/10 | 5/10 | −5 |

The corresponding JSON files contain the global camera changes and each receiver's original and adjusted errors. Matched samples use the same source coordinate in the two calibrations. Changes in visibility and overlap are reported separately. These tests are on source images, before evaluation of any candidate surface. The outline-only run holds the depth origin fixed. The second experiment allows one depth origin change per non-front sensor in both arms. Lev's joint fit increased the underside median depth error by 1.12 model mm and the front 95th percentile by 3.77 model mm. The outline must be checked together with the actual interior signals.

```sh
export THRUM_OFFLINE=1
.venv/bin/python -m unittest tests/test_surface_outline_probe.py tests/test_surface_outline_fit.py tests/test_surface_ray_support.py
# Substitute arun and refine96-10 to repeat on the other case.
.venv/bin/python proof/80-surface/camera_witness.py lev joint129-10 --out .cache/surface80/lev-outline
.venv/bin/python proof/80-surface/camera_witness.py lev joint129-10 --options '{"cross":true,"witness":0}' --out .cache/surface80/lev-control
.venv/bin/python proof/80-surface/camera_witness.py lev joint129-10 --options '{"cross":true}' --out .cache/surface80/lev-joint
```


## Turntable axis check

The eight level cameras might differ mainly by rotation around a shared axis. For a level camera with rotation R, the matrix R R₀ᵀ should preserve one common unit vector in the first camera frame. I tested a vertical axis and the least-squares axis from all level views. The pole views stay in the depth check and take no part in the axis constraint. This experiment imposed no individual yaw values, never looked at a mesh and changed no production cameras. [Tests](../checks/runs/holdout/turntable-axis.txt) cover irregular azimuths, a tilted axis, a finite-difference derivative, invalid weights and exclusion of the high and low sensors.

The table reports the number of views out of ten where the median absolute depth error declined on the held-out spatial blocks, the mean change in those medians in model mm, the number with lower median angular error, the change in paired sample count, and the number of outline samples with an empty convex interval. Each candidate is compared with the same frozen calibration. The unadjusted empty counts were 5,725 for Arun and 5,048 for Lev.

| Input | Condition | Depth gains | Mean change | Normal gains | Net samples | Empty |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Arun | [Free](arun-control164.json) | 7 | −0.17 | 6 | −49 | 5,532 |
| Arun | [Vertical](arun-vertical182.json) | 1 | +0.59 | 3 | −178 | 5,688 |
| Arun | [Fitted axis](arun-axis182.json) | 1 | +0.28 | 5 | −107 | 5,695 |
| Lev | [Free](lev-control164.json) | 7 | −0.03 | 8 | −73 | 4,875 |
| Lev | [Vertical](lev-vertical182.json) | 2 | +0.08 | 2 | −190 | 5,039 |
| Lev | [Fitted axis](lev-axis182.json) | 1 | +0.27 | 8 | −47 | 4,990 |

Both axis fits lose overlap and make the depth medians worse on most views. This is specific to these images and calibration choices. The results do not establish that physical turntables are unsuitable for real cameras.

```sh
for subject in arun lev
do
  for axis in axis vertical
  do
    vertical=false
    if [ "$axis" = vertical ]; then vertical=true; fi
    THRUM_OFFLINE=1 .venv/bin/python proof/80-surface/camera_witness.py "$subject" joint160-10 \
      --options "{\"cross\":true,\"witness\":0,\"turntable\":{\"vertical\":$vertical}}" \
      --out "proof/80-surface/holdout/$subject-${axis}182"
  done
done
```

