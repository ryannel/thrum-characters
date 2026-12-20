# 66 · Fitting a MakeHuman head without Tripo

**Keep the turnaround. Test a direct MakeHuman fit for the body.** Across five faces, adding a side outline to the front depth and normal maps halved the mean discrepancy with the opposite outline. The two sides are so similar that this measures agreement with a generated sheet. It cannot establish 3D accuracy or portrait likeness.

[Probe](probe.py) · [Isolated replay](check.py) · [Measurements](report.json) · [Full character plan](../../docs/full-character.md)

![Face profiles from five offline fits compared with the opposite outline and the existing export](profiles.png)

The horizontal line marks the eye level. Each curve shows the most forward point at each height. The dark line is the opposite profile from the original turnaround. Orange uses both frontal maps. Teal adds one side outline. Purple is the existing neutral export, which follows the full production process. The chart omits the single-map and single-profile variants to keep the curves legible.

## What changed

Mean absolute difference in forward projection, in model millimetres. Lower means closer to the opposite generated outline. Every trial starts from the same recipe and frontal landmark fit for that person. The last column compares the original left and right outlines after reflection and alignment.

| Person | Template | Depth | Normals | Both maps | Side only | Maps + side | Existing export | Side pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | 3.77 | 2.85 | 4.07 | 2.91 | 1.66 | 1.81 | 1.73 | 0.64 |
| Arun | 9.33 | 6.27 | 9.91 | 7.42 | 1.93 | 3.56 | 3.08 | 1.16 |
| Ivar | 3.69 | 3.03 | 3.74 | 2.99 | 1.64 | 1.81 | 3.79 | 0.80 |
| Mara | 2.53 | 2.33 | 3.27 | 1.84 | 1.14 | 1.33 | 1.94 | 0.31 |
| Ren | 5.80 | 7.61 | 5.15 | 5.76 | 1.78 | 1.95 | 3.27 | 0.14 |
| **Equal-person mean** | **5.02** | **4.42** | **5.23** | **4.18** | **1.63** | **2.09** | **2.76** | **0.61** |

* Depth alone improved four faces and worsened Ren. Frontal normals alone worsened four. The current weighting favours local slope agreement even where the sheet disagrees. Test normals on local relief under moving light before deciding their value.
* Side alone beat maps plus side on this metric for every person. This is a strong reason to fit broad dimensions first and to test how much each map can change them. The mirrored profiles differ by just 0.14 mm for Ren. Good scores can come from matching duplicated information.
* With maps and one side, Orla and Arun scored worse than the existing exports. Ivar, Mara and Ren scored better. All the existing head sculpts had access to both sides. The production files also include later adjustments and use a different eye reference. This comparison cannot isolate the effect of removing Studio.
* The shape at the lips remains visibly wrong on several curves. Arun's [opposite view](../../sources/arun/east.jpg) includes projecting brows, moustache and beard. An unmasked outline rewards fitting hair as skin. Isolate those areas before using this for production.
* No tested relief change turned a subdivided triangle normal by more than 90° relative to the anchored baseline. This narrow check says nothing about initial anchoring errors, self-intersections, animation, or texture quality.

## Method and isolation

1. Use the HM08 recipe, cached frontal landmarks and the existing landmark correspondences to adjust the template in the image plane. Retain its initial depth. The mask, depth, normals and original turnaround use the frontal image as their only reference. Verify the SHA-256 chain from that frame to those four files.
2. Use [the existing surface equations](../../pipeline/multifit.py) for visibility, signs, depth scale and robust weighting. Substitute a smooth forward displacement over the cage. A single linear solve changes depth only, with fixed cameras, a fixed regularizer and the same basis on every face. The optional profile term fits the current outermost points to the west silhouette with a free constant offset. Recompute the actual envelope after deformation.
3. Scale both sheet panels by the frontal panel's pupil spacing, with the recipe's 62.5 mm assumption for these five. Register the vertical origin at eye level and remove a constant horizontal translation using each forehead. Measure the forward edge every model millimetre from eye level to 90% of the eye-to-chin interval. No scale or rotation was optimized on the east profile. Shape above the eye and the underside of the chin are outside this metric.
4. Keep east out of all candidate solves. Both panels come from the same generation. No independent three-quarter capture was available for this comparison. The production comparison reads the neutral Face primitive and normalizes it by the centres of the two eye meshes. The fit itself never reads it.
5. The isolation check copies the code to a temporary project and exposes the MakeHuman data, recipe, two cached landmark files, front image and four original observations with receipts. It splits the sheet again. No Studio exports, fitted identities, guided captures, shared motion estimate, or finished GLBs are supplied. All recorded metrics other than the optional export comparison matched on replay.

## What has to replace Studio

| Current dependency | Candidate replacement | Main risk or test |
| --- | --- | --- |
| [Head registration](../../pipeline/conform.py) and [camera framing](../../pipeline/cameras.py) | Fit the whole HM08 cage to silhouettes, landmarks and per-view fields. Establish the camera frame from the rig and observed scale. | Keep an oblique angle independent. Check skull depth, ear attachment, muzzle, neck and jaw from above and below. |
| [Additional reference views](../../pipeline/fit_capture.py) | Render guides from the first local fit. Keep independently generated observations for evaluation. | Existing guided views can reproduce the Studio shape. A new guide can repeat its own errors too. |
| [Skin fusion](../../pipeline/skin.py) and [beard projection](../../pipeline/beard_surface.py) | Project high-resolution colour directly from accepted cameras onto the same UVs. Track visibility and missing coverage. | Losing the second texture source risks blurred ear recesses, missed under-jaw detail, stretched beard and seams. Check flat colour and moving lights. |
| [Scalp scale](../../pipeline/hair_fit.py) and [hair volume](../../pipeline/hair_volume.py) | Measure the fitted skull. Intersect isolated hair silhouettes to bound the style, refine with hair depth and normals and run the local groom. | Side outlines cannot resolve gaps and concavities. Test Orla's part and curl mass and Arun's nape and ear clearance. Turning off the volume alone still reads the head sculpt. |
| [Capture dependencies](../../pipeline/capture_set.py), caches and replay | Give the direct route its own input manifest and validation. Trace derived guides, masks, motion data and UV references back to their sources. | Existing publication checks still apply. Verify a clean build with no Studio files or credentials. |

## Next experiment

Use the approved full-length sheet for a silhouette-only HM08 fit first. Fit front, back and one profile. Separate arms, clothing, hair and torso. Keep one opposite profile as a consistency check. Test a known digital shape and reserve an independently generated three-quarter view for real evaluation. Use a separate close head pass and a shared neck-and-shoulders overlap. Compare depth, normals and both against that baseline only when corresponding body captures exist. Avoid inferring hidden tissue shape, joint placement or physics parameters from a single visible surface.

No paid jobs, body reconstructions, new character exports or publication changes were made. The [provider review](../../docs/provider-terms.md) still applies to retained inputs and to the existing cast.

## Reproduce from the project root

Requires the saved local observations and the project's Python environment with Matplotlib. The first command includes existing GLBs for comparison. Omit `--compare-export` and use a separate output directory for a run without them. The second command checks the recorded comparison.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/66-template-fit/probe.py orla arun ivar mara ren --compare-export --out proof/66-template-fit
THRUM_OFFLINE=1 .venv/bin/python proof/66-template-fit/check.py
```
