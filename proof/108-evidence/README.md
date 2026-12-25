# Conditional evidence for character changes

25 December 2026. **Moving the skin explains most of the new profile error.** On the left open vowel the outline error on the earlier rig was 2.20 mm. Swapping in the new rigid arches alone gave 2.16 mm, the tongue alone 2.20 mm, and the skin alone 4.48 mm. The assembled rig measured 4.61 mm. This comparison uses the [same five actions](../107-occlusion/RESPONSE.md), their original 21 registered images and one development actor, Nessa. The results locate a cause of the **change**. They cannot establish the true jaw angle, the correct dental shape or the consistency of the photographs.

[Previous smile comparison](http://127.0.0.1:5301/?study=pairedarch1&case=smile%2Fleft) · [Profile traces](../../.cache/review108/change1/traces.jpg) · [Causal swap report](../../.cache/review108/cause2/local.json)

## Control the measurement before fitting another shape

1. Reopen each Blender file and evaluate it at subdivision two. Freeze every ray to the neutral C7 camera and the original image grid. No mouth-specific alignment is allowed. Project the first visible surface and its material, including both dental arches, gum, skin and tongue. Preserve the articulated neutral and posed silhouette. Measurements in millimetres are in the fitted projection at 0.16 mm per sample. They do not measure physical accuracy on a person.
2. Keep the plausible reference support fixed across the two renders. Given an inner and outer support, [paired_evidence.py](../../pipeline/inspection/paired_evidence.py) finds the **exact range** of the change in Dice over all shared reference masks consistent with the bounds. For each optional pixel count, the two denominators are fixed. Taking the best and worst pixels in four before/after classes gives both extrema. Enumerate counts, including the empty-mask case. Five [tests](../../tests/test_paired_evidence.py) include brute force over all subsets on 90 random grids.
3. Require the whole interval to clear ±0.01 for a directional claim. Stable means the whole interval lies within tolerance. Withhold an empty core or an exclusion contradicted by a separate image cue. A likely improvement with an interval spanning both outcomes stays undecided. All conclusions remain conditional on calibration and image supports. Even two detectors can share a bias.
4. Compare the studio silhouette over the *same rows* on original rest and posed plates, independently of the lip annotations. Retain the upper, middle and lower bands, signed shift, motion and coverage. A contour can improve while the oral cavity gets worse.
5. For causal substitutions, project the movable patch with the same full surrounding mesh as the file. The first attempt omitted 2,651 rays through the rear lining of the frontal smile, giving only 0.933 opening agreement on an unchanged control. The corrected depth competition reproduces the parent regions exactly. On the changed rig the minimum agreements are 0.9998 for the opening, 0.9983 for the lip band and 0.9997 for enamel. The worst profile RMS difference is about 0.03 mm. Some hybrids intersect in hundreds of places. These are isolated interventions for diagnosis only. Always remeasure the assembled file.

## What was hidden by aggregate scores

Compared with `corneas2`, `occlude3` improved 19 opening, 18 lip-band and 16 enamel regions robustly. But the right turn of the open vowel lost 0.160 likely enamel Dice and 0.334 lower-tooth Dice. The left EE lost 0.113 upper-tooth Dice. The profile of the open vowel deteriorated even as the neutral at that bearing improved from 1.57 to 0.90 mm. Posed RMS went from 2.20 to 4.61 mm and error in movement from 2.78 to 5.10 mm. Smile profiles deteriorated from 2.03 to 2.64 mm on the left and 2.31 to 2.73 mm on the right. The next closure adjustment, `occlude4`, had stable paired region comparisons wherever measured.

On the **left AA** the independent colour cue disputed 25.22 mm² of missing enamel. Of this area 23.24 mm² also fell outside the likely opening and 3.66 mm² even lay outside its possible extent. Withhold disputed enamel and affected parent regions. This cue challenges the image annotation. It never paints in missing teeth. A zero against its four labelled pixels would misdiagnose the fit. Raw numbers from the existing viewer include these weak readings. Use the paired JSON for decisions.

## Offline replay

Start with [the pinned cast](../100-cast/README.md) and [the paired rig and camera study](../107-occlusion/CLOSURE.md). Use a clean study cache or new tags for every run. Do not regenerate any inputs or replace earlier studies. The projection files use `.cache/review108`. Geometry shared with the existing Blender installer uses `.cache/review107`.

```sh
export THRUM_OFFLINE=1 THRUM_SCULPT_SET=nessa HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/take84/mpl"
export PYTHONPATH=proof/108-evidence:proof/107-occlusion:proof/106-articulation:proof/105-eyes:proof/104-neutral:proof/103-mouth:proof/102-bearings:proof/101-alignment:proof/100-cast:proof/83-body:proof/98-sculpt:pipeline
s=proof/108-evidence
r=proof/107-occlusion
a=proof/101-alignment
b=proof/102-bearings
p=.venv/bin/python
$p -m unittest tests/test_paired_evidence.py
$p $s/screens108.py pixels1 corneas2 occlude3 occlude4
$p $s/bounds108.py change1 pixels1 corneas2 occlude3
$p $s/bounds108.py change2 pixels1 occlude3 occlude4
$p $s/local108.py cause1 --partial
$p $s/outside108.py back2
$p $s/outside108.py back1 --travel travel7
$p $s/outside108.py back0 --travel travel6
$p $s/local108.py cause2
```

41.56 s for projections, 7.4 and 5.4 s for paired comparisons, 5.8 s for the incomplete projection, about 34 s for the three surroundings, 6.73 s for the revised comparison. Local CPU and Blender. No new provider requests, rentals, licences or fees. All private development files stay local. Keep Sanaa and Lev reserved.
