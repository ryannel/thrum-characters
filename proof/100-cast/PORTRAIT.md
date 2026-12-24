# Nessa · retaining shape through a blink

24 December 2026. Working adult portrait `hero`, cleared portrait `clear`, body description and framing `oneturn`, frontal fitting camera `bonded`. Height is an assumed 1.71 m. See [camera setup](CAMERAS.md) and [sensor results](SENSORS.md). The working selection (`nessa_side.json`) uses six body views to fit, four for checking and separate portrait cameras. Front and side images come from a generative model and can disagree. A check view is not an unseen person.

## What changed

The same anatomical topology is fitted to the calibrated turn. Free 3D estimates and point fields are observations, each with its own likely bias. Preserve oral cavities, inner parts and controls by correspondence. Compare geometry in clay at the same focal length, at angles the frontal camera cannot see and in the animated master.

* The 512 TRELLIS.2 portrait did not materially improve the profile in the first two weighted trials (`front10`, `front30`). Raising resolution to 1024 produced 2,699,108 vertices and 5,398,082 faces with 28,239 boundary edges and 26,804 nonmanifold edges. The estimate has sharp artificial ridges. Keep it as a comparison only. The portrait solver uses zero weight on this volume.
* Two displaced ear impressions survived the fit. Compare the projected 3D normal field against local profile normal contrast, then move the connected area elastically. A 31 mm search clipped one match. Widening the search fixed it. The independent solution distorted the rim on one side. The paired solution shares the broad translation and reduces the influence of uncertain detail on the temple. It gives up some registration accuracy. The peak cage shift was 29.89 mm. The neutral cage and smoothed surface both checked clear.
* Fit the crease, globe and lid before opening the corners. The full corner proposal collapsed one patch to 13% of its signed area and intersected at level one. A late blink correction from the earlier character produced 31 new cage contacts. Solving closure before the corners, then applying 65% of the corner displacement, kept the lower lid in place through closure. The later nasal and lip relief pass retained a minimum signed area ratio of .751.
* At full downward left gaze, the new crease hit the eye. Find the first separating directions on the clear side of a control sweep, then solve for the smallest smooth edit to the control using the shared subdivision stencils. The left downward gaze had 97 candidate pairs across samples. The solver reduced that to zero, with peak control point movement of .2452 mm. The seven other gaze shapes were unchanged.

| Ear candidate | Left gap, mm | Right gap, mm | Left mean angular error | Right mean angular error |
| --- | ---: | ---: | ---: | ---: |
| Initial | 37.09 | 25.06 | 22.42° | 22.16° |
| Independent | 1.34 | .60 | 17.98° | 16.63° |
| Paired | 6.60 | 2.55 | 21.90° | 17.54° |

Gaps are apparent translations at the profile cameras. They are sensitive to image-to-image drift. The last row is a visual choice. Inspect `pairedCheck/ears.jpg`, `review/compare1.jpg`, `planes/read3.jpg` and `planescheck/details.png` beneath `.cache/sculpt98/nessa`. I see a better lip ridge and cheek fold. The brow is smooth, the inner corner is dark, the lateral eye reads too shallow and fine pores are missing in clay. There is no proof of pore recovery or identity transfer.

## Motion and timing

`sight` is a control for the portrait only. All 64 tested states cleared after reloading Blender at levels zero, one, two and three (7.77, 12.44, 26.62 and 67.51 seconds). The set includes combinations and individual channels. It does not cover the whole motion space. Ear fit took 2.54 s, expression transfer 6.18 s, lip and oral setup 3.43 s, closure training 35.17 s, final carving 6.40 s and gaze repair 4.61 s locally. No new rental. The **body** of that control had 86 intersection frames in 145 at level one. The raw runtime also deviated by up to 2.391 mm at sampled points. Do not select `sight` for release. Later changes, including deepening the nostrils, require the entire motion check again.

## Replay

From the repository root with the approved private input cache, local model files and registered volumes already present. The study lock for this comparison starts `86c9ccd1f35e`. `build100.py` prints the ordered commands by default. `--run` rebuilds derived artifacts in the selected private study. It refuses the historical E root. It does not submit requests or fetch dependencies.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 THRUM_SCULPT_SET=nessa
export PYTHONPATH="$PWD/pipeline:$PWD/proof/98-sculpt"
p=.venv/bin/python
s=proof/100-cast
$p $s/take100.py .cache/take100/nessa_side.json
$p $s/earlyvolume.py --reuse bonded
$p $s/earlyvolume.py --head --reuse clear
$p $s/build100.py base hands head lids check --subject nessa --run
$p -m unittest discover -s tests -p 'test_cast*.py'
```

For the ear alternatives, use the protected hand result and `aligned`. Execute the following commands after `head`. The images stay in the local study root.

```sh
u=proof/98-sculpt
$p $u/vector_head.py --label faceControl --source protected --lenses aligned --weight 0 --steps 11 --levels 2
$p $s/ears100.py --label auricle2
$p $u/vector_head.py --label concha2 --source protected --lenses auricle2 --weight 0 --steps 11 --levels 2
$p $s/ears100.py --label pairedCheck --compare faceControl concha2 concha3
```
