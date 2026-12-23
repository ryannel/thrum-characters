# 90 · Which parts of the surface should move the light?

A much sharper derivative can live on a deformable surface with substantially lower spatial resolution. Test that proposition before changing any cage points. This study changes only the normal texture. Open the unlit layers and the moving grey test separately. The geometric silhouette cannot improve here.

Use the study 87 master, the isolated study 80 137-clean colour and normal sheets, their verified camera transforms and study 84 frontal landmarks. No new API calls. Keep these private inputs and all derivatives outside git. Preserve the previous normal as a disconnected packed texture inside a new Blender file. Generated observations are correlated and have uncertain calibration. Neither the 62.5 mm eye gauge nor the normal directions are scans.

## Frozen development experiment

Mara, Ivar, Orla, Arun and Ren. Register only the front using 158 common landmarks and a smooth thin-plate displacement on a 0.20 mm grid. Gate the silhouette, occluded regions, eyelids and lip opening. Compare a 3.8 / .77 mm screened integration, a 6.5 mm screened integral of the residual slopes over the subdivided surface, and a 72% directional blend on eligible samples. No per-person settings. Measure mean angular error and p95 on identical supported pixels in each independently registered oblique normal image. Rotate each target into the frontal frame with the earlier camera. The two obliques are unused for fitting. Registration quality and the generator's own consistency affect this metric.

All ten development views prefer the directional blend. Equal-weight means in degrees were 17.51 on the untextured cage, 16.92 for height, 15.08 for residual height and 10.25 for direction. Clipping the low band also leaves visible plateaus on Ivar. Freeze direction before Sanaa and Lev. Transfer the change to the actual position, normal, UV, tangent and handedness streams from the study 87 glTF and preserve 58% of its fine slope in the projected region. A depth gate avoids projecting a nose onto the cheek. Clamp the tangent-space forward contribution to at least .54 before normalization.

Reload the new GLB, extract the embedded image, reconstruct the shading normals and measure on the same supported grid. Require identical positions, directions, handedness, UVs and triangle order. Blender changed four tangent values by one 1e-4 quantum on Mara, so allow 2e-4 absolute component tolerance for the tangent alone. The reloaded study 87 control scores 17.50° and this export scores 10.23° over the same ten views. Baking and Blender publishing on the local Mac took about 1.3 and 4.3 seconds per subject. Review found useful brow furrows, creases and scar relief on Ivar, a conspicuously carved philtrum on Mara and Orla, painted beard detail on Arun and lines frozen through expressions on all. Cost $0.

## Replay from the repository root in bash

```sh
export THRUM_OFFLINE=1
people="mara ivar orla arun ren"
# Repeat with people="sanaa lev" after freezing
s=proof/90-relief
.venv/bin/python $s/check.py
.venv/bin/python $s/observe.py $people
.venv/bin/python $s/score.py $people
.venv/bin/python $s/relief_map.py $people
.venv/bin/python $s/pack.py $people
STUDY=90 node proof/84-take/check.mjs $people
.venv/bin/python $s/audit.py $people
.venv/bin/python $s/view.py  # separate terminal, loopback only
.venv/bin/python $s/review.py $people
```

Open [the viewer](http://127.0.0.1:5290/?person=ivar&asset=relief&room&detail&clay) or look under .cache/relief90/NAME at observed.jpg, direction.jpg and hero-relief.jpg. Use asset=hero for the prior export. Omit detail in clay mode to check actual geometry. Compare reloaded.json to angles.json and check both contact clips in audit.json.
