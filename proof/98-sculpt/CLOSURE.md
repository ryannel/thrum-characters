# Closing lids, opening the jaw and fitting the nostrils

24 December 2026. All tests are on the selected E body. The jaw, globes, dentition, topology and camera calibration stay fixed. All lengths below are millimetres. New private master at `.cache/sculpt98/E/contour4/Orla-E.blend`.

## Why this iteration

A lid that obscures the eye in the front projection can still leave a strip visible from below or crush the skin in the crease. A smooth subdivided blink can hide an intersecting editable cage. The jaw was a separate case where improving the neck changed the space available for motion. I measured both the coarse controls and actual Blender subdivision during the movement.

- Fit the vestibule opening, return wall and recessed cap from six calibrated images in the [regional build](REGIONAL.md). Search 122 proposals against dark troughs using a cosine-weighted hemisphere proxy with 18 directions. Recheck with 40 directions, reject crossings and triangles below the orientation floor of 0.302. The objective dropped from 0.522 to 0.247 in 19.52 s. The largest displacement was 6.31 mm, mostly out of sight. See `ventricle/review.jpg` and the relit `review/ridge-01.jpg`. The cavity now reads more deeply. The narrow profile still differs. Several search bounds are active and shadows alone cannot determine the inside of a nose.
- For each eyelid, optimize relative to the old motion with a penalty on local stretches, curvature changes, globe tangency, and separation across the rim and inner lining. The screen-space envelope samples the subdivision limit from several directions. A last minimum-change solve constrains the cage along both diagonals during the second half of closure. This preserves the open shape. See `pipeline/harness/lid_motion.py`.
- The gentle first pass (`plate3`) lowered worst stretch from 4.968 to 2.389 but left 0.469 mm² visible in front. `plate6` blocked the frontal view with 1.81 mm² still visible from below at level 3. `plate16` blocked all sampled views but kept two cage crossings in the inner right corner. `plate17` adjusted the left and right by at most 0.057 and 0.327 mm. At level 2 the stretch range went from 0.030–4.968 to 0.175–1.780. Even now the extreme minimum reaches 0.121 at level 4. The shallow angle, small folded areas and hidden lining deserve further inspection.
- In the blink isolation test there were zero detected crossings in the eye region across 25 samples at level 0, nine at each of levels 1–3 and seven at level 4. No globe visible at closure in the fourteen sampled eye views per level at 25 pixels/mm. See `plate17/lids4.jpg` and `plate17/lids4.json`. The checks sample finite frames and directions.
- Repeating the blink recipe on the current body (`orbit4`) revealed three failures in 64 exercises at level 2. The jaw at full travel compressed the throat near the centreline. A local fit around the submental landmarks constrains stretch at the cage, the first two refinements and the limit. It changes 89 control displacements by up to 2.817 mm while retaining jaw bone motion. The revised `contour4` passes 64/64 exercises at each level 0 through 3. Separate 145-frame sweeps found no collisions at level 1 or 2 (39.15 and 115.09 s). I reviewed the reloaded performances, orbital turns and moving light. Independent control combinations, likeness under new expressions and cross-person transfer remain open.

## Offline replay

Use the [study environment](README.md) with `PYTHONPATH=pipeline`. In the following block `study` invokes `.venv/bin/python` from the repository root. Start with `united` and keep the original private folders intact. Use new labels to change parameters.

```sh
study() { local script="$1"; shift; .venv/bin/python "proof/98-sculpt/$script.py" "$@"; }
study cartilage --label ventricle --search 122
study patch_stack --label atrium --patch ventricle --key estimate --index trial
study eyelids --source atrium --label orbit4Lid --publish orbit4Skin --rounds 12 --floor .56 --ceiling 1.42 --steps 180 --match .055 --pin .039 --edge .04 --raise_mm 1.26 --overlap .18 --seal 3.2 --arc .6 --contact .035 --hardness 280 --dense 1.6 --fan 14.5 --turn 1.10 --slip 0 --envelope .024 --spread .16
study eyelids --source atrium --label contour4Lid --publish contour4Skin --reuse orbit4Lid --guard .024 --throat .54
study master --source contour4Skin --label contour4Raw --levels 4 --sigma 30 --correctives 95 --strain 38
study order --source contour4Raw --label contour4RawCage
study fold_layer --source contour4Skin --label contour4 --master contour4RawCage --observed peaks --resolution .9 --gain .82 --response 1.24
for i in 0 1 2 3; do study perform --label contour4 --level "$i" --full; done
for i in 1 2; do study sweep --label contour4 --level "$i"; done
study inspect_master --label contour4 --level 2 --movie
study salon --label contour4 --height 1030
```

For the isolated comparison, use `--source indicated --label plate16` with the first eyelid options, then `study eyelids --label plate17 --reuse plate16 --guard .024`. Compare with `study eyelids --review indicated plate17 --level 4 --phases 7 --tag check`. The private `closure.json` in each trial also lists inputs, optimizer configuration and diagnostics.

Offline CPU work. No new paid calls, downloads or rentals. Parent stack patch 3.96 s, lid solve 41.67 s, guard and jaw 3.40 s, movie 63.99 s. Nine unit checks for fitted closure and cavity helpers pass.
