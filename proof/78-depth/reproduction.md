# Running the private depth study

[Results](README.md) · [Controls](controls.md) · [Capture trials](experiments.md) · [Attempt ledger](attempts.json)

Run from the [repository root](../../README.md#install-the-tools) with the project environment, local MakeHuman assets, face landmark model and Node dependencies installed. The saved studies also require their private files. A fresh portrait uses no study-specific data. The standard [recipe](../../templates/recipe.json) supplies the body prior and pupil span. Supply a normal recipe with `--recipe file.json` to change those assumptions. All clay outputs are experimental. The existing publication path and its checks are separate.

## A new portrait

Start with an upright frontal image showing both eyes. Choose a new identifier. This command is free and prints the exact prompts, source hash, destination and planned requests. Omitting the stage flag also plans.

```sh
.venv/bin/python thrum.py depth example /path/to/portrait.png --plan
```

With a configured Gemini credential, the next command requests **one paid sheet**. No other image conditions that sheet. It runs the local lighting, separation, identity and pose checks.

```sh
.venv/bin/python thrum.py depth example /path/to/portrait.png --sheet
```

Inspect the printed `preview.jpg` and `review.json`. Check the same person, expression, pigment and detail through the turn, eight distinct headings, scalp to occiput and chin to throat. Check for cropping, head articulation, repeated cells, shadows and scale changes. A visually unacceptable result ends the attempt. A failed automatic review blocks field requests. The local `--review` stage can repeat the checks. Only after approving the actual pixels, replace REVIEW_SHA256 below with the printed digest. This requests **two paid maps**, each conditioned only on the approved colour sheet. The submitter records each request before transport. It refuses to resend an ambiguous request or silently change its input.

```sh
.venv/bin/python thrum.py depth example /path/to/portrait.png --maps REVIEW_SHA256
THRUM_OFFLINE=1 .venv/bin/python thrum.py depth example /path/to/portrait.png --check-rays
THRUM_OFFLINE=1 .venv/bin/python thrum.py depth example /path/to/portrait.png --offline --evidence
THRUM_OFFLINE=1 .venv/bin/python thrum.py depth example /path/to/portrait.png --offline --evidence --views 4
```

The [workflow](../../pipeline/turnaround/workflow.py) prints the paths below `.cache/depth/<id>/<portrait hash>/experiments/<run hash>/<views>/`. The unmodified fit, cage and score stay beside `checked/clay.glb` and `checked/score.json`. The checked model has a separate eye clearance pass. `--evidence` also saves the matched reference and clay, native depth and signed errors for each camera under `checked/evidence/`. Look in `support/index.json` for independent matches and disagreements at native resolution. The optional evidence groups in each score file share the same source masks. The model can be inspected even when the four independent depth and relief checks fail. A completed export alone certifies no likeness.

* `--check-rays` is a separate optional local stage. It registers the cameras and tests [the unfilled silhouettes](cells.md) without a range fit or an export. Open the printed `preview.jpg` and `index.json` in the private `checks` directory. Each camera also has a native PNG and an NPZ with masks, per-ray decisions and the depths of possible points. A point satisfying the silhouettes can still be occluded or inconsistent with a different measurement. The test assumes a common frame and is sensitive to different neck crops. Nothing is excluded from subsequent evaluation.
* `--views 4` fits the main cameras and evaluates all ten. The default uses all ten. Both use the same calibration and evaluation rays. During `--check-rays` the same option limits the witness masks.
* `--balance` also fits [outlines, depth and relief](profiles.md) jointly on a separate `balanced/clay.glb`. This offline option preserves the checked GLB, writes its own scores and honours `--evidence` for both. The results are mixed on held-out portrait depth.
* `--visibility` adds a [visibility-aware fit](peers.md) at `visibility/clay.glb`, with its own scores and optional previews. With four views, only the four main cameras supply support votes, even when the remaining six are scored.
* `--relief` adds a [directional relief fit](directional.md) at `relief/clay.glb`. This is optional. Its local and fine scores improve on all 16 main-camera comparisons. It attenuates some [controlled changes](response.md). Each optional fit starts independently from the checked surface and keeps its own score and evidence files.
* `--unlit` selects the earlier unlit wording in its own directory. After a lighting rejection, `--metered` derives a separate exposure-balanced input from this portrait. Optional `--meter-mask labels.png` uses existing registered labels of that portrait for exposure only. Keep the same selection for plan, sheet, review, maps and offline solve. Each extra sheet attempt is a separate paid decision. The [meter check](checks/meter.txt) reproduces the earlier conditioning offline.
* `--expanded` selects finer depth codes on the initial map request. It cannot replace a cached standard map. The ordinary range was more repeatable on the duplicate Orla requests.
* `--atlas DIR` and optional `--fields DIR` import a verified existing plate and its maps offline. `--portrait-fields DIR` optionally adds the original registered close depth and normals, mask and landmarks. The close source must match the chosen portrait. This option is unnecessary for a new subject.

## Offline command checks

The first two runs use the stock recipe under fresh identifiers. The third uses a separately stored approved atlas and high-resolution portrait observations. These commands require the local study assets and make no provider requests.

```sh
export THRUM_OFFLINE=1
export MPLCONFIGDIR="$PWD/.cache/mpl"
source .venv/bin/activate
study=proof/78-depth
python thrum.py depth evidence sources/orla/front.png --offline --evidence \
  --atlas .cache/depth78/captures/orbit/orla
python thrum.py depth coupled sources/orla/front.png --offline --evidence --balance \
  --atlas .cache/depth78/captures/orbit/orla
python thrum.py depth arun sources/arun/front.png --recipe sources/arun/recipe.json \
  --offline --atlas proof/76-coverage/balanced/arun \
  --fields .cache/depth78/captures/balanced/arun --portrait-fields sources/arun
```

The [stock command](checks/evidence.txt) reproduces both original GLBs and all ten [native evidence arrays](checks/evidence-check.txt). The [supplemented run](checks/high-resolution.txt) reproduces all 11 scores, positions, weights and rig. The only byte differences on the checked export are [27 eye-normal components](checks/cli-check.txt) within 2.1 × 10⁻¹⁵ of their originals. See the [actual Orla](checks/cli-orla.txt) and [Arun](checks/cli-arun.txt) outputs for the two sheet-only runs. The stock replay checks the command and recipe under an unlisted name. It does not test a third identity.

The [optional run](checks/coupled.txt) reproduced all three GLBs byte for byte. The [comparison](checks/coupled-check.txt) also checks ten native renders, source masks, depth and signed errors. With the saved outputs in place use `python "$study/cli_check.py" --packed --full --evidence --balance`.

The following command exercises the outline and visibility fits and the native support report together.

```sh
python thrum.py depth visibility sources/orla/front.png --offline --evidence --balance --visibility \
  --atlas .cache/depth78/captures/orbit/orla
python "$study/replay_adapter.py" standalone
```

For the [four-view control](checks/quadrant.txt) the only witnesses for fitting and source support are front, left, rear and right. Its [independent check](checks/quadrant-check.txt) reproduced both GLBs, all ten scores and every diagnostic array on the native cameras, including the six omitted from fitting.

```sh
python thrum.py depth quadrant sources/orla/front.png --offline --evidence --views 4 \
  --atlas .cache/depth78/captures/orbit/orla
python "$study/quadrant.py"
```

The [combined command](checks/standalone.txt) reproduced all four Orla GLBs byte for byte. The [comparison](checks/standalone-check.txt) also reproduced the native votes and all ten camera measurements for each checked candidate. The integrated visibility fit matched the [saved Orla](checks/adapter-orla.txt) and [both Arun](checks/adapter-arun.txt) exports exactly. The [support tests](checks/peer-tests.txt) put a false depth in one oblique. Its contradiction appears in the ten-view vote and stays out of the four-view vote. Both runs still report the oblique.

The [complete offline run](checks/directional.txt) includes directional relief. It [reproduced all five exports](checks/directional-check.txt) byte for byte, plus the 40 native evidence archives for the four models with clearance checks.

```sh
python thrum.py depth directional sources/orla/front.png --offline --evidence --balance --visibility --relief \
  --atlas .cache/depth78/captures/orbit/orla
python "$study/replay_adapter.py" directional
python "$study/portrait_check.py" sources/mara/front.png
```

The [third portrait check](checks/third.txt) copies a different person's image to an empty directory under a new filename. It exercises the plan, standard recipe, landmark detection, jaw confidence and template setup without a character record. This check stops before requesting a turnaround. It tests input independence and provides no evidence of a third likeness.

The following optional commands run the silhouette test before any range fit. Each uses local files. The last two commands compare every native class and region count against the independent interval study. They require the records from [the outline experiments](#depth-calibration-and-silhouette-conflicts) below. Save the command output so the checker can find the private results.

```sh
python thrum.py depth raytest sources/orla/front.png --check-rays \
  --atlas .cache/depth78/captures/orbit/orla > "$study/checks/raytest.txt"
python thrum.py depth raytest sources/orla/front.png --check-rays --views 4 \
  --atlas .cache/depth78/captures/orbit/orla > "$study/checks/raytest-four.txt"
python thrum.py depth raytestb sources/arun/front.png --check-rays \
  --recipe sources/arun/recipe.json --atlas proof/76-coverage/balanced/arun \
  --fields .cache/depth78/captures/balanced/arun --portrait-fields sources/arun \
  > "$study/checks/raytest-close.txt"
python "$study/cells_readback.py" raytest.txt/orla/direct/all
python "$study/cells_readback.py" raytest-four.txt/orla/direct/main raytest-close.txt/arun/alternative/all
```

The [ten-view replay](checks/raytest-verified.txt) tests 31,240,572 centres. The [four-view and supplemented replays](checks/raytest-other.txt) check the same Orla pixels again and 30,112,662 on Arun. See the [Orla sheet](orla/ray-check.jpg) and [Arun sheet plus portrait](arun/ray-check.jpg).

## Small checks and clean geometry

Use the offline shell settings above. The smallest regression reads a saved numerical strip. The synthetic and body runs generate their own observations. They do not consume the portrait captures. The head and body controls need local MakeHuman assets.

```sh
python -m unittest tests.test_depth_study tests.test_depth_fusion tests.test_depth_capture tests.test_eye_clearance tests.test_depth_balance tests.test_depth_peers tests.test_depth_chords tests.test_depth_outline tests.test_depth_epipolar tests.test_depth_visual_hull tests.test_depth_intervals tests.test_depth_crossings tests.test_depth_rim
python "$study/control.py"
python "$study/hm08.py"
python "$study/free.py"
python "$study/free.py" --bounded
python "$study/body.py"
python "$study/transfer.py"
python "$study/body_recovery.py"
python "$study/bias.py"
```

See the [focused suite](checks/core-tests.txt). The unbounded independent-cage case deliberately retains its [failed result](checks/free.txt). Compare the [bounded case](checks/bounded.txt), [ordinary controls](checks/control.txt), [subdivided head](checks/hm-head.txt), [body](checks/body.txt), [bounded transfer](checks/transfer.txt), [body precision](checks/body-measured.txt) and [prior bias](checks/bias.txt).

## Replaying both saved studies

The remaining work uses the private inputs described by the two study 75 manifests, [cases.json](cases.json) and [attempts.json](attempts.json). Raw captures, registered arrays, MakeHuman assets and GLBs stay local. The study directory includes about 34 GiB of ignored native ray archives on this machine. The private cache uses additional space. Numeric summaries, review plates and hashes are available without starting the viewer.

**To verify the existing results without rebuilding**, use the next commands. The first checks the sealed code, observations and presentation assets. The second checks the scorecards and renders the archived depth from the GLBs again. The third reruns the repository glTF validator against the recorded export list.

```sh
python "$study/integrity.py" --delivery
python "$study/integrity.py" --render
python "$study/revalidate.py"
```

For a rebuild, work in a separate study copy if preserving the current derived files. Use the existing design seals. Rerunning the analysis writes derived results. It never requires a capture retry. Start with one fit using `python "$study/experiment.py" orla/ten` once the input sets exist. A complete replay involves many isolated fits, native field comparisons and motion checks.

### Original objective and registration

```sh
for person in orla arun
do
  python "$study/trace.py" "$person"
  python "$study/trace.py" "$person" --no-depth
done
sets=(orla/saved orla/direct orla/solo orla/alternative orla/same orla/repeat arun/saved arun/direct arun/solo arun/alternative)
for job in "${sets[@]}"
do
  python "$study/data.py" "$job"
  python "$study/fields.py" "$job"
  python "$study/support.py" "$job"
done
python "$study/failure.py" orla arun
python "$study/noise.py"
python "$study/experiment.py"
```

Use Bash or Zsh for these loops. The last two commands reproduce [the noise calculation](checks/noise-replay.txt) and verify the [original experiment seal](frozen.json). Missing or changed evidence stops the comparison. The four direction fit uses a shared frontal vote when both the sheet and close portrait exist. The remaining six cameras never enter its scaffold or updates.

### Solve and score

```sh
python "$study/experiment.py" orla arun
python "$study/compare.py" --fresh orla arun
python "$study/inserts.py" orla arun
python "$study/compare.py" --fresh --checked orla arun
python "$study/motion.py"
for person in orla arun
do
  for method in legacy disabled off four ten
  do
    python "$study/intervention.py" "$person/$method"
  done
done
```

See the [original Orla trace](checks/trace-orla.txt), [Arun trace](checks/trace-arun.txt), [Orla fits](checks/fits-orla.txt), [Arun fits](checks/fits-arun.txt), [base scores](checks/all-scores.txt), [depth changes](checks/interventions.txt), [clearance](checks/inserts.txt), [rescoring](checks/inserts-scores.txt) and [motion sweeps](checks/sweeps.txt).

### Capture comparisons and further tests

The following commands use already submitted observations. They run the matched normal and range substitutions, repeated measurements and cross-view tests. The range and normal follow-ups have [separate](range-protocol.md) [protocols](normal-protocol.md). The normal control wording is only for the paired test.

```sh
python "$study/coverage.py" orla arun
python "$study/photometry.py" orla arun
python "$study/detail.py" orla arun
python "$study/detail_report.py"
for person in orla arun
do
  python "$study/normal_probe.py" "$person"
  python "$study/normal_probe.py" "$person" --solve
  python "$study/range_probe.py" "$person"
  python "$study/range_probe.py" "$person" --solve
done
python "$study/range_probe.py" orla --repeat
python "$study/noise.py" --wide
python "$study/conflicts.py"
python "$study/repeatability.py"
for job in "${sets[@]}" orla/wide orla/wide-repeat arun/wide
do
  python "$study/reach.py" "$job"
done
python "$study/palette.py" orla/saved orla/same orla/direct orla/repeat arun/saved arun/direct
python "$study/gauge.py" orla/saved orla/direct orla/wide arun/saved arun/direct arun/wide
python "$study/strength.py" orla/saved orla/wide
python "$study/frontier.py" orla/saved orla/direct arun/saved arun/direct
python "$study/frontier_fit.py" orla/saved arun/saved
python "$study/missing.py"
```

For the separate relief pass, first run `python "$study/refine.py" orla/ten orla/direct arun/ten`. Run `python "$study/refine.py" arun/direct` separately. Its first output was [rejected for an eye intersection](checks/bands-arun-direct.txt). The verification command below reads these trial outputs, moves an insert back only when necessary, then repeats the complete clearance, motion and measurement checks.

```sh
python "$study/bands_check.py" orla/saved orla/direct arun/saved arun/direct
python "$study/report.py" orla arun
python "$study/control_report.py"
python "$study/capture_report.py" orla arun
python "$study/appendix.py"
python "$study/plates.py" orla arun
python "$study/eye_plate.py" orla arun
python "$study/reach_plates.py" orla arun
python "$study/supplement.py" orla arun
```

### Profiles and independent depth support

The [profile test](profiles.md) uses the existing checked GLBs. The limited-step control in the middle keeps its failing result. Run these commands after the clean controls and original comparisons. The [additional seal](balance-design.json) keeps these settings separate from the original study.

```sh
jobs=(orla/saved orla/direct arun/saved arun/direct)
python "$study/relative_control.py"
python "$study/coupled_free.py"
python "$study/coupled_free.py" --unfiltered
python "$study/coupled_free.py" --bounded
python "$study/edge_case.py"
python "$study/profiles.py" "${jobs[@]}"
python "$study/paired_balance.py" "${jobs[@]}"
python "$study/profile_plate.py" "${jobs[@]}"
python "$study/profile_report.py"
python "$study/native_peers.py" "${jobs[@]}"
python "$study/peer_score.py" "${jobs[@]}"
python "$study/peer_plates.py" "${jobs[@]}"
python "$study/edge_trace.py" "${jobs[@]}"
python "$study/front_edges.py" orla arun
python "$study/visibility.py" --boundary orla/saved
python "$study/visibility.py" "${jobs[@]}"
python "$study/additional.py" orla/saved/boundary orla/saved/visibility orla/direct/visibility \
  arun/saved/visibility arun/direct/visibility
python "$study/boundary_plate.py"
python "$study/peer_report.py"
```

The [two earlier experiments](visibility-design.json) have exact copies of their [head adapter](revisions/balance.py), [coupled driver](revisions/paired_balance.py) and [visibility driver](revisions/visibility.py). The [replay check](revisions/__init__.py) loads the historical adapter and checks that the two study entry points differ only in their references to the original files. The [ordinary adapter](../../pipeline/clay/balance.py) accepts the [native support fields](../../pipeline/turnaround/support.py) directly. The ordinary command does not import the study.

### Depth response and profile conflicts

The [directional trials](directional.md) include a separate clean control, two rejected alternatives and four transfers of the guarded version. The [profile bounds](bounds.md) use the measured input pixels. They test both fixed calibration and any order-preserving conversion of the side maps. The edited pairs use only transient copies of decoded range. All image files and camera records keep their original hashes.

```sh
python "$study/chord_control.py"
python "$study/chord_fit.py" orla/saved/guarded orla/saved/coupled orla/saved/cage \
  arun/saved/guarded orla/direct/guarded arun/direct/guarded
python "$study/additional.py" orla/saved/chords arun/saved/chords orla/direct/chords arun/direct/chords
python "$study/ridge.py"
python "$study/chord_report.py"
python "$study/replay_adapter.py" orla/saved arun/saved arun/direct
python "$study/try_bounds.py" "${jobs[@]}"
python "$study/bound_plate.py" "${jobs[@]}"
python "$study/order_bound.py" "${jobs[@]}"
python "$study/bound_report.py"
python "$study/response.py" orla/saved arun/saved orla/direct arun/direct
python "$study/edit_variants.py" orla arun
python "$study/response_plate.py" saved direct
```

[Directional control](checks/chords-control.txt) · [Trial transfer](checks/chords-transfer.txt) · [Native bounds](checks/bounds.txt) · [Depth order](checks/order.txt) · [Saved edits](checks/edited-saved.txt) · [Replacement edits](checks/edited-direct.txt) · [All variants](checks/edited-variants.txt)

### Restoring coverage and checking edits

The [coverage experiment](retention.md) compares a smooth correction to the original taper. Use the existing four jobs and the previous section’s edited parents. The Orla probe also uses the support archive from `replay_adapter.py orla/saved`. The control deliberately retains a failure when the initial shape remains a permanent reference.

```sh
python "$study/reserve_control.py" fixed moving coverage
python "$study/reserve_fit.py" "${jobs[@]}"
python "$study/additional.py" orla/saved/reserve orla/direct/reserve arun/saved/reserve arun/direct/reserve
python "$study/retention_probe.py"
python "$study/reserve_response.py" "${jobs[@]}"
```

[Clean controls](checks/reserve-control.txt) · [Coverage trials](checks/retention-probe.txt) · [Checked exports](checks/reserve.txt) · [Controlled edits](checks/reserve-edits.txt) · [Regressions](checks/retention-audit.txt)

### Opposing outlines and individual pixel changes

The [opposing outlines experiment](hull.md) starts at the preceding coverage correction. The broad prior uses the same repeat pair as the precision test. The pilot replay checks the transferred choice against the stored Orla GLB. Two initial assertions on the exact shape caught [linear system roundoff](checks/hull-control-float.txt) and [roundoff after storage](checks/hull-control-stored.txt). The [bounded control](checks/hull-control.txt) retains exact zero motion.

```sh
python "$study/correlation.py"
python "$study/hull_control.py"
python "$study/hull_fit.py" "${jobs[@]}"
python "$study/hull_trials.py"
python "$study/hull_response.py" "${jobs[@]}"
python "$study/additional.py" orla/saved/hull orla/direct/hull arun/saved/hull arun/direct/hull
python "$study/profile_plate.py" --opposed "${jobs[@]}"
python "$study/transitions.py" "${jobs[@]}"
python "$study/change_plate.py"
python "$study/change_report.py"
```

The [change ledger](transitions.md) records new passes and failures separately. It checks every camera against both sets of unchanged evaluation criteria. Local light and [skin-detail comparisons](detail.md) use only approved pigment.

[Trial replay](checks/hull-trials.txt) · [Transfer](checks/hull.txt) · [Orla edits](checks/hull-edits-orla.txt) · [Arun edits](checks/hull-edits-arun.txt) · [Paired pixels](checks/transitions.txt) · [New checks](checks/hull-tests.txt) · [Pigment](checks/pigment-report.txt)

### Isolating the first update and the original section

The [first-stage test](stages.md) reruns the saved observations with one switch changed at a time. The [signed test](section-response.md) changes two frontal depth fields in memory at the original section. No template or source file is modified. See the [design](stage-protocol.md). The clearance replay adds a second, checked GLB for each four- and ten-view edit. The historical and depth-disabled controls retain their original export procedure.

```sh
python "$study/stage.py" orla/saved arun/saved
python "$study/stage.py" --check orla/saved arun/saved
python "$study/stage_table.py"
python "$study/strip_response.py" --plan orla arun
python "$study/strip_response.py" orla arun
python "$study/sensitivity.py" orla arun
python "$study/sensitivity_report.py"
python "$study/strip_finish.py" orla/ten arun/ten orla/four arun/four
python "$study/strip_plate.py"
python "$study/revalidate.py"
python "$study/response_report.py"
python "$study/reserve_report.py"
python "$study/hull_report.py"
python "$study/strip_report.py"
```

The [weighting diagnostic](sensitivity.md) replays the frontal update and checks its trajectory against the earlier signed runs. It writes column depths and coefficients without creating more meshes. The final four reports check the edited GLB hashes against the fresh validation roster.

[First update](checks/stage-report.txt) · [Orla pairs](checks/section-response-orla.txt) · [Arun pairs](checks/section-response-arun.txt) · [Weights](checks/sensitivity.txt) · [Sweeps](checks/section-clearance.txt) · [Paired read-back](checks/section-report.txt)

### Depth calibration and silhouette conflicts

The [scale study](scale.md) leaves out whole groups of witness cameras. The [convex test](outline-test.md) removes depth from the question and varies the lower crop. The [unfilled-mask test](cells.md) intersects the native silhouettes along each ray with and without its own range interval. Neither test adjusts a reference to a candidate. The extra Arun set exercises the optional high-resolution portrait in the ordinary command.

```sh
python "$study/scale_control.py"
python "$study/scale_check.py" orla/saved orla/direct arun/saved arun/direct
python "$study/scale_report.py"
python "$study/outline_check.py" control orla/saved orla/direct arun/saved arun/direct
python "$study/outline_report.py"
python "$study/cells.py" control
python "$study/subpixel_case.py"
python "$study/cells.py" orla/saved orla/direct arun/saved arun/direct arun/alternative
python "$study/cells_export.py" orla/saved orla/direct arun/saved arun/direct
python "$study/cells_plate.py"
python "$study/cells_report.py"
```

Add `--replay` to the real-input `cells.py` command to read back the cached witnesses without repeating the search. The [first synthetic run](checks/cells-centres.txt) used centre samples for both the test and witness images. It missed two thin edges. The [two examples](control/subpixel.jpg) show the exact detector-cell crossings in the independent witness construction.

[Scale control](checks/scale-control.txt) · [Held cameras](checks/scale.txt) · [Convex control](checks/outline-control.txt) · [Neck crop](checks/outline-observed.txt) · [Pixel-cell control](checks/cells-control.txt) · [All measured rays](checks/cells.txt) · [Close input](checks/cells-extra.txt) · [Actual exported points](checks/cells-export.txt)

The [range-weight test](confidence.md) repeats the fits on all four sets. It changes only the direct influence of an interval that the other outlines rule out despite a possible free depth. It leaves every source ray in the scores. The raw and checked exports have separate paths from the original fits. These commands use the original per-camera masks above.

```sh
python "$study/confidence_fit.py" orla/saved arun/saved orla/direct arun/direct
python "$study/confidence_eval.py" orla/saved arun/saved orla/direct arun/direct
python "$study/confidence_report.py"
```

The [summary](checks/confidence-report.txt) checks all held and fitted cameras.

### Measuring why relief changes

The [five-site measurement](leverage.md) intercepts the unchanged solver. The [scanline comparison](crossings.md) removes continuous-slope rows and then resolves the motion of the projected boundary. The original clean control with lateral steps deliberately [fails its last assertion](checks/crossing-control.txt). It writes its result before stopping. Inspect that failure before continuing with the corrected cases.

```sh
python "$study/leverage.py" orla/saved
python "$study/crossing_terms.py" orla/saved
python "$study/segment_check.py"
python "$study/leverage_report.py"
python "$study/crossing_control.py"
```

```sh
python "$study/subpixel_control.py"
python "$study/subpixel_transfer.py"
python "$study/subpixel_ablation.py" old interior integer
python "$study/subpixel_witness.py"
python "$study/crossing_fit.py" orla/saved arun/saved orla/direct arun/direct
python "$study/fractional.py" orla/saved arun/saved orla/direct arun/direct
python "$study/crossings_report.py"
```

[Force reconstruction](checks/leverage-report.txt) · [Scan walk](checks/crossings-orla.txt) · [Independent intersections](checks/segments.txt) · [Clean replay](checks/subpixel-transfer.txt) · [Separate factors](checks/subpixel-ablation.txt) · [Actual measurements](checks/rendered-edges.txt) · [Mesh validation](checks/glb-scanline.txt)

The [rim correction](rim.md) uses the same original calibration and shape basis. The line test re-renders all exports and verifies the depth arrays against the measured hashes. The restoration probes use Orla’s original eye inserts for their starting mesh and stay separate from export certification.

```sh
python "$study/rim_fit.py" orla/saved arun/saved orla/direct arun/direct
python "$study/flat_lines.py" orla/saved/membrane arun/saved/membrane orla/direct/membrane arun/direct/membrane
python "$study/rim_plate.py"
python "$study/rim_probe.py"
python "$study/rim_report.py"
```

[Orla fit](checks/rim-orla.txt) · [Transfer](checks/rim-transfer.txt) · [Strip tests](checks/rim-tests.txt) · [Coverage corrections](checks/rim-restore.txt) · [Mesh validation](checks/glb-membrane.txt)

### Verifying the delivery

```sh
python "$study/revalidate.py"
python "$study/integrity.py" --render --no-links
python "$study/integrity.py" --delivery
```

The [validation roster](checks/validated-exports.json) covers the original, control, intervention and follow-up exports. The full render check requires all the earlier caches including the private viewer assets. The delivery check also verifies relative links.

### Private viewer

With the existing display cache, run only the server command. The first seven commands regenerate the private previews and their route manifests if needed. The service binds to loopback and exposes a fixed list of assets. The browser check also verifies both original exports on the [previous viewer](http://127.0.0.1:5201/). If it is offline, run `python proof/75-photo-fit/serve.py --port 5201` in a separate terminal.

```sh
python "$study/display.py" orla arun index
python "$study/band_views.py"
python "$study/band_views.py" --balanced
python "$study/band_views.py" --visibility
python "$study/band_views.py" --chords
python "$study/band_views.py" --reserve
python "$study/band_views.py" --hull
python "$study/serve.py" --port 5202
```

Open [the viewer](http://127.0.0.1:5202/). Use [Orla’s new sheet](http://127.0.0.1:5202/?person=orla&target=direct&build=direct-checked&view=front) and [Arun’s replacement](http://127.0.0.1:5202/?person=arun&target=direct&build=direct-checked&view=front) to see the one-portrait tests. A second terminal can repeat the browser inspection with local Playwright and Chrome.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/78-depth/inspect_viewer.py --all-assets
THRUM_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -p 'test_*.py'
npm test
```

[Browser checks](checks/browser.txt) · [Validator output](checks/revalidation.txt) · [Export hashes](checks/validated-exports.json) · [Python suite](checks/python.txt) · [JavaScript suite](checks/javascript.txt) · [Detailed re-render verification](checks/rendered.txt) · [Delivery checks](checks/assets.txt)
