# General sculpting, humanoids first

**Planning decision · 20 December 2026.** Build a reusable way to reconstruct surfaces. Prove it by making one convincing, portable humanoid who [stands, walks and speaks](playable-character.md#the-shot-that-decides-whether-this-works). A repeat build from approved inputs should run by script with **zero new AI calls**, including agent reviews. A new artist or agent should be able to reproduce a result without the original conversation.

The seven static heads, animated pilots and existing character releases remain separate baselines. This document proposes future work. It does not introduce a new command, enable a provider or install a skill.

## Where the sculpt ends and the character begins

| Responsibility | What it owns | What it gives the next stage |
| --- | --- | --- |
| Evidence preparation | Accept supplied images, local renders or previously generated observations. Keep originals, masks, cameras, pixel conventions, known scale or scale uncertainty, source relationships, usage rights and review decisions. | A versioned set of views. Each field states whether it is measured, predicted or inferred. Separate fit inputs from withheld checks. |
| Shared reconstruction | Calibrate cameras and relative depth, resolve visibility and occlusion, fit outlines, depth and normals, reconstruct surfaces and measure errors after export. Accept a starting surface or constraints when available. | A dense sculpt with part identifiers, scale, surface correspondence where known, observed and inferred regions, conflicting evidence and per-view error reports. It can be inspected without a rig. |
| Humanoid specialisation | Choose the capture poses and anatomy, supply body proportions, landmarks, MakeHuman support and the neck attachment policy. Fit stable animation topology, separate eyes and mouth interiors, joint placement, expression targets, skin, clothing and hair. | An editable, rigged character with documented controls, compatible parts and supported shape ranges. |
| Delivery | Produce the meshes, maps, detail levels and target-specific files from the same approved source. Check the actual exported assets. | The [portable kit and Thrum sources](character-portability.md), sample performance and compatibility evidence. |

The shared solver can accept a point, silhouette or protected edge without knowing that it represents an eyelid. Keep assumptions about pupil distance, ten fixed views, named bones, bilateral symmetry and the removable neck cap in the humanoid work. Specify units, valid boundaries, component count and closure requirements per job. A single closed head is a valid requirement for the current study. A future object could have an opening or separate parts. Preserve the existing head checks.

**First scope.** Humans and humanoids that can share a rig and animation conventions. A dwarf or elf can use that route once the proportions pass the same joint, clothing and motion tests. Architecture, props and other creatures are future applications. Plan no building captures, dragon rigs, procedural city tools or new asset libraries in this phase. A general interface alone cannot establish that the solver recovers an unseen interior or arbitrary topology.

## First engineering brief

**Question.** How much of the current head reconstruction can be reused without any knowledge of a human? Establish that boundary during the next sculpt-to-rig investigation. Keep the work small enough that Orla's animated likeness remains the next visible result.

Start from the [known geometry controls](../proof/78-depth/controls.md), [camera](../pipeline/depth/camera.py), [visibility](../pipeline/depth/rays.py), [fusion](../pipeline/depth/fusion.py) and [evaluation](../pipeline/depth/evaluate.py) code. Use the [seven-head study](../proof/80-surface/README.md) as the current head reference. Move shared behaviour only as a real test exercises it. Identify any operation that still needs a subject-specific initial mesh or camera assumption.

| Future proof | Evidence for the decision |
| --- | --- |
| A small, asymmetric shape made locally, with a recess, a through-opening and a thin projection | Use the same reconstruction and read-back checks as the head where applicable. Supply no human landmarks, body templates or rig data. Change scale and camera count. Withhold an oblique from fitting and calibration. Show whether the opening survives and which regions remain unknown. |
| Orla, then Arun | Compare fixed camera and mesh records before and after the change. Preserve measured coverage, relief and geometry checks. Carry the selected sculpt through the [animation transfer experiment](playable-character.md#1-can-we-keep-the-sculpt-when-we-rig-it). Separate a transfer loss from an error already in the sculpt. |
| Deliberately bad evidence | Repeat with a shifted field, conflicting view or missing scale. Show the conflict or uncertainty in the report. Measure misses and unsupported surfaces alongside error so dropping difficult pixels cannot improve the verdict silently. |

Set tolerances from raster precision on clean geometry and repeat variation on generated inputs. A known starting mesh with matching topology tests fitting. Record separately whether the method can discover the opening without being given it. If that remains unsolved, report the limitation and continue humanoid work with the proven support. Keep the smallest repeatable failure under `proof/` with the exact command, output, asset keys, comparison and timings.

## What should run without an agent

The routine path should accept one recipe, plan dependencies, resume valid work, run checks and emit an asset plus a report. A person should be able to launch it from a terminal or a batch job. Extend the existing [offline head runner](../proof/80-surface/heads.py) and [build workflow](build.md) where useful. Keep experimental outputs separate from publication.

- **Scripts own repeatable work.** Include input checks, camera and map registration, fitting, mesh processing, binding, baking, exports, comparisons and report generation. Use local numerical methods and deterministic tests first. A locally run model still has a compute cost and needs a recorded version.
- **Plan before spending.** Show reused, missing and stale inputs, affected stages, estimated time from similar runs, proposed AI outputs and allowed retries. Unknown costs stay unknown. Report provider requests, generated outputs and agent reviews separately. An offline run with a missing requirement should name it, preserve valid work and continue independent checks.
- **Reuse exact evidence.** Save the original response privately with prompt, input hashes, model revision when available, settings, seed, cost and review outcome. A repeated prompt can produce different evidence. Replay the accepted bytes. Bind decisions to their evidence and invalidate only affected work when it changes.
- **Keep runs small.** Key derived results by dependencies, code, configuration and tool versions. A new haircut should reuse the head. An export preset change should reuse the sculpt and rig. A changed depth field invalidates dependent geometry checks. Verify those three examples and interruption recovery before scaling batches.
- **Measure cost per accepted result.** Record cold and cached elapsed time by stage, cache hits, failed attempts, peak memory, provider charges and agent use. Compare like hardware and quality. On a pinned environment, compare hashes for deterministic outputs and declared tolerances for variable ones. Follow the [build budget](../AGENTS.md) for expensive repeat or cast-wide runs.

**Proof of independence.** With approved observations and decisions present, replay a representative job offline without an agent or provider credentials. Demonstrate zero model requests, zero new review calls and matching results. Then remove one required input from a disposable copy. The plan should identify the exact gap without starting a replacement request. Keep existing publication checks in force.

## Shared review requirements

The [roadmap](roadmap.md#one-place-to-review-the-work) calls for one place to inspect results across phases. Start with the [existing head viewer](../proof/80-surface/README.md#look-at-the-same-surface) and its [inspection procedure](../proof/80-surface/thrum-merge-review/SKILL.md). Use its current camera links and record the export key for task 1.2. Task 1.3 makes the selected revision and comparison reproducible from the link itself.

**One result for both reviewers.** Have the producing script register the saved inputs, output, checks, measurements and failures together under the task and build. The viewer and the agent read the same record. Show the selected asset key, units and source of each measurement. Label what was observed, inferred, withheld or unavailable. Keep earlier records accessible after the default changes. Opening a result must work offline without rebuilding the asset or spending AI quota.

**One link to the problem.** A saved view restores both build keys, the selected stage, source panel, camera, crop, lighting, display mode and marked region where applicable. For motion include the clip revision, time or frame with frame rate, pose controls, outfit, groom and simulation state. For a simulation that cannot replay exactly, preserve the recorded sequence. Let either reviewer attach a short observation and distinguish it from a suspected cause.

**Verify a fix.** Reopen the report in a fresh session. Check the original defect before comparing the candidate under the same conditions. Inspect the adjacent frames or angles for regressions. Return the comparison link and say what changed, what remains visible and which checks ran. If the requested build is absent or the hash differs, show the missing input and keep that check open. Never silently substitute the latest result.

**Keep engine evidence honest.** Bring matched captures, versions, import settings and measurements from the receiving tools into the same viewer. Distinguish recorded imports from live playback. A browser preview alone cannot establish that an engine imported the asset correctly. Keep private captures local and the standalone downloadable demo independent of private review data.

## Fast iteration and batch production

Start with the first reconstruction experiment. An artist needs quick feedback on one change. A production run needs many distinct, usable characters per machine-hour. Report both, with separate figures for static sculpts, animated kits and variants of existing characters. Count only assets that pass the checks for their stated deliverable. A failed batch still consumes time and money.

### First benchmark

Use the [local timing notes](../AGENTS.md) to budget the work. The observed 26-minute offline character build and 36-second isolated groom replay did different jobs. Neither establishes the speed of the new sculpt pipeline. Begin with the small synthetic shape and saved Orla observations. Add Arun to check transfer before scheduling a larger run.

| Workload | What to measure |
| --- | --- |
| New sculpt from approved evidence | Start with an empty derived cache in an isolated directory. Time registration, reconstruction, refinement, export and verification. Measure setup and native compilation separately. Compare the [default final solve](../proof/80-surface/heads.py) with diagnostic history as separate workloads. |
| Unchanged replay and one edit | Repeat unchanged, then vary a single field, haircut or export setting as each becomes available. Record time to a reviewable preview and to a checked result, stages invalidated, bytes read and work reused. Verify against a clean rebuild. |
| Batch of distinct identities | Run the same manifest serially and with bounded parallelism. Include a difficult case, a missing input and an interrupted worker. Count each successful identity once. Report failures, retries, queue time, peak total memory, temporary storage and cost per accepted output. Test outfit and hair variants in a separate batch. |

Save hardware, versions, input hashes, recipe, thread counts, cache state, exact command and raw timings with each comparison. Measure wall time including startup, transfers, checks and retries. Separate provider wait and manual review from local computation. For short runs show individual samples and median. Report tail latency on a large enough batch, with the sample count. Report zero throughput explicitly if every job fails.

Set the production target from a concrete cast size, delivery window and available machines before scaling up. For example, 100 accepted characters in 10 hours on two identical machines needs **5 accepted characters per machine-hour**. This is a sizing example. Establish a separate edit-time target with the artist. Record the measured baseline, target and gap in the study handoff.

### Order of experiments

1. **Find wasted work.** Trace the slowest path through the scripts, including repeated process starts, decoding, mesh copies, disk traffic and verification. The [current source fingerprint](../proof/80-surface/make_heads.py) covers several entire folders. Test whether an unrelated groom change forces a head rebuild. Narrow keys only when changes to every true dependency still invalidate the affected results.
2. **Reduce the work per job.** Test reuse of calibrated views and templates, fewer conversions and allocations, and better algorithms for the measured bottleneck. Keep intermediate history optional. Label reduced-resolution previews and rerun full checks before release.
3. **Use the machine efficiently.** Compare one multithreaded job with several smaller workers. Set a shared CPU, GPU and memory budget, including native library threads. Limit concurrent high-memory stages. Deduplicate identical tasks, isolate temporary files, publish verified cache entries atomically and resume interrupted batches without repeating successful work. Compare output under different worker counts and job orders.
4. **Try Rust where it can change the total.** The [field solver](../pipeline/depth/shell/field.py) already calls [C++](../pipeline/depth/shell/field.cpp). Profile across the language boundary. If a numerical loop dominates, compare the best existing implementation with a release-mode Rust prototype behind the same script interface. Pass arrays in bulk and include copying, compilation, packaging and maintenance costs. If a stage takes 10% of total time, eliminating it can save at most 10% on that run. Revisit orchestration itself only if it remains a measured bottleneck.

**Decision to ship.** Keep an optimisation when repeated, matched runs improve edit time or accepted throughput beyond measurement noise, meet memory and cost budgets and preserve correctness on a held-out case. Compare hashes or predeclared tolerances, coverage, normals, topology, visible detail and downstream motion and export checks as applicable. Preserve the existing failure verdicts and zero new AI calls on replay. Keep a reference path for debugging. Record the decision, including reasons to stay with the current language, in the handoff. Run the small benchmark on relevant changes and reserve full batches for scale and release decisions.

## Where AI earns its cost

For [Phase 2 body capture](full-character.md#standard-panel-layout), use the fixed sheets. Reviewers can accept or flag a required slot. Additional views are a question for future recipe design. The exploratory choices below apply outside that fixed production run.

| Unresolved question | What scripts should supply first | When AI is useful |
| --- | --- | --- |
| Is the back of the head, inner arm or garment edge visible enough? | Coverage, projected size and the smallest missing angle | Generate one justified view or map if current evidence and local estimates cannot answer the question. |
| Is a feature real, an identity change or a reconstruction artefact? | Aligned source, clay, depth and normal crops from neighbouring views with the changed regions highlighted | Review the ambiguous region, record the evidence and recommend retaining, replacing or escalating it. |
| Does the person still look and move like themselves? | Matched clips, contact failures and the worst transitions | Judge expression, gaze, groom and movement where measurements leave more than one plausible result. Preserve room for artistic review. |

Keep a scripted comparison against the cheaper method. Retain the AI step when the gain survives a withheld check or a documented visual judgement at the intended viewing distance. AI review cannot waive a failed geometry or publication check. A missing input, conflicting charge or exhausted budget should never trigger an automatic paid retry. Use the current task's authorisation. Historical study allowances are not a budget for a new job.

## Skills and handoff for fresh agents

Plan these alongside the first real task that needs them. Keep one procedure per skill. Put commands, validation rules and spending limits in the scripts that enforce them. Reserve skills for decisions that benefit from context or visual judgement.

| Skill file or candidate | Load for | Result and boundary |
| --- | --- | --- |
| [Existing face review](../.agents/skills/thrum-face-review/SKILL.md) | Identity, expression, dental or skin evidence | A judgement tied to the subject and capture. Extend coverage to posed sculpts when the first smile study exists. |
| [Existing hair review](../.agents/skills/thrum-hair-review/SKILL.md) | Hairline, style, root attachment or clipping in motion | Identify the failing view or frame and distinguish capture, groom and rendering causes. |
| [Study draft for merge review](../proof/80-surface/thrum-merge-review/SKILL.md) | A disputed contour, seam, relief change or camera contribution | Evaluate reuse for general sculpt review. Keep head-specific viewer details with the head study. Test the existing Arun and Orla cases before promotion. |
| Proposed `thrum-capture-review/SKILL.md` | Coverage or identity problems that remain after the scripted evidence report | Explain which missing observation could change the decision, the lowest-cost alternative and proposed request count. Leave submission to the authorised capture path. |
| Proposed `thrum-motion-review/SKILL.md` | Whole-body acting, hand contact, skin compression and garment behaviour in the reference take | Pin the clip, frame and comparison. Refer a local eye or hair issue to the existing specialist only when needed. |
| Proposed `thrum-export-review/SKILL.md` | A visible discrepancy after import that file validation cannot explain | Compare the plain asset, enhanced viewer and receiving tool. Classify source loss, conversion loss or a host feature gap. Keep untested targets explicit. |

**Skill acceptance.** Start outside installed skill directories. Use real failures and neighbouring tasks that should skip the skill, such as a routine offline replay. Agree on the evaluation cases, success criteria and quota cost before any approved comparison runs. Compare fresh sessions with and without the candidate, review the results, validate the skill folder with the skill-creator checker and record the outcome. Install a useful, approved skill under `.agents/skills/` with its references. Retire duplicated guidance when a script can do the work reliably.

**Repository context to deliver with each capability**

- Keep [AGENTS.md](../AGENTS.md) short. Point to the active plan, test budget, established entry points and task-specific skills. Mark older briefs as historical when they conflict with the current objective.
- Maintain a concise handoff beside the current proof. State the question, selected baseline and candidate keys, recipe and code revision, exact offline commands, expected outputs, worst remaining failure, withheld cases, decisions and next useful check. Distinguish public fixtures from private cache dependencies. Keep secrets and account-specific links out.
- Give each supported operation a discoverable example, a small redistributable fixture and an expected report. Keep facts generated by scripts in their reports. Link to them from the handoff so the next agent can tell a stale result from a current one.

**Handoff test.** A fresh agent with only the checkout should be able to identify the current objective, replay the small fixture offline, open a saved review link, locate a planted fault and return the matching comparison. With the private inputs available it should also resume the saved character, change one setting and show which stages reran. Without them it should identify the missing inputs and still finish the public fixture. Record any missing context and correct the script, guide or skill that owns it. This is a separate, budgeted onboarding test. Routine replays stay agent-free.
