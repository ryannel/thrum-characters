# Working in Thrum

Read the [asset pipeline vision](vision.md) for the quality bar, shared
technology, specialist branches and open release goals. Thrum is the primary
engine. Design assets for use in any engine.

Apply the `prompting-agents` skill before you hand a prompt to another agent.

## How we work

Follow [How we work](docs/roadmap.md#how-we-work) for every roadmap task.
The roadmap is the single progress tracker. Work independently within the
requested task or phase and [record evidence](docs/roadmap.md#how-to-close-a-task)
as you go. Stop at the requested boundary. Leave Phase 11 and deferred
editor checks open until explicitly requested.

Use the [shared review viewer](docs/roadmap.md#one-place-to-review-the-work)
throughout development. Inspect the result yourself. For a reported issue,
reopen the user's exact build and view, then return a verified comparison.
Keep [routine work scripted and replayable offline](docs/roadmap.md#scripts-ai-and-cost).
Maintain the handoff and relevant skills so a fresh agent can resume.

For asset creation or design edits, use [thrum-casting](.agents/skills/thrum-casting/SKILL.md).
Start technical capture from the [signed complete subject](proof/82-references/HANDOFF.md#signed-designs).
Older portraits and trials are design history.

For rough sculpts, start with the [Phase 1 handoff](proof/81-sculpt/HANDOFF.md).
It links the [shared viewer](http://127.0.0.1:5204/sculpt/), public reel,
private experiments and [surface review procedure](proof/80-surface/thrum-merge-review/SKILL.md).
The older head handoff describes a separate baseline.

For silhouettes, depth, normals or a first hollow, use
[map inspection](.agents/skills/thrum-map-inspection/SKILL.md) before sharing
the result. Compare the raw values, display masks, actual fitting inputs and export.

For Phase 2, open the [reference handoff](proof/82-references/HANDOFF.md) and
[reference viewer](http://127.0.0.1:5204/references/). A missing approved input
needs its exact archived bytes. Replay never submits a generation request.

Follow the [holdout process](docs/roadmap.md#five-development-characters-and-two-holdouts)
from Phase 2 onwards. Reserve Sanaa and Lev for each phase’s final test.

## Choosing tests

Start with the smallest check that exercises the change. For routine regression
coverage, both unit suites together took about **82 seconds** on the development
Mac during Phase 2. Run from the repository root.

| Scope | Command | Observed time |
| --- | --- | ---: |
| Viewer and JavaScript | `npm test` | 0.9 s · 100 tests |
| Reference registration, budget and coverage | `THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_reference_study.py` | 1.1 s · 45 tests |
| Rough surfaces, study cache and public control | `THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_sculpt_study.py tests/test_sculpt_control.py` | 3.9 s · 13 tests |
| Focused Python example for camera and comparison changes | `THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_groom_camera.py tests/test_comparisons.py` | 2.9 s · 13 tests |
| Capture lighting, skin, crown and portrait outline | `THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_capture_light.py tests/test_surface_light.py tests/test_hair_crown.py tests/test_portrait_outline.py` | 3.7 s · 34 tests |
| Full Python unit suite | `THRUM_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -p 'test_*.py'` | 81.1 s · 1,170 tests |

For the [complete offline reference viewer](proof/82-references/HANDOFF.md#one-command-review-replay),
the approved pack took 12 seconds from cache, 919 seconds in isolation.
The optional post-test trials use the separate experiment archive.

For visual changes, inspect the affected view or motion on saved assets first.
Unit tests alone cannot establish likeness, clipping in motion or export quality.

## Budgeting character rebuilds

- `thrum.py create --offline` reuses saved captures but still rebuilds geometry,
  materials and hair. Use `--plan` to see the work before starting.
- A single offline build with `--no-blend` took **26 minutes**. A four-character
  replay with `--render` took **88 minutes**. The roughly two-hour estimate for
  the later full-cast and repeatability work was a forecast. Those runs were
  stopped before completion.
- When just the groom changes, the [isolated Arun groom replay](proof/63-lighting/reproduction.md#groom-and-motion)
  took **36 seconds** plus **5 seconds** for asset verification. Browser rendering
  and sampled hair motion cost extra.
- When a solver change needs fresh geometry, start with one affected character.
  Add a contrasting case to check transfer. Reserve full-cast and duplicate
  builds for release, cast-wide regression or repeatability work. State the
  expected cost and what the extra run will establish before starting it.
  Keep all publication checks intact.

These are local observations from the [five-character checkpoint](proof/62-generalisation/README.md)
and the [lighting review](proof/63-lighting/README.md).
Runtime varies with the recipe, hardware and concurrent jobs.
