# Working in Thrum

Apply the `prompting-agents` skill before you hand a prompt to another agent.

## Working through the character plan

[The roadmap](docs/roadmap.md) is the single task tracker. “Complete Phase 3”
covers the remaining work in that phase. “Complete task 3.2” covers one
checkbox. Record evidence and blockers there, then stop at the requested
boundary. Leave the Phase 11 stretch goal and deferred editor checks open
until explicitly requested.

Follow the [holdout process](docs/roadmap.md#five-development-characters-and-two-holdouts)
from Phase 2 onwards. Reserve Sanaa and Lev for each phase’s final test.

Use the [shared review viewer](docs/roadmap.md#one-place-to-review-the-work)
for every phase. Open the user's saved view when investigating a report.
Verify the selected build and reproduce the issue there. Return a link to
the exact comparison you inspected. If the view is unavailable, state what
you could verify and leave the visual check open.

## Choosing tests

Start with the smallest check that exercises the change. For routine regression
coverage, both unit suites together took about **28 seconds** on the development
Mac. Run from the repository root.

| Scope | Command | Observed time |
| --- | --- | ---: |
| Viewer and JavaScript | `npm test` | 0.9 s · 54 tests |
| Focused Python example for camera and comparison changes | `THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_groom_camera.py tests/test_comparisons.py` | 2.9 s · 13 tests |
| Capture lighting, skin, crown and portrait outline | `THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_capture_light.py tests/test_surface_light.py tests/test_hair_crown.py tests/test_portrait_outline.py` | 3.7 s · 34 tests |
| Full Python unit suite | `THRUM_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -p 'test_*.py'` | 27.4 s · 524 tests |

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
