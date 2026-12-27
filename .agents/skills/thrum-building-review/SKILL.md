---
name: thrum-building-review
description: Evaluate a Thrum building against its concept, held-out view and walkability requirements. Use for design drift, realism, window and door checks, portable imports and in-engine evidence.
---

# Review a Thrum building

Read [the handoff](../../../docs/asset-production.md) and apply [thrum-visual-inspection](../thrum-visual-inspection/SKILL.md) to visual evidence. Use the building's own reload checks, camera views and walkthrough for architectural geometry. Use [thrum-motion-inspection](../thrum-motion-inspection/SKILL.md) for movement. Preserve the build key and brief with each review.

- Follow `JOB/asset.json`. Run `THRUM_OFFLINE=1 .venv/bin/python thrum.py asset verify BRIEF JOB` with `--cooker PATH` when available. Read the actual import reports, master checks and placement errors. Record any skipped engine and the active publication on warm cooks.
- Before consulting the held-out view, record the method version. Compare `fit/openings.png` with the rectified front at full resolution. Record per-storey drift in metres, pane counts, roof and door placement, signage and wall finish. Compare the opposite oblique against the exported model. Distinguish inconsistent generated references from reconstruction defects. Count fallbacks and corrections separately.
- Review wide, eye-level and close views under changed light. Inspect glass from both sides, the sill and reveal at grazing angles, room depth, contact shadows, repeated stock, normals, excessive grain, baked highlights and fabric seams. Check the exterior against the furnished version at matching viewpoints. Identify which renderer made each frame.
- For walk coverage inspect `checks/access.json`, `locks.json` and `walk.json`. Try a blocked entrance and the same route with a door opened, stair turns, room thresholds, return and a window collision. List which were actually exercised in native Thrum, the browser or a geometric test. A successful cook alone proves no player behaviour.
- Report the largest remaining visible error first. Link the exact reference, matching output and any negative control. Keep uncorrected holdouts separate from revised runs. Mark missing proof as open and leave source rights for explicit review.
