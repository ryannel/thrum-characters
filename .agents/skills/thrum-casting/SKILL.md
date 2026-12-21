---
name: thrum-casting
description: Propose and inspect one clothed full-body character design from an existing Thrum portrait before any technical capture. Use for character art direction, likeness checks and body design sign-off.
---

# Thrum casting

Start with the original portrait and the user's character brief. Agree on the role, wardrobe and silhouette. A portrait does not establish body proportions. An old technical turn is not a body design approval.

Use a fresh development slot in a copy of `proof/82-references/orla-look.json`. Pin the SHA-256 of `sources/<subject>/concept.png` and use only that portrait. Keep the existing Orla brief intact for replay.

- Plan with `.venv/bin/python proof/82-references/character_look.py BRIEF`. Check the prompt, one call, zero retries and spend estimate. Keep mockups at 2K. Discuss higher resolution first.
- Only for an authorized generation, pass the printed pin with `--submit PIN`. Respect the local generation pause. A saved request is never an invitation to resubmit.
- Replay offline with `.venv/bin/python proof/82-references/look_review.py BRIEF` and open its link on the shared viewer. Compare Fit, Face and native Cheek. Check expression, proportions, freckle placement and actual resolved detail. Landmark distance alone cannot establish likeness.
- Show the full shot, comparison link and cost. Wait for the user's design decision. Preserve the original portrait for facial identity and the accepted full shot for silhouette and styling. Never promote a mockup to a sculpting reference automatically.
