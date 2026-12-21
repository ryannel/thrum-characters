---
name: thrum-casting
description: Describe a Thrum asset and inspect one clothed full-body proposal against its source portrait before technical capture. Use for silhouette, wardrobe and likeness review.
---

# Thrum asset review

Use only visible design attributes and supplied measurements. Keep the description to the face, hair, skin, build, garments and materials. Skip biographies, occupations, props and scene development. A portrait alone leaves the body unspecified. Keep design proposals distinct from measured features and approved technical shots.

For a new development asset, copy the visual fields of `proof/82-references/orla-look.json`. Omit `archive`, choose a fresh `slot` such as `fieldlook2`, set `subject` and pin the SHA-256 of `sources/<subject>/concept.png` in `portrait`. Supply `identity`, `build` and `wardrobe`. When a portrait-led draft misses the silhouette, an optional `"layout": "build-first"` puts proportions and garment fit first while retaining the same source portrait. The [five asset proposals](../../../proof/82-references/wardrobe.md) are options for review.

- Plan with `.venv/bin/python proof/82-references/character_look.py BRIEF`. Inspect the prompt, one call, zero retries and spend estimate. Use 2K for mockups.
- Only for an authorized generation, pass the printed pin with `--submit PIN`. Respect the local generation pause. Do not retry a saved request.
- Replay offline with `.venv/bin/python proof/82-references/look_review.py BRIEF`. Open the printed link. Compare Fit, Face and native Cheek. Check expression, proportions, freckle placement and resolved detail. A still cannot verify cloth or soft tissue in motion.
- Show the full shot, comparison link and cost. Wait for design sign-off. Review face, neck and build together. For weight or muscle changes, compare matched eye spacing and inspect cheek volume, jaw, neck and shoulders alongside eye shape, nose, mouth and distinguishing marks. Expression, head angle and lighting can also change the impression. Use the approved combined design to set the facial fullness and body shape for subsequent shots. Keep the original portrait for likeness and fine detail where consistent. Resolve any conflict before technical capture. Never promote a mockup to a sculpting reference automatically.
