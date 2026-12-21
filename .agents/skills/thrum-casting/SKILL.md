---
name: thrum-casting
description: Create a character sheet for user sign-off or establish the complete design of another Thrum asset. Use when creating or revising a character, creature, building or other asset, or deciding which design to take into technical capture.
---

# Approve the complete design

For a new character, go straight from the character prompt to one clothed design sheet. Show the whole person from the front, three-quarter, profile and back in their intended outfit, with hair. Skip the portrait and standalone front render. The user approves all four views together. A single front view leaves the depth of the chest, abdomen and hips open to interpretation.

Use visible identity, build, wardrobe and supplied dimensions. Skip backstory. For other assets choose views that reveal the full design, including a dragon's wings and tail or a house's roofline and foundation.

## Make and review a proposal

From the repository root, plan Orla with `.venv/bin/python proof/82-references/character_sheet.py proof/82-references/looks/orla-4.json`. This reads only the subject and descriptive text. No image is attached. For another development character use their visual brief. Follow the project budget and holdout rules. Check the prompt, calls, retries and cost before a requested submission. The explicit `--submit PIN` makes one request. Use a fresh `--attempt NAME` for an authorized revision and keep its brief.

Use the same command with `--review` to open the saved sheet offline. Show the full-resolution image and a viewer link. Check the face, stance, silhouette, garment fit and body depth across all four angles. Treat prompted measurements as targets. Apply requested edits to the design and get approval on the resulting sheet before making hairless views, maps, detail captures or sculpts. A request to try an edit leaves the result pending.

## After sign-off

Keep the native sheet private. Record the asset ID, exact file, SHA-256, decision and review link in the handoff. Pin the approved version in `proof/82-references/designs.json` with `layout` set to `four-view` for the one-row character sheet. Paths are relative to `.cache/references82/`. Use the front panel for crown and sole rows. Preserve previous versions for replay. Earlier signed fronts remain historical comparison inputs.

Run `.venv/bin/python proof/82-references/designs.py ID` to verify the approved file. If missing or changed, identify the exact input needed and stop dependent work. Use only the approved sheet and traceable derivatives for technical references. Record its hash with each branch. Judge likeness and shape against corresponding panels. Mark hidden geometry and newly generated detail as inferred. Design approval alone does not approve technical outputs or authorize spending.
