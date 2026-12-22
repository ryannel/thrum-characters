---
name: thrum-casting
description: Create a character sheet for user sign-off or establish the complete design of another Thrum asset. Use when creating or revising a character, creature, building or other asset, or deciding which design to take into technical capture.
---

# Approve the complete design

For a new character, go straight from the character prompt to one clothed design sheet. Show the whole person from the front, three-quarter, profile and back in their intended outfit, with hair. Skip the portrait and standalone front render. The user approves all four views together. A single front view leaves the depth of the chest, abdomen and hips open to interpretation.

Use visible identity, build, wardrobe and supplied dimensions. Skip backstory. For other assets choose views that reveal the full design, including a dragon's wings and tail or a house's roofline and foundation.

## Make and review a proposal

Plan a new Orla design from the repository root with `.venv/bin/python proof/82-references/character_sheet.py proof/82-references/looks/orla-4.json`. This uses the visual description alone. For another development character use their brief.

**Keep the exact seed for tweaks.** The script assigns each character a stable seed in `character_sheet.SEEDS` and includes it in the plan, submission and review. For a prompt tweak, change only the requested words in a copy of the brief. Keep the model, settings and seed fixed. Use a fresh `--attempt NAME` and retain the brief. Nearby seed numbers have no reliable relationship to visual similarity.

When editing an existing sheet, pin the user's chosen four-view image and describe just the change. See `proof/82-references/looks/orla-projection-edit.json` for the source slot and SHA-256. Check the planned input hash and seed against the source before spending. A sheet made before seed recording has an unknown original seed. Keep its exact image as the reference and use the character seed from this revision forward.

Follow the project budget and holdout rules. Check the prompt, calls, retries and cost. The explicit `--submit PIN` makes one request. Report seed rejection without silently retrying unseeded. In Orla’s three 2K trials, identical prompts and seeds still changed pose, hair and silhouette. A small prompt change moved the clothed profile less than the repeat difference. Check edits against that variation and keep the selected sheet for likeness. See the seed results in `proof/82-references/HANDOFF.md`. Exact offline replay uses saved pixels.

Use the same command with `--review` to open the saved sheet offline. Show the full-resolution image and a viewer link. Check the face, stance, silhouette, garment fit and body depth across all four angles. Treat prompted measurements as targets. Apply requested edits to the design and get approval on the resulting sheet before making hairless views, maps, detail captures or sculpts. A request to try an edit leaves the result pending.

## After sign-off

If a signed whole-body face is small and the user wants a separate head reference, trace the signed sheet back to its actual request. For a portrait-led sheet, use [the dedicated head replay](../../../proof/82-references/HANDOFF.md#additional-head-reference). Preserve the source, seed and view order. Show the proposed head next to both the concept and signed front at matched eye spacing, then inspect each angle at native scale. Distinguish any extra pixels from corresponding features. Keep the signed asset unchanged until the user signs off. Test the proposal as a separate input only at the user’s request.

Keep the native sheet private. Record the asset ID, exact file, SHA-256, decision and review link in the handoff. Pin the approved version in `proof/82-references/designs.json` with `layout` set to `four-view` for the one-row character sheet. Paths are relative to `.cache/references82/`. Use the front panel for crown and sole rows. Preserve previous versions for replay. Earlier signed fronts remain historical comparison inputs.

Run `.venv/bin/python proof/82-references/designs.py ID` to verify the approved file. If missing or changed, identify the exact input needed and stop dependent work. Use only the approved sheet and traceable derivatives for technical references. Record its hash with each branch. Judge likeness and shape against corresponding panels. Mark hidden geometry and newly generated detail as inferred. Design approval alone does not approve technical outputs or authorize spending.

Before expanding a turnaround, compare the first technical angles to the signed views at matching scale. Check the face, side projection, pose, wrist rotation and actual camera angle. Inspect coverage boundaries at source resolution and at the same spot in depth and normals. A seam, inconsistent band or apparent compression can change the sculpt even when the prompt specified flat colour. Missing fields leave this check open. Save a marked link to the failure. See the [Orla example](../../../proof/83-body/HANDOFF.md) for what to reject.

When a garment changes the shape, first inspect the direct photographic turn. Check the user's intended proportions, a real profile, both hands and the exposed skin. Keep a request for a different likeness or build separate from the signed character. For [Orla's follow-up](../../../proof/83-body/DIRECT.md) use the supplied face and approved design only as requested. The user rejected the mannequin as a source of shape. Exclude it from both generation and fitting. A coloured area can still produce relief in the maps. Compare the raw fields and the result of excluding suspect measurements in the shared viewer.
