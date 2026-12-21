---
name: thrum-casting
description: Establish the user-approved whole-subject reference for a Thrum asset. Use when creating or revising a character, creature, building or other asset from a description, sketch, portrait or image, or deciding which design to take into technical capture.
---

# Step 1 · Approve the complete asset

The user signs off on one image showing the whole subject with their edits. That exact version becomes the sole design reference for every later view, including the face. If the user already chose a complete image, keep that decision. No replacement render or second approval is needed.

## Before sign-off

Start from the supplied description or images. Describe visible attributes and supplied dimensions. Skip backstory. A portrait, a cropped wing or a facade can guide a proposal but leaves the rest of the design open.

Show the complete subject in one readable frame. Check the silhouette and all major parts, such as a person's hair through feet, a dragon's wings and tail, or a house's roofline and foundation. One view can leave the far side unknown. Give the user a full-resolution link and a comparison for revisions. Apply requested edits and get sign-off on the resulting image before making turnarounds, maps, close-ups or sculpts. A request to try an edit or a technical quality score does not approve the result.

For the development cast, `proof/82-references/character_look.py BRIEF` plans one 2K portrait-led mockup. Use a fresh slot, review cost and retries before submission and use `look_review.py BRIEF` to inspect the saved proposal. These helpers serve the design discussion only. Use the project's capture budget and holdout rules.

## After sign-off

Keep the native image private. Record the asset ID, exact file, SHA-256, decision and review link in the project handoff. Pin the selected version in `proof/82-references/designs.json` only after user approval. The path is relative to `.cache/references82/`. Preserve previous versions as history. A later edit needs sign-off on its own version.

Run `.venv/bin/python proof/82-references/designs.py ID` from the repository root to verify the approved file. If it is missing or changed, identify the exact input needed and stop dependent work. Never substitute a portrait, another attempt or a regeneration.

Use only the signed image and traceable derivatives for technical references. Record the signed hash for each branch. Keep earlier portraits and proposals out of generation, fitting, texturing and identity checks. Judge likeness against the signed image, using crops of its own pixels where useful. Mark hidden geometry and newly generated detail as inferred. Design approval alone does not approve technical outputs or authorize new spending.
