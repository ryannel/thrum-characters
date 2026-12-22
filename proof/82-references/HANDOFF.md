# Phase 2 · private reference studies

Use [References in the body workspace](http://127.0.0.1:5204/sculpt/?field=normal&light=36&page=inputs&step=3&v=2&walk=671e4ff62d69d1a5abb0262bd4e5f750d411faf85c4ac40661173f048c3a4825) for the selected Orla turn. **Full frame** and **Crop** compare independent estimates from the same colour source. **Target** shows the map used for scoring. The **Reference library** in the [gallery](http://127.0.0.1:5204/references/) keeps the earlier studies and sign-offs separate. Use **Review sculpt steps** in a locked camera study to inspect the exact incoming view. [Navigation and limitations](../../docs/ux-map.md).

For the historical technical study, open the [reviewed cast](http://127.0.0.1:5204/references/?batch=approved) or the [recipe and alternatives](http://127.0.0.1:5204/references/?batch=approved&guide=1). The [roadmap](../../docs/roadmap.md#phase-2-human-reference-generation) tracks completion. [Sanaa and Lev](http://127.0.0.1:5204/references/?batch=first) are the original pre-decision records from `f86bac3`. The test used the [frozen contract](freeze.md) from commit `a42e04d`. Both decisions refer to the unmodified originals. Both subjects are reserved again for the end of Phase 3. Use only the [development five](http://127.0.0.1:5204/references/?batch=development) when work on that phase begins.

## Additional head reference

22 December 2026 · Compare [the original portrait](http://127.0.0.1:5204/references/?person=orla&a=3de4a0359e05634feeb7764101ce72e4dcff11004148e5e0b817c6d316f831c6&b=e4f67dbe4bf13046afe32a90eddd5dde2896df8e3d406fa01ed77ddacec72e48&u=Front&v=Front&region=Face), [the approved full-body sheet](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=e4f67dbe4bf13046afe32a90eddd5dde2896df8e3d406fa01ed77ddacec72e48&u=Front&v=Front&region=Face) and the proposed head at matched eye spacing. In **Prompt & input**, check which file supplied the face. The [other angles](http://127.0.0.1:5204/references/?person=orla&a=e4f67dbe4bf13046afe32a90eddd5dde2896df8e3d406fa01ed77ddacec72e48&b=e4f67dbe4bf13046afe32a90eddd5dde2896df8e3d406fa01ed77ddacec72e48&u=Front&v=L+45&region=Fit&free=1) are proposals. Keep the approved body sheet and the new face decision separate.

Orla’s signed design came from `looks/orla-portrait-extreme.json` and her original 2,048 px square concept. The requested head experiment reuses that file, identity, clothing, model, thinking level, seed 12345, 21∶9 canvas and four-view order. Framing changes to head and shoulders at eye level. I chose 4K instead of the earlier 2K setting. Nano Banana 3 returned 6,122 × 2,624 in 53.0 seconds, one call, zero retries, $0.1531 estimated from usage against a $0.17 plan.

The [new front at native scale](http://127.0.0.1:5204/references/?person=orla&a=3de4a0359e05634feeb7764101ce72e4dcff11004148e5e0b817c6d316f831c6&b=e4f67dbe4bf13046afe32a90eddd5dde2896df8e3d406fa01ed77ddacec72e48&u=Front&v=Front&region=Face&native=1) has 318.81 px between pupils against 49.88 on the body sheet and 473.75 on the portrait. The aligned landmark distance is 2.17% of pupil spacing from the signed front and 2.63% from the original portrait. The slightly stronger dimples, lid shape and freckle distribution deserve separate visual review. Individual spots and the profile remain inferred. The signed body remains unchanged.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/82-references/face_sheet.py proof/82-references/looks/orla-portrait-extreme.json --check
```

This reopens the exact private portrait, original body request and saved head response in `.cache/references82/inputs/orla/face-sheet/portrait`. It reproduces the saved browser assets, checks [the head record](orla-head-sheet.json) and writes `links.json`. Omitting `--check` prints a plan. Reusing an attempted submission slot fails closed. No image bytes are tracked.

## Character sheet

For the [post-approval capture study](../83-body/HANDOFF.md), the user stopped Nano Banana and local experiments. Keep the approved sheet intact. The eight saved technical views are a failure case for checking the next workflow. No replacement set has been approved.

21 December 2026 · Start directly from the character prompt. One clothed four-view sheet is the design for sign-off. Keep the approved file and all panels together. No standalone portrait or front step. The earlier signed fronts stay available for comparison. The user approved [all four panels of Orla’s portrait-extreme sheet](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&v=Left&free=1) on 21 December 2026. Use only this design and its traceable derivatives for the new technical turn and Phase 3 trial. Verify with `.venv/bin/python proof/82-references/designs.py orla`. The [private input and receipt](#original-portrait-to-four-views) are pinned below.

[Orla’s four views](http://127.0.0.1:5204/references/?person=orla&a=31f9c9bd4c6a244616a2ef695d8077afc2babd9d49856bfc4c615c62d93b4953&b=31f9c9bd4c6a244616a2ef695d8077afc2babd9d49856bfc4c615c62d93b4953&v=Left&free=1) came directly from the [revised brief](looks/orla-projection.json), with no image attachment. One 4K request, $0.17 forecast, $0.160 estimated from usage, zero retries, 52.8 s. The [profile comparison](http://127.0.0.1:5204/references/?person=orla&a=df0bf954875c2b2c3208d2b45fdeeeb71470fe5ca265455828361167c00dc683&b=31f9c9bd4c6a244616a2ef695d8077afc2babd9d49856bfc4c615c62d93b4953&u=Left&v=Left&region=Torso&y=0.1&Y=0.1) shows a modest increase in forward projection. The new front looks slightly narrower and the [face](http://127.0.0.1:5204/references/?person=orla&a=df0bf954875c2b2c3208d2b45fdeeeb71470fe5ca265455828361167c00dc683&b=31f9c9bd4c6a244616a2ef695d8077afc2babd9d49856bfc4c615c62d93b4953&region=Face), pose and clothing details also changed. The prompts and input methods differ. These are design alternatives. Neither the stated measurements nor a change in anatomical volume can be verified from these views.

Replay with `THRUM_OFFLINE=1 .venv/bin/python proof/82-references/character_sheet.py proof/82-references/looks/orla-projection.json --attempt projection --review`. The private folder `inputs/orla/character-sheet/projection/` contains the submission, receipt and image.png (SHA-256 `f020c549ccdcb8120fe34a29a0c34417528fde0a1a041eaca926de5b05e2310a`). Record the approved one-row layout as `four-view` in the registry only after sign-off.

The [front and profile](http://127.0.0.1:5204/references/?person=orla&a=df0bf954875c2b2c3208d2b45fdeeeb71470fe5ca265455828361167c00dc683&b=df0bf954875c2b2c3208d2b45fdeeeb71470fe5ca265455828361167c00dc683&v=Left&free=1) and [matched faces](http://127.0.0.1:5204/references/?person=orla&a=c8736989d0eecb8a5e3b0ec98a97cf2b2e541c2c45578872f00cb1fab4026055&b=df0bf954875c2b2c3208d2b45fdeeeb71470fe5ca265455828361167c00dc683&region=Face) are a separate comparison. That one call had already used the signed front before the change of direction. It returned 6,122 × 2,624 pixels in 41.3 s for an estimated $0.148, no retries. The front closely repeats the source and adds a drawstring. The profile proposes torso depth and the feet are staggered in projection. The original front cannot validate either. Reopen with `THRUM_OFFLINE=1 .venv/bin/python proof/82-references/signed_turn_review.py --outfit` using the signed front and `inputs/orla/signed-outfit/first/` receipts and image under the private bank. The review script pins the output hash.

For a requested edit, use the exact four-view version the user selected. [This brief](looks/orla-projection-edit.json) pins the earlier clothed sheet as the sole input. Replay with `THRUM_OFFLINE=1 .venv/bin/python proof/82-references/character_sheet.py proof/82-references/looks/orla-projection-edit.json --attempt projection-edit --review`. Keep both private originals and the new receipts in `inputs/orla/character-sheet/projection-edit/`. Output SHA-256 `a7b947335705cf472ff47781035fed1678b73a9e447b43c571dcad748b17fe06`. One 4K call, zero retries, $0.17 forecast, $0.146 estimated from usage, 52.5 s.

In the [profile comparison](http://127.0.0.1:5204/references/?person=orla&a=df0bf954875c2b2c3208d2b45fdeeeb71470fe5ca265455828361167c00dc683&b=86d254ff19dad663a44de2d8ea831738f243d7c76ad0e54674a3deaba9afe062&u=Left&v=Left&region=Torso&y=0.1&Y=0.1), the tank projects about 12 pixels farther forward. In each native tile take the median green fabric edges over 11 rows centred at 34% of tile height, using green above red by more than 8 and above blue. The profile left edge moves from x 552 to 540. The front tank spans 479 pixels in both. This measures the garment outline only. The [matched front faces](http://127.0.0.1:5204/references/?person=orla&a=df0bf954875c2b2c3208d2b45fdeeeb71470fe5ca265455828361167c00dc683&b=86d254ff19dad663a44de2d8ea831738f243d7c76ad0e54674a3deaba9afe062&region=Face) have a mean landmark gap of 0.0059 eye spans. Some forehead freckles are more pronounced. The edit remains a proposal.

### Original portrait to four views

At the user's request, [this proposal](http://127.0.0.1:5204/references/?person=orla&a=df25d202af172b9495b3983c918e0cecbfb08725afece3cd23905bbb68ae1310&b=df25d202af172b9495b3983c918e0cecbfb08725afece3cd23905bbb68ae1310&v=Left&free=1) starts from the [original portrait](http://127.0.0.1:5204/references/?person=orla&a=3de4a0359e05634feeb7764101ce72e4dcff11004148e5e0b817c6d316f831c6&b=df25d202af172b9495b3983c918e0cecbfb08725afece3cd23905bbb68ae1310&region=Face) alone. The [brief](looks/orla-portrait-full.json) explicitly pins the image via `face_reference`. Old text-only briefs still ignore their historical portrait fields. No intermediate front or body image entered the request. Seed 12345, one 2K sheet, zero retries, 56.2 s, $0.10 forecast and $0.094 estimated from usage.

Run `THRUM_OFFLINE=1 .venv/bin/python proof/82-references/character_sheet.py proof/82-references/looks/orla-portrait-full.json --attempt portrait-full --review` with `sources/orla/concept.png` and the private `inputs/orla/character-sheet/portrait-full/` image and receipts. Image SHA-256 `5fac9ddf79057b7c221b438e217e016425b6892a8e6550dfa6b52f006eb2cdc9`. Front pupil spacing falls from 474 to 50 pixels. Fine freckles are lost. [Compared with C](http://127.0.0.1:5204/references/?person=orla&a=3b4fc09b9eb33b79a055c4014b58b9143439e2dc428aac2f882ea61158ad6668&b=df25d202af172b9495b3983c918e0cecbfb08725afece3cd23905bbb68ae1310&u=Left&v=Left&region=Torso&y=0.1&Y=0.1), the tank projection is 22 versus 20 px at green threshold 8. Threshold 16 fails to isolate enough tank pixels. A clear size increase remains unconfirmed. Keep this design pending review.

[One-word revision](looks/orla-portrait-extreme.json) · Same portrait, seed 12345 and settings. Only “very” became “extremely” in the submitted prompt. [Compare faces](http://127.0.0.1:5204/references/?person=orla&a=df25d202af172b9495b3983c918e0cecbfb08725afece3cd23905bbb68ae1310&b=d6d751ce6515f28e4b9d8e6401108f5c465ca703d871671094197657f63f900b&region=Face) and [profiles](http://127.0.0.1:5204/references/?person=orla&a=df25d202af172b9495b3983c918e0cecbfb08725afece3cd23905bbb68ae1310&b=d6d751ce6515f28e4b9d8e6401108f5c465ca703d871671094197657f63f900b&u=Left&v=Left&region=Torso&y=0.1&Y=0.1). The green tank projects 23 versus 22 px at threshold 8. That 1 px difference is smaller than the 3 px spread in the earlier text-only repeat. Posture and shading also changed. The wording alone did not establish a clear increase.

Replay with `THRUM_OFFLINE=1 .venv/bin/python proof/82-references/character_sheet.py proof/82-references/looks/orla-portrait-extreme.json --attempt portrait-extreme --review` and private `inputs/orla/character-sheet/portrait-extreme/` files. Image SHA-256 `3c8622bf14b54809f9d9483509be5e12c8d2370d6d4f61f18c66c8ddb229d471`. One 2K sheet, no retries, 51.3 s, $0.10 forecast and $0.099525 estimated from usage.

### Character seeds

[Character sheets](character_sheet.py) use a fixed integer per development subject for new proposals, prompt tweaks and edits. The seed belongs to the character and stays constant across attempts. Compare these two dry runs. Both plan Orla with seed 12345. Only the second reads the earlier four-view sheet.

```sh
.venv/bin/python proof/82-references/character_sheet.py proof/82-references/looks/orla-4.json
.venv/bin/python proof/82-references/character_sheet.py proof/82-references/looks/orla-projection-edit.json --attempt seed-check
```

The plan pin covers the seed. [The sender](capture.py) passes it in [generation_config.seed](https://aistudio.google.com/api-reference/interactions-api) and records it in submission.json. A provider rejection consumes the attempt without an unseeded retry. New review records include the requested seed. The two archived Orla proposals above are unseeded and retain their original keys. Reopen them with their original review commands. Their original random state is unknown.

[Three text-only 2K sheets](seed_trial.json) used Nano Banana 3 with high thinking and seed 12345. The script starts from the original Orla brief and inserts just one phrase in C. The offline test verifies the actual request bodies using a mock. Three successful calls, zero retries, 118.1 s provider time, $0.24 estimated before submission and $0.270 from usage.

- [A and B](http://127.0.0.1:5204/references/?person=orla&a=774c7e57706867a6f9d06efaf9461e1b4afae4fd8b18658eb9e20d7e117d687e&b=4069eb070234443d872977ebbca5bfb394348323a041d5a8b5539b1044f8ad8f&region=Face) had identical requests. The decoded RGB and file hashes differ. Curls, arm spacing and fit changed. After alignment on the pupils, the mean gap across 25 facial landmarks was 1.92% of pupil spacing.
- [A and C](http://127.0.0.1:5204/references/?person=orla&a=774c7e57706867a6f9d06efaf9461e1b4afae4fd8b18658eb9e20d7e117d687e&b=3b4fc09b9eb33b79a055c4014b58b9143439e2dc428aac2f882ea61158ad6668&region=Face) differed by 1.45% and B and C by 2.09%. Each face has roughly 50 pixels between pupils. Those differences are around one source pixel. They measure broad alignment, with limited precision for small features. They do not establish matching skin detail or a benefit over other seeds.
- [Profile A versus C](http://127.0.0.1:5204/references/?person=orla&a=774c7e57706867a6f9d06efaf9461e1b4afae4fd8b18658eb9e20d7e117d687e&b=3b4fc09b9eb33b79a055c4014b58b9143439e2dc428aac2f882ea61158ad6668&u=Left&v=Left&region=Torso&y=0.1&Y=0.1) and [B versus C](http://127.0.0.1:5204/references/?person=orla&a=4069eb070234443d872977ebbca5bfb394348323a041d5a8b5539b1044f8ad8f&b=3b4fc09b9eb33b79a055c4014b58b9143439e2dc428aac2f882ea61158ad6668&u=Left&v=Left&region=Torso&y=0.1&Y=0.1) show similar projection. The green tank extends 19, 16 and 20 pixels in front of its waist edge respectively. The [script](seed_trial.py) samples the leftmost green fabric from 28–36% of panel height relative to 39%, with 11-row medians. Two colour thresholds give the same numbers. A 1 px gain over A is smaller than the 3 px repeat difference. Clothing, posture and framing affect this measure.

Run `THRUM_OFFLINE=1 .venv/bin/python proof/82-references/seed_trial.py --review` to validate all three records, republish the native panels and compare against the saved report. Private inputs are image.png, submission.json and outcome.json in each of `.cache/references82/inputs/orla/character-sheet/seed-{a,b,c}/`. Keep the seed fixed for revisions, use the chosen sheet when exact likeness matters and archive its pixels for replay. These trials do not constitute design approval.

## Signed designs

Start new designs with the [character sheet](#character-sheet). For historical replay the user signed off on [these five whole subjects](http://127.0.0.1:5204/references/?looks=ba54f42e6469e307ffeef474fe2b58e6aeaf8f78484ecc66e3613a9c81d2c1ec) on 21 December 2026. Orla and Arun use fieldlook4, Mara fieldlook3, Ivar and Ren fieldlook2. The [current registry](designs.json) replaces Orla’s front with her signed sheet. The two early turnaround scripts explicitly use [the original front registry](signed-front.json). Earlier portraits, wardrobe attempts and head-led technical sets are history only. Keep them out of capture, fitting, texturing and identity evaluation for these designs.

```sh
.venv/bin/python proof/82-references/designs.py orla
THRUM_OFFLINE=1 .venv/bin/python proof/82-references/designs.py --publish
```

The first command verifies one local original. In a new capture script, use `designs.approved(name)` to read the verified record and bytes, and persist the design hash with each derivative. The second command registers just the five signed images for local review. It needs no portrait, prior attempt or provider. [Orla](http://127.0.0.1:5204/references/?person=orla&a=c8736989d0eecb8a5e3b0ec98a97cf2b2e541c2c45578872f00cb1fab4026055&b=c8736989d0eecb8a5e3b0ec98a97cf2b2e541c2c45578872f00cb1fab4026055&region=Face&free=1&native=1) shows one image at two scales. The full view and detail come from the same pixels. This historical single view has been superseded. The user asked for a ten-view trial and an initial 3D sculpt of Orla only.

## Orla ten-view trial

21 December 2026 · [Match the eyes](http://127.0.0.1:5204/references/?person=orla&a=c8736989d0eecb8a5e3b0ec98a97cf2b2e541c2c45578872f00cb1fab4026055&b=abd8c71bdaef7089ac5d68f172df1b4ee763d14c0c7241d82fafc9b8707276c5&region=Face), [see native pixels](http://127.0.0.1:5204/references/?person=orla&a=c8736989d0eecb8a5e3b0ec98a97cf2b2e541c2c45578872f00cb1fab4026055&b=abd8c71bdaef7089ac5d68f172df1b4ee763d14c0c7241d82fafc9b8707276c5&region=Face&native=1) or [match eye height and soles](http://127.0.0.1:5204/references/?person=orla&a=c8736989d0eecb8a5e3b0ec98a97cf2b2e541c2c45578872f00cb1fab4026055&b=abd8c71bdaef7089ac5d68f172df1b4ee763d14c0c7241d82fafc9b8707276c5&region=Fit&z=1.1095&y=0.0205). Choose the other angles on B. Only the signed fieldlook4 image went to Nano Banana. The prompt describes the coverings in words. One 8K colour request, zero retries, $0.50 forecast ceiling, $0.404 estimated from usage, 76.8 s. The local submission guard is paused again.

Run `THRUM_OFFLINE=1 .venv/bin/python proof/82-references/signed_turn_review.py` from the root (6 s). Keep the signed original, local landmark detector and private `.cache/references82/inputs/orla/signed-ten/first/` image.png, submission.json and outcome.json. Replay checks the request against [the plan](signed_turn.py), verifies the pinned output and restores both sides without the older portraits. Output SHA-256 `8033dbf7845463e86205a6d16a76834b5024804a3192c9339d4ba48ce9f9cd91`.

The 9,984 × 6,656 image has ten uncropped cells. The first eight bodies span 3,053–3,078 pixels. The front reads as Orla. Pupil spacing rose from 101 to 131 px and mouth width from 88 to 109 px. The mouth is about 4% narrower relative to the eyes. After aligning the eyes, 25 detected facial points differ by a mean 3.03% of pupil spacing. This describes the two front images only. Freckles are lighter and their exact placement is unverified. Side and rear anatomy are predictions.

Brows and lashes remain. Hands repeat the relaxed curl of the design, limiting finger separation. Blue covers the outer hips. Camera names describe requests. [The low view resembles another rear oblique](http://127.0.0.1:5204/references/?a=abd8c71bdaef7089ac5d68f172df1b4ee763d14c0c7241d82fafc9b8707276c5&b=abd8c71bdaef7089ac5d68f172df1b4ee763d14c0c7241d82fafc9b8707276c5&free=1&person=orla&u=R+135&v=Low). Check actual pitch and pose before fitting. No technical approval, maps, regional images or fit.

## Character design

[Review the revised lineup](http://127.0.0.1:5204/references/?looks=a4edfdf1cf2034747b7db29768c97a360b3249256f316d777dcbb68eea8e8c71) and [check faces and necks at matched eye spacing](http://127.0.0.1:5204/references/?looks=a4edfdf1cf2034747b7db29768c97a360b3249256f316d777dcbb68eea8e8c71&tab=neck). Run `THRUM_OFFLINE=1 .venv/bin/python proof/82-references/look_review.py --revised` to restore this version. In addition to the originals below it checks `fieldlook3` for Orla, Arun and Mara and `fieldlook4` for Orla and Arun. [Revision records](looks/revisions.json) pin the render and framing for each attempt, with the selected proposal last. Use Before and after to open a pair and switch either side to an intermediate attempt. Keep the approved face and body coherent if the chosen build changes the cheeks, jawline or neck. This historical comparison documents the selection.

Open [the five 2K mockups](http://127.0.0.1:5204/references/?looks=0fe6e5749e0201f2100e09d9fb25310642cce17d691945bee9b92e8da09657b8), [equal heights](http://127.0.0.1:5204/references/?looks=0fe6e5749e0201f2100e09d9fb25310642cce17d691945bee9b92e8da09657b8&tab=fit) or [the portrait pairs](http://127.0.0.1:5204/references/?looks=0fe6e5749e0201f2100e09d9fb25310642cce17d691945bee9b92e8da09657b8&tab=faces). From the repository root, replay with `THRUM_OFFLINE=1 .venv/bin/python proof/82-references/look_review.py --lineup`. It needs the five original portraits and private `.cache/references82/inputs/<name>/fieldlook2/first/` images and receipts. The [framing anchors](looks/framing.json) pin the outputs and record approximate crown and sole rows for display. Only the viewer scales these images. Select a character to inspect the untouched originals. Five calls, 172.6 seconds of provider time and $0.392394 estimated from token usage. These were the first proposals.

Orla’s jacket and jeans image is a separate, unapproved design proposal. The earlier technical sets do not establish her likeness. With the original portrait and private `inputs/orla/fieldlook/first` receipt and image in place, run `.venv/bin/python proof/82-references/look_review.py proof/82-references/orla-look.json` offline and open the printed link. Check Fit, Face and Cheek at 1∶1. The source and result have 474 and 385 pixels between pupils respectively. Finer eye and skin features visibly soften. This single draw cannot isolate the cause.

Use the [five asset descriptions and silhouette checks](wardrobe.md) to compare the proposed wardrobe with the original Phase 2 silhouettes. The archived jacket proposal pins its private request and output by hash. Describe only visible attributes in new briefs. Follow the [casting skill](../../.agents/skills/thrum-casting/SKILL.md) before any new work. The original 8K request cost an estimated $0.379. The CLI now plans 2K only. Use these portrait-led tools only for pre-approval proposals and historical replay.

## Reopen

From the repository root, use the [installed tools](../../README.md#install-the-tools) and the existing server. Start it only if needed.

```sh
.venv/bin/python proof/80-surface/serve.py --port 5204
```

### One-command review replay

With the private originals in place, run this from the repository root to restore the complete approved cast and its diagnostic tabs. Open [the reviewed gallery](http://127.0.0.1:5204/references/?batch=approved) after it finishes.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/82-references/review_pack.py
```

Use `--plan` to print the 62 required paths and their SHA-256 digests. The inputs are 61 private images and the archived landmark detector, 1,461,932,308 bytes in total. The script checks the seven original decisions and candidate links, replays the approved sets and restores missing or damaged diagnostic images. A cached run also rechecks the projected opening counts. It needs no provider credentials, receipt directory or new acceptance decision. Prior study images are separate. Historical comparisons that need those inputs show an archive notice in the guide.

Use `--refresh` to repeat every export and compare all numerical studies with the saved reports. Use `--isolated` to perform the same check in a disposable local workspace, repeat it from cache and recover a deliberately damaged copy of one diagnostic. These longer checks need the Node dependencies and local build tools. Both modes use the same seven approved inputs. For just one person or one field, use the commands under [Selected sets](#selected-sets).

The [complete isolated run](pack_replay.json) reproduced the seven original decisions and pre-decision links. Rebuilding the whole study from the selected inputs took 919 seconds, checking the cache 12 seconds and restoring one damaged edge map 10 seconds. Keep the hardware and concurrent jobs in mind.

Open [Clothing](http://127.0.0.1:5204/references/?batch=approved&guide=1&chapter=clothing) or select another topic under **Why this recipe?**. The copied URL keeps the chapter and display mode. On [Orla](http://127.0.0.1:5204/references/?study=back) A is the edited swimsuit with straps and B the V colour mask.

Choose two sheets and a region. The filmstrip switches both cameras when the angle exists on both sides. Drag and wheel affect both. Hold Shift to change just one. **1∶1** resets the magnification to one display pixel per source pixel. Mark the symptom and record the suspected cause separately, copy the link and open it again in a fresh session. The hash on each side opens its review record. The original source SHA and crop rectangle identify a pixel even when a new set supersedes this one. Native colours are decoded from the archived PNG or JPEG. The skin proxy thresholds warm pixels inside the main silhouette against blue clothing. It can include eyes, mouth or hair. It measures projected coverage only.

## Selected sets

Start at [Orla](http://127.0.0.1:5204/references/?set=2b7f55e07ae73c67b333b9ad75b8817ff8621a42d977e0fbd3007c4b63a076f4). **Turn** starts with the angles free. The other tabs compare aligned regions. **Coverage mask** shows candidate colour pixels in white. **Coverage** toggles the smaller measurement windows. The report below the panels explains registration, cost, limitations and the rough probes. Pick an experiment in the comparison menu to leave the selected set. Preserve the entire copied URL. `set` pins the evaluation and decision, `a` and `b` pin specific image records, and `mx` and `my` store a pixel in the displayed tile. A hash link opens its data. Failure to resolve a build leaves inspection open.

From the repo root, before any provider work, plan an offline replay with [sets.py](sets.py). [Approvals](approvals.json) bind an assessment to a technical report, source checksums, cost and derivation choices. [Capture receipts](captures.json) pin the conditioning graph. The [study registry](sources.json) also contains negative controls, which are unnecessary for a selected replay.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/82-references/sets.py plan orla
.venv/bin/python proof/82-references/sets.py replay orla
.venv/bin/python proof/82-references/sets.py export orla --group body --view Front --output .cache/references82/orla-front.npz
.venv/bin/python proof/82-references/review_check.py --full orla
.venv/bin/python proof/82-references/offline_proof.py orla
```

Replay accepts several names. It reports each missing file, attempts the other names and returns failure for unresolved gaps. Restore the exact input and rerun. `offline_proof.py` tests this in a temporary copy. It needs the local environment, native build tools, the archived landmarker and only the originals in the plan. It excludes submission credentials, the generation program, provider receipts and the viewer cache. The browser check needs Playwright, Chromium (or `--chrome /path/to/executable`), the running viewer and the archived early Orla cut study for the historical-link test. The browser only connects to loopback.

Use a fresh output filename for each export. Other examples are `--group head --view Front` and `--group detail --view Sole`. Read the NPZ with `allow_pickle=False`. `colour`, `foreground`, `valid`, `depth`, `normal`, `blueCoverage`, `colourCandidate`, `backFacing` and `lowConfidence` all share a grid. The body export includes `nativeColour` and `nativeColourCandidate` at double resolution. Map a field pixel centre to the mean centre of its 2 × 2 source samples. Normal vectors use camera X right, Y up, Z towards lens. Unsupported samples have NaN depth and zero normal. Use `valid & ~lowConfidence` to select the most reliable first hits. A colour candidate alone says nothing about the matching depth. Rejected back-facing directions have their own flag. `derivedNormals` marks slopes computed locally. Preserve this dependency even at points outside the uncertainty band.

Body grey values use (grey − 128) / 224, the hand and foot atlas (grey − 128) / 900, both nominal metres towards the lens. The head uses the earlier inverse distance palette and the prior fit's orientation only. Each source has its own local frame and estimated scale. Treat all depth as relative. The reported body cameras are effective estimates on the 600 px fit grid. Cardinal orientations stay fixed. Do not copy offsets into another grid unscaled. The three hand and three foot views describe a requested anatomical right side. A visible wrist or ankle cut is intentional. Check pose and actual handedness before any left-side inference.

### New evidence and acceptance

The local optional `.cache/references82/limit-to` file restricts submission to the one subject it names. It is now set to `paused`, which matches no subject. No new submissions are needed to reproduce this study. Verify the historical program at its frozen revision with `.venv/bin/python proof/82-references/contract.py`. Current main differs in `pipeline/banana.py` (portrait backstory removal) and `proof/82-references/capture.py` (optional seed forwarding). The original contract matched in a clean extract of `pipeline` and `proof/82-references` at `a42e04d`. Preserve the original contract. After restoring the two review sets, run `.venv/bin/python proof/82-references/first_results.py` to verify that both original reports and pre-decision links still match [the recorded pair](first.json).

[generate.py](generate.py) plans a subject by default. Its budget includes one 8K body and five 4K requests, no automatic retries. Use the existing reviewed 137-clean hairless turn, its two fields and an adult design. Confirm the plan against the authorised scope before the separate `--submit PLAN_PIN` operation. Input changes invalidate the pin. A started request occupies its slot even on failure. The optional normal pass has a predefined local derivative alternative. A 400 there permits the independent hand and foot requests. A quota error stops the batch. Never move a failed submission out of the way to generate a replacement. Preserve both first attempts before any holdout repair.

After inspecting the raw images, use `intake.py NAME` to verify the response and parent bytes, record the candidate, compute any axis correction and publish the crops. Run `sets.py evaluate NAME` offline, inspect it in the viewer, and check [the review procedure](../80-surface/thrum-merge-review/SKILL.md). Use `sets.py accept NAME --pin REPORT_DIGEST --decision 'findings and exclusions'` only for usable evidence. A failed gate cannot be overridden by the note. Replaying a signed-off set never repeats intake or requests a new judgement. The decision concerns reference usefulness and carries no distribution licence.

## Replay the exploration

Use the reviewed local sources in [sources.json](sources.json). Keep the originals and receipts under `.cache/references82/inputs/<person>/<role>/first/`. The receipts contain private prompts and provider information. Retain the Phase 1 and earlier study inputs at the paths in [bank.py](bank.py). The archived detector is `.cache/face_landmarker.task`. No provider is contacted.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/82-references/bank.py orla --plan
.venv/bin/python proof/82-references/bank.py orla
.venv/bin/python proof/82-references/rough.py orla shaded > .cache/references82/shaded.jsonl
.venv/bin/python proof/82-references/rough.py orla orbit --counts 4 6 8 > .cache/references82/orbit.jsonl
node proof/81-sculpt/validate.mjs .cache/references82/orbit.jsonl
```

The local viewer needs `.cache/references82/review` and the [Phase 1 review store](../81-sculpt/HANDOFF.md). Preserve historical review blobs, including colour-only versions before field registration. Missing exact keys must stay missing. Registration checks digests before reuse. Repeating the job restores a damaged derivative. Resolve a missing source by restoring the approved bytes. Never fill gaps by calling the provider.

## Online intake is separate

`capture.py orla shaded` prints a plan with the exact source, model, prompt, forecast and pin. The separate `--submit PIN` makes **one** request on the configured Gemini project. It refuses to overwrite a submitted slot. Review the colour, plan each derivative, and sign off each batch budget before submitting. Refusal ends that request. A failed transfer has unknown billing until reconciled. The [ledger](attempts.json) counts delivered usage at [standard published prices](https://aistudio.google.com/docs/pricing#gemini-nano-banana-3). It excludes prior head creation, historical body studies and unpriced failures. No account balance, licence grant or invoice is implied. Keep raw artwork and fields out of Git and open releases.

## Camera and field checks

The [control](control.py) requires the existing HM08 template and study 78 clothing, including boots. It writes the summary in the study directory and emits validator inputs on stdout. The second command group uses private generated observations. Same-sheet comparisons use common nominal scoring cameras. The measured records retain the original registered export keys. See [field decoding](fields.py) before supplying the maps to any other fitter.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/82-references/control.py > .cache/references82/control.jsonl
node proof/81-sculpt/validate.mjs .cache/references82/control.jsonl
.venv/bin/python proof/82-references/garment.py > .cache/references82/garment.json
.venv/bin/python proof/82-references/fields.py orla swim smooth orbit atlas fine
.venv/bin/python proof/82-references/refits.py orla orbit > .cache/references82/orbit.json
.venv/bin/python proof/82-references/refits.py orla fine --counts 4 6 8 front6 rear6 > .cache/references82/fine.json
```

The Antigravity pilot is a private JPEG at `.cache/references82/subscription/sheet.jpg`. Preserve the exact bytes for replay. It used the API text pilot's brief with extra credits disabled. No relay session or CLI is needed to inspect it. The CLI itself was staged outside version control.

## Test the coverage and identity decision

Use **Coverage** in the [V mask comparison](http://127.0.0.1:5204/references/?study=contour&areas=1). The linked windows are defined in fractions of the body bounding height. Front and back show the same windows. Inspect the skin proxy beside colour before interpreting them. Check each side profile separately. A band that disappears in the normal map can still have changed the colour silhouette. Use **Mark a spot** on the exact build to record the disagreement. Compare registration using the matching half-resolution grid, then return to the native sheet for texture.

Run from the root with the archived sources in place. The command with no person on bank.py refreshes the entire *development study*. It does not create new captures. The camera trial takes longer than the image samples.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/82-references/bank.py
.venv/bin/python proof/82-references/likeness.py > .cache/references82/identity.json
.venv/bin/python proof/82-references/texture.py orla body subscription ten guided matched orbit shaded-bust atlas fine wide > .cache/references82/samples.json
.venv/bin/python proof/82-references/revision.py beach recut > .cache/references82/revision.json
.venv/bin/python proof/82-references/coverage_study.py multi scan zones beach recut contour core scanmaps zonemaps recutmaps contourslope > .cache/references82/coverage.json
.venv/bin/python proof/82-references/refits.py orla contourslope --counts 4 rear6 8 > .cache/references82/orla-contourslope.json
.venv/bin/python proof/82-references/challenge.py --planes > .cache/references82/challenge.json
.venv/bin/python proof/82-references/parts.py orla arun mara ivar ren
.venv/bin/python proof/82-references/normal_study.py
.venv/bin/python proof/82-references/normal_control.py
.venv/bin/python proof/82-references/ledger.py
```

[Sources](sources.json) is a study registry, including intentionally unsuccessful comparisons. Intake records exact existing bytes after inspection. It never grants production approval. A source from the API has the raw PNG, submission and outcome side by side. The colour half-size grids are local 2 × 2 box reductions. Every field request uses the full parent, transferred as a high-quality JPEG if over 14 MB. Its exact conditioning hash is in the receipt. An unexpected HTTP result stops submission. The first shaped-mask request (local) returned 400 with unknown cause. The V-mask normal pass also returned HTTP 400. Google reported a block for unspecified reasons. These two failures and the two earlier limit responses have no usage data. The registry marks the local slope diagnosis explicitly. No failed request is resubmitted by the replay. Keep failures even when a subsequent plan succeeds.

Set a single subject in the optional private file `.cache/references82/limit-to` to fence submissions during focused experiments. This restriction applies only to paid calls.

## Inspect colour coverage in three dimensions

Run the following offline after publishing the three candidate colours, their registered fields and the filtered slope variants. This supplementary study has separate keys and never changes the approval. It reuses Phase 1 exports or rebuilds them from the registered fields.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/82-references/footprint.py orla zoneplane recutplane contourplane > .cache/references82/footprint.json
cmp .cache/references82/footprint.json proof/82-references/footprint.json
```

Open [the surface study](http://127.0.0.1:5204/references/?study=cutsurface). Choose 4, 6 or 8 colour views in either channel menu. The filmstrip rotates the inspection camera. It leaves the chosen observations fixed. Follow **Trace a conflict** to see a candidate and a conflicting blue sample in the centres of their native images. Check the adjacent angles before attributing a pink region to a change in cut. A bad rough wrist can hit the hip in profile. The saved source evidence is valid even if the rough correspondence is wrong.

## Review a group

Open [Reviewed cast](http://127.0.0.1:5204/references/?batch=approved), [First attempts](http://127.0.0.1:5204/references/?batch=first) or [the current catalogue](http://127.0.0.1:5204/references/?batch=current). Toggle the view above the gallery. Select a character to open the corresponding comparison. **Copy link** pins the exact list of evaluation and approval records, in order, even after subsequent approval changes. Use **First attempt** and **Review decision** on either holdout. The report hash, selected angles, source pixels and mark stay fixed across those two records. A recorded estimate excludes old head inputs and failures with no usage receipt. Both Orla and Lev use depth-derived body normals. Check the horizontal normal reversal on Mara.

Check **Head maps** when the convention is uncertain. Exclude the cut neck edge from the boundary sign test, retaining the actual interior votes. Use the existing five head sheets to compare the original and updated tests.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/82-references/neck_check.py > .cache/references82/necks.json
cmp .cache/references82/necks.json proof/82-references/necks.json
```

## Repeat the transfer checks

After a replay, run the camera and sampling checks on the same list of people. The sampling check compares each person with **every other guide in the supplied list**. Preserve that list when quoting a rank. The earlier chest-covering sheets with measured depth exist for Arun, Mara and Ivar. The same local plane calculation on both cuts keeps a changed normal source out of this comparison. For Ren use just `contourplane`. Keep the main approval and the supplementary surface measurements distinct.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/82-references/framing.py orla arun mara ivar > .cache/references82/framing4.json
.venv/bin/python proof/82-references/sampling.py orla arun mara ivar > .cache/references82/sampling4.json
.venv/bin/python proof/82-references/bank.py ivar --only multi coreplane contourplane
.venv/bin/python proof/82-references/footprint.py ivar coreplane contourplane > .cache/references82/ivar-area.json
```

Open **Centring** from the set to see camera errors. The test holds the rough mesh fixed and changes how the camera lines up with the image. Full mask search fits to the target it scores. The angle selector switches between the two unused obliques. **Surface coverage** compares projection from four, six or all eight original colour cameras. Publishing either diagnostic uses a short lock on the shared catalogue. Independent character jobs may finish in either order. The catalogue points at the current decision. A cold replay also restores the link to the same report before approval.

## Regenerate the supporting studies

For a single character, ordinary `sets.py replay` restores the measurements, colour selectors, reloaded rough comparisons and the decision. To add the optional diagnostics to a clean review store, run the following. They use the same local originals. A whole group can use the last command alone. Budget roughly one minute per subject for exporting and reopening all 24 full-size NPZs. Only one temporary NPZ is needed at a time. Add a further 70–90 seconds per person for the isolated copies. A previously unseen cache also incurs the initial rough fit.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/82-references/sets.py replay orla
.venv/bin/python proof/82-references/validate_views.py orla > .cache/references82/orla-check.jsonl
node proof/81-sculpt/validate.mjs .cache/references82/orla-check.jsonl
.venv/bin/python proof/82-references/patches.py orla
.venv/bin/python proof/82-references/framing.py orla
.venv/bin/python proof/82-references/footprint.py orla approved
.venv/bin/python proof/82-references/suite.py development --isolated > .cache/references82/check-development.json
```

[The group report](development.json) includes the approved report keys, camera and overlap measurements, normal conventions, upper bounds on colour coverage, field support, patch tests, prices and replay evidence. Compare content keys independently of elapsed time. The GLB validator checks the reloaded files for structural errors. Its projection counter is zero for this check. [Framing](framing.py) separately verifies the baseline raster overlaps in the two unused angles. The clean replay omits provider scripts and receipts. The extra study runner needs the installed Python dependencies, Node dependencies and archived detector, with no API credentials.

- **Field support** shows grey green on valid directions, amber on low confidence, pink on rejected directions and blue on missing fields. Front-facing Z is positive. Preserve the source and uncertainty flags.
- **Cheek angles** uses aligned 184-pixel windows. Switch both panels to **Fine** and then **Finest residual**. Select the same oblique on both sides. A always shows the front patch. Mark it to change the destination of **Trace to native pixels**. The two originals open at 1∶1, centred at approximate correspondences. Keep the patch URL with the original note. The native link makes a separate annotation.
- **Body samples** opens a 64-pixel primary window beside its reprojected colour. **Reduction control** keeps the site and switches to an enlarged copy of the aligned 4K colour. The trace returns to the centre of both original windows. Missing sites failed the visibility or window size requirement.
- **Identity** starts with two obliques on the same sheet. B is reflected. The angle selector names its original view and the mark uses the original pixel. **Closest other** loads a different named character as a control only. **Against guide** uses the actual same-angle head without reflection. **One guide** and **Eight guides** refer to the early five-character trials.
- **Colour edges** maps the vertical change in direction on the approved field grid. Follow a row to the strongest strip, switch the right channel to depth or decoded normals and inspect the adjacent folds. Confirm both endpoints were low confidence. Turn to the back as well.
- **Choose views** uses independent A and B source switches above the panels. The lower filmstrips change only the inspection angle. A copied URL includes both bitsets in orbit order, even when no cameras are selected. **Six rear** uses the rough fitting views. **Six colour** uses the four diagonals with front and rear. Regional scores refer to area on the fixed rough surface. The two support bytes in the diagnostic PNG are decoded by the viewer.
- **Opening test** in **Surface coverage** or **Choose views** draws a projected neckline or hip window. Compare [two depths on identical sources](http://127.0.0.1:5204/references/?study=selected&person=orla&l=eight&r=eight&region=Neckline&opening=v&drop=26&dropB=31). Turn on **Separate tips** for independent sliders. For a clothing comparison use the same tip and the same camera set on both sides. Inspect the last third and its sample count separately. Character buttons keep a compatible study, angle and opening. They clear pixel marks and notes. Use the explicit copied URL to return to a particular issue.
- **Registration** keeps all eight colours. Change the channel on either panel to vary the assumed error. The square around a projected point must remain inside eligible pixels. The number in the readout uses native pixels. The [coverage gallery](http://127.0.0.1:5204/references/?batch=approved&tab=surface) and [offset gallery](http://127.0.0.1:5204/references/?batch=approved&tab=shift) pin each map as well as each assessment. The card opens the exact diagnostic with its baseline.
- **Surface coverage** on an approved set uses that exact approval’s GLBs. **Coverage and normals** compares them against the same colour projected with the common filtered slopes. To recreate the alternative, publish `contourplane` and run `footprint.py NAME contourplane` separately. The historical alternatives under **Why this recipe?** require the study originals and their own diagnostics.

For the [complete report](cast.json), use the same seven names in this order. The first command alone is enough for the seven decisions, candidates, exports on demand, matched rough links and standard review tabs. Only repeat the isolated run for a clean reproduction or regression. It adds 7 × 24 temporary exports, all auxiliary measurements and seven isolated acceptance checks. Reserve about twenty minutes on this Mac.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/82-references/sets.py replay orla arun mara ivar ren sanaa lev
.venv/bin/python proof/82-references/contract.py
.venv/bin/python proof/82-references/first_results.py
.venv/bin/python proof/82-references/suite.py cast --isolated > .cache/references82/check-cast.json
.venv/bin/python proof/82-references/body_samples.py orla arun mara ivar ren sanaa lev > .cache/references82/check-skin.json
cmp .cache/references82/check-skin.json proof/82-references/skin_overlaps.json
.venv/bin/python proof/82-references/seam_review.py orla arun mara ivar ren sanaa lev > .cache/references82/check-edges.json
cmp .cache/references82/check-edges.json proof/82-references/edges.json
.venv/bin/python proof/82-references/turns.py > .cache/references82/check-turns.json
.venv/bin/python proof/82-references/angle_cost.py > .cache/references82/check-subsets.json
cmp .cache/references82/check-subsets.json proof/82-references/subsets.json
.venv/bin/python proof/82-references/openings.py > .cache/references82/check-openings.json
.venv/bin/python proof/82-references/tolerance.py orla arun mara ivar ren sanaa lev > .cache/references82/check-tolerance.json
cmp .cache/references82/check-tolerance.json proof/82-references/tolerance.json
.venv/bin/python proof/82-references/review_check.py --full orla arun mara ivar ren sanaa lev
```

For the [original conditions as well](turns.json), run `bank.py orla arun mara ivar ren --only fine multi` and add `--controls` to `turns.py`. After restoring the three [Orla surface comparisons](#inspect-colour-coverage-in-three-dimensions), use `openings.py --controls` to reproduce [all 60 measurements](openings.json). Each frame records its actual person and source digest. The alternative controls are display-only. Retaining separate five- and seven-person comparisons is essential.

With the historical comparisons present, `review_check.py --links` opens the Phase 2 links in the roadmap and study notes in local Chromium. The private file `.cache/references82/links.json` lists the requested and opened locations and any missing sources. The browser test needs approval to launch Chromium on a restricted host. Rebuilding the measurements does not require the browser.

## Additional clothing and illustration studies

Use the full local experiment archive for these optional comparisons. The approved review pack remains independent of them. Run each command in its own process from the repository root. Read the results in [the study](README.md#orla-after-the-frozen-trial).

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/82-references/cut_test.py halter inlay hip
.venv/bin/python proof/82-references/cut_fields.py inlay
.venv/bin/python proof/82-references/cut_fields.py hip
.venv/bin/python proof/82-references/direct_test.py words mannequin regions round minimal gap sides photo pigment
.venv/bin/python proof/82-references/paint_marks.py
.venv/bin/python proof/82-references/swimmer_review.py evaluate arun
.venv/bin/python proof/82-references/swimmer_audit.py arun --preview
.venv/bin/python proof/82-references/followup_cost.py
```

Compare with cuts.json, cut-fields.json, hip-fields.json, direct.json, paint-marks.json, the flagged [Arun candidate](http://127.0.0.1:5204/references/?study=mensurface&person=arun), swimmer-arun-preview.json and followup_cost.json. Run the original Orla review first. The edits require cut-sources.json. The male trial lives under swimmer-v2 in the private bank. Its separate catalog publishes v2 aliases on loopback. Keep the [transfer guard](swimmer-freeze.md) closed. No subsequent holdouts were run.

[The preferred colour draw](http://127.0.0.1:5204/references/?study=minimal) is A, role `round`. Keep that original as the visual comparison. Never feed it into a text-only draw. [The local hip correction](http://127.0.0.1:5204/references/?study=sides) takes that exact turn as the sole input. Use `alternate.py sides` to print the edit plan and verify the source digest. Inspect both outer hips, cheeks and hands before using the extra pixels. The approved frozen reference stays separate. Discuss additional draws before submitting them.

For the [single-draw colour candidate](http://127.0.0.1:5204/references/?study=pigmentedit), B is `pigment`. Run `.venv/bin/python proof/82-references/direct.py pigment` for the text-only plan. [Shading](http://127.0.0.1:5204/references/?study=pigment) compares the flat `photo` control with this variation. The skin measurements in direct.json are contrast only. Do not compare these draws against technical fields from a different body.

To read a prompt with its exact input digest, run direct.py with words, headonly, mannequin, regions, round, minimal, gap, photo or pigment, or alternate.py with sides, halter, inlay, hip, hipmaps-depth or hipmaps-normal. These are offline plans. A null input means no attachment. The head-only trial failed and has no corresponding image. Never use an existing body as a hidden prerequisite for the text-only recipe.
