# Can Thrum release a character under CC0?

Reviewed 18 December 2026 against public terms and local files. **Keep the five showcase characters pending.** The strongest open foundation is the MakeHuman data. The most important unresolved question is whether Tripo lets us give everyone unrestricted reuse of the finished asset. A separate question is how to retain the AI origin of a reconstructed mesh and its textures.

The test is whether someone can take a standalone GLB or editable Blender file, change it, sell a copy, extract and reuse its textures, and redistribute it without a provider account or extra conditions. Regeneration can cost money. A source replay kit needs its own review because it can contain the provider's original files.

This is a release assessment, not a legal opinion or a new licence. We checked public versions, not private account agreements, invoices or the exact terms accepted for every job. See the [source and licence register](provenance.md) for asset origins and the release checklist.

## What the providers allow

### Tripo Studio · resolve first

Thrum uses the [Studio MCP bridge](../pipeline/studio_codex.mjs). [Tripo documents Studio MCP](https://www.tripo3d.ai/product-doc/studio/mcp/mcp-guide) and [its Studio credit pool](https://www.tripo3d.ai/help/mcp/how-do-credits-work-with-tripo-studio-mcp). Check the Studio account and any supplemental terms attached to it. A developer API price or licence page alone cannot establish this account's rights.

The [Studio agreement](https://www.tripo3d.ai/terms) and [acceptable use policy](https://www.tripo3d.ai/acceptable-use-policy) reviewed here are dated 13 November 2026.

* **Paid work.** Sections 5.2 and 5.2.2 expressly allow adaptation, publication, transfer, distribution and licensing, including commercial use. These rights survive cancellation. Check for an active subscription or paid entitlement at creation. The rules cover automated workflows too.
* **Free work.** Section 5.2.1 gives qualifying free outputs a broad public waiver or fallback licence including commercial reuse. It excludes uploaded inputs and third-party rights. An upgrade does not automatically reclassify earlier work. Under §5.2.3, making paid work public in Tripo gives other users a personal, non-commercial default permission. Broader rights need separate authorization from the rights holder.
* **Limits on distribution.** Section 3.2 extends restrictions to what the customer may permit third parties to do. It covers competing products or services as well as competing models, distribution inconsistent with the agreement, and interference with AI identifiers. The policy covers external use, including visible and invisible markers. Confirm whether Thrum's character generator itself falls within the competition clause and which restrictions apply to recipients of a separate reconstruction.

The distinction matters here. [Registration](../pipeline/register.py) fits a local mesh to a Studio guide. [Skin fusion](../pipeline/skin.py) can also transfer high-frequency detail from the Studio retexture. Treat those paths separately. A new topology alone does not establish that the released file is independent of the source imagery.

### Google Gemini Developer API · promising with conditions

[Nano Banana calls](../pipeline/banana.py) go to Google's Gemini Developer API. Under the [Gemini additional terms, effective 23 March 2026](https://ai.google.dev/gemini-api/terms#use-generated), Google claims no ownership of original generated content. Similar results can go to others. The customer is responsible for use by recipients and for applicable attribution when returned. The [Google APIs terms, §5(a) and §5(e), 9 November 2021](https://developers.google.com/terms) restrict copying, modification, redistribution, sublicensing and removal of origin notices unless the owner or law permits the use.

Where we control the rights we can authorize reuse. Google's ownership position alone supplies no rights over someone else's material. Check references, returned notices and the ability to license the actual textures and raw maps. Google's competing-model and regional paid-access conditions concern use of the service. I found no requirement for a player or artist to buy Gemini access to open an offline GLB.

[Google documents SynthID](https://ai.google.dev/gemini-api/docs/image-generation). The ordinary image path re-encodes PNGs and saves selected response fields. The dense perception path can retain the original bytes. Preserve raw responses privately with relevant attribution and provenance fields before conversion. A missing PNG metadata chunk cannot tell us whether an invisible watermark survives.

### OpenAI ImageGen · favourable for fictional portraits

[Europe individual terms](https://openai.com/policies/eu-terms-of-use/) (16 January 2026), [other individual terms](https://openai.com/policies/terms-of-use/) and the [Services Agreement §4.1](https://openai.com/policies/services-agreement/) (both effective 1 January 2026) assign OpenAI's output rights, if any, to the user or business customer as applicable, to the extent allowed by law. Confirm who held the account and can grant rights to the project. Outputs may be similar and third-party rights remain separate.

The terms restrict certain competing-model uses. The [service terms §6](https://openai.com/policies/service-terms/) require express consent and rights for reproducing a person's likeness with visual inputs. Record fictional origins, disclose AI involvement and apply the [sharing policy](https://openai.com/policies/sharing-publication-policy/) when posting generations or demos. I found no general restriction limiting a fictional portrait to a rendered game or requiring recipients to subscribe.

### Reusable data and build tools

The [pinned MPFB2 licence, sections C and D](https://github.com/makehumancommunity/mpfb2/blob/0bf1118c5918b60c6f86c7ad7f05fa3cf1012613/LICENSE.md) places bundled mesh, target and rig data under CC0. All 52 entries in the [face unit metadata](../templates/packs/faceunits01.json) say CC0. Check each future garment or hair pack individually because the [MakeHuman catalogue](https://static.makehumancommunity.org/assets/assetpacks.html) mixes licences. Mixamo-compatible bone names do not establish rights to Adobe animations.

[Blender's licence](https://www.blender.org/about/license/) lets artists choose terms for their work. [MediaPipe](https://github.com/google-ai-edge/mediapipe-samples/issues/407) supplies landmark measurements and its weights stay out of the downloads. Retain the [Three.js notice](../web/public/THIRD_PARTY.txt) with the viewer. None of these tools grants rights over imported artwork.

## Evidence from the workspace

Counted same-stem JSON and PNG pairs with model `gemini-nano-banana-3` under `sources/` and compared SHA-256 against the saved digest. All 494 matched. These are stored observations, not an invoice or a claim that every file is used in each export. Each character has three Studio originals, the head, retexture and hair volume.

| Character | Portrait evidence | Gemini PNGs | Studio GLBs with matching receipt digest |
| --- | --- | ---: | ---: |
| Ivar | Gemini concept receipt | 143 | 1 of 3 |
| Mara | Gemini concept receipt | 143 | 1 of 3 |
| Ren | Gemini concept receipt | 140 | 3 of 3 |
| Orla | OpenAI original (local `proof/redhead-casting/round-06/03.png`) | 34 | 3 of 3 |
| Arun | OpenAI original (local `proof/61-beard/arun.png`) | 34 | 3 of 3 |

* Ivar and Mara's head and retexture receipts lack a digest. There were no mismatches among the 11 recorded Studio hashes. The account holder confirmed a paid plan for the first three heads and retextures. No job-by-job payment evidence was established for the full set.
* Both imported portrait hashes match their original files via `concept.json` → `inputDigest`. The originals contain OpenAI and ChatGPT markers. Embedded credentials were not cryptographically validated. Of the 494 Gemini PNGs, 306 contain a `caBX` chunk. The saved receipts do not establish whether any attribution was returned and omitted.
* All 15 original GLBs have `asset.extras.AIGC` in the glTF JSON. All five `exports/*/face.glb` files lack that field, as do the 30 GLBs in `web/public/characters/`. This is a question about how to mark a newly authored file. It does not establish tampering. Preserve originals and ask what a derivative must carry before copying identifiers that may be specific to the original.
* The [ImageGen turnaround](../proof/64-turnaround/README.md) and [three Gemini sheets](../proof/65-body-study/README.md) are separate body studies. The first Gemini sheet used the portrait. The text-only and clay receipts list no input images. These sheets do not establish rights for a future body reconstruction.

### Existing ZIPs

Inspected the ZIP directories under `exports/`. These are older snapshots of Ivar, Mara and Ren. The working viewer has five people.

| Archive | Contents relevant to release |
| --- | --- |
| `thrum-tools.zip` | Separate candidate for release with the implementation and template notices. Includes a master Blender file and template textures. No cast GLBs. |
| `thrum-faces.zip` | Three editable Blender files and three finished GLBs. Review baked and packed content. |
| `thrum-viewer.zip` | Nine cast GLBs and review imagery. The viewer code licence cannot cover all of these. |
| `thrum-review.zip` | Stills and motion clips. Check publication and disclosure separately. |
| `thrum-replay.zip` | Six Studio GLBs match the original head and retexture files byte for byte. It also contains capture images. Treat as direct redistribution. |

## Questions to resolve before release

1. **Tripo** — May we use paid Studio MCP outputs as fitting guides and texture inputs for a general-purpose character generator? May we distribute the rebuilt rig, GLB, editable Blender file and rebaked maps under CC0, including resale and reuse in competing tools, without recipient terms? Does your answer change if we only measure the geometry, or separately include original exports in a replay kit? What AI identifiers must survive remeshing, rebaking and export?
2. **Google** — For original fictional Developer API images made from our own inputs, can we authorize unrestricted redistribution of standalone PNGs, dense maps and rebaked textures under CC0 under §5(e)? What attribution or origin information must be retained for those transformations?
3. **Project owner** — Match jobs privately to the contracting party, plan or paid entitlement, terms version and reference permissions. Record which files each answer covers. Keep credentials and job URLs private.

Keep [MIT](../LICENSE) on the implementation. Prefer [CC0](https://creativecommons.org/publicdomain/zero/1.0/legalcode.en) for asset rights we can dedicate. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) works when attribution is appropriate, but cannot carry an extra ban on competitive use. If the providers cannot authorize the intended scope, replace the affected inputs and rebuild. Evaluate finished characters and replay archives independently.
