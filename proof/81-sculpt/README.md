# Ten views beyond heads

Phase 1 • 20 December 2026 • private research assets

## First intersection

Compare the registered colour image to the strict ten-way intersection and to a fit that forgives one miss per voxel.

- [Orla](http://127.0.0.1:5204/sculpt/?a=7896e6ff81c184bd5f50ecb424a1b640d6efa8dd11b30f949a49dd01ac791e30&b=ed4557ce83d8a96849480f5629519daed8c12a4c13396f192fd7bda4f3204a41) loses both wrists and most of the waist. Even the second mesh has pieces floating beside the forearms.
- [Gatehouse](http://127.0.0.1:5204/sculpt/?a=04b337c196a6aa091e1a5027e741107ddd52d128b133031d227f1f171c2bd41e&b=6df5446d8fd78a8b6731b9a0a100717a1c88690f9bfc7f28e1eb26fe15bd524f) retains the passage. The pitched-looking roof, recessed stripe in each pier and almost flat windows are wrong.
- [Dragon](http://127.0.0.1:5204/sculpt/?a=1e7119565d52b908486971bffbcd7fb2e00eabe6a7989562c939b951afe0e368&b=f5c7810f79411d20481d827e2a3f7410eb9c379eeb1e8f510dd0a0925b32737f) loses almost all wing membranes. The second version recovers a broken outline. Look at the floating feet too.

Choose **Depth only** and **Depth + normals** for the paired four-step comparison from exactly the strict seed. **Allow one miss** isolates changing the silhouette rule. The viewer reads the GLB and the same reports as the script. Click either key for its manifest. The thumbnails restore registered cameras. During free orbit the scores refer to the selected source camera.

### Reproduce this checkpoint

From the repository root with the private observations in `.cache/sculpt81/inputs/{orla,gatehouse,dragon}/{sheet,depth,normal}.png`, exact SHA-256s in the three recipes, Python requirements and local npm dependencies installed, run

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/81-sculpt/run.py orla gatehouse dragon --plan
THRUM_OFFLINE=1 .venv/bin/python proof/81-sculpt/run.py orla gatehouse dragon
.venv/bin/python proof/80-surface/serve.py --port 5204
```

[First runs and replay](initial.json) include registration, five surfaces, their GLB checks and the review records. In-process times exclude Python startup. All fifteen record digests matched on reuse. Unrelated head exports and release gates are untouched.

### Input decisions

Nine retained Nano Banana 3 images. Each text-only sheet received one registered near-bright range and one normal pass using the same service. See the [one-shot transport and prompts](capture.py) and [token ledger](attempts.json). Initial estimate US$1.30 for nine outputs. Three initial sheets were lost after delivery because the local receipt writer supplied status twice. After fixing and testing it, one manual replacement per sheet brought the forecast to US$1.95. Actual token estimate US$2.19 across twelve responses, including thinking. No automatic retries, external review calls, switched provider or billing changes. No account balance or invoice is implied.

The original portrait upload was blocked before submission. Orla uses her fictional adult design description. The feet separate in profile, the gatehouse shows perspective, and the dragon changes pose. Accept for a stress test only. The last two views are visibly shallower than the requested ±45° in several cases. The initial solution deliberately trusts nominal directions and equal projected heights. The maps are predictions. Ten rotations of one generated sheet cannot validate a real subject. See [generated content terms](https://aistudio.google.com/docs/terms#use-generated) and the [release register](../../docs/provenance.md). Inputs, meshes, review images and detailed provider receipts stay private. No open licence is asserted for them.
