# Neutral heads · 20 December 2026

[Compare the seven live heads](http://127.0.0.1:5204/compare/?view=front&joined=) · [Open the corrected patch on Lev](http://127.0.0.1:5204/work/lev~clean/?view=left135&normals=&surface=mesh&focusX=0.527&focusY=0.519) · [Capture a new portrait](README.md#new-portrait)

**Stopped at the static sculpt checkpoint.** Each person has one reviewed hairless sheet and a closed, single-component head with a removable inferred neck base. All seven live meshes passed topology and export checks. None of their 70 camera comparisons passed the strict whole-view depth test. The main risks remain ear attachment, lid and nostril relief, and the neck base seen from below. Texture and motion pilots remain separate. Rigging and publication are paused.

## What the viewer shows

The work view retains the reviewed selections, including Lev’s correction. To compare the same solver across the cast, use the right column. Use **Previous attempt** to see the earlier mesh at the same angle. The export key appears in the viewer’s status tooltip.

| Person | Live export | Shared recipe |
| --- | --- | --- |
| Orla | [`68b15eace2cdd20c`](http://127.0.0.1:5204/work/orla~clean/?view=front&normals=&surface=mesh) | [`4d7aa8c74a4cf136`](http://127.0.0.1:5204/trial/orla~clean/?view=front&normals=&surface=mesh) |
| Arun | [`c499eab94273f963`](http://127.0.0.1:5204/work/arun~clean/?view=front&normals=&surface=mesh) | [`6411aa2208eba2ed`](http://127.0.0.1:5204/trial/arun~clean/?view=front&normals=&surface=mesh) |
| Mara | [`fb2f20df4f9bfc46`](http://127.0.0.1:5204/work/mara~clean/?view=front&normals=&surface=mesh) | [`081e68267ff3ae75`](http://127.0.0.1:5204/trial/mara~clean/?view=front&normals=&surface=mesh) |
| Ivar | [`c9f9be0bbd4e3d1b`](http://127.0.0.1:5204/work/ivar~clean/?view=front&normals=&surface=mesh) | [`6a6494200542a412`](http://127.0.0.1:5204/trial/ivar~clean/?view=front&normals=&surface=mesh) |
| Ren | [`05d4a71d2543746c`](http://127.0.0.1:5204/work/ren~clean/?view=front&normals=&surface=mesh) | [`f8ce4027036a6756`](http://127.0.0.1:5204/trial/ren~clean/?view=front&normals=&surface=mesh) |
| Sanaa | [`8db517bbcae748c9`](http://127.0.0.1:5204/work/sanaa~clean/?view=front&normals=&surface=mesh) | [`08cb6af69da62eec`](http://127.0.0.1:5204/trial/sanaa~clean/?view=front&normals=&surface=mesh) |
| Lev | [`dfe4ca0ff2b78a38`](http://127.0.0.1:5204/work/lev~clean/?view=front&normals=&surface=mesh) | [`dfe4ca0ff2b78a38`](http://127.0.0.1:5204/work/lev~clean/?view=front&normals=&surface=mesh) |

[Live export hashes](checks/runs/holdout/land/viewer.json) and [per-view results](checks/runs/holdout/land/viewer.csv) describe three different historical builds. Sanaa’s live record is `joint133-10`. Its binary matches the earlier `registered124-10` but the solver receipts differ. [Same-recipe hashes](checks/runs/holdout/land/common.json) and [per-view results](checks/runs/holdout/land/common.csv) record the shared `joint167-10` build. [Each replay](checks/runs/contour167/) includes the ten prefixes and final refinement. Use the [paired rerenders](checks/runs/holdout/revision167/) for changes between versions. They use the same calibration and evaluation code for both meshes. Lev’s earlier side of that comparison predates his live correction.

All seven replays finished, including ten stages and one refinement per head. The 77 exports have 770 camera reports. Against their paired earlier fits, the final heads put more pixels inside the depth tolerance in 55 of 70 views and inside the 10° normal tolerance in 51. Coverage fell in 35 views. Fine relief agreement fell in 37. None of the 70 final views passed the strict depth test. The changes remain available for comparison.

The last viewer spot checks used triangle normals and plain clay. [Arun’s right profile](http://127.0.0.1:5204/trial/arun~clean/?view=right&normals=&surface=mesh) shows one ear, with a shallower inner fold and a more angular lobe than the reference. [Ivar’s left three-quarter view](http://127.0.0.1:5204/trial/ivar~clean/?view=left45&normals=&surface=mesh) has a narrower, shallower ear and stronger facial creases than the source. [Mara’s underside](http://127.0.0.1:5204/trial/mara~clean/?view=below&surface=mesh) shows how the inferred closure can dominate the lower frame. It is counted separately and cannot establish a match to observed skin.

## What changed

* [Lev’s rear ridge](holdout/ridge.md) came from an outline on a more distant depth layer. In the [fixed left rear patch](holdout/lev-stages167.csv), normal error at the 95th percentile fell from 46.16° to 9.50°. All 93,025 normal samples remained covered. In the profile patch, missing samples rose from 1,099 to 1,642. Keep that loss visible.
* [Sanaa’s reload failure](holdout/reload.md) came from choosing subdivision support a second time on deformed geometry. The loader now uses the original support and checks the resulting triangles. Both new people informed revisions after their [first test](holdout/README.md).
* The later [Lev](holdout/lev-pixel191.csv) and [Arun](holdout/arun-pixel191.csv) fits kept every previously covered sample in their ten matched views against the immediate parent. Normal agreement regressed in the front and left profiles. The final [curvature check](holdout/lev-pixel192.csv) remained experimental. These trials did not replace the live heads.

## Reopen and verify

Run from the repository root with the local `sources/`, `.cache/surface80/`, Python environment and Node dependencies intact. The original images and GLBs stay local. The first command only starts the viewer. The second audits the existing seven exports. The third only prints a build plan.

```sh
.venv/bin/python proof/80-surface/serve.py --port 5204
THRUM_OFFLINE=1 .venv/bin/python proof/80-surface/assessment.py orla arun mara ivar ren sanaa lev --tag joint167 --out .cache/surface80/recheck-land
THRUM_OFFLINE=1 .venv/bin/python proof/80-surface/heads.py orla --history --plan
```

The solver and earlier results are in local commits `f6fb4cb` and `44f6437` on `codex/ten-view-heads`. The final replay records and this handoff are in the workspace. No merge or push was performed. Before any public release, review the archived command logs for local paths.

The cache fingerprint includes all top-level Python and native pipeline files. Earlier unrelated workspace edits were present during the replays. A clean checkout has a different fingerprint and will generate fresh tags. Keep the archived folders and use their exact names for inspection.

The working tree passed [1,115 Python tests](checks/runs/holdout/land-python.txt) and [71 JavaScript tests](checks/runs/holdout/land-javascript.txt). A separate checkout excluding unrelated local edits passed [919 Python tests](checks/runs/holdout/land/isolated-python.txt) and [65 JavaScript tests](checks/runs/holdout/land/isolated-javascript.txt). The [inspection guide](thrum-merge-review/SKILL.md) remains a draft with [four trial reviews](inspection-tests.md).
