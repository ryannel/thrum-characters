# Five-character checkpoint

18 December 2026 · [Working viewer](http://127.0.0.1:5196/?c=arun&shot=Portrait&hair=1&wind=0.42&cut=1) · [Orla](http://127.0.0.1:5196/?c=orla&shot=Portrait&hair=1&wind=0.42&cut=1) · [Build receipts](checks/viewer.json) · [Comparison design](design.md)

The viewer holds five individually checked builds and the latest shared viewer code. The final all-cast export, identical replay and renamed stock run were interrupted before they published anything. The main release and this working preview differ. There is no new unified Blender release. The last speech and oblique sweeps are incomplete. Keep them out of aggregate claims.

## What to inspect

- [Smile playback across the cast](motion/playback-trial.mp4) and [Orla’s close-up](diagnostics/orla-smile.jpg) are matched development comparisons. [Earlier](motion/smiles-base5.json) and [revised](motion/smiles-shell-amber.json) readings show the effect during development. Peak Smile width in model mm changed from 59.5 to 57.3 on Orla and 65.1 to 59.6 on Arun. Orla retained the full 59.5 mm pose. Only Arun’s inferred full width had enough evidence to change. The three photographed full smiles retained their own widths. Projected width and tooth area cannot prove naturalness.
- [Speech](mouth/speech.md) and [lip lighting](mouth/light/README.md) separate cheek lining from tongue motion. [Watch the controlled speech comparison](mouth/light/speech.mp4). Some transitions and side views still look synthetic. [Both sides of Ren’s chin](diagnostics/ren-chin.jpg) and [motion](diagnostics/chin-in-motion.jpg) show the material fix. Uneven shading remains on the weaker side.
- [Arun’s crown](diagnostics/crown-development.jpg), [ear](scalp/profile.md) and [matched nape](hair/arun-whole.png) show the head and hair changes separately. The upper ear still warrants review, especially from 10° and 20°. The three nape stages share seven identical bare renders. [Fibre paths and remaining end clusters](hair/README.md) include rejected approaches.
- [Facial hair tests](growth/README.md) cover growth, shadows, partial coverage and moving shafts. See [viewer and export limits](../../docs/facial-hair.md). New subjects remain untested. Arun informed the prototype and Ren became a regression case during development.

| Working face | Motion evidence | Level 0 facial hairs | Previously completed build |
| --- | --- | ---: | --- |
| [Arun](checks/arun-receipt.json) | Compact, inferred speech and full smile | 36,539 | [Short beard and nape](checks/62-quay-arun.log) |
| [Ivar](checks/ivar-receipt.json) | Captured vowels and smiles | 8,391 | [Four-person replay](checks/62-main-four.log), earlier nape spacing |
| [Mara](checks/mara-receipt.json) | Captured vowels and smiles | 0 | [Dental arch](checks/62-fair-mara.log) |
| [Ren](checks/ren-receipt.json) | Captured vowels and smiles | 0 | [Dental arch](checks/62-ivory-transfer-ren.log) |
| [Orla](checks/orla-receipt.json) | Compact, inferred speech and full smile | 0 | [Four-person replay](checks/62-main-four.log) |

Continuous speech is inferred on all five. The receipts include review findings. Completed development checks include [the earlier four-person repeat](repeat/four-control.json), [baseline integrity](capture/integrity-interim.json), [repeat baseline renders](repeat/pixels-before.json) and [viewer refresh](checks/live-tissue.json). Earlier proof 60 and 61 remains in place. The approved capture completed at 34 images and three Studio jobs. Orla’s separate upgrade remains paused.

## Fast local check

Run from the root. These tests use no provider calls and rebuild no characters. [488 Python tests](checks/tests-62-wrap.log) took 25.0 seconds and [52 JavaScript tests](checks/js-62-wrap.log) took 0.87 seconds on this machine.

```sh
THRUM_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -p 'test_*.py'
npm test
```

The preview uses a local cache. If it is stopped and the files are still present, reopen it with `node_modules/.bin/vite .cache/62-earfit/web --host 127.0.0.1 --port 5196 --strictPort`. The generated assets, logs and images here are local and excluded from Git.

## Separate release work

See [new portrait and offline replay](../../docs/photographic.md#add-another-person) for the ordinary recipe. Use `--plan` first. The interrupted [showcase](checks/62-showcase.log), [repeat](checks/62-second.log) and [stock](checks/62-stock.log) are separate from routine tests. If a unified release is needed later, run the normal offline creation commands with saved inputs and all publication checks intact.

```sh
.venv/bin/python thrum.py create --manifest proof/61-beard/cast.json --photographic --basic --hair-study --hair recipe --offline --max-images 0 --max-studio-jobs 0 --jobs 2 --render
.venv/bin/python thrum.py create --manifest examples/replay.json --hair recipe --offline --max-images 0 --max-studio-jobs 0 --jobs 2 --render
```

For matched views, record the earlier run before switching assets. Use `--camera-from` with the respective earlier output directories for both `scripts/hair_transmission.py` and `scripts/mouth_sequence.py`. Turn framing otherwise depends on the bounds of the groom. Use `scripts/compare_rebuild.py` for paired stills and `scripts/compare_motion.py` for clips. Keep the saved public controls, viewer version and camera files with the comparison.
