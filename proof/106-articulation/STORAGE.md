# Replaying the motion arrays

The editable .blend files, exported GLBs, images and all reference inputs stay intact. The optional compact representation applies only to three kinds of derived scratch array under `.cache/review106`. The sample and importer receipts still describe the identical original byte streams.

`compact106.py pack` writes a sibling `.xor.zip` without changing the array. Each block contains at most 32 time samples. XOR each sample with its predecessor, reorder the bytes by significance and site, then DEFLATE. Store the original NPY header separately. `verify` reconstructs the stream and checks it against the original receipt. `compact` retires just that scratch array if the archive is smaller and both digests match. `restore` reverses the operation without overwriting existing files. Reading a compact array needs memory for a decoded copy. Old plain arrays still use read-only memory mapping.

From the project root with the [capture environment](README.md) set, pick an existing source and export on this computer.

```sh
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_compact106.py
.venv/bin/python proof/106-articulation/compact106.py verify ridgesample ridgeclip
.venv/bin/python proof/106-articulation/compact106.py restore ridgesample ridgeclip
```

The 517-sample source plus two independent decodes for `ridgeclip` went from 455,522,624 to 74,724,975 bytes in 5.66 s. Verified the three receipts and repeated the pre/post comparison in [study 111](../111-crowns/README.md) in both representations. Both readers found exactly the same peaks, changed sites and zero rest-relative change. The viewer regression test now checks the displayed value against the selected sample in the comparison data. Replayed against both a genuine motion change and a fixed tooth change in desktop and mobile Chromium. No paid calls.
