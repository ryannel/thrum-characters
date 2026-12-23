# Orla E · an independent motion check

Open the [rest comparison](http://127.0.0.1:5298/?view=front&compare) or [play the moving-light orbit](http://127.0.0.1:5298/?play&orbit&light). Reference mode returns to the bind and uses the estimated camera, principal point and fit within each pane on the six fitting views. Dragging, playing or inspecting a part switches to a freely movable camera. The four check views initially use the requested angles. Changing the light only affects the mesh. The drawing on the left always uses its original light.

## Replay

After [the motion build](MOTION.md), in the same shell, run the following. Both scripts load local files. The listener serves an allowlist on loopback. Use a private machine.

```sh
v=joints2
$p $s/runtime.py --label "$v"
node $s/validate.mjs "$v"
$p $s/serve.py --label "$v"
```

In a second terminal with the same variables, smoke-test the page and compare positions with Blender. Drop `--gpu` to use software WebGL. Use `$p $s/serve.py --select --label "$v"` to select another checked output without restarting the server.

```sh
$p $s/browser.py --gpu --label "$v"
$p $s/equivalence.py --label "$v"
```

## First observations

The first Blender scene export separated armature, skin, teeth and tongue into four clips. A player choosing only the first clip loses the other motion. Concatenate their disjoint channels and samplers, shift keys to a common zero and reject duplicate targets. The rig stays skinned. Build 64 shape keys at subdivision one by differencing individual evaluations with the armature disabled. Sample driver weights at 24 Hz, including the 12 pose correctives. The editable file keeps its drivers and Multires. The portable copy includes the performance. Another motion will need its own corrective driver support.

On `joints2` the GLB was 37,406,372 bytes. One 145-frame, six-second track had 165 channels, 54 joints and 117,328 triangles. The validator reported zero errors and warnings and nine informational notices for unused UV sets in the clay materials. A mesh and a joint shared an eye name. Three renamed a bone. Subsequent exports rename both globe objects to avoid the collision.

A new Chromium process played the GLB. The web page sampled 4,882 deformed vertices per frame on seven distinct frames using actual Three skin matrices and morph weights. Map the samples once to vertices of the saved subdivision-one master at bind, then track the same IDs in Blender. On this run bone positions agreed within 0.0014 mm and all body morph values within 0.000002. The body vertex 99th percentile stayed below 0.20 mm, but a neck sample differed by **2.38 mm** on frame 43. Budgeting four influences on the subdivided vertices is a candidate explanation. This comparison checks the geometry data path. The captured WebGL pixels still need inspection. Check `browser.png`, `small.png` and `webgl.jpg` in the output folder. Export took 16.4 s, automated browser inspection 3.0–5.1 s on local Metal. No paid calls.
