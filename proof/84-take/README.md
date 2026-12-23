# 84 · A moving control for reconstruction experiments

This is a low-cost instrument for comparing methods through motion. The development renders fail the hero bar. The five characters share one stock outfit. The heads are hairless and have projected lighting, weak profiles, a colour transition at the temples and a stiff gaze. The four syllable pulses test articulation without audio. There is no performance capture or live simulation.

[Loopback viewer](http://127.0.0.1:5284/?person=mara) · [Blender re-export](http://127.0.0.1:5284/?person=mara&asset=roundtrip)

## Experiment

Mara, Ivar, Orla, Arun and Ren form the development set. Freeze the scripts at this commit before Sanaa and Lev. Hold out the subjects for testing this specific new workflow. Past studies in this repository have already seen them. Portrait-only recipes specify generic heights and builds, so this cannot test accuracy against signed bodies.

The question is how much of the uninterrupted take survives standard skinning, morphs, export and reload. A shared world-space leg solve enforces end constraints and limits vertical pelvis travel by the shorter remaining reach. The control removes just the pelvis bound. Compare [two-joint IK and foot locking](https://www.theorangeduck.com/page/inverse-kinematics-foot-locking). Shoes use rigid foot weights. No heel roll, momentum solve or toe push-off. Hand poses, shoulder timing and weight shifts still look mechanical. Seat height comes from the lowest posed suit sample in the seat footprint, so zero error at frame zero is a serialization check. It says nothing about contact pressure or sliding over the seat.

The 30 Hz first pass had 0.84–0.97 mm of planted ankle drift at 60 Hz. At 60 Hz and sampled at 120 Hz the bounds are 0.18–0.247 mm versus 29.789–31.595 mm unconstrained. Maximum lowest sole deviation at 24 Hz is 0.175 mm. The initial fixed chair intersected the seated jacket by 21–37 mm. A pale triangle in the calf came from including the sock pieces in a rigid shoe. Removing those pieces cleared that visible fault. A geometric depth threshold for mouth darkness painted dark triangles on cheeks. Using the oral UV island instead cleared those. The tongue and arches still need contact tests. A blanket claim of no clipping would be unwarranted.

The full 13,378 quad body in the packed master has a reversible outfit mask, named weights and facial shape keys. The direct GLB uses a subdivided visible crop. Blender re-export reopens the saved file and removes covered geometry on a temporary edit mesh to retain morphs. Its base cage is visibly coarser. The two exports are separate controls. Both were inspected after reload using the local Three.js loader. Rig translations and jaw values were sampled again in Blender. Generic garment weights still need independent penetration and strain testing. See [GarmentCodeData's collision experiments](https://github.com/maria-korosteleva/NvidiaWarp-GarmentCode).

## Offline replay

Use the repository Python environment and installed npm dependencies. Requires private front.png and recipe.json for each person. Existing front landmarks are copied when available. Missing ones use the local digest-checked .cache/face_landmarker.task. No credentials or paid requests. Builds take about 2.2–2.5 seconds per subject on this host after imports. Blender adds about a second per master and 2–3 seconds per export. Incremental external spend $0. No pod used.

```sh
export THRUM_OFFLINE=1
people="mara ivar orla arun ren"
.venv/bin/python -m unittest tests/test_take.py
.venv/bin/python pipeline/take_build.py $people
node proof/84-take/check.mjs $people
.venv/bin/python pipeline/take_master.py $people
.venv/bin/python pipeline/take_export.py $people
.venv/bin/python proof/84-take/serve.py
# In another bash shell with the same people variable
.venv/bin/python proof/84-take/review.py $people
ASSET=roundtrip .venv/bin/python proof/84-take/review.py $people
```

Run the commands in bash. All generated files reside under .cache/take84/NAME. See take.json for input and export digests, audit.json for reload measurements, take.blend for the master, take.glb and roundtrip.glb for runtime checks. Only the direct export is checked by check.mjs. See [provenance](../../docs/provenance.md) and [provider notes](../../docs/provider-terms.md). HM08, attachments and expression deltas come from the existing template data. Private portrait-derived imagery and outputs remain local research assets. The experimental release flag is false.
