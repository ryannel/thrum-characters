# Dialogue transfer after 52a30fb

Used both reserved people, both development lines and a third utterance synthesized only after the freeze. No pose edits, shape changes or per-subject timing offsets. The numbers below are maxima for sampled M/B/P centres and their ±10 ms neighbours. The first pair compares the identical line to the old study 90 animation. Central seal measures the middle 60% of the wet edge. Projected interior is the worst visible enamel, gum or tongue area across the three camera directions combined by maximum, including corners.

| Person | Line | Central gap, mm | Visible inside, mm² | Maximum opening on sampled poses, mm |
|---|---|---:|---:|---:|
| Sanaa | Previous pulses at Approach times | 17.8131 | 387.281 | 16.959 |
| Sanaa | Approach | .0329 | .484 | 7.884 |
| Sanaa | Reply | .0261 | .281 | 9.512 |
| Sanaa | Pickup | .0265 | .328 | 9.519 |
| Lev | Previous pulses at Approach times | 10.5944 | 283.141 | 15.418 |
| Lev | Approach | .0344 | .250 | 7.669 |
| Lev | Reply | .0277 | .234 | 9.401 |
| Lev | Pickup | .0284 | .234 | 8.982 |

Inspected the before/after contact grids under a moving key and reloaded all speaking actions, including the reserved “Put it back, please.” The closure reads convincingly from below and off axis at this display size. Small flashes remain, especially on the transition into the short vowels. Lev still looks pale, with very marked cheek relief and a fixed stare. Sanaa's lower face moves more naturally than the upper face. Enamel catches light too strongly, dentition is generic and the skin folds stay nearly constant in a smile. The chair rise and walk need more relaxed hands and weight shift. These scratch voices demonstrate the timing controls only.

The four actions survived Blender save, reopen, export and clean Three.js reload. Khronos validation had zero errors and warnings on both. At 120 Hz all three speaking actions have identical plant drift on each subject (.232 mm Sanaa, .198 mm Lev). No morph track disappeared in the alternate actions. Playback with the real controls passed audio start, pause, seek, resume, three-way line switching and return to silent ReachControl on each file. Decoded every frame of the sixteen development and transfer movies, checked stream durations, visually reviewed sampled frames from each and listened to the new audio. This is a sampled visual test. It cannot certify every instant, tongue collision, exact acoustic sync or rig interchange in another engine.

## Inspect and replay

[Local Sanaa](http://127.0.0.1:5292/?asset=speech&person=sanaa&room&clip=Pickup) · [Local Lev](http://127.0.0.1:5292/?asset=speech&person=lev&room&clip=Pickup). Use the Play audio button. See [setup and replay](README.md) for all prior commands. After the server is started, from the repository root in bash run

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/92-speech/player.py sanaa lev
for clip in Pickup Approach Reply; do
  .venv/bin/python proof/90-relief/movie.py --root .cache/speech92 --port 5292 --asset speech --rate 30 --clip "$clip" sanaa lev
done
```

Local only, $0 spend. Blender publish 12.84 s and 10.67 s. It could not write a desktop thumbnail in the sandbox. Reopening the actual files succeeded. First paired 210-frame renders including concurrent verification took 81.9 and 58.8 seconds. Remaining four took 30.6–31.4 seconds each. Hardware and paths match the development run. Generated clips, character masters and audio stay in the private cache.
