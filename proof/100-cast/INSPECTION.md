# Human surface inspection · study 100

24 December. Use the [face](../../.agents/skills/thrum-face-review/SKILL.md) and [surface](../../.agents/skills/thrum-surface-review/SKILL.md) review skills. Start from the approved original and work forward. Camera thumbnails are enough to check framing. They cannot establish pore retention. Private outputs are below `.cache/take100` and `.cache/sculpt98/nessa`. No image, asset or private receipt goes into version control.

## Original and direct edit

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 THRUM_SCULPT_SET=nessa
export PYTHONPATH="$PWD/pipeline:$PWD/proof/98-sculpt:$PWD/proof/83-body"
p=.venv/bin/python
s=proof/100-cast
$p "$s"/original_detail.py
```

Open `.cache/take100/review/native/parent.png`, `turns.png`, `zones.png` and `samples.json`. Three original Krea portraits, each 2048 × 2560, each compared with its **own** H3 hair-removal edit. Only the frontal hero is the selected likeness. The two independent prompt variants are repeatability probes. Do not mix their skin coordinates or treat them as photographs of precisely the same individual. The three front columns retain their original pixel coordinates through the smile. The cheek moves.

The nine native cheek, temple and forehead samples avoid brow and lash removal. Measure differences of Gaussian-smoothed log luminance. The four filter sigmas are 0.55, 1.65, 4.95 and 14.85 native pixels. Match by an integer translation on the middle band within ±24 pixels. All nine chose offsets of at most one pixel. Median ratios of local RMS contrast after editing were **0.726**, **0.649** and **0.885** at fine, middle and broad scales. Median patch correlations were **0.149**, **0.620** and **0.853**. These measure sensitivity to editing and any residual misalignment. They are neither fractions of physical pores that survived nor measurements of pore depth. The middle-band match is favoured by alignment. The finest pattern can move without becoming any weaker.

Visible examples include a persistent small dark cheek mark, weaker under-eye texture, changed lip sheen and clear lines radiating from both eyes on smiling. The working decision is to keep the Krea neutral as the skin evidence and use H3 for pose and expression change. Measure the H3 angle relative to the appropriate neutral camera. Never rely on a repeatedly edited portrait as the only pore sample.

## Inspect actual relief

```sh
$p "$s"/wrinkle_window.py --label together1 --level 4
$p "$s"/wrinkle_test.py --label fold9 --level 3
```

Open `together1/corners4.jpg` and `fold9/line_audit3.jpg`. These use evaluated vertices, without shader bump, in a fresh Blender read. The left column of the corner comparison is the matched smile. The others show the expression layer disabled, enabled and lit from the opposite direction. Measure vertex displacement only between matching topology. The count above 50 µm is diagnostic. Large smooth dents can score highly despite losing every fine line. Inspect the shape and continuity of each crease, including the lighter side.

For a new method, compare on a fresh output label. A field in a materials chart, a crease under moving light and a physically credible moving crease are different claims. Separate them. In particular, inspect the inner and outer canthi with the light reversed, a full smile over a closing blink, and the mouth at three-quarter angle. Read [acting](ACTING.md) and [motion](MOTION.md) for what has actually been exercised.

## Decisions for the next subject

| Question | Strong evidence | Failure to investigate |
|---|---|---|
| Can the input resolve this detail? | Native crop with a scale and a direct parent | Sharpened reconstruction, wrong identity, invented texture or repeated resampling |
| Is the geometry carrying it? | Untextured relief and measured change on corresponding vertices with the disputed layer disabled and enabled | A dark albedo stripe, bump-only result or disconnected rigid grooves |
| Does it survive performance? | Same skin patch followed through compression, extension, return, an unfamiliar camera and a mixed pose | Timing pop, inward bulge, stretched permanent crease, movement lagging behind the limb |
| Is it portable? | Reloaded runtime mesh tested on the same poses and at each intended distance | Correct Blender playback with no equivalent engine test, wrong tangent basis, missing driver |

Keep explicit negative records when source evidence is too weak. The reference does not justify adding every possible wrinkle or dimple. A real holdout must remain outside the tuning process.
