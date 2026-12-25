# Tongue subdivision and the failed mouth

25 December 2026. **The mouth fails visual review.** [The comparison](../../.cache/review114/verify3/compare.jpg) only tests the tongue. All rows have the same failed lip response. The percentages measure the overlap of a visible tongue mask. The pixel figure is the low-angle dip between two shoulders. Neither measures tooth location or overall alignment. Earlier plates say “weak” for an unscored profile. New labels clarify the scope. [See the cause](../115-profile/README.md).

[Blender experiment](../../.cache/sculpt98/nessa/refined1/Nessa.blend) · [Inspection](http://127.0.0.1:5301/?study=contacts4&case=aa%2Flow) · [Motion](../../.cache/review101/livepose25/orbit.mp4) · [Compare imports](http://127.0.0.1:5308/?frame=64&region=mouth&yaw=8&map=1&field=form).

Plain subdivision removes 4.95% of resting volume. Full inverse compensation overshoots. Fit a bounded blend of four iterative residual updates using 41 uniform controls and 1,024 Sobol samples. Of 919 eligible trials 23 passed the preview. Require the actual projection, volume, occlusion and contact checks. Keep the 226-vertex cage and 74 editable keys. A reversible modifier gives 3,586 tongue sites. Reopened volume loss 0.13%, low dip 9.76 px against 9.62. The 290 unmeasured readings in the comparison remain unknown.

At each of three levels 1,440 sampled states and 1,187 connecting sweeps cleared the tested contacts. Tongue volume drift reaches 3.84% on independent extension versus 3.87% before. Worst in the imported take was 0.32%. The two actual decoders followed 517 samples within 0.040 mm. Match to a neutral bijection once and sample the original split triangles at child addresses. No outside movement in either decoder. Inspected both relit 130-frame sequences and browser reload. The portrait export lacks the full detailed skin and eye optics. Development only, no transfer claim.

## Offline replay

Use [the previous study](../113-lingual/README.md#replay) and its private caches. Fresh output tags only.

```sh
u=proof/114-surface
export PYTHONPATH=$u:$PYTHONPATH
$p -m unittest tests/test_limit_fit.py
$p $u/surface114.py fit1
$p $u/install114.py build refined1 fit1
$p $u/install114.py reopen verify3 refined1
$p $s/screens108.py cleft4 phoneme1 refined1
$p $s/bounds108.py panels4 cleft4 phoneme1 refined1
$p $r/other107.py ends4 phoneme1 refined1
$p $r/ledger107.py ends4 refined1 shift4
$p $a/history.py publish contacts4 shift4 --before shift3 --gate
$p $a/intervals.py refined1 refinedcheck1 --levels 0 1 2 --gate
$p $a/passage.py refined1 livepose25 --level 2 --size 608
$p $r/oblique107.py inclines7 refined1 --gate
$p $r/oblique107.py inclines8 refined1 --probe --step .044 --gate
$p $u/sweep114.py full1 refined1 --steps 31 --gate
$p $u/sweep114.py control1 phoneme1 --steps 31 --levels 0 --gate
$p $f/samples106.py silksample --master refined1 --steps 4
$p $f/export106.py silkclip --source silksample --joint-samples
node $f/decode106.mjs silkclip
$p $f/decode106.py silkclip
$p $f/check106.py silkclip three --gate
$p $f/check106.py silkclip blender --gate
$p $u/compare114.py match1 dorsalclip silkclip
$p $f/film106.py silkfilm --source silkclip --compare --movie --pixels 320 --samples 5
$p $u/view114.py dorsalclip silkclip --port 5308
```

Local seconds. Search 19.59, installation 8.04, reopen 18.55, checks 174.12, orbit 159.79, obliques 105.81 and 135.51, sweeps 1,363.45 and 222.72. Capture 84.47, export 5.93, checks 32.17 and 32.63, material comparison 6.52, movie 119.89. No provider cost.
