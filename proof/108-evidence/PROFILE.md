# Recovering the moving silhouette without changing the rigid teeth

25 December 2026. **A much better profile can hide a regression in the turn.** The first candidate `edges1` survives the 130-frame take, then fails on six other transitions. Keep it as a failure case. The [live comparison](http://127.0.0.1:5301/?study=profilearch1&case=aa%2Fright45) shows the reopened files. The [profile curves](../../.cache/review108/change3/traces.jpg), [smile](../../.cache/review107/actual3/smile_clay.jpg), [open vowel](../../.cache/review107/actual3/aa_clay.jpg) and [moving light](../../.cache/review101/livepose18/orbit.mp4) are private. The new camera setup is common to both versions.

## Which signal helps?

On each reliable image, follow the *visible* triangle forming the boundary. Compute its perspective differential, map the barycentric address through the actual subdivision operator onto the editable cage and fit a displacement along the image boundary normal. This permits motion along the edge without forcing material points on the side of the lips to correspond. Use symmetric closest contours for the opening and outer lip band. Model roughness and initial displacement carry penalties. Require clear poses at three levels, fitting at level one. Only the active expression layer can change. Skin, lining and tongue may respond to contact. All dental shapes, jaw transforms, cameras and source observations stay fixed. See [the control](README.md) for why the rest of the mesh needs to stay in the depth buffer.

| Profile RMS, nominal mm | Left AA | Left smile | Right smile |
| --- | ---: | ---: | ---: |
| Previous `occlude5` | 4.61 | 2.64 | 2.73 |
| Opening and lip band only | 4.56 | 3.20 | 3.35 |
| Silhouette only | 0.47 | 1.21 | 0.55 |
| All three signals | 0.68 | 1.34 | 0.83 |
| Leave the left out | 4.56 | 2.18 | 0.78 |
| Leave the right out | — | 1.36 | 2.02 |

These are projected displacements on the reopened parent. The left profile gives almost all the new information on AA. The other profile provides some transfer across the smile. No profile is a held-out *person*. An early prediction test rejected the missing identity between the installed modifier stack and the local deformation approximation. At one bite vertex the difference exceeded 0.40 mm, whereas the dental positions differed by under 0.003 mm. Keep these records and test the actual file separately.

## Check the animation and all bearings

Before changing interpolation, the proposed fit failed 46, 40 and 37 of 673 sampled states and take chords respectively on cage, first and second subdivision. Constraining the old separating side wherever the mouth hit a tooth demanded a 47 mm update and then a 257 mm update in a discarded run. Two instants can slide past different faces of the same tooth. Their old separating normals can point opposite ways. The solver now stops above 6 mm per update. Use an outward direction from the dental arch only for skin against the rigid teeth and gum, with the old pose for other contacts. This is a geometric side choice. It does not model pressure.

Use diagonal drivers `4u(1−u)` for the rest transition and `4uv` for two active expressions. Subtract the diagonal contribution on each pair so the intended response survives rebaking to Blender. The 13 additional paired correctives leave all target shapes, isolated controls and prescribed single-control paths unchanged. Peak update 1.96 mm on the sampled poses. The script verified the rebaked algebra.

* The reopened file passed 544 sampled poses and 390 checks of the performed take at three levels. Its maximum preview discrepancy at cage level was 0.1145 mm. All 130 moving-light frames were inspected. Maximum local stretch ratio still exceeds four and compression reaches 0.15 in the smile. The pointed lip ridge, angular tongue and missing EE lower teeth are visible.
* Reopened left AA fell to 0.68 mm. Left and right smile errors fell to 1.34 and 0.83 mm. Left EE, bite and labial measured 0.95, 2.16 and 0.46 mm. The right turn of AA fell from 0.832 to 0.803 opening Dice and from 0.214 to 0.138 enamel Dice. The paired test finds robust losses on those regions, tongue and upper teeth in that same view, on the low smile opening, and on four lower-tooth regions. Reject.
* Ten separate transitions at 50 steps found 45 failing sample records, including swept-only intersections. There is one on sad to smile and 44 across five speech transitions. Matching `occlude5` controls at the two affected resolutions cleared all six paths. The take alone misses this problem.

## Offline replay

Use [the environment and projections](README.md#offline-replay). A failed gate returns 2. Review its output and do not chain a failed file into production. These commands create new outputs in an empty replay folder. Old tags are immutable.

```sh
$p $s/step108.py edge1 --actions smile aa ee bite labial
$p $s/step108.py edge2 --profile 0
$p $s/step108.py edge3 --opening 0 --whole 0
$p $s/step108.py edge4 --omit left
$p $s/step108.py edge5 --omit right --actions smile
$p $s/inspect108.py contours2 edge1 edge2 edge3 edge4 edge5 --images edge1
$p $r/bind107.py score8 --check edge1 --targets travel6 travel7 travel8 --sweep
$p $s/between108.py transit2 edge1 --margin .06 --slack .002 --gate
$p $r/master107.py edges1 transit2 --full --gate
$p $a/intervals.py edges1 edgecheck1 --levels 0 1 2 --gate
$p $a/passage.py edges1 livepose18 --level 2 --size 608
$p $s/screens108.py pixels2 occlude5 edges1
$p $s/bounds108.py change3 pixels2 occlude5 edges1
$p $r/other107.py actual3 occlude5 edges1
$p $r/ledger107.py actual3 occlude5 profileprev1
$p $r/ledger107.py actual3 edges1 profilenow1
$p $a/history.py publish profilearch1 profilenow1 --before profileprev1
$p $b/sweep_path.py edgeprior1 occlude5 aa/bite aa/ee aa/labial bite/ee bite/labial sad/smile --steps 50 --levels 0 1
# Each of the next two tests is expected to return status 2
$p $b/sweep_path.py edgepaths1 edges1 rest/smile smile/aa sad/smile rest/aa oo/smile --steps 50 --gate
$p $b/sweep_path.py edgepaths2 edges1 aa/bite aa/ee aa/labial bite/ee bite/labial --steps 50 --gate
```

On this host the five endpoint fits took 44.45, 31.84, 9.82, 17.81 and 15.32 s. Preview 35 s. Contact survey 64 s, corrective solve 67 s and installation 92 s. Take verification 139 s and moving-light rendering 146 s. Material comparison 22 plus 5 s, presentation 29 s, viewer records 28 and 27 s. Extra path checks 329 and 331 s, earlier baseline control 145 s. Local and offline throughout, $0 marginal provider cost. Retain the licensing and release restrictions of the source studies.
