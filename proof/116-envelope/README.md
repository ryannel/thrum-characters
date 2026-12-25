# Unfinished lip response experiments

25 December 2026. **No candidate accepted or installed.** [Resume prompt](NEXT.md) · [Initial failure](../../.cache/review116/view1/aa.jpg) · [Line of sight](../../.cache/review116/view2/smile.jpg) · [Stretch failures](../../.cache/review116/view3/aa.jpg). Use [the attribution study](../115-profile/README.md) and its environment. Previews change the local skin on top of the reopened `phoneme1` cage, before the optional tongue subdivision. All local, zero fees.

`skin1` reduced left AA profile error from 3.99 to 1.17 mm but lost the turned tongue and lower teeth in the low smile. Tracking material beyond the initial edge and penalising changes in projected area, centroid and span preserved some earlier observations. `guard3` and `guard4` differed only by the additional line-of-sight term and both still failed the AA lip band. `band1` passed the endpoint image and contact checks while producing local incremental stretch up to 2.96× and a negative normal dot on the cage. Reject. Additional stretch limits in `motion116.py` are a prototype. The user asked to stop during `skin2`. Its partial directory is not a result. No new master or holdout run. Measured search seconds 17.19, 38.89, 28.17, 23.11, 28.54, 32.24, 47.31 and 46.5 respectively.

```sh
w=proof/116-envelope
export PYTHONPATH=$w:$PYTHONPATH
$p -m unittest tests/test_screen_guard.py tests/test_tissue_motion.py
$p $w/fit116.py skin1
$p $w/sight116.py guard1
$p $w/sight116.py guard2 --dry 4 --lock 7 --hold .04 --budget 12 --target .1 --release 0 --beam 2 --rounds 5
$p $w/sight116.py guard3 --dry 3 --lock 5 --hold .035 --budget 8 --target .35 --release 0 --beam 0 --rounds 5
$p $w/sight116.py guard4 --dry 3 --lock 5 --hold .035 --budget 8 --target .35 --release 0 --beam 1.5 --rounds 5
$p $w/liner116.py band1 --rounds 6 --lock 5 --hold .035 --target .35
$p $w/liner116.py band2 --rounds 6 --lock 5 --hold .035 --target .35 --band 4 --all-views
$p $w/liner116.py band3 --rounds 7 --lock 4 --hold .02 --target .5 --band 2 --dry 2 --beam .5 --release .1
$p $w/show116.py view1 skin1
$p $w/show116.py view2 guard1 guard2 guard3 guard4
$p $w/show116.py view3 band1 band2 band3
# Incomplete experiment, use a fresh tag
$p $w/motion116.py resume1 --rounds 5 --hold .02 --lock 4 --dry 2
```

Use unused tags in a populated cache. The existing inspection scores can pass a severe collapse. Independently check tangent singular values and oriented normals before judging any new candidate. Rebuild and recheck all moving contacts and visibility after installation.
