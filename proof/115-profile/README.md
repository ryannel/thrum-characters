# Which step moved the outer lip?

25 December 2026. **Moving tissue with the new arch damaged the open-vowel profile.** [29 reopened masters](../../.cache/review115/trail2/history.png) · [Dental inputs separated](../../.cache/review115/raw1/wrap.jpg) · [Whole mouth](../../.cache/review107/ends4/aa_clay.jpg). Teal in the intervention plate is projected geometry. Gold is the reference silhouette. These are development observations on Nessa in the same registered cameras. Distances are projected model mm.

The lower region 17–32 mm below the mouth anchor measured 1.15 mm RMS before the arch update, 4.73 after. The full profile went from 2.20 to 3.99. Front opening overlap rose from .813 to .949, below from .814 to .942. This is a genuine tradeoff in our implementation. It does not show that the original photographs were inconsistent. Smile profile RMS actually improved overall, while a central band still retracts excessively. The smile corrective and jaw have different roles. Five smile views remain unproven as a physically consistent set. See [the camera controls](../104-neutral/PREDICTION.md) and [independent cross-expression findings](../102-bearings/ENAMEL.md).

Replaying the original 144-site, 11 mm radial basis interpolation from the repositioned teeth gives 1.15, 1.82, 4.99 and 5.73 mm lower-profile error with no transfer, upper input alone, lower alone and both. The compressed response gives 5.72. The same interventions have 186, 58, 136 and 20 forbidden pairs on the local proxy. Simply deleting the layer is unsafe. The later installed fit reduces the error and clears the sampled intersections. It preserves substantial shape errors. The control attribution averages marginal contributions over every group order. It measures projected motion, including switches of visible tissue. It cannot identify a muscle or diagnose a source conflict on its own.

Use [the preceding study](../114-surface/README.md#offline-replay), fresh outputs and the same archived masters. CPU only, no fees.

```sh
v=proof/115-profile
export PYTHONPATH=$v:$PYTHONPATH
$p -m unittest tests/test_control_attribution.py
$p $v/drive115.py groups1
$p $v/lineage115.py chain1
$p $v/review115.py trail2 chain1
$p $v/bind115.py isolate1
$p $v/wrap115.py raw1
```

Wall seconds 72.97, 259.54, 0.06, 26.22 and 8.28. A first chart failed its label check. Fixed the stage indices against the archived receipts. The last [experimental fits](../116-envelope/README.md) are rejected.
