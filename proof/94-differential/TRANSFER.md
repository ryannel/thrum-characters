# Frozen check of be48ff1

The editable form transferred. The change to the shaded surface did not consistently transfer. Scores average both generated obliques per subject after glTF reload, in degrees. Lower is better.

| Subject | Bare before / Sculpt | Prior skin | Stacked | Residual | Worst hair root error, mm | Worst central seal, mm |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sanaa | 20.661 / 18.683 | 12.464 | 12.667 | 12.358 | .096 | .033 |
| Lev | 18.487 / 17.201 | 13.769 | 15.191 | 13.975 | .107 | .034 |

Both front-only fields matched the more expensive ablation run bit for bit. No flipped limit triangles in the neutral analytic solve. Sanaa's analytic control / solid / frontal / mixed scores were 20.656 / 19.345 / 18.721 / 18.874. Lev's were 18.556 / 17.416 / 17.202 / 17.065. The mixture wins narrowly on Lev. Both published assets use the frozen frontal solution. Ordinary right profile error barely moved (1.528 to 1.532 and 5.913 to 5.906 mm). The large remaining miss on Lev calls for a better coarse fit before this detail stage. Re-encoding the residual reduces the error of simply stacking the maps on both. It slightly loses to the old skin on Lev, including a worse 95th percentile, so retain the original package as a comparison.

Inspected the clay from both sides, the three moving skin comparisons with lighting changes, and decoded Approach and Pickup on both. The new folds under the nose show in clay. The difference in skin is slight. Sanaa's real neck fullness is missing and Lev's eye whites and pale angular cheeks remain distracting. Each exported master survived the saved-key comparison and standard GLB checks. No visible globe samples at the four tested peak blinks. No measured hair contact at 110 poses per person, including both gusts. Ankle drift was .232 / .198 mm and floor error .188 / .197 mm. This establishes continuity of the sampled contacts and controls. It does not certify the materials or all-frame quality.

Ran the README replay with dev="sanaa lev" and the second film with --clip Pickup. The solves took 1.06 / .44 s, each pair of exports about 34 s, intervening bakes 1.45 / 1.35 s, angular readback 2.59 / 2.23 s and contact audits 23.41 / 23.85 s. Each 210-frame decoded film with dialogue took 7.1–9.4 s. Zero provider spend.

[View Sanaa](http://127.0.0.1:5294/?asset=sculpt&person=sanaa&room&clip=Pickup) · [View Lev](http://127.0.0.1:5294/?asset=sculpt&person=lev&room&clay). Local artifacts under .cache/diff94/NAME, including the original sculpt-and-map comparison under combined/. All restrictions in README remain.
