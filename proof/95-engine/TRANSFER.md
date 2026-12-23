# Clean engine transfer after db235ca

Used the frozen runtime import and camera jump on Sanaa and Lev including Pickup, through all four actions at 120 Hz. Both exported files and their bounds hashes matched. The default 30 Hz control and 60 Hz with bounds both rendered a fully hidden globe at 6.31 s from all three diagnostic cameras.

| Measure | Sanaa | Lev |
| --- | ---: | ---: |
| Worst bone position difference at 30 Hz, mm | 2.662 | 3.263 |
| Worst bone position difference at 60 Hz, mm | .000406 | .000423 |
| Maximum absolute weight error | .0000054 | .0000045 |
| Stance drift, 30 Hz / 60 Hz, mm | .924 / .232 | .899 / .198 |
| Smallest visible open control, pixels | 1014 | 1252 |
| First draw eye islands after hard seek, pixels | 443 / 594 | 549 / 740 |
| Seconds, control / supplied bounds | 5.76 / 5.90 | 4.44 / 6.38 |

Both eyes drew consistently on both subjects, including without bounds. This replicates the rate effect and checks compatibility of the companion on these heads. The only observed positive case for the visibility intervention remains Ivar. The test does not isolate a Godot internal defect. It does show the original symptom and its prevention in the same project, same geometry and same pose.

Visually inspected both imported speaking bodies, from the chair through the late close-ups, with a rotating light and both eye material passes. Sanaa keeps a narrow dark horizontal rim at full closure. Lev's stretched pink lids and lost stubble stand out. The hairline under moving light is still heavy. These imports meet the sampled pose and bounds checks. They do not meet the skin or eye quality goal. No external rendering or rentals, $0.

Replay with README commands for clean, bounded and verify using dev="sanaa lev". Local evidence is in .cache/engine95/NAME/bounded. The diagnostic projections are still frames from seeks. Audio remains available separately in the study 94 moving exports.
