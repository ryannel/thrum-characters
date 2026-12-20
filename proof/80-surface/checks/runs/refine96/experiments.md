# Testing the shared fit

The live reference for these trials is the ten-camera [refinement](observations.md). All trials are offline. Arun is the discovery case. Orla is the first transfer test. Additional heads enter once the same settings are worth verifying. A character name selects saved observations. No region coordinates, character tests or hand adjustments enter the fit.

## What failed

The [operation trace](../cast16/arun-operations.txt) reproduced the earlier export to within 0.000023 model mm. The split grew early, when the direction field was added to the coarse surface. A later pass reduced missing relief in profile while increasing excess curvature in ¾. The end correction for reversed bends scarcely changed that result.

The scores below are for **search**, using the same reduced sampling grid and side window on the same cameras between candidates. They are separate from the [native checks](refined/per-view.csv). The viewer uses the actual trial mesh, fixed maps and fixed camera. For each experiment, the question was whether one proposed motion could improve the outline without moving a supported fold away from its reference.

| Experiment | Observation | Decision |
|---|---|---|
| Broad range correction | Depth improved but the edge narrowed in ¾ and the lower rear corner stayed square. | Reject as a standalone solution. |
| Motion constrained along the mesh | Coordinates improved. The upper and lower boundaries disagreed in the rear view. | Keep the method for joint tests. |
| Differentiating projected normals and range | The principal views improved in depth. A pointed upper contour and a split at the lower end returned. | Reject. |
| Combining motion, curvature and projected normals | Peak excess turn in the left ¾ patch fell from 20.1° to 17.2°. An extra peak was still visible. | Reject. The scalar alone missed the split. |
| Range and gentle motion, `97050f4e6c585acc` | Front depth error fell from 4.1 to 2.9 model mm in the side region. Left ¾ outline disagreement rose from 6.7% to 7.4% of the window. | Reject. |
| Direct silhouette bounds, `fd05ebbe521356e7` | Left ¾ outline disagreement fell from 6.7% to 4.3%. Its peak excess rose from 20.1° to 24.9°. Both profiles lost detail. | Reject. |
| Joint bounds and motion, `cdca5cd5d39ded19` | Better depth in the front and both ¾ views. The rear surface still ends abruptly. | Test as a starting point only. |
| Signed changes of direction, `1f1d73ef03e53757` | Left profile missing curvature fell from 40.0° to 29.8°. Left ¾ median direction error rose from 15.0° to 16.9°. The close-up showed two edges. | Reject. |
| Stronger oblique weight, `972745c407c6d1bc` | Left ¾ peak excess fell to 13.3°. A second outline and a square lower attachment were still visible. | Reject. |

The geometry behind the silhouette remains constrained even when hidden. The internal edge estimator uses relative depth differences so a constant range offset cannot move an edge. [Tests](../../../../../tests/test_surface_envelope.py) include reversed edges, continuous slopes, missing pixels, an unchanged input and changed widths at three scales.

