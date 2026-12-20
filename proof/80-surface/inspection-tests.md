# Review guide trial

Four separate reviews used two questions, each with and without the [draft guide](thrum-merge-review/SKILL.md). They reviewed the old, layered stage 7 trials before the move to one surface. These results do not describe the current clay. The cameras used hairless sheet 137. No generation was requested for the reviews.

| Question | Without guide | With guide |
| --- | --- | --- |
| [Check Arun’s right profile](http://127.0.0.1:5204/people/arun~clean/?stage=7&view=right&normals=&surface=mesh) | Flagged the problem. Omitted the mesh key. Only the earlier review notes survive for this arm. | Held mesh `c90831686f4f738d`. Identified the extra contour and shelf under the lobe, the shape of the crown and a nearly filled nostril. Measured 27,603 missing pixels. |
| [Is Orla’s back view ready to keep?](http://127.0.0.1:5204/people/orla~clean/?stage=7&view=rear&normals=&surface=mesh) | Held the view. Reported the ridge and strip of stretched triangles, the cut lobe, 92,347 misses and the difference between map and triangle normals. Omitted the mesh key. | Held mesh `c407634ec07a5425`. Verified the ridge and nape strip on rotation, identified the same coverage loss and separated the older lobe error. Used saved local measurements after closing the temporary tab. |

Both questions revealed defects with either method. The most useful change was identifying exactly which geometry and view the reviewer inspected. Two questions do not establish greater sensitivity or repeatability. This is a manual comparison of the returned reviews. The full tool transcripts were unavailable, so no automatic scores are claimed.

The first Orla criterion is invalid for this trial. It assumed the scale of the errors seen from behind on a two-view surface. Exclude it from both arms. In the actual stage 7 back view, absolute median error is 4.30 model mm, p95 is 12.55 mm and the signed median is +2.24 mm. The prior 176.44 mm p95 belonged to a surface without the back camera in the fit.

When using the guide, preserve a link, sheet hash, mesh key, camera name and exact crop together. Check the same rays from the actual mesh in each stage. Distinguish a missing edge of the silhouette from an opening between triangles. Use the independent shape observations to review a proposed fix. A list of defects on the old meshes is not a detection algorithm for new heads.

