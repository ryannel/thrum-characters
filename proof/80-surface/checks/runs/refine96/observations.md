# Early correspondence fit

One frozen [recipe](../../../experiments/v96.json) refits the same coarse mesh before applying fine detail. The fitting code accepts cameras, measured fields, a surface and a model span. Names and the lateral review windows do not enter the deformation equations. The first detailed cases are Arun and Orla. Ivar, Mara and Ren are reserved for transfer checks on this revision. Their earlier failures are already known, so this is a transfer check on a frozen method. A blind population test remains open.

The [matched measurements](comparison.md) compare each new GLB with the original ten-camera export. The [calibration and mesh records](refined/exports.json) identify the actual camera set and geometry. Both sides include misses. The closed end beneath the neck is inferred and is included in the exported comparison. Coverage and fidelity can disagree.

## Arun

The export `c499eab94273f963` has 1,097,126 triangles including the removable base. The ten cameras and the old export `f9ed5afa60624ec4` use the same source. The [geometry checks](arun-geometry.json) show no reversals after reloading the new mesh. This checks orientation and attachment continuity. It cannot certify likeness.

In the private viewer I inspected all ten registered views with triangle normals, then the front and left three-quarter views in plain clay. The previous broken top and second projecting lip have become a single contour in [left three-quarter](http://127.0.0.1:5204/work/arun~clean/?view=left45&normals=&surface=mesh&stage=11). The new rim is too narrow and slightly pointed. In the [left profile](http://127.0.0.1:5204/work/arun~clean/?view=left&normals=&surface=mesh&stage=11), the forward fold is softer than the reference. The lobe appears too short and blocky from the [left rear](http://127.0.0.1:5204/work/arun~clean/?view=left135&normals=&surface=mesh&stage=11). A second shallow line runs along its back. The right rim is continuous in profile but more sharply angled on the three-quarter than the reference. Both lobes end high in the back view. Front lids, nasal opening and lip outline remain distinct. The nasolabial fold reads strongly in the clay. The crown shows no split, but the ears at the edge and the brow from above disagree. The under-jaw map is poorly explained, especially the expression and lower cut.

The largest excess turn in the left three-quarter side window falls from 33.4° to 20.0°. Lost turn rises from 33.0° to 43.8°. The right profile has a whole-view depth regression, from 50.26% to 43.10% within tolerance. The improved contour is useful, but the candidate still needs work.

The development runs also tested full-field transport, extra silhouette pressure, a joint fit and stronger one-sided carving into free space. More pressure made the ear narrower or created a new reflected line under the lobe. These experiments were kept separate from the published comparison. Earlier attempts are recorded in [the investigation](../../../README.md).


## Orla

Export `68b15eace2cdd20c` was checked in the private viewer from all ten cameras. The same key appeared after switching from the detached experiment to Refined. The frontal and both three-quarter clays retain the tip and paired lips. The two upper rims now read as single curves at the usual viewing size. On enlargement there is still a small high point, and the inner folds are softer. The left rear outline is too straight with a square lower end. The right rear has a sharp crease. From behind both attachments are too narrow. The right profile mouth corner misses the photograph. The scalp has no long join across it. There is a flared projection beside the screen-left ear from above. The inferred base and the eye pose disagree with the underside shot. The lower left and right ¾ peak excesses improve, with a corresponding loss of some real curvature (see the angular peaks and unsupported pixels in the matched table).

## Secondary range test on Arun

In detached `d069541eeb0be1d6`, the eye-level ¾ rim is continuous but narrow at the base. The profile lacks a sharp interior boundary. The rear oblique has a second line along the back of the rim, a flat termination and an upper notch. The original photograph, depth and normals from the rear oblique all show a much more projecting round edge. The earlier live `c499eab94273f963` has the same short squared lobe and notch. The range trial cannot resolve this on its own.


## Mara

Export `fb2f20df4f9bfc46` from the same recipe was inspected against all ten normal maps and the front and right rear in clay. A single upper curve replaces the large offset ridge on the left ¾. Close inspection still shows a slight peak, softer inside relief and a short lobe. The right ¾ is narrow with a sharper point atop the rim. From behind both sides end in short, nearly horizontal ledges that are absent in the photograph. The right rear example is especially clear in clay. Her front retains the lip bow, lid margins and jaw. The high view misses the spread of both lateral projections. The underside shows a large inferred cap, mismatched eyelids and a strong contour on the neck.


## Ivar

The viewer showed `c9f9be0bbd4e3d1b` in all ten normal views and the front and left ¾ clay views. The folds around the eyes, cheek and nose are clear. The central brow is more deeply incised than in the photograph. The left ¾ upper rim retains a small double peak. Both sides lack the rounded spread at their lower ends. The rear left shows a second crease and short shelf, and the rear right shows a thick ridge. Ivar's right ¾ loses silhouette support with this change. The crown is continuous but both ears are too shallow from above. The underside cap projects beyond the photographed base from several angles. This is a counterexample to treating the upper-rim improvements on the first cases as universal.


## Ren

Export `05d4a71d2543746c` was verified in the viewer in all ten normal views and in front and ¾ clay. The extra outer arc in the [left ¾](http://127.0.0.1:5204/work/ren~clean/?view=left45&normals=&surface=mesh) has collapsed to one at ordinary viewing scale. Enlarging reveals a small point at the top, reduced inner relief and a shortened lobe. Both rear obliques show an extra vertical line and a short flat bottom. The right profile is close in outline. The ¾ mouth corners and the sides of the nose show pose or shape differences. The scalp has an unbroken gradient with too little spread near both sides, and the neck attachment projects far beyond the original lower crop at the low angle.

## Decision on transfer

Every ¾ side window has a lower median angular error on the new geometry. Nine of ten have a lower peak excess turn. None of those facts establishes a match. The opposite-side peak on Ivar increases, and curvature loss is higher in nine windows (including one rounded tie) and lower in only one. At full-frame scale only 11 of the 50 depth-within-tolerance fractions improved. The new surface is available as an experiment beside the earlier ten-camera fit. These are engineering comparisons of the same pixels. They do not certify the quality of any of the five heads.

