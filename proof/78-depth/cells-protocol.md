# A direct test on the unfilled outlines

[Prior convex test](outline-protocol.md) · [Study](README.md)

Keep each native silhouette, including concavities. Use exactly the stored cameras and the recovered level, diagonal and pole groups. The earlier convex calculation leaves most nasal rays undecided. This check asks three questions on each ray.

1. Does any point at any depth project into all the measured silhouettes allowing 1 + √2 pixels at each boundary?
2. Can it do so with an additional allowance of one absolute depth tolerance in the plane of each witness?
3. Keeping that larger allowance, is a point still possible if depth along the source ray is restricted to the measured value ± the same tolerance?

In each test include a destination cell if its centre is within the stated radius plus one half diagonal of an occupied foreground centre. Thus a projected point inside the stated radius cannot be rejected due to nearest-centre rounding. A returned point can be slightly further out. Allow the same expansion across a touched frame edge, but assume complete coverage beyond it. Keep the earlier open-neck comparison for interpretation of cropped contours.

Use all source interior pixels for the first two questions. Test the third only where source depth is available. Report missing values, unresolved searches and incompatible pixels separately. No depth from any other camera is used. A positive result requires an actual point passing every mask simultaneously. Save camera-depth witnesses locally and check them by direct reprojection. A negative result requires excluding every interval. A small interval which cannot be resolved is reported explicitly.

Compare the four main cameras, the eight level cameras and the ten cameras. Never include the source image itself. The close portrait is an additional source only. All comparisons are independent of any fitted mesh. Use the fixed windows solely to describe the results. Test the three known objects first. Check the numerical method by enumerating every native cell crossing of independent small synthetic rays.
