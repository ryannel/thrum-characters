# Two unseen identities

Written before generating either portrait. Sanaa and Lev contrast in age, pigmentation, proportions, soft tissue and how far the ears stand out. They are two challenge cases. They cannot establish a failure rate for the general population.

1. Generate one original square photograph per person using built-in imagegen and the saved prompts for [Sanaa](sanaa-portrait.txt) and [Lev](lev-portrait.txt). Use only that portrait to condition the turntable. Use the same neutral macro mix and 62.5 model mm pupil span. Supply the intended age and frame through the ordinary recipe. No manual target or contour edits.
2. Use the existing hairless turntable, seed 137 and the existing colour and skin review. Keep failures. Reject invalid or unusable captures before requesting maps and explain the decision. Retain the first approved source per person. Compare original and conditioned sheets in the viewer.
3. Run the existing [ten-camera recipe](../recipe.json) `2703f6bc28d27975` and [refinement](../experiments/v96.json) `4688001a46245d03` without changes. Exclude all later experiments. Preserve the first exports and all ten camera reports even for a poor result. No input, calibration or mask changes between measured candidates.
4. Use the frozen per-pixel [limits](../../78-depth/tolerances.json) and coverage accounting. Show individual depth, normal, coarse and fine scores and both excess and missing curvature on both sides. A full-pixel claim requires every valid pixel. Compare the direction and spread of the changes to the first five. Do not select a character or view by its average.
5. Inspect triangle normals and clay in all ten viewer cameras before using the results to refine the model. A duplicate contour, visible join, soft or missing feature, shifted silhouette or failed geometry check remains a failure. Record the first results independently. Any subsequent fitting using lessons from these cases is a development result.

