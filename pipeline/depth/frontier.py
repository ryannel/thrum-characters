"""Transport a model-space confidence prior to newly covered source rays."""
from dataclasses import replace
import numpy as np
from scipy.ndimage import distance_transform_edt


def extend(view,hit):
    """Continue the confidence of the nearest model boundary into empty space.

    The initial projection defines the prior only where a triangle was hit.
    Its support is different from observed validity. Preserve intentional
    zeroes (e.g. the clothing cut) and every measured pixel. An uncovered
    pixel still contributes no equation until a new first hit appears.
    """
    if view.confidence is None:
        return view
    if view.valid.shape!=hit.shape or not np.any(hit>=0):
        raise ValueError('Expected an overlapping confidence prior')
    outside = hit<0
    if not outside.any():
        return view
    y,x = distance_transform_edt(outside,return_distances=False,return_indices=True)
    return replace(view,confidence=view.confidence[y,x])
