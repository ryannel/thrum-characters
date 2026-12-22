"""Reconcile repeated depth readings and full-frame normals on one camera.

No predicted field or observation mask is changed. The single reading
also contributes to the four-reading mean, so these are correlated anchors.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import ndimage

import h3_capture_fit as capture
from h3_body import HERE, digest
from depth.integration import angular, screened
from sculpt.sequence import complete


def registration_bias(original, repeated, valid, period=8):
    """Estimate the broad change of depth origin between two registered fields.

    Use one full decoder cycle in each axis (4 samples doubled on the
    stamp). Centre the even block by averaging its four possible placements.
    Only the *disagreement* is pooled. A feature shared by the two depth
    readings cancels before the estimate, regardless of spatial frequency.
    Require all samples of a block, so it cannot cross a missing finger gap.
    """
    if (original.shape != repeated.shape or original.shape != valid.shape or
            original.ndim != 2 or valid.dtype != bool or not valid.any() or
            not isinstance(period, int) or period < 2 or period % 2 or
            not np.isfinite(original[valid]).all() or not np.isfinite(repeated[valid]).all()):
        raise ValueError("Check registered depth and decoder period")
    delta = np.zeros_like(original, dtype=float)
    delta[valid] = original[valid].astype(float) - repeated[valid]
    full = ndimage.minimum_filter(valid, size=period, mode="constant")
    mean = ndimage.uniform_filter(delta, size=period, mode="constant")
    total = np.where(full, mean, 0.)
    # An incomplete cycle has no vote. Never wrap between opposite borders.
    padded = np.pad(total, ((0,1),(0,1)))
    return .25*(padded[:-1,:-1] + padded[:-1,1:] + padded[1:,:-1] + padded[1:,1:])


def repeated_depth(solver, view):
    raw, (k,b) = solver.average
    return (capture.resize(raw, view.z.shape).astype(float)*k+b).astype("f")


def solve_base(solver, view, *, use_bias=True):
    """Keep the offsets' fine structure and split the broad change equally."""
    if view.z.shape != tuple(2*s for s in solver.standard.z.shape):
        raise ValueError("Expected the two-times stamp")
    depth = repeated_depth(solver, view)
    if use_bias:
        bias = registration_bias(view.z, depth, view.valid)
        depth = (depth + .5*bias).astype("f")
    heights, normals = complete(replace(view, z=depth))
    return angular.fit(heights, normals, view.foreground, view.valid, view.camera.scale)


def dependencies():
    return {p.name:digest(p) for p in (Path(__file__), Path(angular.__file__), Path(screened.__file__),
           HERE/"h3_capture_fit.py", HERE/"h3_front_observe.py", HERE/"h3_local.py")}
