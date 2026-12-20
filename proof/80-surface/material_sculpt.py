"""One registered surface for the whole turn.

The first passes recover the support shared with the baseline. Refit from
there, before fine relief can turn a correspondence error into two creases.
The shape operations below know nothing about identity or input filenames.
The evaluator has its own cameras, masks and ranges and never uses tracks.
"""

from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree

from base import ramp
from clay.neutral import neutral
from clay.sculpt import reconstruct
from depth.shell.boundary import loop
from depth.shell.safety import safe
from depth.shell.turns import bends, limit, resolve
import front_relief
import layers
import project_width
import relief_field
import transverse
import transport
import visibility_fit


def support_count(steps, spec):
    k = spec["support"]
    if not isinstance(k, int) or not 1 <= k <= len(steps) or steps[k - 1][0] != "solid":
        raise ValueError(
            "A closed, connected support is required before material fitting"
        )
    return k


def seed(source, s, images, recipe, spec):
    k = support_count(recipe["steps"], spec)
    v, t, count, intro = neutral(source, s.path, s.cal, images, debug=False)
    v, t, count, track, exterior = reconstruct(
        v, t, count, images, s.fixture.span, deepcopy(recipe["steps"][:k]), debug=True
    )
    if count != len(v):
        raise ValueError("Material fit requires a single skin")
    return v, t, exterior, [intro, *track]


def apply(v, t, images, span, exterior, spec):
    methods = {
        "layers": layers.refine,
        "field": relief_field.recover,
        "width": project_width.adjust,
        "detail": front_relief.integrate,
        "transverse": transverse.refine,
        "move": transport.move,
        "clearance": visibility_fit.refine,
    }
    log = []
    fixed = None

    def advance(step, displacement, metrics, angle):
        if displacement.shape != v.shape or not np.isfinite(displacement).all():
            raise ValueError(f"Invalid surface motion at {step}")
        before = bends(v, t)
        if angle:
            displacement, metrics["limited"] = limit(
                v, t, displacement, angle=angle, spread=5
            )
        if fixed is not None:
            # Taper before the open attachment. The removable disk is
            # never part of a vote or a surface smoothness constraint.
            displacement = (
                displacement
                * ramp(0.0, spec["attachment"], fixed.query(v)[0] / span)[:, None]
            )
        out, check = safe(v, t, displacement)
        if fixed is not None and not np.array_equal(out[boundary], pinned):
            raise ValueError("Attachment moved")
        movement = np.linalg.norm(out - v, axis=1)
        log.append(
            dict(
                step=step,
                measurement=metrics,
                protection=check,
                before=int(np.sum(before < 0)),
                after=int(np.sum(bends(out, t) < 0)),
                moveMm=np.percentile(movement, [50, 95, 100]).tolist(),
            )
        )
        print(step, log[-1]["after"], "reversals, moves", log[-1]["moveMm"], flush=True)
        return out

    for step, params in deepcopy(spec["passes"]):
        if step == "topology":
            if (
                fixed is not None
                or not params
                or [op for op, _ in params] != ["split", "open"]
            ):
                raise ValueError("Expected one split and one attachment")
            v, t, count, stats, exterior = reconstruct(
                v, t, len(v), images, span, params, exterior=exterior, debug=True
            )
            if count != len(v):
                raise ValueError("Unexpected extra skin")
            log.extend(stats)
            boundary = loop(t, len(v))
            pinned = v[boundary].copy()
            fixed = cKDTree(pinned)
            continue
        angle = params.pop("max_bend", 0.0)
        gain = params.pop("amplitude", 1.0)
        dx, info = methods[step](v, t, images, span, **params)
        v = advance(step, dx * gain, info, angle)
    if fixed is None:
        raise ValueError("Missing attachment")
    guard = spec["safety"]
    for _ in range(guard["passes"]):
        dx, stats = resolve(v, t, **guard["options"])
        if not stats["affected"]:
            break
        v = advance("turns", dx, stats, 0.0)
    if np.any(bends(v, t) < 0):
        raise ValueError("Surface still has a reversed fold")
    return v, t, log


def rebuild(source, s, images, recipe, spec):
    v, t, exterior, track = seed(source, s, images, recipe, spec)
    v, t, log = apply(v, t, images, s.fixture.span, exterior, spec)
    return v, t, [*track, *log]
