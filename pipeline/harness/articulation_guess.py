"""Bootstrap an expression from the actual neutral rig and observations.

Fit the lower arch through observed apertures. This makes its motion
independent of how well the lips of the current template are posed.
Units are millimetres. An arc here consists of sampled evaluated meshes,
including the joint, bone constraints and any driven layers.
"""

from dataclasses import dataclass
import numpy as np
from raster import raster
from inspection.visibility import dice


def responses(evaluate, names, n):
    """Sample the response of live controls, including inherited drivers.

    A few corrective controls have to be measured with their actuator
    engaged. Always reevaluate the combined result before using the fit.
    """
    if n <= 0 or len(set(names)) != len(names) or not len(names):
        raise ValueError("Check rig channels")

    def sample(state):
        p = np.array(evaluate(state)[:n], dtype=float, copy=True)
        if p.shape != (n, 3) or not np.isfinite(p).all():
            raise ValueError("Check evaluated rig")
        return p

    base = sample({})
    fields = []
    for k in names:
        if k in ("mouthClose", "tongueOut"):
            if "jawOpen" not in names:
                raise ValueError("Missing jaw control")
            context = dict(jawOpen=1.0 if k == "mouthClose" else 0.68)
            fields.append(sample({**context, k: 1.0}) - sample(context))
        else:
            fields.append(sample({k: 1.0}) - base)
    return base, np.stack(fields)


@dataclass(frozen=True)
class JawSamples:
    steps: np.ndarray
    positions: np.ndarray
    faces: np.ndarray
    lower: np.ndarray

    def __post_init__(self):
        a, b, t, u = self.steps, self.positions, self.faces, self.lower
        if (
            a.ndim != 1
            or len(a) < 3
            or not (a[0] == 0.0 and a[-1] == 1.0 and np.all(np.diff(a) > 0))
        ):
            raise ValueError("Check jaw sample range")
        if (
            b.ndim != 3
            or b.shape[0] != len(a)
            or b.shape[2] != 3
            or not np.isfinite(b).all()
        ):
            raise ValueError("Check jaw geometry")
        if (
            t.ndim != 2
            or t.shape[1] != 3
            or not len(t)
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or t.max() >= b.shape[1]
        ):
            raise ValueError("Check dental indices")
        if u.shape != (len(t),) or u.dtype != bool or not u.any() or u.all():
            raise ValueError("Check arch membership")

    @classmethod
    def measured(cls, evaluate, tri, part, count=41):
        use = np.isin(part, [5, 6, 8])
        ids, t = np.unique(tri[use], return_inverse=True)
        d = np.linspace(0.0, 1.0, count)
        p = np.array([evaluate(dict(jawOpen=float(v)))[ids] for v in d])
        return cls(d, p, t.reshape(-1, 3), part[use] == 6)

    def exposed(self, shot, i):
        hit, _, _ = raster(
            shot.plane.clip(shot.camera.project(self.positions[i])),
            self.faces,
            *shot.plane.size,
        )
        return (hit >= 0) & self.lower[hit]

    def observe(self, shot, lower, opening):
        if shot.split != "fit":
            raise ValueError("Reserved image in pose estimation")
        if not (
            0 <= lower.split_dice <= 1
            and 0 <= opening.split_dice <= 1
            and opening.likely.shape == lower.likely.shape == shot.plane.size[::-1]
            and lower.likely.dtype == opening.likely.dtype == bool
        ):
            raise ValueError("Check arch observation")
        d = shot.plane.step
        area = lower.likely.sum() * d**2
        data = dict(area=float(area), mirror=float(lower.split_dice), confidence=0.0)
        # A tiny enamel sliver may be a highlight, or the end of one
        # upper incisor erroneously classified as lower. Keep it visible
        # to inspection but do not let it decide the jaw motion.
        if area < 10.0 or lower.split_dice < 0.55 or opening.split_dice < 0.65:
            return dict(data, reason="weak")
        overlap = np.array(
            [
                dice(self.exposed(shot, i) & opening.likely, lower.likely)
                for i in range(len(self.steps))
            ]
        )
        if overlap.max() < 0.28 or np.ptp(overlap) < 0.08:
            return dict(data, reason="ambiguous", curve=overlap.tolist())
        weight = float(min(1.0, area / 50.0) * lower.split_dice**2 * opening.split_dice)
        return dict(
            data,
            confidence=weight,
            curve=overlap.tolist(),
            best=float(self.steps[overlap.argmax()]),
            peak=float(overlap.max()),
        )

    def estimate(self, shots, fallback):
        if not 0 <= fallback <= 1:
            raise ValueError("Check fallback")
        stats = {}
        action = None
        for s, g in shots:
            if action is None:
                action = s.action
            if s.action != action or s.bearing in stats:
                raise ValueError("Check views")
            stats[s.bearing] = self.observe(s, g["lower_teeth"], g["opening"])
        use = [v for v in stats.values() if v["confidence"]]
        result = dict(
            views=stats,
            used=len(use),
            steps=self.steps.tolist(),
            fallback=float(fallback),
        )
        if not use:
            return dict(result, jaw=float(fallback), source="prior")
        curve = np.average(
            [v["curve"] for v in use], axis=0, weights=[v["confidence"] for v in use]
        )
        choices = self.steps[curve >= curve.max() - 0.03]
        return dict(
            result,
            jaw=float(self.steps[curve.argmax()]),
            source="arch",
            overlap=float(curve.max()),
            span=[float(choices.min()), float(choices.max())],
        )


def clean_seed(
    state, evaluate, contacts, *, release=("mouth", "noseSneer", "cheek"), attempts=11
):
    """Find a usable start for a spatial solve using the measured jaw.

    Relax the conflicting soft tissue controls first, preserving measured
    skeletal pose. Return failure if this cannot produce a clear starting
    point. Other poses and transitions require their own physical tests.
    """
    if not all(0 <= v <= 1 for v in state.values()) or attempts < 2:
        raise ValueError("Bad seed")
    ledger = []
    for amount in np.linspace(1.0, 0.0, attempts):
        active = {
            k: float(v * amount if k.startswith(release) else v)
            for k, v in state.items()
        }
        p = evaluate(active)
        hit = contacts(p)
        ledger.append(dict(scale=float(amount), contacts=hit))
        if not hit:
            return active, p, ledger
    raise ValueError(f"No contact-free starting point: {ledger[-1]}")
