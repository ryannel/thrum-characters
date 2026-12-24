"""Check a requested mouth action against retained expression elsewhere.

Inputs are 2D landmark positions in square pixels and paired output scores.
A view has its own neutral and smile reference. The diagnostic only
compares activation relative to that same camera, never raw image sizes.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Face:
    xy: np.ndarray
    scores: dict

    def __post_init__(self):
        if (
            self.xy.ndim != 2
            or len(self.xy) < 468
            or self.xy.shape[1] != 2
            or not np.isfinite(self.xy).all()
            or np.linalg.norm(self.xy[263] - self.xy[33]) < 12
        ):
            raise ValueError("Check whole face")
        for key in [
            "jawOpen",
            *(
                part + side
                for part in ("mouthSmile", "eyeSquint")
                for side in ("Left", "Right")
            ),
        ]:
            if key not in self.scores or not 0 <= self.scores[key] <= 1.0:
                raise ValueError("Missing or invalid channel " + key)

    def measures(self):
        p = self.xy

        def dist(i, j):
            return np.linalg.norm(p[i] - p[j])

        def average(k):
            return (self.scores[k + "Left"] + self.scores[k + "Right"]) / 2.0

        u = p[263] - p[33]
        span = np.linalg.norm(u)
        down = np.array([-u[1], u[0]]) / span
        if down @ (p[152] - p[168]) < 0:
            down = -down
        cheek = np.mean(p[[50, 205, 187, 280, 425, 411]], 0)
        eye = np.mean(p[[33, 133, 362, 263]], 0)
        lid = (dist(159, 145) + dist(386, 374)) / max(
            1.0, dist(33, 133) + dist(263, 362)
        )
        return {
            k: float(v)
            for k, v in dict(
                smile=average("mouthSmile"),
                squint=average("eyeSquint"),
                gape=self.scores["jawOpen"],
                width=dist(61, 291) / span,
                eyelid=lid,
                cheek=-float((cheek - eye) @ down) / span,
                gap=dist(13, 14) / span,
                chin=float((p[152] - eye) @ down) / span,
            ).items()
        }


# A weak channel cannot vote for or against the action. These floors are
# development diagnostics in normalised landmark or model-score units.
LIMITS = dict(smile=0.3, squint=0.10, width=0.075, eyelid=0.055, cheek=0.015)
ZONES = {
    "corners": ("smile", "width"),
    "lids": ("squint", "eyelid"),
    "malar": ("cheek",),
}


def relative(start, end, trial):
    return {
        k: (
            (trial[k] - start[k]) / (end[k] - start[k])
            if abs(end[k] - start[k]) >= floor
            else None
        )
        for k, floor in LIMITS.items()
    }


def response(front, bearing):
    """Triples of neutral, smile and requested/evaluated action."""
    if len(front) != 3 or len(bearing) != 3:
        raise ValueError("Supply both camera triples")
    sets = [tuple(f.measures() for f in series) for series in (front, bearing)]
    want, actual = [relative(*s) for s in sets]
    delta = {
        k: (
            float(actual[k] - want[k])
            if actual[k] is not None and want[k] is not None
            else None
        )
        for k in want
    }
    groups = {}
    for name, components in ZONES.items():
        values = [delta[k] for k in components if delta[k] is not None]
        groups[name] = float(np.median(values)) if values else None
    leak = [k for k, x in groups.items() if x is not None and x > 0.5]
    got = sets[1][-1]
    requested = sets[0][-1]
    open_too_little = (
        requested["gape"] > 0.55 and got["gape"] < 0.20 and got["gap"] < 0.16
    )
    return dict(
        front=sets[0],
        view=sets[1],
        requested=want,
        observed=actual,
        bias=groups,
        delta=delta,
        carryover=leak,
        missed_open=bool(open_too_little),
        state=(
            "excess"
            if len(leak) >= 2 or open_too_little
            else "weak" if list(groups.values()).count(None) >= 2 else "screened"
        ),
    )
