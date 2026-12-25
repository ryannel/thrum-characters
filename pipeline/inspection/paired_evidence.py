"""What can two renders tell us when they share an uncertain reference?

The interval covers *all* masks containing the core and contained in the
possible set. It is conditional on those sets. A shared error across two
image detectors can still put the real feature outside both bounds.
"""

from dataclasses import dataclass
import numpy as np
from .visibility import dice


@dataclass(frozen=True)
class Change:
    lower: float
    likely: float
    upper: float
    before: float
    after: float
    counts: tuple

    def verdict(self, tolerance=0.0):
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Check change tolerance")
        if self.lower > tolerance:
            return "improved"
        if self.upper < -tolerance:
            return "regressed"
        if max(abs(self.lower), abs(self.upper)) <= tolerance:
            return "stable"
        return "uncertain"


def compare(earlier, later, core, likely, possible):
    """Tight bounds on the paired Dice change, keeping the same target.

    For a fixed number of optional target pixels the change is linear
    in the counts in four categories. A pixel present only in the new
    mesh always helps the change most. One present only in the old
    mesh helps it least. Pixels matched by both can have either sign
    depending on the sizes of the two predicted regions.
    """
    args = (earlier, later, core, likely, possible)
    if any(
        not isinstance(m, np.ndarray)
        or m.dtype != bool
        or m.ndim != 2
        or not m.size
        or m.shape != earlier.shape
        for m in args
    ):
        raise ValueError("Expected masks on a shared grid")
    if np.any(core & ~likely) or np.any(likely & ~possible):
        raise ValueError("Need nested reference supports")
    na, nb, nt = map(lambda q: int(q.sum()), (earlier, later, core))
    ta, tb = int((earlier & core).sum()), int((later & core).sum())
    q = possible & ~core
    histogram = np.bincount(earlier[q].astype("u1") * 2 + later[q], minlength=4)
    # Category 01 is the largest, 10 the smallest.
    rank = [1, 3, 0, 2] if nb <= na else [1, 0, 3, 2]
    base = dice(earlier, likely)
    trial = dice(later, likely)

    def limit(order, reduce):
        # Within each block the counts are affine in the number chosen.
        # Enumerating the distinct target sizes also handles empty masks.
        totals = []
        a, b, n = ta, tb, nt
        for label in order:
            m = int(histogram[label])
            if not m:
                continue
            u, v = divmod(label, 2)
            steps = np.arange(m + 1)
            da = na + n + steps
            db = nb + n + steps
            x = np.divide(2 * (a + u * steps), da, out=np.ones(m + 1), where=da > 0)
            y = np.divide(2 * (b + v * steps), db, out=np.ones(m + 1), where=db > 0)
            totals.append(reduce(y - x))
            a += u * m
            b += v * m
            n += m
        return float(reduce(totals)) if totals else trial - base

    return Change(
        limit(rank[::-1], np.min),
        trial - base,
        limit(rank, np.max),
        base,
        trial,
        tuple(int(i) for i in histogram),
    )


def source_alerts(cue, missed, state, supports, step):
    """Flag any parent material that excludes a disputed patch.

    This check never labels a ray as enamel. A failed enamel cue
    challenges the opening only if it also conflicts at that level.
    """
    if state not in ("failed", "inspect", "insufficient") or not 0.02 <= step <= 0.55:
        raise ValueError("Invalid source reading")
    if any(
        not isinstance(x, np.ndarray)
        or x.ndim != 2
        or x.dtype != bool
        or not x.size
        or x.shape != cue.shape
        for x in (cue, missed)
    ) or np.any(missed & ~cue):
        raise ValueError("Check challenged pixels")
    result = {}
    for name, (expected, possible) in supports.items():
        if (
            any(m.dtype != bool or m.shape != cue.shape for m in (expected, possible))
            or (expected & ~possible).any()
        ):
            raise ValueError("Check material supports")
        missing = missed & ~expected
        disputed = missed & ~possible
        area = step**2
        n = int(missing.sum())
        k = int(disputed.sum())
        blocked = state == "failed" and n * area >= max(
            2.0, float(missed.sum()) * area * 0.10
        )
        result[name] = dict(
            unlabelled=round(n * area, 5),
            excluded=round(k * area, 5),
            blocked=bool(blocked),
        )
    return result


def refusal(views, tolerance=0.01, outline=0.05, identity=0.01):
    """Reject the proposal if any protected view could regress beyond tolerance.

    Inputs hold paired region readings for one proposed change. Missing
    source support must carry a reason. Missing *render* support never
    excuses a lost region. Thresholds on outlines use the declared units.
    """
    limits = np.asarray([tolerance, outline, identity])
    if not views or not np.isfinite(limits).all() or np.any(limits < 0):
        raise ValueError("Check evidence limits")
    failures = []
    used = 0
    for name, q in views.items():
        valid = 0
        for key, z in q["regions"].items():
            if z["reason"]:
                continue
            if (
                not np.isfinite([z["lower"], z["likely"], z["upper"]]).all()
                or not z["lower"] - 1.0e-9 <= z["likely"] <= z["upper"] + 1.0e-9
            ):
                raise ValueError("Check paired evidence")
            if z["lower"] < -tolerance:
                failures.append((name, key))
            valid += 1
        if "profile" in q:
            old, new = q["profile"]
            if not np.isfinite([old, new]).all() or min(old, new) < 0.0:
                raise ValueError("Missing profile")
            if new - old > outline:
                failures.append((name, "profile"))
            valid += 1
        for part, loss in q.get("loss", {}).items():
            if not np.isfinite(loss) or abs(loss) > 1.0 + 1.0e-9:
                raise ValueError("Check material loss")
            if loss > identity:
                failures.append((name, part))
            valid += 1
        if valid:
            used += 1
    if not used:
        failures.append(("*", "unmeasured"))
    return failures
