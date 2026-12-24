"""Separate projection, ordering and occlusion on rendered image rays."""

from dataclasses import dataclass
import numpy as np
from raster import raster
from inspection.crown_address import crown_ids

# Signed side and anatomical order. Increasing in an unmirrored front image.
ORDER = tuple(i for i in range(-7, 8) if i)


def ordered_bound(counts):
    """Best overlap for any order-preserving one-to-one partial relabeling.

    Missing indices are legal. Even a hidden central incisor and arbitrarily
    skipped slots are allowed. The witness labels are an upper bound only.
    They must never be copied into an observation or used for fitting.
    """
    w = np.asarray(counts)
    if w.ndim != 2 or not w.size or w.dtype.kind not in "iu" or (w < 0).any():
        raise ValueError("Check confusion counts")
    m, n = w.shape
    score = np.zeros((m + 1, n + 1), np.int64)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            score[i, j] = max(
                score[i - 1, j],
                score[i, j - 1],
                score[i - 1, j - 1] + int(w[i - 1, j - 1]),
            )
    assignment = [None] * m
    i, j = m, n
    while i and j:
        if score[i, j] == score[i - 1, j]:
            i -= 1
        elif score[i, j] == score[i, j - 1]:
            j -= 1
        else:
            assignment[i - 1] = j - 1
            i, j = i - 1, j - 1
    return int(score[-1, -1]), assignment


@dataclass
class Layers:
    material: np.ndarray
    visible: np.ndarray
    upper: np.ndarray
    isolated: dict

    @classmethod
    def render(cls, view, pose, codes):
        """One pose through one fixed projection. Independently remove occluders."""
        verts = view.plane.clip(view.camera.project(pose.action))
        labels = crown_ids(pose)

        def hit(select):
            return raster(verts, pose.tri[select], *view.plane.size)[0]

        if not codes or any(k not in ORDER for k in codes):
            raise ValueError("Check upper slots")
        all_ids = hit(slice(None))
        front = np.where(all_ids < 0, 0, pose.part[all_ids])
        visible = np.where(front == 5, labels[all_ids], 0)
        use = pose.part == 5
        a = hit(use)
        upper = np.where(a < 0, 0, labels[use][a])
        isolated = {k: hit(labels == k) >= 0 for k in codes}
        return cls(front, visible, upper, isolated)

    def audit(self, regions):
        if not regions or set(regions) != self.isolated.keys():
            raise ValueError("Inconsistent regions")
        ids = sorted(regions)
        if any(
            k not in ORDER or v.dtype != bool or v.shape != self.visible.shape
            for k, v in regions.items()
        ):
            raise ValueError("Check observation masks")
        if not (
            self.material.shape == self.upper.shape == self.visible.shape
        ) or not np.array_equal(self.material == 5, self.visible != 0):
            raise ValueError("Check visible material")
        if any(
            v.shape != self.visible.shape or v.dtype != bool
            for v in self.isolated.values()
        ):
            raise ValueError("Invalid footprint")
        if (
            not np.isin(self.visible, (0, *ORDER)).all()
            or not np.isin(self.upper, (0, *ORDER)).all()
        ):
            raise ValueError("Check layer IDs")
        support = np.sum(list(regions.values()), axis=0)
        overlap = int((support > 1).sum())
        exact = support == 1
        table = {}
        for i in ids:
            m = regions[i] & exact
            # Every tested pixel has exactly one cause for its first miss.
            f = m & (self.visible == i)
            a = m & (self.upper == i)
            e = m & self.isolated[i]
            if (f & ~a).any() or (a & ~e).any():
                raise ValueError("Coverage increased with additional occluders")
            loss = a & ~f
            if np.any(loss & (self.material == 5)):
                raise ValueError("Competing front ID")
            seen = int(f.sum())
            hidden = {
                int(j): int(n)
                for j, n in zip(*np.unique(self.material[loss], return_counts=True))
            }
            breakdown = dict(
                off_ray=int((m & ~e).sum()),
                other_crown=int((e & ~a).sum()),
                blocked=int(loss.sum()),
                matched=seen,
            )
            if sum(breakdown.values()) != m.sum():
                raise ValueError("Missing or repeated pixel")
            table[i] = dict(n=int(m.sum()), blockers=hidden, parts=breakdown)
        n = int(exact.sum())
        if not n:
            raise ValueError("No unambiguous rays")

        def assignment(layer):
            counts = np.array(
                [
                    [np.count_nonzero(regions[i] & exact & (layer == j)) for j in ORDER]
                    for i in ids
                ],
                int,
            )
            value, which = ordered_bound(counts)
            any_hit = int(counts.sum())
            fixed = sum(int(c[ORDER.index(i)]) for i, c in zip(ids, counts))
            if not fixed <= value <= any_hit <= n:
                raise ValueError("Impossible upper bound")
            return dict(
                any=any_hit,
                ordered=value,
                fixed=fixed,
                rows=[
                    dict(
                        rank=i,
                        witness=None if j is None else ORDER[j],
                        votes={k: int(t) for k, t in zip(ORDER, c) if t},
                    )
                    for i, j, c in zip(ids, which, counts)
                ],
            )

        return dict(
            n=n,
            overlap=overlap,
            by_rank=table,
            visible=assignment(self.visible),
            upper=assignment(self.upper),
            isolated=sum(r["n"] - r["parts"]["off_ray"] for r in table.values()),
        )


def rates(receipt):
    n = receipt["n"]
    return {
        stage + "_" + metric: 100.0 * receipt[stage][metric] / n
        for stage in ("visible", "upper")
        for metric in ("any", "ordered", "fixed")
    } | {"isolated_fixed": 100.0 * receipt["isolated"] / n}
