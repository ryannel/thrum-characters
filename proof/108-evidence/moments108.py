"""Preserve local material moments alongside the visible contour fit."""

import argparse
import numpy as np
from scipy import sparse
from step108 import run, collect, STEP
from shield108 import Exposure
from harness.screen_moments import Boundary
from inspection.visibility import coordinates
from mouth import GROUPS


class Moments(Exposure):
    def __init__(self, pull, hold, budget, move):
        super().__init__(pull, hold, 1.0)
        self.settings.update(budget=budget, move=move)
        self.initial = {}
        self.blocks = []
        if budget < 0.0 or not 0 <= move <= 1:
            raise ValueError("Check moment weights")

    def __call__(self, m, v, s, lab, p, d, step, metrics):
        out = super().__call__(m, v, s, lab, p, d, step, metrics)
        z = s.depth.ravel()
        tags = s.part.ravel()
        prior = self.initial.setdefault(id(v), {})
        soft = (tags == 1) & (s.hit.ravel() >= 0)
        for k, c in GROUPS.items():
            ref = v.z[k + "_likely"]
            core = v.z[k + "_core"]
            if (
                k in v.exclude
                or ("enamel" in v.exclude and k.endswith("teeth"))
                or core.sum() * STEP**2 < 4.0
            ):
                continue
            region = np.isin(lab, c)
            if region.sum() * STEP**2 < 4.0:
                continue
            if region[[0, -1]].any() or region[:, [0, -1]].any():
                metrics.setdefault("cropped", []).append(k)
            border = Boundary.grid(region, STEP, allow_crop=True)
            i, j = border.inside, border.outside
            index = np.where(z[i] >= z[j], i, j)
            use = soft[index]
            if not np.any(use):
                continue
            speed = collect(
                m,
                v,
                s,
                p,
                index[use],
                border.outward[use],
                np.zeros(use.sum()),
                np.ones(use.sum()),
                d,
                step,
            )
            if speed is None:
                continue
            M, _ = speed
            if len(M.indptr) != use.sum() + 1:
                raise ValueError("Check visible boundary")
            values, J = border.variation(region)
            target = np.r_[ref.sum() * STEP**2, *coordinates(ref, STEP)]
            anchor = prior.setdefault(k, values)
            move = self.settings["move"]
            aim = anchor + np.clip(
                (target - anchor) * move,
                [-24.0, -1.0, -1.0, -2.0, -2.0],
                [24.0, 1.0, 1.0, 2.0, 2.0],
            )
            R = sparse.csr_matrix(J[:, use] / np.sqrt(STEP)) @ M
            h = R @ d.ravel() + aim - values
            w = self.settings["budget"] / np.array([4.0, 0.55, 0.55, 0.8, 0.8])
            self.blocks.append((R.multiply(w[:, None]).tocsr(), w * h))
        return out

    def solve(self, H, J, rhs):
        # The moment derivatives can touch several thousand columns each.
        # Avoid forming the dense outer product inside the cage stiffness.
        from scipy.sparse.linalg import splu

        normal = splu((H + J.T @ J).tocsc())
        free = normal.solve(J.T @ rhs)
        if not self.blocks:
            return free
        A = sparse.vstack([v[0] for v in self.blocks]).tocsr()
        f = np.concatenate([v[1] for v in self.blocks])
        self.blocks.clear()
        W = normal.solve(A.T.toarray())
        u = np.linalg.solve(np.eye(A.shape[0]) + A @ W, f - A @ free)
        return free + W @ u


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument(
        "--actions", nargs="+", default=["smile", "aa", "ee", "labial", "bite"]
    )
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--pull", type=float, default=1.0)
    cli.add_argument("--preserve", type=float, default=7.0)
    cli.add_argument("--budget", type=float, default=10.0)
    cli.add_argument("--move", type=float, default=0.1)
    cli.add_argument("--rounds", type=int, default=6)
    cli.add_argument("--profile", type=float, default=2.2)
    opts = vars(cli.parse_args())
    force = Moments(
        opts.pop("pull"), opts.pop("preserve"), opts.pop("budget"), opts.pop("move")
    )
    run(**opts, exposure=force)
