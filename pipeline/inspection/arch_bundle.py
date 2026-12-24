"""An image-space feasibility test for an upper arch on a shared head.

There is one pinhole per view. A separate displacement for the mouth is
deliberately absent. Changing an angle changes every feature and the
supporting plane shared with each other camera. Measurements from repeated
poses must have been registered on independent tissue before this step.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from inspection.silhouette_rays import Frontier


def summary(values):
    xy = np.array(list(values), float)
    if xy.size == 0:
        return dict(n=0)
    if not np.isfinite(xy).all() or xy.ndim != 2:
        raise ValueError("Check error vectors")
    dist = np.linalg.norm(xy, axis=1)
    return dict(
        n=len(xy),
        rms=float(np.mean(dist**2) ** 0.5),
        max=float(dist.max()),
        median=float(np.median(dist)),
        p95=float(np.percentile(dist, 95)),
    )


def projected(cameras, points, obs):
    """Report actually fitted or predicted 3D coordinates without triangulating again."""
    errors = {}
    for k, m in obs.items():
        errors[k] = {
            j: (cameras[k].project(points[j])[:2] - xy).tolist()
            for j, xy in m.items()
            if j in points
        }
    return dict(
        errors=errors,
        by_view={k: summary(v.values()) for k, v in errors.items()},
        total=summary(e for row in errors.values() for e in row.values()),
        observations=sum(map(len, obs.values())),
    )


def side_index(j):
    if j == "M":
        return 0
    if len(j) != 2 or j[0] not in "LR" or j[1] not in "1234567":
        raise ValueError("Unknown arch division")
    return int(j[1]) * (1 if j[0] == "L" else -1)


def arc(x):
    u = x / 20.0
    return np.column_stack([np.ones(len(u)), u, u**2])


def curve(x, q):
    """Both depth and level of the edge are quadratic in the same lateral coordinate."""
    return np.column_stack([x, arc(x) @ q.reshape(3, 2)])


def archfit(cameras, obs):
    """Fit a single rigid arc with the cameras fixed. No correspondence changes."""
    from inspection.ray_consistency import Bundle, Track

    ids = sorted({j for m in obs.values() for j in m}, key=side_index)
    if len(ids) < 4:
        raise ValueError("Insufficient independent sites")
    xyz = []
    for j in ids:
        tracks = {k: Track(cameras[k], r[j], 1.0) for k, r in obs.items() if j in r}
        xyz.append(Bundle(tracks, np.zeros(3), radius=160.0).fit())
    xyz = np.array(xyz)
    x = xyz[:, 0]
    q = np.linalg.lstsq(arc(x), xyz[:, 1:], rcond=None)[0]
    pairs = [
        (
            k,
            [i for i, j in enumerate(ids) if j in r],
            np.array([r[j] for j in ids if j in r]),
        )
        for k, r in obs.items()
        if r
    ]

    def objective(a):
        p = curve(a[:-6], a[-6:])
        return np.concatenate(
            [(cameras[k].project(p[col])[:, :2] - xy).ravel() for k, col, xy in pairs]
        )

    res = least_squares(objective, np.r_[x, q.ravel()], x_scale="jac")
    if not res.success or np.any(np.diff(res.x[:-6]) <= 0) or res.x[-1] >= 0:
        raise ValueError("Unresolved or reversed fixed curve")
    return dict(zip(ids, curve(res.x[:-6], res.x[-6:]), strict=True))


class HeadBundle:
    """Upper-face evidence and optional tooth measurements in native pixels.

    Numeric names are detector landmarks. Names beginning with eye denote
    independently localized pupil observations. Arch keys follow side_index.
    Translation and scale are in the arbitrary gauge of CameraTest.
    """

    def __init__(
        self,
        scene,
        face,
        eyes,
        edges,
        *,
        twins=(),
        ranges=None,
        normals=None,
        pivot=(0.0, 0.0, -50.0)
    ):
        self.scene = scene
        self.face = face
        self.eyes = eyes
        self.keys = scene.keys
        self.twins = tuple(twins)
        self.ranges = ranges or {}
        self.normals = normals or {}
        self.front = Frontier(scene.shapes, edges, scene.focal, pivot=pivot)
        for k in self.keys:
            if k not in face or k not in eyes or len(face[k]) < 6:
                raise ValueError("Incomplete face evidence")
            if not all(j.isdigit() for j in face[k]) or not all(
                j.startswith("eye") for j in eyes[k]
            ):
                raise ValueError("Check feature names")
        nominal = self.front.evaluate(scene.lenses(scene.base))
        self.select = (
            (nominal["vertical"] > 0.6)
            & (nominal["distance"] > 200.0)
            & nominal["valid"]
        )
        if not self.select.any():
            raise ValueError("Missing supported baseline")

    def fit(
        self,
        teeth=None,
        *,
        model="arc",
        weight=2.5,
        eye=5.0,
        depth=0.7,
        normal=0.4,
        outline=4.0,
        symmetry=0.75,
        regularity=3.0
    ):
        if model not in ("arc", "free") or not 0 < weight <= 20 or not 0 < eye <= 20:
            raise ValueError("Check model or confidence")
        if not (
            0 < regularity <= 20
            and all(0 <= v <= 20 for v in (depth, normal, outline, symmetry))
        ):
            raise ValueError("Check weights")
        if teeth is None:
            teeth = {}
        if set(teeth) - set(self.keys):
            raise ValueError("Unknown bearing")
        ids = sorted({j for row in teeth.values() for j in row}, key=side_index)
        use_arc = model == "arc" and bool(ids)
        if use_arc and len(ids) < 4:
            raise ValueError("Insufficient arch coverage")
        scene = self.scene
        joint = {
            k: {**self.face[k], **self.eyes[k], **teeth.get(k, {})} for k in self.keys
        }
        tracks, mask, obs = scene.geometry(joint)
        v0 = scene.initial(obs, mask, scene.lenses(scene.base))
        base = scene.base
        mid = self.front.mid
        n = scene.n
        m = len(self.keys)
        f = scene.focal
        ix = {name: i for i, name in enumerate(tracks)}
        fixed = np.array([i for i, j in enumerate(tracks) if j not in ids], int)
        sites = np.array([ix[j] for j in ids], int)
        if not use_arc:
            fixed = np.arange(len(tracks))
        # Parameterize only observed sites. Excluded teeth have no latent targets.
        start = np.r_[base.ravel()[4:], v0[fixed].ravel()]
        stop = len(start)
        if use_arc:
            x = v0[sites, 0]
            Q = np.linalg.lstsq(arc(x), v0[sites, 1:], rcond=None)[0]
            start = np.r_[start, x, Q.ravel()]
        last = len(start)
        pair = np.array(
            [(ix[a], ix[b]) for a, b in self.twins if a in ix and b in ix], int
        ).reshape(-1, 2)
        i, j = np.where(mask)
        uv = obs[i, j]
        w = np.array(
            [
                eye if t.startswith("eye") else weight if t in ids else 1.0
                for t in tracks
            ]
        )[j, None]
        # Range has a free zero per bearing. No oral ranges enter this check.
        links = [
            (a, b, self.keys[a], tracks[b])
            for a, b in zip(i, j)
            if tracks[b] not in ids
        ]
        rz = [
            (a, b, self.ranges[k][t])
            for a, b, k, t in links
            if t in self.ranges.get(k, {})
        ]
        rn = [
            (a, b, self.normals[k][t])
            for a, b, k, t in links
            if t in self.normals.get(k, {})
        ]
        if rz and depth:
            zi, zj = np.array([r[:2] for r in rz], int).T
            zdata = np.array([r[2] for r in rz])
            if not np.isfinite(zdata).all() or len(set(zi)) != m:
                raise ValueError("Missing depth support")
            start = np.r_[start, np.zeros(m)]
        if rn and normal:
            ni, nj = np.array([r[:2] for r in rn], int).T
            fields = np.array([r[2] for r in rn])
            if fields.shape != (len(rn), 3) or not np.allclose(
                np.linalg.norm(fields, axis=1), 1.0, atol=0.02
            ):
                raise ValueError("Bad direction")
            p1, p2 = np.where(np.triu(nj[:, None] == nj, 1))
            den = np.sqrt(np.bincount(nj)[nj[p1]])
        prior = np.tile(np.r_[np.deg2rad([5.5, 4.0, 1.3]), 0.28, 24.0, 24.0], m)[4:]
        camera_limit = np.tile(
            np.r_[np.deg2rad([29, 19, 12]), scene.scale * 0.27, 86, 86], m
        )[4:]
        limit = np.r_[camera_limit, np.full(len(start) - n, 98.0)]

        def coordinates(x):
            b = base.copy()
            b.ravel()[4:] = x[:n]
            xyz = np.empty_like(v0)
            xyz[fixed] = x[n:stop].reshape(-1, 3)
            if use_arc:
                xyz[sites] = curve(x[stop : last - 6], x[last - 6 : last])
            return b, xyz

        def residual(x):
            b, points = coordinates(x)
            R = Rotation.from_euler("YXZ", b[:, :3]).as_matrix()
            local = (R @ points.T).transpose(0, 2, 1)
            dist = 1 - local[:, :, 2:] * b[:, 3, None, None] / f
            xy = (
                local[:, :, :2] * [1, -1] * b[:, 3, None, None]
                + b[:, None, 4:]
                - mid[:, None, :]
            ) / np.maximum(0.05, dist) + mid[:, None, :]
            values = [
                ((xy[i, j] - uv) * w / 6).ravel(),
                (x[:n] - start[:n]) / prior * regularity,
                np.array([points[:, 2].mean() / 15.0]),
            ]
            if outline:
                optical = (
                    np.column_stack([(mid - b[:, 4:]) * [1, -1], np.full(m, f)])
                    / b[:, 3, None]
                )
                center = (optical[:, None, :] @ R)[:, 0]
                s = self.front.support(R, center, select=self.select)
                values.append(s["error"] * outline / 1.5)
            if symmetry and len(pair):
                diff = points[pair[:, 0]] * [-1, 1, 1] - points[pair[:, 1]]
                values.append(diff.ravel() * symmetry / 1.75)
            if rz and depth:
                dz = local[zi, zj, 2] - zdata * scene.scale / b[zi, 3] - x[last:][zi]
                values.append(dz * depth / 3.0)
            if rn and normal:
                vectors = (fields[:, None, :] @ R[ni])[:, 0]
                values.append(
                    ((vectors[p1] - vectors[p2]) / den[:, None]).ravel() * normal / 0.22
                )
            return np.concatenate(values)

        smooth = least_squares(
            residual,
            start,
            bounds=(start - limit, start + limit),
            x_scale="jac",
            loss="soft_l1",
            f_scale=2.0,
            max_nfev=100,
            ftol=1.0e-6,
        )
        b, xyz = coordinates(smooth.x)
        cams = scene.lenses(b)
        visible = self.front.evaluate(cams)
        if (
            not smooth.success
            or not np.all(visible["valid"][self.select])
            or not np.isfinite(xyz).all()
            or any(
                np.max((xyz - c.origin) @ c.R[2]) * c.inverse >= 0.95
                for c in cams.values()
            )
        ):
            raise ValueError("Failed camera bundle")
        points = dict(zip(tracks, xyz, strict=True))
        score = projected(cams, points, teeth)
        trace = dict(
            cost=float(smooth.cost),
            iterations=smooth.nfev,
            bounds=int((smooth.active_mask != 0).sum()),
            ordered=bool(np.all(np.diff(xyz[sites, 0]) > 0)),
            curve=smooth.x[last - 6 : last].reshape(3, 2).tolist() if use_arc else None,
            face=projected(cams, points, self.face),
            eyes=projected(cams, points, self.eyes),
            teeth=score,
            tracks={k: a.tolist() for k, a in points.items()},
            angles=np.degrees(b[:, :3]).tolist(),
            values=b.tolist(),
            sides=[
                dict(
                    first=self.keys[a],
                    second=self.keys[d],
                    error=float(e),
                    fitted=bool(q and outline),
                    valid=bool(v),
                    u=u.tolist(),
                    v=w.tolist(),
                )
                for a, d, e, q, v, u, w in zip(
                    self.front.first,
                    self.front.second,
                    visible["error"],
                    self.select,
                    visible["valid"],
                    visible["a"],
                    visible["b"],
                    strict=True,
                )
            ],
        )
        if use_arc:
            trace["concave"] = bool(smooth.x[last - 1] < 0)
        return cams, points, trace

    def one_lens(
        self, fit, view, extra=None, *, eye=5.0, weight=2.5, regularity=3.0, outline=4.0
    ):
        """Refit one lens. Freeze all geometry and every other lens.

        Run twice, once on the upper head alone and once adding a second
        expression's seams, with the same prior and active measurements.
        This branch omits fields in both arms. Never use withheld labels.
        """
        if view not in self.keys or view in fit["teeth"]["errors"]:
            raise ValueError("Expected a bearing with the dental observations withheld")
        if not (
            0 < eye <= 20
            and 0 < weight <= 20
            and 0 < regularity <= 20
            and 0 < outline <= 20
        ):
            raise ValueError("Check lens weights")
        start = np.array(fit["values"])
        poses = np.array(start)
        q = self.keys.index(view)
        sel = self.select & ((self.front.first == q) | (self.front.second == q))
        if not sel.any():
            raise ValueError("Insufficient independent silhouette")
        xyz = {j: np.asarray(p) for j, p in fit["tracks"].items()}
        points = {**self.face[view], **self.eyes[view]}
        if extra:
            for j in extra:
                side_index(j)
            points.update(extra)
        pos = np.asarray([xyz[t] for t in points])
        uv = np.asarray(list(points.values()))
        if uv.shape != (len(points), 2) or not np.isfinite(uv).all():
            raise ValueError("Invalid image sites")
        confidence = np.array(
            [
                eye if j.startswith("eye") else 1.0 if j.isdigit() else weight
                for j in points
            ]
        )
        prior = np.r_[np.deg2rad([5.5, 4.0, 1.3]), 0.28, 24.0, 24.0]
        limit = np.r_[np.deg2rad([29, 19, 12]), self.scene.scale * 0.27, 86, 86]
        anchor = self.scene.base[q]

        def residual(a):
            poses[q] = a
            cameras = self.scene.lenses(poses)
            screen = cameras[view].project(pos)[:, :2]
            boundary = self.front.evaluate(cameras)["error"][sel]
            return np.r_[
                ((screen - uv) * confidence[:, None] / 6.0).ravel(),
                (a - anchor) / prior * regularity,
                boundary * outline / 1.5,
            ]

        result = least_squares(
            residual,
            start[q],
            bounds=(anchor - limit, anchor + limit),
            x_scale="jac",
            loss="soft_l1",
            f_scale=2.0,
            max_nfev=100,
        )
        if not result.success:
            raise ValueError("Single camera did not converge")
        poses[q] = result.x
        cameras = self.scene.lenses(poses)
        target = self.front.evaluate(cameras)
        if not target["valid"][sel].all():
            raise ValueError("Degenerate silhouette")
        return cameras, dict(
            values=poses[q].tolist(),
            tangent=summary([e] for e in target["error"][sel]),
            angles_deg=np.rad2deg(poses[q, :3]).tolist(),
            bounds=int((result.active_mask != 0).sum()),
            face=projected(cameras, xyz, {view: self.face[view]}),
            eyes=projected(cameras, xyz, {view: self.eyes[view]}),
            added=projected(cameras, xyz, {view: extra or {}}),
        )
