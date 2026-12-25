"""Split Light's welded oral assembly along its native charts and bridge the root."""

import numpy as np
from scipy import sparse


# Polygon ranges in the pinned Light release, not loose spatial partitions.
CHARTS = {
    "Body": np.r_[:14034],
    "UpperGums": np.r_[14034:14560, 15108:15422],
    "LowerGums": np.r_[14560:15108, 15422:15750],
    "Tongue": np.r_[16572:17006],
    "OralFloor": np.r_[15750:16572],
    "UpperTeeth": np.r_[17006:19250],
    "LowerTeeth": np.r_[19250:21496],
}
ROOT_LOOP = np.array([
    16313, 16631, 16630, 16634, 16633, 16840, 16632,
    17038, 16858, 16859, 16856, 16857, 16317, 16218, 16294, 16288, 16282, 16281,
    16303, 16306, 16304, 16305, 16307, 16308, 16139,
    16138, 16137, 16135, 16134, 16136, 16133, 16111, 16112, 16118, 16124, 16041,
])


def triangles(q):
    """Keep polygon and loop order. Choose one diagonal for every evaluation."""
    i = np.r_[0:len(q), np.where(q[:, 3] >= 0)[0]]
    j = np.tile([0, 1, 2], (len(i), 1))
    j[len(q):] += [0, 1, 1]
    return i[:, None], j


def laplacian(polys, count):
    t = polys[triangles(polys)]
    e = np.vstack([t[:, [i, (i+1) % 3]] for i in range(3)])
    a = sparse.coo_matrix((np.ones(len(e)), e.T), shape=(count, count)).tocsr()
    return sparse.csgraph.laplacian((a + a.T).sign()).tocsr()


def bridge():
    """A 12 × 6 harmonic quad patch fills the open 36-edge sublingual root."""
    grid = np.empty((7, 13), np.int32)
    grid[0] = ROOT_LOOP[:13]
    grid[1:, -1] = ROOT_LOOP[13:19]
    grid[-1, -2::-1] = ROOT_LOOP[19:31]
    grid[-2:0:-1, 0] = ROOT_LOOP[31:]
    grid[1:-1, 1:-1] = np.arange(21451, 21506).reshape(5, 11)
    faces = np.array([grid[[i, i+1, i+1, i], [j, j, j+1, j+1]]
                      for i in range(6) for j in range(12)])
    # Harmonic interpolation of rest positions and transfer weights, evaluated
    # once. The new ring shares the original indices on both sides of each cut.
    a = 4 * np.eye(55)
    b = np.zeros((55, 36))
    for i in range(1, 6):
        for j in range(1, 12):
            idx = grid[i, j] - 21451
            for k in grid[[i-1, i+1, i, i], [j, j, j-1, j+1]]:
                if k >= 21451:
                    a[idx, k-21451] -= 1
                else:
                    b[idx, np.flatnonzero(ROOT_LOOP == k)] += 1
    # Narrow reserved strip beside the native oral tile.
    uv = {int(grid[i, j]): [.965 + .032 * j/12, .02 + .96 * i/6]
          for i in range(7) for j in range(13)}
    return faces, np.linalg.solve(a, b), np.asarray([[uv[int(j)] for j in row] for row in faces])


def split(model, data, fitted):
    faces, transfer, sleeve_uv = bridge()
    x = np.vstack([fitted, transfer @ fitted[ROOT_LOOP]])
    model.polys, model.poly_uv, model.ids, model.rest, model.uv = {}, {}, {}, {}, {}
    for name, chart in CHARTS.items():
        q = data["polys"][chart]
        uv = data["uv"][data["uv_polys"][chart].clip(min=0)].copy()
        # 2 × 2 atlas from native tiles 1001 through 1004. The sleeve gets an
        # independent UV strip, the native triangle and quad loops stay intact.
        tile = np.floor(uv[:, 0, 0]).astype(int)
        uv[:, :, 0] -= tile[:, None]
        if name in {"Tongue", "OralFloor", "UpperGums", "LowerGums"}:
            uv[:, :, 0] *= .96
        if name == "OralFloor":
            q = np.vstack([q, faces])
            uv = np.vstack([uv, sleeve_uv])
            tile = np.r_[tile, np.full(len(faces), 2)]
        uv[q < 0] = 0.
        uv = (uv + np.stack([tile % 2, tile // 2], 1)[:, None]) * .5
        ids = np.unique(q[q >= 0])
        local = np.where(q >= 0, np.searchsorted(ids, q), -1).astype(np.int32)
        order = triangles(local)
        model.polys[name] = local
        model.poly_uv[name] = uv
        model.ids[name] = ids
        model.rest[name] = (x[ids], local[order])
        model.uv[name] = uv[order]
        if uv.min() < 0 or uv.max() > 1:
            raise ValueError(f"{name} atlas out of bounds")
    return x


def articulation(model):
    """Share the exact same bind on both copies of every cut vertex."""
    ids = model.ids
    w = np.zeros(21506)
    w[np.r_[ids["LowerTeeth"], ids["LowerGums"], ids["Tongue"]]] = 1.
    fixed = np.r_[ids["LowerGums"], ids["UpperGums"], ids["Tongue"]]
    floor = ids["OralFloor"]
    free = np.flatnonzero(~np.isin(floor, fixed))
    lap = laplacian(model.polys["OralFloor"], len(floor))
    w[floor[free]] = sparse.linalg.spsolve(lap[free][:, free], -(lap[free] @ w[floor]))
    return w.clip(0, 1)


def seat(source, fitted, model):
    """Preserve crown form through fitting. Never bend teeth with face PCA."""
    oral = np.s_[14062:21451]
    a, b = source[oral], fitted[oral]
    u, s, vt = np.linalg.svd((a-a.mean(0)).T @ (b-b.mean(0)))
    scale = s.sum() / np.sum((a-a.mean(0)) ** 2)
    r = vt.T @ u.T
    assert np.linalg.det(r) > .9999
    # Native posterior interproximal collisions. Reduce the cross-section of
    # the ten contacting left/right pairs only, leaving both incisal rows intact.
    points = source[:21451].copy()
    for begin, end, size in [
        (17416, 17607, .95), (17607, 17730, .95), (17730, 17895, .95),
        (18391, 18556, .95), (18556, 18679, .95), (18679, 18870, .95),
        (19426, 19602, .965), (19602, 19814, .965), (19814, 19952, .965),
        (19952, 20079, .965), (20079, 20169, .965), (20529, 20619, .965),
        (20619, 20746, .965), (20746, 20884, .965), (20884, 21096, .965),
        (21096, 21272, .965),
    ]:
        p = points[begin:end, :2]
        p += (size - 1.) * (p - p.mean(0))
    # Separate the native interlocking molars at rest by opening the bite a
    # little. The full assembly, including its floor, follows the same transform.
    points[oral, 2] -= 1.15 * model.weights[oral]
    # The retromolar sheet has almost no reserve between the moving and fixed
    # seams. Lay a small posterior fold, distributing thin rows by jaw weight.
    # All seam vertices stay fixed, including both sides of the tongue root.
    ids = model.ids["OralFloor"]
    ids = ids[(ids < len(points)) & (model.weights[ids] > 0) & (model.weights[ids] < 1)]
    x, y, z = points[ids].T
    w = model.weights[ids]
    mask = np.clip((abs(x)-14.)/8., 0, 1) * np.clip((-y-35.)/8., 0, 1)
    pocket = mask * mask * (3.-2.*mask)
    points[ids, 1] += 3.2 * pocket * np.sin(w*np.pi)
    near_seam = np.minimum(1., 8.*np.minimum(w, 1-w))
    points[ids, 2] += .45 * pocket * near_seam * (-25.8-7.*w-z)
    model.oral_origin = b.mean(0) - a.mean(0) @ r.T * scale
    fitted[oral] = points[oral] @ r.T * scale + model.oral_origin
    _, transfer, _ = bridge()
    fitted[21451:] = transfer @ fitted[ROOT_LOOP]
    model.scale, model.oral_rotation = float(scale), r


def tongue_pose(model, c):
    """Anterior lift, forward release and central groove in mandible space."""
    ids = model.ids["Tongue"]
    x, y, z = model.native[ids].T
    t = np.clip((-y - 61.5) / 36, 0, 1)
    lift = c["curl"] * (6 + 22 * c["jaw"]) + c["tongue"] * (2 + 5 * c["jaw"])
    reach = (3.66 + 4.14 * c["curl"]) * c["tongue"] + c["curl"]
    arc = t * t * (3 - 2*t)
    curl = 6 * t * (1 - t) * lift / 36
    # Sides narrow during extension. The underside follows the tip while the
    # root's full edge remains on the skinned oral sleeve.
    dx = -.08 * c["tongue"] * x * arc
    dy = -reach * arc + .58 * curl * (z + 39)
    dz = lift * arc - .64 * c["tongue"] * np.exp(-(x/4)**2) * arc
    return np.column_stack([dx, dy, dz]) @ model.oral_rotation.T * model.scale
