"""Cross-camera adjustment with depth, normals and contour witnesses.

Every image stays on the native sensor grid. Rotations, frame translations,
one uniform scale per view and the range origin are the only variables.
"""

import numpy as np
from dataclasses import replace
from outline_fit import lines, linear, cost
from depth.shell.calibrate import Plate, camera_at, link


def samples(sources, span, spacing):
    sets = []
    for a in sources:
        uv = a.path[:: max(1, round(a.camera.scale * span * spacing))]
        block = np.floor(uv / (span * a.camera.scale * 0.15)).astype(int)
        sets.append(uv[(3 * block[:, 0] + block[:, 1]) % 5 != 1])
    if not all(map(len, sets)):
        raise ValueError("Insufficient independent silhouette samples")
    return sets


def rays(plate, span, pivot, par, params):
    for a, p in zip(plate, par):
        a.track(p, pivot, span)
    h = np.zeros((par.size, par.size))
    g = np.zeros(par.size)
    objective = 0.0
    for i, a in enumerate(plate):
        for j, b in enumerate(plate):
            if i == j:
                continue
            pair = link(a, b, span, **params)
            if pair is None:
                continue
            index = np.r_[7 * i : 7 * i + 7, 7 * j : 7 * j + 7]
            h[np.ix_(index, index)] += pair[0]
            g[index] += pair[1]
            objective += pair[2]
    return h, g, objective


def cut(sources, coords, pivot, span, par, steps, scale, loss):
    # Axial offset is a gauge for a contour. Exclude it from both the ray
    # search and the columns of the silhouette Jacobian.
    values = par[:, :6]
    images = [
        a
        if i == 0
        else replace(a, camera=camera_at(a.camera, np.r_[v, 0], pivot, span))
        for i, (a, v) in enumerate(zip(sources, values))
    ]
    state = lines(images, pivot, span, coords, steps)
    radius = scale * span
    errors = np.concatenate([d[d > 0.0] for d, z in state]) / radius
    h = np.zeros((par.size, par.size))
    g = np.zeros(par.size)
    if not len(errors):
        return h, g, 0.0
    data, w = cost(errors, loss)
    j = (
        np.vstack(list(linear(sources, values, pivot, span, coords, images, state)))
        / radius
    )
    active = np.arange(par.size).reshape(par.shape)[:, :6].ravel()
    h[np.ix_(active, active)] = j.T @ (w[:, None] * j)
    g[active] = j.T @ (w * errors)
    return h, g, data


def solve(
    sources,
    span,
    exposures,
    *,
    spacing=0.05,
    steps=97,
    limit=(0.044, 0.047, 0.034, 0.027, 0.039, 0.037, 0.103),
    strength=0.05,
    scale=0.043,
    witness=0.6,
    iters=7,
    loss="cauchy",
    pitch=0.021,
    stride=3,
    link_options=None,
    turntable=None,
    debug=False,
):
    if (
        len(sources) < 2
        or [e.name for e in exposures] != [a.key for a in sources]
        or len(set(a.key for a in sources)) != len(sources)
        or len(limit) != 7
        or span <= 0.0
        or spacing <= 0.0
        or np.any(np.asarray(limit) <= 0.0)
        or strength <= 0
        or scale <= 0
        or witness < 0
    ):
        raise ValueError("Invalid cameras or parameters")
    params = dict(outline=0.72, detail=1.65, contact=0.58)
    if link_options is not None:
        params.update(link_options)
    pivot = np.median(
        [
            s.camera.unproject(np.r_[s.path.mean(axis=0), s.camera.offset[2]])
            for s in sources
        ],
        axis=0,
    )
    coords = samples(sources, span, spacing)
    par = np.zeros((len(sources), 7))
    plate = [Plate(e, span, pitch * span, stride, False) for e in exposures]
    prior = strength * np.concatenate(
        [len(e.xyz) / np.asarray(limit) ** 2 for e in plate]
    )
    amount = witness * sum(len(e.xyz) for e in plate) / sum(map(len, coords))
    history = []
    axes = []
    for _ in range(iters):
        H, g, raw = rays(plate, span, pivot, par, params)
        if witness:
            h_edge, g_edge, d = cut(
                sources, coords, pivot, span, par, steps, scale, loss
            )
            H += amount * h_edge
            g += amount * g_edge
        else:
            d = 0.0
        if turntable:
            from turntable_axis import linearize

            hr, gr, energy, up = linearize(
                np.stack([s.camera.R for s in sources]),
                par,
                [len(q.xyz) for q in plate],
                **turntable,
            )
            H += hr
            g += gr
            axes.append(dict(energy=energy, axis=up.tolist()))
        value = float(np.dot(par.ravel() ** 2, prior))
        grad = g + prior * par.ravel()
        H += np.diag(prior + 0.035 * np.diag(H))
        step = np.zeros_like(par)
        step.ravel()[7:] = np.linalg.solve(H[7:, 7:], -grad[7:])
        par += np.clip(0.85 * step, -0.55 * np.asarray(limit), 0.55 * np.asarray(limit))
        par = np.clip(par, -2.5 * np.asarray(limit), 2.5 * np.asarray(limit))
        report = list(map(float, [raw, amount * d, value, np.max(abs(step))]))
        history.append(report)
        if debug:
            print("Cross-view", np.round(report, 5).tolist(), flush=True)
        if report[-1] < 1.0e-5:
            break
    result = [
        a
        if i == 0 or not np.any(p)
        else replace(a, camera=camera_at(a.camera, p, pivot, span))
        for i, (a, p) in enumerate(zip(sources, par))
    ]
    return result, dict(
        pivot=pivot.tolist(),
        changes=par.tolist(),
        history=history,
        axes=axes,
        params=params,
        samples=[len(e.xyz) for e in plate],
        cameras={a.key: a.camera.record() for a in result},
    )
