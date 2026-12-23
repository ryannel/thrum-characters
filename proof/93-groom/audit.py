"""Cross the actual reskinned ribbon edges against body and clothing after GLB reload."""

import json
import numpy as np
from scipy.spatial import cKDTree
from rig import pose, binding_body
from fit import arguments
from hair_segments import Surface
import time, os

CHECK = np.array(
    [
        0.03,
        0.22,
        0.46,
        0.74,
        0.95,
        1.21,
        1.68,
        1.95,
        2.25,
        2.52,
        2.89,
        3.2,
        3.46,
        3.85,
        4.13,
        4.53,
        4.96,
        5.08,
        5.45,
        5.97,
        6.21,
        6.78,
    ]
)


def edge_check(surface, p):
    from hair_fibres import interior

    left, right = p[:, :, 0], p[:, :, 1]
    across = (surface.test(left, right)[0] >= 0).any(1)
    sides = (surface.test(p[:, :-1], p[:, 1:])[0] >= 0).any((1, 2))
    diagonal = (surface.test(left[:, :-1], right[:, 1:])[0] >= 0).any(1)
    other = (surface.test(right[:, :-1], left[:, 1:])[0] >= 0).any(1)
    return across | sides | diagonal | other | interior(surface, p).any(1)


def test(n, style, out, times=CHECK, clip="Approach"):
    start = time.monotonic()
    g = dict(np.load(out / "guides.npz"))
    a = np.load(out / "cards.npz")
    file = out / "roundtrip.glb"
    base, poses = pose(file, times, ("Body", "Suit", "Locks"), clip)
    (neutral, skin), (suit, coat), (hair, rf) = base
    plan = a["pos"]
    miss, index = cKDTree(hair).query(plan)
    if miss.max() > 0.002:
        raise ValueError(f"Card locator error {miss.max()}")
    # Stored anchors refer to speech92 Body vertices. Enforce ordering
    # rather than silently accepting a different mesh on republish.
    body = binding_body(n)
    if not np.allclose(body["v"], neutral, atol=0.0002, rtol=0) or not np.array_equal(
        body["f"], skin
    ):
        raise ValueError("Body indexing changed")
    assert len(rf) == len(g["points"]) * (plan.shape[1] - 1) * 2
    report = []
    for t, (v, w, r) in zip(times, poses):
        scalp = (v[g["faces"]] * g["bary"][..., None]).sum(1)
        p = r[index]
        edge = p[:, 0].mean(1)
        # Expected 390 micron stand-off above the *pin*, along the normal.
        offset = edge - scalp
        err = np.linalg.norm(offset - 0.39 * g["normal"], axis=1)
        near = np.linalg.norm(offset, axis=1)
        skinHits = edge_check(Surface(v, skin), p)
        coatHits = edge_check(Surface(w, coat), p)
        report.append(
            dict(
                t=float(t),
                head=int(skinHits.sum()),
                coat=int(coatHits.sum()),
                maxRootMm=float(err.max()),
                p99RootMm=float(np.percentile(err, 99)),
                distanceMm=[float(near.min()), float(near.max())],
                headGuide=np.flatnonzero(skinHits).tolist(),
                coatGuide=np.flatnonzero(coatHits).tolist(),
            )
        )
    summary = {
        k: max(r[k] for r in report) for k in ["head", "coat", "maxRootMm", "p99RootMm"]
    }
    summary["seconds"] = round(time.monotonic() - start, 2)
    wind = float(os.environ.get("GROOM_WIND", "0"))
    tag = clip + (f"-wind{wind:+g}" if wind else "")
    print(n, style, tag, summary, flush=True)
    (out / ("motion-" + tag + ".json")).write_text(
        json.dumps(dict(summary=summary, frames=report), indent=2)
    )


if __name__ == "__main__":
    for args in arguments():
        test(*args, clip=os.environ.get("CLIP", "Approach"))
