"""Re-evaluate early pole cameras without changing the saved sensor packs.

Only original contour hypotheses, the pre-fit scaffold and observed normal
directions may take part in selecting a camera. Recalibrate relative range
after selecting a direction. The native mask and image registration never move.
"""

from pathlib import Path
import json
import numpy as np


def corrections(s, *, log=None):
    """Old captures used a scalp-only proxy for the normal check."""
    from clay import registration as reg
    from base import normals

    requests = {}
    for key in reg.POLES:
        pose = s.reg["process"]["auxiliary"][key]
        check = pose.get("normalCheck", {})
        if check.get("options") and check.get("support") != "head and neck":
            requests[key] = check
    if not requests:
        return {}

    body, _, _, panels, report = reg.load(s.path, s.cal)
    if report != s.reg:
        raise ValueError("Changed registration")
    recipe = json.loads((s.path / "source.json").read_text())["recipe"]
    support = reg.Surface(reg.template(recipe))
    v = support.smooth(body)
    span = report["span"]
    t = reg.head_triangles(v, support.tri, span)
    n = normals(v, t)
    result = {}
    for key, check in requests.items():
        tile = panels[key]
        old = report["views"][key]
        candidates = [(row["contour"], np.array(row["pose"])) for row in check["options"]]
        if tile.points is not None or not np.array_equal(reg.bundle.vec(tile.cam), old["pose"]):
            raise ValueError("Different camera inputs")
        new = reg.pole_normals(tile, v, t, candidates, span)
        if new["pixels"] != check["pixels"]:
            raise ValueError("Different normal support")
        updated = reg.bundle.vec(tile.cam).tolist()
        audit = dict(previous=old["pose"], selected=updated,
                     before=check["options"], after=new["options"], pixels=new["pixels"])
        if log is not None:
            log[key] = audit
        if updated == old["pose"]:
            continue
        after = reg.calibrate_range(tile, v, t, n, span)
        before = old["calibration"]
        if before["rawDigest"] != after["rawDigest"] or min(after["scale"], before["scale"]) <= 0.:
            raise ValueError("Changed depth or reversed depth order")
        factor = after["scale"] / before["scale"]
        result[key] = dict(
            evidence=audit, before=before, after=after,
            camera=reg.rigid(tile.cam).resample(4.).record(),
            scale=factor, bias=after["bias"] - factor * before["bias"]
        )
    return result


def initial_cameras(s, names, overrides):
    return {key: (overrides[key]["camera"] if key in overrides else s.camera(key).record())
            for key in names}


def in_frame(z, change):
    """Convert from the immutable decoded range to the remeasured frame."""
    return z * change["scale"] + change["bias"] if change else z


def composed(optics, change):
    """Express the full transform on the original sensor, including unit gain."""
    if not change:
        return optics
    # z0 = a*z + b. z1 = (z0 - center)*gain + center.
    a, b = change["scale"], change["bias"]
    return dict(center=(optics["center"] - b) / a, gain=a * optics["gain"],
                offset=optics["center"] - (optics["center"] - b) / a)


def calibrated(z, transform):
    y = (z - transform["center"]) * transform["gain"] + transform["center"]
    return y + transform["offset"] if "offset" in transform else y


def integrated(s, key, z, valid, mask, change):
    """Repeat the same normal integration at the new camera's pixel spacing.

    The warm start is used in the coarse camera pass and for holes only.
    Return values in the old sensor frame so the serialized transform applies
    exactly once to every sample.
    """
    import cv2
    from depth.palette import reliable
    from depth.rays import smooth_image
    from scan import integrate, load
    report = change["camera"]
    pitch, span = report["scale"], s.fixture.span
    ok = reliable(z, valid)
    holes = mask & ~ok
    raw = in_frame(z, change)
    clean = cv2.inpaint(np.where(ok, raw, 0).astype("f"), holes.astype("uint8"), 3, cv2.INPAINT_NS)
    clean = smooth_image(clean, mask, span * .006 * pitch)
    field = integrate(clean, load(s, key).n, mask, pitch, span * .32, edge_scale=span * .006)
    return (field - change["bias"]) / change["scale"]
