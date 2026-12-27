"""Measure geometric changes after a lot promotion or a material-batch export."""

import argparse
import json
from pathlib import Path
from math import cos, sin, radians
import sys
import cv2
import numpy as np
from ...receipts import atomic_write_json, sha256_file
from ...verify.glb_audit import parse_glb_chunks
from .cell import triangles


def load(path, front_lots=None):
    meta = json.loads(path.with_suffix(".json").read_text())
    if sha256_file(path) != meta["glb_sha256"]:
        raise ValueError(f"{path} and manifest disagree")
    doc, blob = parse_glb_chunks(path)
    groups = list(triangles(doc, blob))
    positions = []
    indices = []
    panes = []
    fronts = []
    n = 0
    for name, m, attrs, ix in groups:
        pos = attrs["POSITION"]
        indices.append(ix + n)
        positions.append(pos)
        # Match only front glazing. Back sashes and the contents behind glass may change.
        if doc["materials"][m]["name"] == "Glazing":
            faces = ix[np.all(pos[ix, 2] > -0.27, axis=1)]
            if len(faces):
                panes.append(faces + n)
        if name.endswith(".Front") and (
            front_lots is None or name.partition(".")[0] in front_lots
        ):
            fronts.append(ix + n)
        n += len(pos)
    return (
        meta,
        np.concatenate(positions),
        dict(
            scene=np.concatenate(indices),
            glass=np.concatenate(panes),
            **({"front": np.concatenate(fronts)} if fronts else {}),
        ),
    )


def compare(source, target, out, ppm=36):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pipeline"))
    try:
        from raster import raster
    finally:
        sys.path.pop(0)
    out.mkdir(exist_ok=True, parents=True)
    # A partially batched row retains named Front nodes on the detachable lot
    # only. Match that layer to its own source. Scene and glass cover every lot.
    scope = json.loads(target.with_suffix(".json").read_text()).get("detachable")
    a, va, fa = load(source, scope)
    b, vb, fb = load(target, scope)
    if scope and ("front" not in fa or "front" not in fb):
        raise ValueError("Missing detachable front layer")
    promotion = a.get("mode") == "shell" and b.get("mode") == "full"
    court = b.get("court_source") == a["glb_sha256"]
    if promotion:
        if a["design"] != b["design"]:
            raise ValueError("Compare the same design")
        span = a["design"]["width"]
        height = a["height"] + 3.711
    elif court or (
        b.get("source") == a["glb_sha256"] and a["triangles"] == b["triangles"]
    ):
        span = a["length"]
        height = (
            max(17.6, float(va[:, 1].max()) + 4.8)
            if a.get("family") == "harbour" or a.get("quay")
            else 17.6
        )
    else:
        raise ValueError("Expected shell and full lots, or matching street and batch")
    w, h = round((span + 1.5) * ppm), round(height * ppm)
    stats = []
    plates = []
    for j, angle in enumerate((-56, -39, -18, 0, 18, 39, 56)):
        yaw = radians(angle)
        pitch = radians(2 * j - 4)
        matrix = np.array(
            [
                [cos(yaw), 0, -sin(yaw)],
                [sin(yaw) * sin(pitch), -cos(pitch), cos(yaw) * sin(pitch)],
                [sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)],
            ],
            np.float32,
        )

        def project(v):
            return (
                (v - [span / 2, height / 2 - 0.24, 0]) @ matrix.T * [ppm, ppm, 1]
                + [w / 2 - 0.5, h / 2 - 0.5, 0]
            ).astype(np.float32)

        left, right = project(va), project(vb)
        plate = np.full((h, w, 3), (44, 38, 28), np.uint8)
        row = dict(yaw=angle, pitch=2 * j - 4)
        for group in [key for key in fa if key in fb]:
            _, _, x = raster(left, fa[group], w, h)
            _, _, y = raster(right, fb[group], w, h)
            valid = (x > -9999) | (y > -9999)
            # Back and side returns can contain new openings. Protect hits at the street face.
            if (promotion or court) and group == "scene":
                yy, xx = np.ogrid[:h, :w]
                local_depth = matrix[0, 2] * ((xx + 0.5 - w / 2) / ppm) + matrix[
                    1, 2
                ] * ((yy + 0.5 - h / 2) / ppm)
                protected = -10.0 if court else -0.266
                valid &= (local_depth + matrix[2, 2] * x > protected) | (
                    local_depth + matrix[2, 2] * y > protected
                )
            diff = x.view("u4") != y.view("u4")
            displaced = int((diff & valid).sum())
            row[group] = dict(
                samples=int(x.size),
                covered=int(valid.sum()),
                changed=displaced,
                over_mm=int(((np.abs(x - y) > 0.001) & valid).sum()),
                total_changed=int(diff.sum()),
            )
            if group == "scene":
                plate[valid] = (135, 131, 117)
                plate[diff & ~valid] = (61, 154, 236)
            if group == "glass":
                plate[valid] = (211, 183, 75)
                # Positive displacement control. Moving the protected glazing toward
                # the street must be detectable even when the real result is exact.
                shifted = left.copy()
                shifted[:, 2] += 0.05
                _, _, control = raster(shifted, fa[group], w, h)
                row["control_5cm"] = int((np.abs(control - x) > 0.04).sum())
            plate[diff & valid] = (46, 56, 255)
        stats.append(row)
        plates.append(plate)
    visual = np.hstack(plates) if promotion else np.vstack(plates)
    cv2.imwrite(str(out / "locks.png"), visual)
    groups = {
        key: {attr: sum(r[key][attr] for r in stats) for attr in stats[0][key]}
        for key in fa
        if key in fb
    }
    summary = dict(
        before=a["glb_sha256"],
        after=b["glb_sha256"],
        ppm=ppm,
        promotion=promotion,
        court=court,
        front_scope=scope,
        layers=groups,
        views=stats,
        control_changed=sum(r["control_5cm"] for r in stats),
        bit_exact=all(g["changed"] == 0 for g in groups.values()),
    )
    atomic_write_json(out / "locks.json", summary)
    print(groups, "control", summary["control_changed"])
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "target", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--ppm", type=int, default=36)
    compare(**vars(p.parse_args()))
