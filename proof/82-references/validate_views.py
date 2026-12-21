"""Reopen each exported view and emit the rough build list for the GLB validator."""

import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image

from sets import export, reviewed, load, DEVELOPMENT, TEST, BODY
from measure import ORBIT
from bank import NAMES, BANK, REVIEW, updating, image
from sculpt.store import Cache, encode


def check(data, group, view, stamp):
    """Check arrays consumed downstream. No quality inference from format validity."""
    if data["report"].item() != stamp or data["angle"].item() != view["name"]:
        raise ValueError("Wrong provenance or angle")
    a, b, x, y = view["crop"]
    shape = (y - b, x - a)
    masks = [
        "foreground",
        "valid",
        "lowConfidence",
        "colourCandidate",
        "blueCoverage",
        "backFacing",
    ]
    if any(data[k].shape != shape or data[k].dtype != bool for k in masks):
        raise ValueError("Non-binary or misregistered mask")
    if data["colour"].shape != (*shape, 3) or data["colour"].dtype != np.uint8:
        raise ValueError("Mismatched colour")
    fg, valid, low, candidate, blue, away = [data[k] for k in masks]
    if not valid.any() or (valid & ~fg).any() or (low & ~valid).any():
        raise ValueError("Invalid field mask")
    if (blue & ~fg).any() or (candidate & (blue | ~fg)).any() or not candidate.any():
        raise ValueError("Invalid material mask")
    z, n = data["depth"], data["normal"]
    if z.shape != shape or n.shape != (*shape, 3):
        raise ValueError("Mismatched field size")
    if not np.isfinite(z[valid]).all() or not np.isnan(z[~valid]).all():
        raise ValueError("Invalid depth support")
    if np.any(n[~valid]) or not np.allclose(
        np.linalg.norm(n[valid], axis=1), 1, atol=2e-6, rtol=0
    ):
        raise ValueError("Invalid normal support")
    if (away & (valid | ~fg)).any() or (n[:, :, 2][valid] <= 0).any():
        raise ValueError("Back-facing sample used for a first hit")
    if data["derivedNormals"].item() != (view["normals"] == "derived from depth"):
        raise ValueError("Wrong source of normals")
    if group == "body":
        rgb, eligible = data["nativeColour"], data["nativeColourCandidate"]
        h, w = shape
        if (
            rgb.shape != (2 * h, 2 * w, 3)
            or eligible.shape != (2 * h, 2 * w)
            or eligible.dtype != bool
        ):
            raise ValueError("Missing or unequal native samples")
        half = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BOX))
        if not np.array_equal(half, data["colour"]):
            raise ValueError("Body colour does not match the native grid")
    return dict(
        valid=round(float(valid.sum() / fg.sum()), 6),
        low=round(float(low.sum() / valid.sum()), 6),
        rejected=round(float(away.sum() / (valid | away).sum()), 6),
        pixels=int(valid.sum()),
    )


def confidence(data):
    """Display decoded support at its true field resolution."""
    out = np.zeros((*data["valid"].shape, 3), "uint8")
    out[data["foreground"]] = (75, 131, 252)
    out[data["valid"]] = (147, 185, 173)
    out[data["lowConfidence"]] = (254, 177, 70)
    out[data["backFacing"]] = (255, 51, 106)
    return out


def audit(name):
    approval = reviewed()[name]
    stamp = approval["report"]
    report = load(stamp)
    if (
        report["name"] != name
        or report["evidence"] != approval["sources"]
        or report["reasons"]
    ):
        raise ValueError("Invalid approval")
    labels = {"body": ORBIT[:8], "head": ORBIT, "detail": NAMES["extremities"]}
    if report["roles"][1] != BODY or set(report["views"]) != set(labels):
        raise ValueError("Incomplete set")
    summary = {}
    cache = Cache(BANK, False)
    catalog = {}
    keys = {}
    with tempfile.TemporaryDirectory(prefix="views82-") as work:
        for group, expected in labels.items():
            items = report["views"][group]
            if [r["name"] for r in items] != expected:
                raise ValueError("Wrong angle sequence")
            summary[group] = {}
            source = load(
                report["keys"][
                    {
                        "head": "head",
                        "body": report["roles"][2],
                        "detail": report["roles"][3],
                    }[group]
                ]
            )
            for view in items:
                angle = view["name"]
                out = Path(work) / "sample.npz"
                proof = export(name, group, angle, out)
                if proof["providerRequests"] or proof["reviewCalls"]:
                    raise ValueError("Unexpected call")
                with np.load(out, allow_pickle=False) as archive:
                    data = dict(archive)
                    row = check(data, group, view, stamp)
                    frame = source["frames"][angle]
                    frame["images"]["confidence"] = image(cache, confidence(data))
                    frame["confidence"] = row
                    del data
                summary[group][angle] = row
                out.unlink()
            role = "confidence-" + group
            source.update(role=role, report=stamp)
            code = cache.blob(encode(source), "json").split(".")[0]
            keys[group] = code
            catalog[role] = dict(
                title=group.title() + " · field support",
                key=code,
                kind=source["kind"],
                views=expected,
                report=stamp,
            )
    with updating(REVIEW / "catalog.json") as index:
        if load(index[name][BODY]["review"])["report"] != stamp:
            raise ValueError("Current report changed during audit")
        index[name].update(catalog)
    return dict(
        subject=name,
        report=stamp,
        issues=[],
        views=summary,
        support=keys,
        builds={tag: v["key"] for tag, v in report["rough"]["models"].items()},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+", choices=DEVELOPMENT + TEST)
    for name in cli.parse_args().names:
        print(json.dumps(audit(name)), flush=True)
