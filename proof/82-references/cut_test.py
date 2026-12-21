"""Measure complementary colour on the original mesh without blending or moving pixels."""

import argparse
from contextlib import redirect_stdout
import json
import sys
import numpy as np
import bank
from bank import BANK, HERE, REVIEW, read, updating
from angle_cost import windows
from challenge import mesh
from footprint import plot
from openings import study as openings, measure, frame_map
from reference_views import load
from refits import record
from revision import paired
from sculpt.store import Cache, encode
from texture import compare, rgb, sample
from tolerance import LEVELS, rays, statistics

LABELS = {
    "halter": "Halter swimsuit",
    "inlay": "Painted material IDs",
    "hip": "Clear hip request",
}
LOCK = HERE / "cut-sources.json"


def prepare(roles, intake):
    bank.LOCK = LOCK
    for role in roles:
        bank.LAYOUT[role] = (4, 2)
        bank.NAMES[role] = bank.ORBIT[:8]
        bank.TITLES[role] = LABELS[role] + " · 8K edit"
        if intake:
            from alternate import planned

            data, _ = planned(role)
            if read(bank.receipt("orla", role) / "submission.json") != data:
                raise ValueError("Unmatched input")
            bank.register("orla", role)
    bank.publish(["orla"], only=roles)


def combine(first, second, strict=False):
    """Preserve first choices. Never count the same camera twice across draws."""
    result = first.copy()
    supported = (first == 1) | (first == 2)
    extra = (second == 1) | (second == 2)
    accept = (first == 4) & (second == 2) if strict else ~supported & extra
    result[accept] = second[accept]
    return result


def compare_pixels(source, target):
    result = {}
    for angle in source["views"]:
        frames = [row["frames"][angle] for row in (source, target)]
        result[angle] = paired(
            *[rgb(f) for f in frames], *[rgb(f, "mask")[:, :, 0] > 128 for f in frames]
        )
    return dict(
        mean={
            k: round(float(np.mean([v[k] for v in result.values()])), 5)
            for k in result["Front"]
        },
        views=result,
        cheek=compare(sample(source), sample(target)),
    )


def study(roles, intake):
    prepare(roles, intake)
    index = read(REVIEW / "catalog.json")["orla"]
    saved = load(index["survey-approved"]["key"])
    inputs = saved["survey"]["inputs"]
    source = load(inputs["colour"])
    rig = record(inputs["cameraFit"])["frames"]
    surface = mesh(record(inputs["relaxed"]))
    centres, area, base, _ = rays(surface, rig, source)
    masks = windows(centres, source["inputs"]["height"])
    before = statistics(base[0], area * masks["body"])
    if any(
        v != saved["survey"]["probes"]["relaxed"]["eight"][k] for k, v in before.items()
    ):
        raise ValueError("Baseline surface changed")
    result = {}
    for role in roles:
        code = index[role]["key"]
        target = load(code)
        parent = load(index["inlay"]["key"]) if role == "hip" else source
        if (
            target["inputs"]["parent"] != parent["inputs"]["files"]["colour"]
            or target["views"] != source["views"]
        ):
            raise ValueError("Different source or view order")
        pixels = compare_pixels(source, target)
        against_parent = compare_pixels(parent, target) if role == "hip" else None
        _, _, edits, radii = rays(surface, rig, target)
        channels = {
            "edit": edits[0],
            "union": combine(base[0], edits[0]),
            "repeat": combine(base[0], edits[0], True),
            "guard": combine(base[0], edits[list(LEVELS).index("half")], True),
        }
        regions = {
            k: {n: statistics(v, area * m) for n, m in masks.items()}
            for k, v in channels.items()
        }
        for v in channels.values():
            v[~masks["body"]] = 5
        frames = plot(surface, rig, channels)
        for a, f in frames.items():
            f["thumb"] = target["frames"][a]["thumb"]
        tag = "cut-" + role
        observation = dict(
            name="orla",
            role=tag,
            kind="body",
            views=target["views"],
            frames=frames,
            size=target["size"],
            inputs=target["inputs"],
            stats={},
            cut=dict(source=code, base=inputs, regions=regions, radii=radii),
        )
        stamp = Cache(BANK, False).blob(encode(observation), "json").split(".")[0]
        with updating(REVIEW / "catalog.json") as catalog:
            catalog["orla"][tag] = dict(
                key=stamp,
                views=observation["views"],
                title=LABELS[role] + " · coverage",
                kind="body",
            )
        counts = {}
        for channel in channels:
            # Use the same independent pixel count as the original opening experiment.
            angles = {}
            for angle in ["Front", "Rear"]:
                frame = frames[angle]
                grid = frame_map({"images": {"eight": frame["images"][channel]}})
                tests = [("hip", 44), ("hip", 49)]
                if angle == "Front":
                    tests += [("v", 26), ("v", 31)]
                angles[angle] = {
                    k + str(d): measure(grid, frame["box"], k, d) for k, d in tests
                }
            counts[channel] = angles
        result[role] = dict(
            key=stamp,
            source=code,
            changes=pixels,
            parentChanges=against_parent,
            regions=regions,
            openings=counts,
        )
    return dict(
        original=inputs,
        baseline=openings(index["survey-approved"]["key"]),
        edits=result,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("roles", nargs="+", choices=LABELS)
    cli.add_argument("--intake", action="store_true")
    args = cli.parse_args()
    with redirect_stdout(sys.stderr):
        result = study(args.roles, args.intake)
    print(json.dumps(result, indent=2, allow_nan=False))
