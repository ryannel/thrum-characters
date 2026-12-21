"""Rescore retained exports against exact first hits on reserved cameras."""

import json
import numpy as np
from control import HOME, design, observe, run, View, ORBIT
from refits import record, measure
from challenge import mesh
from bank import filehash
from measure import HERE
from slopes import plane
from sculpt.store import Cache, atomic, encode, key


def adapter(recipe):
    for obs, rgb, meta in observe(recipe):
        if obs.name.startswith("Check "):
            yield obs, rgb, meta
            continue
        z = (np.rint(obs.z * 224) / 224).astype("f")
        normal = obs.normal
        if recipe["inputs"]["estimate"]:
            normal = plane(z, obs.valid, obs.camera.scale, 0.006)[0]
        yield (
            View(obs.name, obs.camera, z, obs.valid, normal, foreground=obs.foreground),
            rgb,
            meta,
        )


def test(label):
    summary = {}
    cache = Cache(HOME, False)
    for estimated in [False, True]:
        cfg = design(label)
        cfg["inputs"].update(
            estimate=estimated,
            method=filehash(HERE / "slopes.py"),
            source=filehash(HERE / "control.py"),
        )
        cfg["fit"] = ORBIT[:8]
        cfg["subject"] = "directions-" + label
        cfg["title"] = "Slope control " + label
        cfg["task"] = "2.5"
        cfg["stages"].insert(
            1,
            dict(
                id="depth",
                parent="strict",
                settings=dict(slopes=0),
                label="Depth only",
                note="Rounded depth without a normal constraint.",
            ),
        )
        run_result = run(cfg, HOME, adapter=adapter)
        if run_result["issues"]:
            raise ValueError(run_result["issues"])
        for stage, original in run_result["builds"].items():
            if estimated and stage != "both":
                continue
            row = record(original)
            tag = ("derived" if estimated else "exact") if stage == "both" else stage
            # Reproject the saved meshes onto one complete observation grid.
            # The eight training views have rounded depths. Test cameras are exact.
            if not estimated and stage == "strict":
                target = row["frames"]
                observations = [obs for obs, _, _ in adapter(cfg)]
            row["subject"] = "checked-directions-" + label
            row["registration"] = key([label, "normal check", target])
            row["frames"] = target
            row["stats"]["views"] = measure(mesh(row), observations, 0.015)
            row["original"] = original
            row["stage"] = tag
            row["label"] = {
                "strict": "Strict outlines",
                "depth": "Depth only",
                "exact": "Exact directions",
                "derived": "Filtered slopes",
            }[tag]
            row["decision"] = (
                "Fit eight level views with 4.46 mm depth increments. Check A and B have exact normals and depth. Only compare direction scores on these two reserved cameras."
            )
            row["note"] = (
                "Normals calculated from the rounded ranges."
                if estimated
                else "Source directions from the known mesh."
            )
            stamp = cache.blob(encode(row), "json").split(".")[0]
            atomic(HOME / "review/catalog" / (stamp + ".json"), encode(dict(key=stamp)))
            summary[tag] = dict(
                key=stamp,
                checks={k: row["stats"]["views"][k] for k in ["Check A", "Check B"]},
            )
    return summary


if __name__ == "__main__":
    print(json.dumps({label: test(label) for label in ["A", "B"]}, indent=2))
