"""Read the lip, physical tooth edge and visible enamel at identical image columns.

Plates choose the stations. The candidate supplies neither crop nor alignment.
Disabling layers only affects unsaved copies and logs new contact failures.
"""

import argparse
from mouth103 import OUT, valid, write, identity, photo
from inspection.exposure_lines import stations, cross, summarize, paired
from inspect_master import bpy, evaluated
from perform import change
from interior import components
from registered import performance
from pose_seed import plates
from mouth import label_mesh, material_rows
from inspection.projection import draw
from raster import raster
from outline_run import calibration
from dataclasses import replace
import numpy as np
from time import monotonic


def arc(labels, k):
    return np.isin(
        labels,
        {
            "upper": [7],
            "lower": [3],
            "opening": [3, 4, 5, 6, 7],
            "whole": np.arange(1, 8),
            "gum": [5],
        }[k],
    )


keys = ["whole", "opening", "upper", "lower", "gum"]


def see(pose, band, s, c):
    screen = draw(c, s.plane, pose.action, pose.tri, pose.part)
    m = label_mesh(screen, pose.tri, band)
    parts = {k: arc(m, k) for k in keys}
    for j, r in [("upper", 5), ("lower", 6)]:
        parts[j + "_only"] = (
            raster(
                s.plane.clip(c.project(pose.action)),
                pose.tri[pose.part == r],
                *s.plane.size,
            )[0]
            >= 0
        )
    return parts


def sampled(s, g):
    out = {}
    for width in (6, 10, 14):
        cols = stations(g["opening"].likely, s.plane.step, width)
        ref = {
            name: cross(photo(g, name), cols, s.plane.step)
            for name in ("likely", "core", "possible")
        }
        out[str(width)] = (cols, ref)
    return out


def describe(s, values, mask):
    out = {}
    for name, (col, ref) in values.items():
        geom = cross(mask, col, s.plane.step)
        out[name] = dict(
            mesh=summarize(geom), error={k: paired(x, geom) for k, x in ref.items()}
        )
    return out


def variants(pose, action):
    """Suppress one family at a time then restore before the next test."""
    controls = pose.recipe
    kb = bpy.data.objects["Master"].data.shape_keys.key_blocks
    v = change(kb, controls)
    shift = pose.action - v[pose.source_indices]
    if np.max(np.ptp(shift, axis=0)) > 0.001:
        raise ValueError("Check pose registration")

    def probe(name, state, disabled=()):
        before = [x.mute for x in disabled]
        try:
            for x in disabled:
                x.mute = True
            v = change(kb, state)
            _, tr, part = evaluated(1)
            mask = ((np.max(v[tr, 1], 1) > 1390) & (np.min(v[tr, 2], 1) > 0)) | (
                part >= 4
            )
            hit = components(v, tr[mask], part[mask])[0]
            p = replace(pose, action=v[pose.source_indices] + shift)
            return (
                name,
                p,
                dict(contacts=hit, muted=[x.name for x in disabled], state=state),
            )
        finally:
            for x, y in zip(disabled, before):
                x.mute = y
            change(kb, controls)

    for desc in (
        "contour",
        "contour rest",
        "contour " + action,
        "travel",
        "response",
        "uncover",
        "bulk",
        "stability",
        "Lower wall",
    ):
        mods = [
            x
            for x in kb
            if x.name.startswith("Corrective " + desc) and abs(x.value) > 0.0001
        ]
        if mods:
            yield probe("off-" + desc.replace(" ", "-"), controls, mods)
    if action == "aa":
        for u in [0.85, 0.88, 0.90, 0.92, 0.96, 1.0]:
            yield probe(f"jaw-{u:g}", dict(controls, jawOpen=u))


def run(tag, masters, level=2, ablate=None, cameras=False):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    if len(set(masters)) != len(masters) or (ablate and ablate not in masters):
        raise ValueError("Check roster")
    actions = ["smile", "aa"]
    deck = {}
    targets = {}
    for k in actions:
        for s, g, x in plates(k):
            if s.bearing not in {"front", "low", "right45"}:
                continue
            name = k + "/" + s.bearing
            values = sampled(s, g)
            targets[name] = (s, values)
            deck[name] = dict(
                source=s.source,
                probe=x,
                step=float(s.plane.step),
                views={},
                reference={
                    width: dict(
                        col=col.tolist(),
                        **{key: summarize(e) for key, e in ref.items()},
                    )
                    for width, (col, ref) in values.items()
                },
            )
    lenses = calibration("origin2")[1] if cameras else {}
    records = {}
    for master in masters:
        records[master] = identity(master)
        band = None
        for k, pose in performance(master, actions, level):
            if band is None:
                band = material_rows(pose)

            def examine(key, object_pose, trial, lens=None):
                for name, (s, values) in targets.items():
                    if not name.startswith(k + "/"):
                        continue
                    c = s.camera if lens is None else lens[s.bearing]
                    fields = describe(s, values, see(object_pose, band, s, c))
                    deck[name]["views"][key] = dict(action=trial, measured=fields)
                    row = fields["10"]["mesh"]
                    print(
                        name,
                        key,
                        *[
                            row[q]["median"]
                            for q in (
                                "top",
                                "bottom",
                                "above",
                                "upper_tip",
                                "lower_tip",
                                "lower_visible",
                                "lower_raw",
                            )
                        ],
                        trial.get("contacts", {}),
                        flush=True,
                    )

            examine(master, pose, {})
            if master == masters[0]:
                for kind, setting in lenses.items():
                    if kind != "recorded":
                        examine(master + "/" + kind, pose, {}, setting)
            if master == ablate:
                for q, p, info in variants(pose, k):
                    examine(master + "/" + q, p, info)
    seconds = round(monotonic() - tick, 2)
    write(
        out / "exposure.json",
        dict(level=level, assets=records, entries=deck, seconds=seconds),
    )
    print(tag, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="+")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--ablate")
    cli.add_argument("--cameras", action="store_true")
    run(**vars(cli.parse_args()))
