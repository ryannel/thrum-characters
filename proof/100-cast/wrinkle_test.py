"""Evaluate motion in the signed crease layer after reloading the saved blend."""

from time import monotonic
import argparse
import numpy as np
from target import HOME, SUBJECT, write, digest
from inspect_master import evaluated, bpy, render
from perform import setup, change
from response100 import load_recipe
from wrinkle100 import LABEL, POSES
from sculpt_action import key
from cache100 import valid
from studio import save, board


def run(label, level=3):
    start = monotonic()
    path = HOME / valid(label)
    recipes, *_ = load_recipe(label)
    keys, rig, v, t, r = setup(path, level)
    body = bpy.data.objects["Master"]
    mod = body.modifiers[LABEL]
    controls = [n for n in mod.node_group.nodes if n.type == "VALUE"]
    if {n.label for n in controls} != {key(n) for n in POSES}:
        raise ValueError("Check driver labels")
    results = []
    images = []
    for name in ("rest", *POSES, "rest"):
        w = recipes["actions"].get(name, {}).get("controls", {})
        actual = change(keys, w)
        val = {a.label: float(a.outputs[0].default_value) for a in controls}
        if any(abs(x - w.get(k, 0)) > 0.0001 for k, x in val.items()):
            raise ValueError(("Check driver activation", name, val))
        mod.show_viewport = False
        try:
            base = evaluated(1, False)
        finally:
            mod.show_viewport = True
        d = np.linalg.norm(actual - base, axis=1)
        support = d > 0.002
        if d.max() > 0.0002 if name == "rest" else not (0.005 < d.max() < 1.55):
            raise ValueError(("Unexpected displacement", name, d.max()))
        entry = dict(
            name=name,
            values=val,
            max_mm=float(d.max()),
            sites=int(support.sum()),
            p50_99=np.percentile(d[support], [50, 99]).tolist()
            if support.any()
            else [],
        )
        results.append(entry)
        print(name, round(entry["max_mm"], 4), entry["sites"], flush=True)
        if name != "rest":
            focus = (
                (0, 1607, 135)
                if name == "sad"
                else ((-36, 1590, 124) if name == "smile" else (0, 1520, 135))
            )
            span = 75 if name in ("sad", "smile") else 96
            images.append(
                [
                    render(
                        q,
                        t,
                        r,
                        focus=focus,
                        span=span,
                        size=(518, 345),
                        yaw=0,
                        pitch=0,
                        light=light,
                        up=24,
                    )
                    for q, light in ((base, -64), (actual, -64), (actual, 64))
                ]
            )
    tag = f"line_audit{level}"
    save(
        board(
            images,
            ["Disabled", "Active", "Relit"],
            f"{SUBJECT.title}   /   Signed displacement · {level}",
        ),
        path / (tag + ".jpg"),
        1610,
    )
    write(
        path / (tag + ".json"),
        dict(
            source=digest(path / SUBJECT.blend),
            records=results,
            seconds=round(monotonic() - start, 3),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=3)
    run(**vars(cli.parse_args()))
