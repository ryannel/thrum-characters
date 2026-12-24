"""Adapt the original shared lid arc to a rig with stacked pose correctives."""

from time import monotonic
import argparse
import numpy as np
from target import read, write, HOME, SUBJECT, digest
from perform import setup, change
from canthus100 import shape
from master import AXES, axes
from installed import prepare
from response100 import load_recipe
from inspect_master import open_file, bpy
from harness.socket import lining
from harness.blink_mixture import adjustment
from slide100 import source, channel


def drive(dr, data, controls, blink, k, fast, full, stress):
    source(dr, "b", data, blink)
    terms = []
    for i, (name, values) in enumerate(controls.items()):
        v = values.get(blink, 0.0)
        tag = f"p{i}"
        if v or name == k:
            source(dr, tag, data, "Detail " + name.title())
        if v:
            terms.append(f"{v:.9g}*{tag}")
        if name == k:
            target = tag
    baseline = "(" + ("+".join(terms) or "0") + ")"
    if k.startswith("eyeLook"):
        if any(c.get(k, 0.0) for c in controls.values()):
            raise ValueError("Gaze already embedded")
        source(dr, "g", data, k)
        target = "g"
    fraction = f"min(1,max(0,(b-{baseline})/max(.01,1-{baseline})))"
    expr = f"{target}*(1-(1-{fraction})**2)" if fast else f"{target}*{fraction}"
    if full and k.startswith("eyeLook"):
        side = blink[len("eyeBlink") :]
        for d in ("Up", "Down", "In", "Out"):
            source(dr, "m" + d[0], data, "eyeLook" + d + side)
        reduction = "+.18*((mI+mO)**2+(mU+mD)**2)" if stress else ""
        expr = f"g*(1-(1-{fraction})**2/(1+.45*(mI+mO)*(mU+mD){reduction}))"
    if len(expr) > 248:
        raise ValueError("Split closure driver")
    dr.expression = expr


def run(master, label, follow=0.72, linear=False, full=False, stress=False):
    if stress and not full:
        raise ValueError("Stress option needs the full lid term")
    if linear and full:
        raise ValueError("Choose one look correction")
    started = monotonic()
    cfg, src, out = prepare(master, label, "closure")
    rec, opts, raw, _ = load_recipe(master)
    bank = np.load(HOME / opts["src"] / "blink.npz")
    controls = {
        k: x["controls"]
        for k, x in rec["actions"].items()
        if x["controls"].get("Detail " + k.title(), 0) == 1.0
    }
    if not controls:
        raise ValueError("Missing gesture controls")
    keys, _, _, _, _ = setup(src, 0)
    base = shape(keys[0].data) @ AXES
    shift = np.array([0.0, -float(raw["ground"]), 0.0]) * 0.001
    delta = base - raw["v"] * 0.001 - shift
    # The oral lining changed since the old basis. Test the actual socket sites.
    corrections = {}
    entry = {}
    for side in ("Left", "Right"):
        rows = bank[side + "rings"]
        inside = lining(raw["q"], rows[0])
        if max(abs(delta[a]).max() for a in (rows, inside)) > 5.0e-7:
            raise ValueError("Changed socket rest shape")
        c, r = bank[side]
        blink = "eyeBlink" + side
        closed = shape(keys[blink].data) @ AXES - base
        for k, state in controls.items():
            # Include all active corrective keys when evaluating the underlying
            # lid travel. Keep normal-driven crease layers on top.
            change(keys, state)
            motion = sum(
                (
                    q.value * (shape(q.data) @ AXES - base)
                    for q in keys[1:]
                    if q.value and not q.name.startswith("eyeBlink")
                ),
                start=np.zeros_like(base),
            )
            d, angle = adjustment(
                base, closed, motion, rows, inside, c + shift, r, follow
            )
            corrections[side, k] = d
            entry[side + "_" + k] = dict(
                peak_mm=float(np.linalg.norm(d, axis=1).max() * 1.0e3),
                rot=np.rad2deg(angle).tolist(),
            )
        if not linear:
            for direction in ["Down", "Up", "In", "Out"]:
                key = "eyeLook" + direction + side
                motion = shape(keys[key].data) @ AXES - base
                # Rotate the globe fully. During closure fade only the
                # squint/lift that normally follows an open-eyed gaze.
                d, angle = adjustment(
                    base, closed, motion, rows, inside, c + shift, r, 0.0
                )
                if full:
                    # An interrupted fade puts a sharp bend into the tertiary
                    # upper lid fold. Return the entire look displacement to
                    # neutral on closure and ease the two-axis lid motion.
                    d = -motion
                corrections[side, key] = d
                entry[key] = dict(
                    peak_mm=float(np.linalg.norm(d, axis=1).max() * 1.0e3)
                )
    body, _ = open_file(src)
    for (side, k), d in corrections.items():
        dr = channel(body, "Corrective Lid " + side + " " + k.title(), axes(base + d))
        drive(
            dr,
            body.data.shape_keys,
            controls,
            "eyeBlink" + side,
            k,
            not linear,
            full,
            stress,
        )
    body.data.shape_keys.update_tag()
    body.data.update()
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    out.mkdir()
    dest = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)
    stats = dict(
        parent=master,
        prior=cfg["sha256"],
        channels=entry,
        linear=linear,
        full=full,
        stress=stress,
        follow=follow,
        seconds=round(monotonic() - started, 2),
    )
    write(out / "master.json", dict(cfg, closure=stats, sha256=digest(dest)))
    write(out / "recipes.json", dict(rec, master=label))
    keys, _, _, _, _ = setup(out, 0)
    for k, state in controls.items():
        for u in (0.0, 0.5, 1.0):
            value = state.copy()
            for s in ["Left", "Right"]:
                b = "eyeBlink" + s
                value[b] = state.get(b, 0.0) * (1.0 - u) + u
            change(keys, value)
            for s, j in corrections:
                if (
                    abs(
                        keys["Corrective Lid " + s + " " + j.title()].value
                        - ((u if linear else 1.0 - (1.0 - u) ** 2) if k == j else 0.0)
                    )
                    > 2.0e-5
                ):
                    raise ValueError("Lid drive")
    print(label, len(controls), stats["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--follow", type=float, default=0.72)
    cli.add_argument("--linear", action="store_true")
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--stress", action="store_true")
    run(**vars(cli.parse_args()))
