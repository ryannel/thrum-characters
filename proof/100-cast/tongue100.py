"""Fit and independently verify a fuller mobile tongue in the posed oral chamber."""

from time import monotonic
import argparse
import numpy as np
from target import HOME, SUBJECT, write, read, digest
from cache100 import valid
from harness.lingual_volume import calibrate, volume, closed
from canthus100 import shape
from master import AXES, axes, write_coords
from slide100 import source, SLIDE
from inspect_master import open_file, bpy, render
from perform import setup, change
from interior import components
from studio import save, board


def drive(obj, data, name, expr):
    channel = obj.shape_key_add(name=name, from_mix=False)
    if channel.name != name:
        raise ValueError("Duplicate tongue correction")
    driver = channel.driver_add("value").driver
    driver.type = "SCRIPTED"
    for var, k in zip(("o", "t", "a"), ("jawOpen", "tongueOut", SLIDE)):
        source(driver, var, data, k)
    driver.expression = expr
    return channel


def tongue(obj, seam, ground, study, data, settings):
    keys = obj.data.shape_keys.key_blocks
    obj.data.calc_loop_triangles()
    t = np.array([list(x.vertices) for x in obj.data.loop_triangles])

    def local(k):
        return shape(keys[k].data) @ AXES * 1.0e3 + [0.0, ground, 0.0]

    p = local("Basis")
    extended = p + 0.68 * (local("jawOpen") - p) + (local("tongueOut") - p)
    edits = calibrate(p, t, seam, study, extended, **settings)
    after = edits.pop("Basis")
    stats = dict(
        old=volume(p, t), new=volume(after, t), tip=float(after[:, 2].max() - seam[2])
    )
    edited = axes((after - [0.0, ground, 0.0]) * 0.001)
    write_coords(keys["Basis"].data, edited)
    write_coords(obj.data.vertices, edited)
    for k, x in edits.items():
        if k == "opening_mid":
            key = drive(obj, data, "Corrective tongue body", "4*(o+a)*(1-o-a)*(1-t)")
        elif k == "extension_mid":
            key = drive(obj, data, "Corrective tongue reach", "4*t*(1-t)")
        else:
            key = keys[k]
        write_coords(key.data, edited + axes(x * 0.001))
    # Couple protrusion to the same guided jaw path used by the skeletal
    # hinge, the lower face and the tongue. Preserve larger manual openings.
    glide = data.key_blocks[SLIDE].path_from_id("value")
    curves = [f for f in data.animation_data.drivers if f.data_path == glide]
    if len(curves) != 1:
        raise ValueError("Check opening driver")
    driver = curves[0].driver
    source(driver, "reach", data, "tongueOut")
    driver.expression = "max(" + driver.expression + ",.68*(1-max(0,1-3*reach)**3)-o)"
    if len(driver.expression) > 250:
        raise ValueError("Check expression length")
    obj["tissue"] = (
        "Inferred lingual body and blade. Rest volume constrained through jaw opening and supported protrusion."
    )
    obj.data.shape_keys.update_tag()
    obj.data.update()
    return stats


def install(label, master, advance, width, height, drop, follow):
    settings = dict(
        advance=advance, width=width, height=height, drop=drop, follow=follow
    )
    tick = monotonic()
    out, src = HOME / valid(label), HOME / valid(master)
    if out == src or (out / SUBJECT.blend).exists():
        raise ValueError("Choose a fresh master")
    recipe = read(src / "recipes.json")
    bundle = HOME / recipe["options"]["src"]
    args = read(bundle / "acting.json")
    body, rig = open_file(src)
    obj = bpy.data.objects["Tongue"]
    with np.load(HOME / args["src"] / "oral.npz") as oral, np.load(
        bundle / "basis.npz"
    ) as raw:
        seam = raw["limit"][[474, 493]].mean(0)
        stats = tongue(
            obj, seam, float(raw["ground"]), oral, body.data.shape_keys, settings
        )
    out.mkdir(exist_ok=True, parents=True)
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    report = read(src / "master.json")
    report["lingual"] = dict(
        parent=report["sha256"],
        source=master,
        settings=settings,
        stats=stats,
        seconds=round(monotonic() - tick, 2),
    )
    report["sha256"] = digest(file)
    write(out / "master.json", report)
    write(out / "recipes.json", dict(recipe, master=label))
    print("tongue", label, stats, flush=True)


def inspect(label, level, steps=12, thumb=0):
    start = monotonic()
    src = HOME / valid(label)
    keys, _, v, t, r = setup(src, level)
    j = np.unique(t[r == 5])
    tri = np.searchsorted(j, t[r == 5])
    closed(tri, len(j))
    ref = volume(v[j], tri)
    keep = (v[t, 1].max(1) > v[j, 1].min() - 55) & (v[t, 1].min(1) < v[j, 1].max() + 36)
    rec = read(src / "recipes.json")["actions"]
    report = {}
    for name in (
        "jawOpen",
        "jawForward",
        "jawLeft",
        "jawRight",
        "tongueOut",
        "freeReach",
        "smile",
        "aa",
        "oo",
    ):
        rows = []
        bad = []
        state = rec[name]["controls"] if name in rec else {name: 1.0}
        if name == "freeReach":
            state = {"tongueOut": 1.0}
        for step in range(steps + 1):
            weights = {k: a * step / steps for k, a in state.items()}
            if name == "tongueOut":
                weights["jawOpen"] = 0.68
            p = change(keys, weights)
            if name == "freeReach" and step == steps and keys[SLIDE].value < 0.67:
                raise ValueError("Missing clearance driver")
            hit, _ = components(p, t[keep], r[keep])
            if hit:
                bad.append((step, hit))
            rows.append(volume(p[j], tri) / ref)
        report[name] = dict(relative_volume=rows, failures=bad)
        print(name, np.round([min(rows), max(rows)], 5), len(bad), flush=True)
    if thumb:
        images = []
        for pose in ({}, rec["aa"]["controls"], {"jawOpen": 0.68, "tongueOut": 1.0}):
            p = change(keys, pose)
            visible = np.isin(r, [4, 5, 6])
            gum = np.unique(t[r == 4])
            jaw = np.percentile(v[gum], 50, axis=0)
            images.append(
                [
                    render(
                        p,
                        t[visible],
                        r[visible],
                        size=(thumb, round(thumb * 0.77)),
                        span=81,
                        focus=jaw + [0, -7.0, -4.0],
                        yaw=y,
                        pitch=pitch,
                        light=-38,
                    )
                    for y, pitch in [(0, 2), (39, 27), (0, 72)]
                ]
            )
        save(
            board(images, title="Oral assembly   /   Rest · AA · Protrusion"),
            src / f"tongue{level}.jpg",
        )
    write(
        src / f"tongue{level}.json",
        dict(
            source=digest(src / SUBJECT.blend),
            rest=ref,
            states=report,
            seconds=round(monotonic() - start, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--master")
    cli.add_argument("--level", type=int, default=0)
    cli.add_argument("--steps", type=int, default=12)
    cli.add_argument("--thumb", type=int, default=0)
    cli.add_argument("--advance", type=float, default=5.4)
    cli.add_argument("--width", type=float, default=1.19)
    cli.add_argument("--height", type=float, default=1.52)
    cli.add_argument("--drop", type=float, default=0.32)
    cli.add_argument("--follow", type=float, default=0.94)
    a = cli.parse_args()
    if a.master:
        install(a.label, a.master, a.advance, a.width, a.height, a.drop, a.follow)
    inspect(a.label, a.level, a.steps, a.thumb)
