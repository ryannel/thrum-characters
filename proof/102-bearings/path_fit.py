"""Re-estimate two paths on the current identity. Preserve every expression endpoint."""

from dataclasses import asdict
import argparse
from time import monotonic
import numpy as np
from correspond import BASE, valid, write, checksum
from target import read, HOME, SUBJECT
from perform import setup, change
from inspect_master import bpy
from path_probe import surface
from inspection.contacts import Contacts
from slide100 import SLIDE, source, channel
from canthus100 import shape
from master import axes
from lip_rings import BOOTH
from harness.travel_interval import Pulse
from inspection.face_orientation import compare
from harness.differential_repair import restore
from harness.lip_roll import ease
from harness.sliding_contact import Projection, DrivenBounds


KEY = "Corrective funnel release"
F = "mouthFunnel"
J = "jawForward"


def circuit(keys):
    return keys.id_data.animation_data.drivers.find(keys[SLIDE].path_from_id("value"))


def install_glide(keys, original, gain):
    # All recipients of the installed glide (jaw, soft tissue and tongue)
    # must read the same opening, including at the existing control extrema.
    f = circuit(keys)
    variables = {v.name: v.targets[0].data_path for v in f.driver.variables}
    for letter, control in [("u0", J), ("o", "jawOpen")]:
        if variables.get(letter) != keys[control].path_from_id("value"):
            raise ValueError("Check existing slide driver")
    f.keyframe_points.clear()
    # The earlier tongue reach guard uses Python exponentiation. Keep
    # its value and use Blender's simple-expression subset for the entire path.
    term = original.replace("max(0,1-3*reach)**3", "pow(max(0,1-3*reach),3)")
    text = term + f"+{4.*gain:.12g}*(1-o)*(1-o)*u0*(1-u0)"
    if len(text) > 254:
        raise ValueError("Driver length")
    f.driver.expression = text
    keys.id_data.update_tag()
    bpy.context.view_layer.update()
    if not f.driver.is_simple_expression or not f.driver.is_valid:
        raise ValueError("Invalid driver")
    return text


def check_path(keys, ix, tree, arch, control, steps, *, sweep=False):
    poses = {}
    issues = {}
    intervals = {}
    prior = None
    for x in steps:
        v = change(keys, {control: float(x)})[ix].astype(float)
        pairs = tree.pairs(v)
        hits = arch.groups(pairs)
        if hits:
            issues[float(x)] = hits
        if prior is not None and sweep:
            test = arch.groups(tree.pairs(prior, v))
            if test:
                intervals[float(x)] = test
        prior = v
        poses[float(x)] = v
    return poses, issues, intervals


def glide(keys, ix, tree, arch, steps):
    original = circuit(keys).driver.expression
    _, bad, _ = check_path(keys, ix, tree, arch, J, steps)
    if not bad or 0.0 in bad or 1.0 in bad:
        raise ValueError("Check failure interval")
    trials = []
    for gain in (0.002, 0.004, 0.006, 0.008, 0.012, 0.018, 0.027, 0.04, 0.06):
        install_glide(keys, original, gain)
        _, errors, _ = check_path(keys, ix, tree, arch, J, sorted(bad))
        trials.append({"gain": gain, "count": len(errors)})
        if errors:
            continue
        for pad in (1.14, 1.0):
            a = gain * pad
            exp = install_glide(keys, original, a)
            _, miss, swept = check_path(keys, ix, tree, arch, J, steps, sweep=True)
            trials.append({"gain": a, "count": len(miss), "intervals": len(swept)})
            if not miss and not swept:
                return dict(
                    original=original, gain=a, driver=exp, trials=trials, before=bad
                )
    raise ValueError("No unobstructed slide")


def funnel(keys, ix, t, r, tree, arch, steps, locks):
    posed, bad, _ = check_path(keys, ix, tree, arch, F, steps)
    if not bad:
        raise ValueError("Check lip failure")
    pulse = Pulse.from_samples(locks, list(bad))
    mobile = np.isin(ix, np.asarray(BOOTH)[:, :7])
    safety = keys["Corrective contour rest"]
    if safety.value != 1.0:
        raise ValueError("Expected contour enabled")
    smooth = {}
    bounds = []
    u = np.zeros_like(posed[0.0])
    mass = np.ones(len(u))
    faces = t[r == 0]
    trace = []
    for k in range(12):
        failed = {}
        for x, v in posed.items():
            w = float(pulse.weight(x))
            z = v + w * u
            pairs = tree.pairs(z)
            hits = pairs[arch.keep(pairs)]
            if not len(hits):
                continue
            if w <= 1e-7:
                raise ValueError("Endpoint interferes")
            failed[x] = arch.groups(hits)
            if x not in smooth:
                # Use the same gesture before the rest-contour adjustment
                # as the witness for which side of a fold is correct.
                safety.value = 0.0
                try:
                    ref = change(keys, {F: x})[ix].astype(float)
                finally:
                    safety.value = 1.0
                if arch.groups(tree.pairs(ref)):
                    raise ValueError("No clean witness")
                smooth[x] = ref
            bounds.append(
                DrivenBounds.from_motion(
                    smooth[x], v, t, hits, mobile, amount=w, margin=0.019
                )
            )
        if not failed:
            break
        fit = Projection(
            posed[0.0][None],
            faces,
            mobile,
            DrivenBounds.stack(bounds),
            mass,
            limit=0.58,
            smooth=0.52,
            penalty=(6.0, 26.0),
        )
        val, rec = fit.solve(np.zeros_like(u[None]), iterations=320, initial=u[None])
        u = val[0]
        trace.append(dict(failed=failed, fit=rec))
        print("funnel", k, len(failed), rec, flush=True)
    else:
        raise ValueError("Could not clear lips")
    field = np.zeros((len(keys[0].data), 3))
    field[ix[mobile]] = u[mobile]
    return field, dict(pulse=asdict(pulse), before=bad, trace=trace)


def install_funnel(keys, field, info):
    body = bpy.data.objects["Master"]
    d = channel(body, KEY, shape(keys[0].data) + axes(field * 0.001))
    source(d, "c", keys.id_data, F)
    d.expression = (
        info["driver"] if "driver" in info else Pulse(**info["pulse"]).driver()
    )
    curve = keys.id_data.animation_data.drivers.find(keys[KEY].path_from_id("value"))
    curve.keyframe_points.clear()
    keys.id_data.update_tag()
    body.data.update()
    bpy.context.view_layer.update()
    if not d.is_simple_expression or not d.is_valid:
        raise ValueError("Invalid pulse")


def return_gradient(keys, ix, t, r, tree, arch, steps, locks):
    lo = max([0.0, *locks])
    if not 0.0 <= lo < 1.0:
        raise ValueError("Funnel endpoint locked by a reference")
    safety = keys["Corrective contour rest"]
    if safety.value != 1.0:
        raise ValueError("Expected contour")
    posed, bad, _ = check_path(keys, ix, tree, arch, F, steps)
    safety.value = 0.0
    try:
        witness, weak, _ = check_path(
            keys, ix, tree, arch, F, [x for x in steps if x > lo]
        )
    finally:
        safety.value = 1.0
    if weak:
        raise ValueError(f"Check pre-edit correspondence {weak}")
    mobile = np.isin(ix, np.asarray(BOOTH)[:, :7])
    skin = t[r == 0]
    faces = skin[mobile[skin].all(1)]
    before = compare(witness[1.0], posed[1.0], faces)
    if not before.summary()["negative"]:
        raise ValueError("No reversal detected")
    scores = []
    for k in (1.0, 4.0, 10.0, 30.0, 100.0):
        delta = restore(posed[1.0], witness[1.0], skin, mobile, strength=k)
        records = {}
        prior = None
        failed = []
        for x, v in posed.items():
            w = ease(lo, 1.0, x)
            z = v + w * delta
            if x <= lo:
                if w != 0.0 or not np.array_equal(v, z):
                    raise ValueError("Protected pose changed")
                prior = v
                continue
            measure = compare(witness[x], z, faces).summary()
            hits = arch.groups(tree.pairs(z))
            swept = arch.groups(tree.pairs(prior, z)) if prior is not None else {}
            if (
                hits
                or swept
                or measure["least_cosine"] < 0.5
                or measure["least_area"] < 0.30
            ):
                failed.append(x)
            records[x] = dict(
                before=compare(witness[x], v, faces).summary(),
                after=measure,
                contacts=hits,
                swept=swept,
            )
            prior = z
        peak = float(np.linalg.norm(delta, axis=1).max())
        print("tangent", k, len(failed), failed[:6], peak, flush=True)
        scores.append(dict(strength=k, peak_mm=peak, failures=failed))
        if not failed:
            break
    else:
        raise ValueError("No acceptable differential correction")
    field = np.zeros((len(keys[0].data), 3))
    field[ix[mobile]] = delta[mobile]
    return field, dict(
        lo=lo,
        driver=f"smoothstep({lo:.12g},1,c)",
        before=bad,
        trace=scores,
        results=records,
    )


def run(master, tag, steps=50, pulse=False):
    begin = monotonic()
    path = BASE / valid(tag)
    path.mkdir()
    src = HOME / valid(master)
    sha = checksum(src / SUBJECT.blend)
    if sha != read(src / "master.json")["sha256"]:
        raise ValueError("Check input")
    recipe = read(src / "recipes.json")
    locks = [row["controls"].get(F, 0.0) for row in recipe["actions"].values()]
    if any(row["controls"].get(J, 0.0) for row in recipe["actions"].values()):
        raise ValueError("Forward travel is locked by a reference")
    keys, _, _, _, _ = setup(src, 0)
    ix, t, r, arch = surface(keys)
    v = change(keys, {})[ix].astype(float)
    frames = sorted(
        set(np.linspace(0.0, 1.0, steps + 1).round(8).tolist() + [0.455, 0.54, 0.81])
    )
    with Contacts(v, t) as tree:
        fit = funnel if pulse else return_gradient
        field, lip = fit(keys, ix, t, r, tree, arch, frames, locks)
        install_funnel(keys, field, lip)
        _, failed, swept = check_path(keys, ix, tree, arch, F, frames, sweep=True)
        print(
            "lip",
            lip.get("pulse", lip.get("lo")),
            "failed",
            failed,
            "swept",
            swept,
            flush=True,
        )
        if failed or swept:
            raise ValueError("Lip path failed on rig")
        jaw = glide(keys, ix, tree, arch, frames)
        print("jaw", jaw["gain"], jaw["trials"], flush=True)
    f = path / "field.npy"
    np.save(f, field)
    write(
        path / "fit.json",
        dict(
            master=master,
            asset=sha,
            recipe=checksum(src / "recipes.json"),
            steps=frames,
            field=checksum(f),
            lip=lip,
            jaw=jaw,
            seconds=round(monotonic() - begin, 3),
        ),
    )
    print(tag, round(monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("tag")
    cli.add_argument("--steps", type=int, default=50)
    cli.add_argument("--pulse", action="store_true")
    run(**vars(cli.parse_args()))
