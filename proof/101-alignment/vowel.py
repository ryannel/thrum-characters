"""Fit one editable tongue gesture to the visible AA, with a volume-preserving inbetween."""

from time import monotonic
import argparse
import cv2
import numpy as np
from target import read, write, HOME, SUBJECT, digest
from cache100 import valid
from archive101 import CACHE
from mouth import measured, GROUPS
from inspection.visibility import infer, dice
from cast101 import sources
from perform_views import Face
from perform import change
from interior import components
from raster import raster
from harness.articulator import Blade, search
from harness.lingual_volume import volume
from inspect_master import open_file, bpy
from master import axes, AXES
from canthus100 import shape
from slide100 import source, channel


class Camera:
    def __init__(self, shot, obs, xyz, nonmoving, tri, center, scale=3):
        self.shot = shot
        self.center = center
        self.tri = tri
        self.res = tuple(x // scale for x in shot.plane.size)
        self.ratio = np.array(self.res) / shot.plane.size
        self.observed = (
            cv2.resize(
                obs.likely.astype("B"), self.res, interpolation=cv2.INTER_NEAREST_EXACT
            )
            > 0
        )
        self.fixed = raster(self.on(xyz), nonmoving, *self.res)[2]
        if not self.observed.any():
            raise ValueError("No visible tongue")

    def on(self, p):
        q = self.shot.plane.clip(self.shot.camera.project(p))
        q[:, :2] = (q[:, :2] + 0.5) * self.ratio - 0.5
        return q

    def score(self, pos):
        z = raster(self.on(pos + self.center), self.tri, *self.res)[2]
        shown = (z > self.fixed) & (z > -1.0e3)
        return dice(self.observed, shown), np.log(
            (shown.sum() + 1.0) / (self.observed.sum() + 1.0)
        )


def run(master, label, probes="headoral2", n=460, refine=5):
    start = monotonic()
    out = HOME / valid(label)
    src = HOME / valid(master)
    folder = CACHE / valid(probes)
    if out.exists():
        raise FileExistsError(label)
    cfg = read(src / "master.json")
    if cfg["sha256"] != digest(src / SUBJECT.blend) or "vowel" in cfg:
        raise ValueError("Check source")
    f = Face(master, "angles")
    entries = read(folder / "probes.json")
    actions = f.rec["actions"]
    control = "Detail Aa"
    state = actions["aa"]["controls"]
    if state.get(control) != 1.0 or any(
        v["controls"].get(control) for k, v in actions.items() if k != "aa"
    ):
        raise ValueError("Check gesture")
    xyz = change(f.keys, state) + f.origin
    ix, tri = np.unique(f.t[f.r == 5], return_inverse=True)
    tri = tri.reshape(-1, 3)
    v = xyz[ix] - f.seam
    rest = f.v[ix] + f.origin - f.seam
    blade = Blade(rest, v, tri)
    cams = []
    receipt = {}
    for shot in sources(["aa"]):
        prob, sup, checksum = measured(folder, entries, shot)
        obs = infer(prob, GROUPS["tongue"], sup.shape, sup)
        if (
            obs.core.sum() * shot.plane.step**2 < 16
            or obs.split_dice < 0.62
            or shot.profile
        ):
            continue
        if shot.split != "fit" or shot.bearing in receipt:
            raise ValueError("Unexpected camera")
        cams.append(Camera(shot, obs, xyz, f.t[f.r != 5], tri, f.seam))
        receipt[shot.bearing] = checksum
    print("Cameras", list(receipt))
    tests = {
        u: change(f.keys, {k: x * u for k, x in state.items()}) + f.origin
        for u in (1.0, 0.5, 0.75, 0.25, 0.875)
    }

    # Only the tongue moves during this search. Reuse the fixed BVHs.
    from mathutils.bvhtree import BVHTree
    from harness.contact import crossings

    fixed = {
        u: BVHTree.FromPolygons(p.tolist(), f.t[f.r != 5].tolist(), all_triangles=True)
        for u, p in tests.items()
    }

    def arc(delta):
        return blade.correct(tests[0.5][ix] - f.seam + 0.25 * delta)

    def clear(pos):
        delta = pos - v
        try:
            mid = arc(delta)
        except ValueError:
            return False
        for u, base in tests.items():
            p = base[ix] + u * u * delta + 4 * u * (1 - u) * mid
            mobile = BVHTree.FromPolygons(p.tolist(), tri.tolist(), all_triangles=True)
            if mobile.overlap(fixed[u]) or len(crossings(p * 0.001, tri)):
                return False
        return True

    result = search(blade, cams, clear, n=n, refine=refine)
    print("Result", result.checked, result.rejected, result.control.round(3))
    print("Scores", result.before.round(3), result.after.round(3))
    delta = result.shape - v
    mid = arc(delta)
    stretch = blade.lengths(result.shape) / blade.original
    recipe = f.rec
    body, rig = open_file(src)
    obj = bpy.data.objects["Tongue"]
    base = shape(obj.data.shape_keys.key_blocks[0].data)
    if not np.allclose(
        base @ AXES * 1.0e3 + f.origin - f.seam, rest, rtol=0.0, atol=0.001
    ):
        raise ValueError("Check tongue indices")
    for tag, d, expr in [("AA blade", delta, "a*a"), ("AA balance", mid, "4*a*(1-a)")]:
        driver = channel(obj, "Corrective " + tag, base + axes(d * 0.001))
        source(driver, "a", body.data.shape_keys, control)
        driver.expression = expr
    obj.data.shape_keys.update_tag()
    obj.data.update()
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    out.mkdir()
    bpy.context.preferences.filepaths.save_version = 0
    file = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    write(out / "master.json", dict(sha256=digest(file), status="pending validation"))
    from perform import setup

    keys, _, p0, t, r = setup(out, 0)
    curve = []
    for u in np.linspace(0, 1, 17):
        p = change(keys, {k: x * u for k, x in state.items()}) + f.origin
        if components(p, t, r)[0]:
            raise ValueError(f"Collision at {u}")
        curve.append(volume(p[ix], tri) / blade.goal - 1.0)
    error = np.max(np.abs(p[ix] - f.seam - result.shape))
    print("reload", float(error), "relative volume", np.max(np.abs(curve)))
    if error > 0.001:
        raise ValueError("Roundtrip")
    stats = dict(
        parent=master,
        prior=cfg["sha256"],
        cameras=receipt,
        controls=result.control.tolist(),
        count=result.checked,
        rejected=result.rejected,
        initial=result.before.tolist(),
        fitted=result.after.tolist(),
        edge_ratios=np.percentile(stretch, [0, 5, 50, 95, 100]).tolist(),
        volume_error=curve,
        seconds=round(monotonic() - start, 2),
    )
    write(out / "master.json", dict(cfg, vowel=stats, sha256=digest(file)))
    write(out / "recipes.json", dict(recipe, master=label))
    print(label, list(receipt), stats["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--probes", default="headoral2")
    cli.add_argument("--n", type=int, default=460)
    cli.add_argument("--refine", type=int, default=5)
    run(**vars(cli.parse_args()))
