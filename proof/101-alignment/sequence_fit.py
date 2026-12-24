"""Fit contours in sequence. Log every earlier camera and replay the fitted arch."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from plates import label, MINT, MUTED, INK, BG
from windows import frame
from crown_sculpt import prepared, install, samples
from installed import prepare
from target import write
from archive101 import CACHE, valid
from harness.dental_sequence import View, sequential
from harness.retained_rays import cast
from harness.dental_surface import Protected
from harness.view_lock import damage
from inspection.crown_address import screen
from inspection.records import checksum
from registered import performance

DEFAULT = ("smile_front", "smile_right45", "smile_left", "smile_right", "smile_low")


class Live:
    """Evaluate the exact float coordinates that will reach the rasterizer.

    A difference below one micron can flip a pixel next to a shared edge.
    The optimization uses smooth derivatives. Acceptance samples the real
    Blender mesh, including its driven jaw, at every trial displacement.
    """

    def __init__(self, src, poses, arc):
        from inspect_master import bpy
        from perform import setup
        from canthus100 import shape

        self.arc = arc
        self.poses = poses
        self.keys, _, v, _, _ = setup(src, 0)
        q = next(iter(poses.values()))
        self.offset = (q.neutral - v[q.source_indices])[0]
        self.obj = bpy.data.objects["Teeth"]
        if self.obj.data.shape_keys:
            raise ValueError("Check existing identity layer")
        self.base = shape(self.obj.data.vertices)
        self.obj.shape_key_add(name="Basis", from_mix=False)
        self.layer = self.obj.shape_key_add(
            name="Fitted crowns and gums", from_mix=False
        )
        self.layer.value = 1.0
        self.last = None
        self.cache = {}
        self.reads = 0

    def __call__(self, k, d):
        from inspect_master import bpy, array
        from master import AXES, axes, write_coords

        if self.last is None or not np.array_equal(d, self.last):
            self.last = d.copy()
            self.cache = {}
            write_coords(self.layer.data, self.base + axes(0.001 * d))
            self.obj.data.shape_keys.update_tag()
            self.obj.data.update()
        if k not in self.cache:
            state = self.poses[k].recipe
            for key in self.keys[1:]:
                if not key.name.startswith("Corrective "):
                    key.value = float(state.get(key.name, 0))
            bpy.context.view_layer.update()
            bpy.context.scene.frame_set(1)
            graph = bpy.context.evaluated_depsgraph_get()
            graph.update()
            obj = self.obj.evaluated_get(graph)
            m = np.array(obj.matrix_world)
            v = (array(obj.data) @ m[:3, :3].T + m[:3, 3]) @ AXES
            q = (v * 1.0e3).astype("f") + self.offset
            p = self.poses[k].action
            if (
                np.max(
                    abs(p[self.arc.idx] + self.arc.motion(d, self.arc.placement(p)) - q)
                )
                > 0.004
            ):
                raise ValueError("Different rig interpretation")
            self.cache[k] = q
            self.reads += 1
        return self.cache[k]


def board(path, views, shapes, start, preflight):
    if len(views) > 9:
        raise ValueError("Too many views for one plate")
    arc = views[0].arch
    cols = ["Photo", "Initial"] + [
        str(i + 1) + "   " + v.shot.bearing for i, v in enumerate(views)
    ]
    w, h = 207, 107
    page = Image.new("RGB", (w * len(cols) + 26, 130 + (h + 47) * len(views)), BG)
    b = ImageDraw.Draw(page)
    title = (
        "Protect all camera scores from the start"
        if preflight
        else "Protect each camera after fitting it"
    )
    label(b, (12, 10), title, 24, INK, True)
    for j, k in enumerate(cols):
        label(b, (14 + w * j, 55), k, 17, MUTED, True)
    for j, row in enumerate(views):
        p = row.pose
        s = row.shot
        x = 12
        y = 83 + j * (h + 47)
        cy = int(np.clip(np.median(np.nonzero(row.target.opening > 0)[0]), 116, 284))
        box = (70, cy - 116, 530, cy + 116)
        page.paste(
            Image.fromarray(s.rgb)
            .crop(box)
            .resize((w - 3, h), Image.Resampling.LANCZOS),
            (x, y),
        )
        label(b, (x + 4, y + h + 5), row.key, 16, MUTED)
        for i, d in enumerate([start, *shapes]):
            u = x + w * (i + 1)
            img = frame(s.plane, s.camera, arc.deform(p, d), p.tri, p.part, -42)
            page.paste(
                img.crop(box).resize((w - 3, h), Image.Resampling.LANCZOS), (u, y)
            )
            c = MINT if i >= j + 1 else MUTED
            if i == j + 1:
                b.rectangle((u, y, u + w - 4, y + h - 1), outline=c, width=2)
            label(b, (u + 6, y + h + 5), f"{1.-row.evaluate(d)[0]:.4f}", 16, c, True)
    label(
        b,
        (14, page.height - 37),
        "Weighted crown and arch overlap, base mesh. Green marks individual feature checks. Higher is better.",
        17,
        MUTED,
    )
    page.save(path, quality=97, subsampling=0)


def verify(views, master, book):
    """Check first-hit renders again, after Blender's coordinate rounding."""
    actions = list(dict.fromkeys(v.shot.action for v in views))
    reloaded = dict(performance(master, actions, 0))
    metrics = {}
    losses = {}
    for v in views:
        vis = screen(v.shot, reloaded[v.shot.action])
        loss, values = v.score(vis)
        metrics.update(values)
        losses[v.key] = loss
    drop = damage(book[-1]["ceilings"], metrics)
    return dict(
        loss_after_reopen=losses, violations=drop, peak=max(drop.values(), default=0.0)
    )


def run(
    master,
    label_out,
    slots="slots2",
    steps=DEFAULT,
    *,
    mode="edge",
    n=4,
    margin=0.0,
    span=1.85,
    common=0.44,
    compare=False,
    skip_preview=False,
):
    start = monotonic()
    if not 2 <= len(steps) <= 9 or len(set(steps)) != len(steps):
        raise ValueError("Select 2 to 9 unique observations")
    cfg, src, out = prepare(master, label_out, "dental_surface")
    log = CACHE / valid(label_out)
    if log.exists():
        raise FileExistsError(label_out)
    recipe, poses, arc, cases = prepared(master, slots)
    views = [
        View(arc, poses[cases[k][0].action], cases[k], 0.36, span, margin)
        for k in steps
    ]
    d0 = np.zeros_like(arc.rest)
    for v in views:
        if np.any(v.render(d0) != screen(v.shot, v.pose)):
            raise ValueError("Check screen parity " + v.key)
    clips = samples(master, poses["aa"], recipe)
    states = dict(rest=poses["aa"].neutral, **{k: p.action for k, p in poses.items()})
    if not compare:
        # Fixed high-risk motion probes. Any missed combination from the
        # complete sweep also becomes a hard constraint before saving.
        for key in (
            "between/oo-smile/0.5",
            "stock/jaw",
            "stock/smile",
            "between/smile-aa/0.75",
            "control/mouthRollUpper",
        ):
            if key in clips:
                states[key] = clips[key]
    log.mkdir()
    if not compare:
        sampler = Live(src, poses, arc)
        for v in views:
            v.sampler = sampler
            if np.any(v.render(d0) != screen(v.shot, v.pose)):
                raise ValueError("Changed rig prior")
    negative = {r.key: r.evaluate(d0)[0] for r in views}
    opts = dict(
        mode=mode, n=n, margin=margin, span=span, steps=list(steps), common=common
    )
    info = dict(
        parent=master,
        compare=compare,
        prior=cfg["sha256"],
        slots=slots,
        slot_file=checksum(CACHE / valid(slots) / "slots.json"),
        settings=opts,
        initial=negative,
        passed=[],
        tested=len(clips),
    )
    probe = Protected(arc, poses["aa"])
    preflight = not compare
    try:
        for i in range(5):
            if mode in ("hard", "soft"):
                if not compare:
                    raise ValueError("Unconstrained baseline for comparison only")
                shapes, book = sequential(
                    arc, poses, states, views, n=n, strategy=mode, verbose=True
                )
            else:
                shapes, book = cast(
                    arc,
                    poses,
                    states,
                    views,
                    n=n,
                    mode=mode,
                    trim=True,
                    preflight=preflight,
                    common=common if preflight else 0.0,
                    verbose=True,
                )
            d = shapes[-1]
            fail = {}
            for k, p in clips.items():
                q = p.copy()
                q[arc.idx] += arc.motion(d, arc.placement(p))
                hits = probe.collisions(q)
                if len(hits):
                    fail[k] = len(hits)
            print("motion misses", len(fail))
            info["passed"].append(dict(contacts=fail, history=book))
            np.save(log / f"step{i}.npy", shapes)
            write(log / "stages.json", info)
            if not fail or compare:
                break
            states.update({k: clips[k] for k in fail})
        else:
            raise ValueError("Cannot clear motion")
    finally:
        probe.close()
    if not skip_preview:
        board(log / "stages.jpg", views, shapes, d0, preflight)
    if not compare:
        metadata = dict(
            live_samples=sampler.reads,
            sequence=label_out,
            digest=checksum(log / "stages.json"),
            tested=len(clips),
            contact_frames=list(states),
            parent=master,
            prior=cfg["sha256"],
        )
        install(src, out, cfg, recipe, arc, poses, d, metadata, start)
        check = verify(views, label_out, book)
        check.update(seconds=round(monotonic() - start, 2))
        write(log / "reopen.json", check)
        print("reloaded", check)
        if check["violations"]:
            raise ValueError("Re-rasterization changed protected measurements")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_out")
    cli.add_argument("--slots", default="slots2")
    cli.add_argument("--steps", nargs="+", default=DEFAULT)
    cli.add_argument(
        "--mode",
        choices=("edge", "first", "seen", "all", "free", "hard", "soft"),
        default="edge",
    )
    cli.add_argument("--n", type=int, default=4)
    cli.add_argument("--margin", type=float, default=0.0)
    cli.add_argument("--common", type=float, default=0.44)
    cli.add_argument("--span", type=float, default=1.85)
    cli.add_argument(
        "--compare",
        action="store_true",
        help="Disable lookahead and installation for ablations",
    )
    cli.add_argument("--skip-preview", action="store_true")
    run(**vars(cli.parse_args()))
