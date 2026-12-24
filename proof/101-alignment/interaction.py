"""Reopen a saved combined action, subtract isolated performances, retain contact sites."""

import argparse
from time import monotonic
import numpy as np
from target import read, write, HOME, SUBJECT
from cache100 import valid
from archive101 import CACHE
from combined import take, FPS
from body_guides import transforms
from body_motion import orientation, faces, signals
from gaze_matrix import aim
from inspect_master import evaluated, bpy, open_file
from perform import change
from inspection.coupling import Interaction, local
from inspection.regions import head_regions
from inspection.kinetics import labels
from inspection.contacts import Contacts, classify, by_type
from inspection.records import signature


def regions(p, t, part, j, mouth):
    eyes = np.stack([j[k][0] for k in ("EyeRight", "EyeLeft")])
    ids = labels(p, j)
    atlas = head_regions(p, np.ones(len(p), bool), mouth, eyes)
    z = np.asarray(["", *atlas.names])[atlas.ids]
    use = (z != "") & np.isin(
        ids,
        [
            side + "_" + k
            for k in ("head", "chin", "neck")
            for side in ("left", "right")
        ],
    )
    ids[use] = z[use]
    for i, name in enumerate(
        ["skin", "eye", "iris", "pupil", "teeth", "tongue", "gums"]
    ):
        if i:
            ids[np.unique(t[part == i])] = name
    return ids, eyes.mean(0)


class Stage:
    def __init__(self, master, level):
        path = HOME / valid(master)
        cfg = read(path / "master.json")
        rec = read(path / "recipes.json")
        self.body, self.rig = open_file(path)
        self.body.modifiers["Sculpt detail"].levels = level
        self.keys = self.body.data.shape_keys
        self.ra = self.rig.animation_data.action
        self.ha = self.keys.animation_data.action
        scene = bpy.context.scene
        self.end = scene.frame_end
        self.track = take(rec["actions"], self.end)
        if (
            cfg["paired_take"]["score"] != signature(self.track)
            or scene.frame_start != 1
            or abs(scene.render.fps / scene.render.fps_base - FPS) > 1.0e-6
        ):
            raise ValueError("Check paired take")
        self.sha = cfg["sha256"]
        self.active = {
            k for k in self.keys.key_blocks.keys() if not k.startswith("Corrective ")
        }
        self.eye = ("EyeLeft", "EyeRight")
        self.ra.use_fake_user = True
        self.ha.use_fake_user = True
        rest, t, part = evaluated(1)
        self.j = transforms(self.rig)
        with np.load(HOME / rec["options"]["src"] / "basis.npz") as f:
            self.mouth = f["limit"][[474, 493]].mean(0) - [0.0, float(f["ground"]), 0.0]
        self.tags, self.eyes = regions(rest, t, part, self.j, self.mouth)
        self.meter = Interaction(rest, t, self.tags)
        self.v = rest
        self.t = t
        self.part = part
        self.faces = faces(t[part == 0])
        self.origin = self.j["Head"][0]
        self.old = None

    def authored(self, i):
        self.rig.animation_data.action = self.ra
        self.keys.animation_data.action = self.ha
        p, t, ids = evaluated(i)
        if (
            p.shape != self.v.shape
            or not np.array_equal(ids, self.part)
            or not np.array_equal(faces(t[ids == 0]), self.faces)
        ):
            raise ValueError("Changing topology")
        tag, ctrl = self.track[i - 1]
        err = max(
            abs(k.value - ctrl.get(k.name, 0.0))
            for k in self.keys.key_blocks[1:]
            if k.name in self.active
        )
        bones = {
            q.name: (q.location.copy(), q.rotation_quaternion.copy(), q.scale.copy())
            for q in self.rig.pose.bones
        }
        j = transforms(self.rig)
        rot = orientation(self.rig)
        mark = signals(self.rig, j, rot)
        self.rig.animation_data.action = None
        self.keys.animation_data.action = None
        return (
            p,
            t,
            j,
            rot["Head"],
            bones,
            dict(frame=i, action=tag, controls=ctrl, channel_error=err, rig=mark),
        )

    def separate(self, bones, ctrl):
        rig = self.rig
        # Check authored globe rotations against the actual aim convention.
        aim(rig, ctrl)
        eye_error = max(
            1.0
            - abs(
                float(
                    rig.pose.bones[k]
                    .rotation_quaternion.normalized()
                    .dot(bones[k][1].normalized())
                )
            )
            for k in self.eye
        )

        def select(want):
            for q in rig.pose.bones:
                if (q.name in self.eye) == want:
                    q.location, q.rotation_quaternion, q.scale = bones[q.name]
                else:
                    q.matrix_basis.identity()

        select(True)
        a = change(self.keys.key_blocks, ctrl)
        select(False)
        b = change(self.keys.key_blocks, {})
        return a, b, max(0.0, eye_error)

    def sample(self, i, tree):
        p, t, j, R, bones, row = self.authored(i)
        a, b, eye_error = self.separate(bones, row["controls"])
        h = j["Head"][0]
        both = local(p, self.origin, h, R)
        body = local(b, self.origin, h, R)
        zones, residual = self.meter.measure(a, body, both)
        issues = {}

        def register(kind, pairs, tuples):
            active, allowed = classify(self.part, pairs)
            issues[kind] = dict(
                count=len(active),
                omitted=len(allowed),
                types=by_type(self.part, active),
                sites=active[:12].tolist(),
                regions=[self.tags[tuples[pair, 0]].tolist() for pair in active[:12]],
            )

        base = tree.pairs(p)
        register("fixed", base, self.t)
        if np.array_equal(t, self.t):
            register("live", base, self.t)
        else:
            with Contacts(p, t) as live:
                register("live", live.pairs(p), t)
        if self.old is not None:
            register("interval", tree.pairs(self.old, p), self.t)
        self.old = p
        row.update(contacts=issues, eye_error=eye_error, regions=zones)
        return row, (p, t, j, both, residual)


def run(master, label, level=1, start=1, end=None, video=False, gate=False):
    tic = monotonic()
    stage = Stage(master, level)
    end = end or stage.end
    if not 1 <= start <= end <= stage.end:
        raise ValueError("Check frame window")
    out = CACHE / valid(label)
    out.mkdir()
    info = dict(
        subject=SUBJECT.stem,
        master=master,
        asset=stage.sha,
        fps=FPS,
        level=level,
        start=start,
        end=end,
        delivery=signature(stage.track),
        frames=[],
    )
    if video:
        from coupled_film import Film

        film = Film(stage, out, start, end)
    bad = 0
    with Contacts(stage.v, stage.t) as tree:
        try:
            if start > 1:
                stage.old = stage.authored(start - 1)[0]
            for f in range(start, end + 1):
                row, data = stage.sample(f, tree)
                info["frames"].append(row)
                count = sum(r["count"] for r in row["contacts"].values())
                bad += int(
                    count > 0
                    or row["eye_error"] > 2.0e-6
                    or row["channel_error"] > 1.0e-5
                )
                if video:
                    film.add(row, *data)
                if f in (start, end) or f % 10 == 0 or count:
                    print(
                        f,
                        row["action"],
                        count,
                        row["channel_error"],
                        round(row["regions"]["chin"]["peak"], 4),
                        round(monotonic() - tic, 2),
                        flush=True,
                    )
        finally:
            if video:
                film.close()
    info.update(failed=bad, seconds=round(monotonic() - tic, 2))
    write(out / "interactions.json", info)
    print(master, label, bad, info["seconds"], flush=True)
    if gate and bad:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--start", type=int, default=1)
    cli.add_argument("--end", type=int)
    cli.add_argument("--video", action="store_true")
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
