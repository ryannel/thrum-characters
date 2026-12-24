"""Are changing limb profiles visible in both sensors, beyond rigid motion?"""

from pathlib import Path
import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from target import SUBJECT
from cache100 import read, valid, write, digest, ROOT
from archive101 import CACHE
from joint_surface import rig_data, camera_data
from body_guides import FRAMES, ANGLES
from body_motion import orientation, signals
from pose101 import SIZE, fragments
from audit101 import held
from inspect_master import bpy
from inspection.body_pose import POINTS, body_points
from inspection.records import Record, contract
from inspection.charts import strips, smooth
from inspection.sections import capture, compare, CHANNELS, COLUMNS
from inspection.projection import draw
from inspection.plane import Plane
from inspection.measure import Reading
from harness.stage import Lens
from plates import label, INK, BG, AMBER, MINT, MUTED, clay

STUDY = Path(__file__).parent
OBS = (87, 195, 166)
GRAD = (254, 185, 97)
MESH = (138, 184, 255)
RIGID = (177, 170, 194)
PINK = (235, 122, 127)


def bones():
    rig = bpy.data.objects["Master"].modifiers["Deformation"].object
    turns = {}
    for state, frame in FRAMES.items():
        bpy.context.scene.frame_set(frame)
        turns[state] = orientation(rig)
    return turns


def frozen_section(p, strip, height, rest, R):
    """Move the neutral limb as one rigid piece with the measured
    rig bone. Mask out rays occupied by other body parts. Never fit the
    rotation to the surface or the reference image.
    """
    idx = strip.ids[0]
    anchor = POINTS[idx]
    v0 = rest.joints[anchor][0]
    pivot = p.pose.joints[anchor][0]
    centre = p.fit.pixels(pivot[None])[0]
    axes = p.fit.R @ R
    scale = p.fit.scale
    lens = Lens(np.array(SIZE), axes, v0, scale, centre, 0.0)
    rigid_xy = lens.project(body_points(rest.joints))[:, :2]
    # Keep a generous margin around the two endpoints, on the same pixel grid.
    lo = np.floor(
        rigid_xy[list(strip.ids)].min(0)
        - strip.radius * 2.35 * scale * height / 1700.0
        - 16
    )
    hi = np.ceil(
        rigid_xy[list(strip.ids)].max(0)
        + strip.radius * 2.35 * scale * height / 1700.0
        + 16
    )
    dims = tuple(map(int, hi - lo + 1))
    plane = Plane((lo + hi) * 0.5, 1.0, dims, 1.0)
    # Keep one neutral limb, including a margin beyond this segment.
    # Otherwise an unrelated arm, carried rigidly with the thigh, can
    # cover a perfectly visible thigh. Reject new cut edges below.
    side = strip.name.split("_")[0] + "_"
    parts = (
        "hip pelvis seat thigh hamstring knee_front knee_back shin calf ankle heel foot toes"
        if anchor.endswith("Leg")
        else "deltoid axilla triceps biceps elbow_inner elbow_outer forearm wrist hand digits"
    )
    keep = np.isin(
        rest.regions,
        [
            i
            for i, n in enumerate(rest.names, 1)
            if n in [side + a for a in parts.split()]
        ],
    )
    t = rest.tri[keep]
    edge = np.zeros(len(rest.vertices), bool)
    edge[rest.tri[~keep]] = True
    # Mark a second ring so that one sample of contour tolerance cannot
    # turn a newly exposed open edge into a tissue outline.
    edge[t[edge[t].any(1)]] = True
    code = rest.regions[keep].copy()
    code[edge[t].any(1)] = len(rest.names) + 1
    s = draw(lens, plane, rest.vertices, t, code)
    ok = (s.hit >= 0) & (s.normal[:, :, 2] > 0.18)
    field = smooth(
        Reading(s.normal, np.where(ok, s.depth, 0.0), ok, 1.0 / scale), scale
    )
    choice = np.array(
        [False] + [name in strip.patches for name in rest.names] + [False]
    )
    return capture(
        strip, height, rigid_xy - lo, scale, s.hit >= 0, field, choice[s.part]
    )


def stack(p, strip, height, rest=None, R=None):
    k = p.fit.scale
    obs = [
        capture(strip, height, joints, k, p.obs[0], source)
        for joints, source in (
            (p.joints, p.readings[0]),
            (p.joints, p.readings[1]),
            (p.obs[1], p.readings[0]),
        )
    ]
    xy = p.fit.pixels(body_points(p.pose.joints))
    choice = np.array([False] + [name in strip.patches for name in p.pose.names])
    mesh = capture(
        strip, height, xy, k, p.screen.hit >= 0, p.skin, choice[p.screen.part]
    )
    rigid = mesh if rest is None else frozen_section(p, strip, height, rest, R)
    return [*obs, mesh, rigid]


def probe(pair, strip, height, turns):
    k = POINTS[strip.ids[0]]
    maximum = max(float(p.uncertainty[list(strip.ids)].max()) for p in pair)
    vis = min(float(p.other[list(strip.ids)].min()) for p in pair)
    links = [p.links[strip.links[0]]["status"] for p in pair]
    info = dict(
        links=links,
        worst_joint_gap_mm=round(maximum, 2),
        worst_visibility=round(vis, 3),
        bone=k,
    )
    condition = "usable" if links == ["usable", "usable"] else "caution"
    if (
        maximum > 0.032 * height
        or vis < 0.35
        or any(s not in ("usable", "caution") for s in links)
    ):
        condition = "rejected"
    try:
        sections = [
            stack(pair[0], strip, height),
            stack(pair[1], strip, height, pair[0].pose, turns[1][k] @ turns[0][k].T),
        ]
        row, q = compare(sections, condition)
    except ValueError as exc:
        if str(exc) not in ("Collapsed segment", "Short baseline"):
            raise
        return dict(info, coverage=0.0, status="rejected", reason=str(exc)), None
    if q is not None:
        q["chords"] = np.array(
            [[s.pixels[q["ids"]][:, [0, -1]] for s in a[:4]] for a in sections]
        )
    return dict(info, **row), q


def record(book, case, name, row):
    for k, tol in zip(CHANNELS, (1.9, 1.3, 1.3, 0.57)):
        value = row.get("rows", {}).get(k, {})
        info = {n: v for n, v in row.items() if n not in ("rows", "common")}
        info.update(value)
        samples = info.pop("station_error", None)
        meta = (
            {}
            if samples is None or value.get("error") is None
            else dict(stations=dict(zip(map(str, row["common"]), samples)))
        )
        book.add(
            case,
            name,
            k,
            value.get("status", row["status"]),
            "pp" if k == "form" else "mm",
            error=value.get("error"),
            coverage=row["coverage"],
            tolerance=tol,
            details=info,
            **meta,
        )


def run(
    master,
    label_name,
    placements,
    level=1,
    views=None,
    states=("bend", "reach"),
    split="fit",
):
    start = monotonic()
    out = CACHE / valid(label_name)
    ledger = CACHE / valid(placements) / "placements.json"
    frozen = read(ledger)
    if frozen["actor"] != SUBJECT.stem or frozen["split"] != split:
        raise ValueError("Check pose set")
    views = views or (
        ["check"] if split == "reserved" else ["front", "side", "turn", "back"]
    )
    if (
        not states
        or len(set(states)) != len(states)
        or set(states) - {"reach", "bend"}
        or len(views) != len(set(views))
        or any(
            (v == "check") != (split == "reserved") or v not in ANGLES for v in views
        )
    ):
        raise ValueError("Check partition")
    out.mkdir(exist_ok=False)
    poses, sha = rig_data(master, level, "master")
    turns = bones()
    lib = ROOT / "pipeline/inspection"
    rules = contract(
        [
            Path(__file__),
            *(STUDY / (f + ".py") for f in ("joint_surface", "body_motion", "pose101")),
            *(
                lib / (f + ".py")
                for f in (
                    "sections",
                    "profiles",
                    "charts",
                    "body_pose",
                    "kinetics",
                    "measure",
                    "projection",
                    "fragments",
                )
            ),
            ROOT / "proof/100-cast/calipers.py",
        ]
    )
    book = Record(SUBJECT.stem, master, sha, split, "profiles", rules)
    for view in views:

        def load(state):
            k = frozen["selected"][state + "/" + view]
            item = frozen["items"][k]
            if (
                item["state"] != state
                or item["bearing"] != view
                or held(k) != (split == "reserved")
            ):
                raise ValueError("Check camera and pose")
            status = fragments(k)
            if status != item["statistics"].get("intake"):
                raise ValueError("Rerun intake")
            if status["state"] != "clear":
                return k
            return camera_data(item, k, poses[state])

        rest = load("stand")
        for state in states:
            posed = load(state)
            pair = [rest, posed]
            reject = [p for p in pair if isinstance(p, str)]
            inputs = dict(
                placements=digest(ledger),
                level=level,
                frames=[FRAMES[s] for s in ("stand", state)],
                controls=[
                    signals(None, poses[s].joints, turns[s]) for s in ("stand", state)
                ],
            )
            if reject:
                case = book.case(
                    state,
                    view,
                    inputs,
                    rejected="Check disconnected content in " + ", ".join(reject),
                )
                book.add(case, "frame", "fragments", "rejected", "pixels", coverage=0.0)
                continue
            h = frozen["items"][rest.key]["statistics"]["height"]
            path = state + "_" + view
            case = book.case(
                state,
                view,
                dict(inputs, receipts=[p.inputs for p in pair]),
                photo=posed.key,
                plate=path + ".jpg",
            )
            group = {}
            data = {}
            for strip in strips():
                if not strip.name.endswith(
                    ("_upper_arm", "_forearm", "_thigh", "_shin")
                ):
                    continue
                row, q = probe(pair, strip, h, [turns["stand"], turns[state]])
                record(book, case, strip.name, row)
                group[strip.name] = (row, q)
                if q is not None:
                    data.update({strip.name + "_" + k: v for k, v in q.items()})
            book.cases[case].update(
                chart_order=[name for name, (_, q) in group.items() if q is not None],
                chart_top=652,
                chart_step=149,
            )
            np.savez_compressed(out / (path + ".npz"), **data)
            board(master, state, view, pair, group).save(
                out / (path + ".jpg"), quality=95, subsampling=0
            )
            write(out / (path + ".json"), {k: r for k, (r, q) in group.items()})
            print(
                case,
                [
                    (k, r.get("reason") or r["rows"]["width"]["status"])
                    for k, (r, q) in group.items()
                ],
                round(monotonic() - start, 1),
                flush=True,
            )
            del pair, posed
        del rest
    seconds = round(monotonic() - start, 2)
    book.save(out, level=level, placements=placements, seconds=seconds, order=COLUMNS)
    print(master, label_name, seconds, flush=True)


def curves(brush, x, y, data):
    # The centre height is relative to the line between the two flanks.
    profile = data["profile"]
    curves = []
    for i in [0, 1]:
        a = profile[i]
        p = np.stack([a[0, :, 0], a[0, :, 1], a[3, :, 0], a[4, :, 0]])
        f = np.linspace(0, 1, p.shape[-1])
        values = (1.0 - f) * p[:, :, :1] + f * p[:, :, -1:] - p
        curves.append(np.median(values, axis=1))
    v = np.stack(curves)
    h = max(15.0, float(abs(v).max()))
    scale = 64.0 / h
    for i, c in enumerate(v):
        u = x + i * 192
        brush.line((u, y + 78, u + 170, y + 78), fill=(76, 85, 91), width=1)
        brush.line((u + 85, y + 4, u + 85, y + 100), fill=(58, 72, 80), width=1)
        for j in (3, 0, 1, 2):
            line = np.column_stack([u + 170 * f, y + 78 - c[j] * scale])
            line[:, 1] = np.minimum(line[:, 1], y + 110)
            if j == 3:
                for k in range(0, len(line) - 1, 4):
                    brush.line(list(map(tuple, line[k : k + 3])), fill=RIGID, width=3)
            else:
                brush.line(list(map(tuple, line)), fill=(OBS, GRAD, MESH)[j], width=2)
    label(brush, (x, y + 109), f"Shared scale    {h:.0f} mm per 64 pixels", 14, MUTED)


def board(master, state, view, pair, group):
    from dataclasses import replace

    w, h = 290, 435
    shown = [name for name, (r, q) in group.items() if q is not None]
    height = 653 + 149 * len(shown) + 102
    clip = Image.new("RGB", (1222, height), BG)
    b = ImageDraw.Draw(clip)
    label(
        b,
        (20, 12),
        f"{SUBJECT.stem}    /    {state.title()}   ·   {view.title()}    /    Limb sections",
        26,
        INK,
        True,
    )
    label(
        b,
        (19, 53),
        "The rigid replay rotates the neutral limb with its bone. Lines cross the central 68% of the projected limb.",
        18,
        MUTED,
    )
    for i, p in enumerate(pair):
        for j, title in enumerate(["Reference", "Sculpt"]):
            im = (
                p.photo.copy()
                if j == 0
                else clay(
                    replace(p.screen, part=(p.screen.hit >= 0).astype("i")),
                    1.0 / p.fit.scale,
                )
            )
            pen = ImageDraw.Draw(im)
            for k in shown:
                info, q = group[k]
                lines = q["chords"][i, 0 if j == 0 else 3]
                ids = np.linspace(0, len(lines) - 1, min(6, len(lines)), dtype=int)
                color = PINK if info["status"] == "weak" else OBS if j == 0 else MESH
                for a, c in lines[ids]:
                    pen.line([tuple(a), tuple(c)], fill=(45, 50, 54), width=5)
                    pen.line([tuple(a), tuple(c)], fill=color, width=3)
            x = 16 + (w + 10) * (i * 2 + j)
            clip.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x, 118))
            label(
                b,
                (x, 85),
                title + "    ·    " + ("Stand" if i == 0 else state.title()),
                18,
                INK,
                True,
            )
    for k, color, title in zip(
        (19, 243, 493, 704, 936),
        (OBS, GRAD, MESH, RIGID, PINK),
        (
            "Depth estimate",
            "Integrated normals",
            "Reopened mesh",
            "Rigid replay",
            "Unreliable section",
        ),
    ):
        b.line([k, 581, k + 22, 581], fill=color, width=3)
        label(b, (k + 31, 568), title, 18, color)
    for x, name in zip(
        [20, 243, 435, 645, 777, 878, 974, 1070],
        [
            "Material region",
            "Stand",
            "Action",
            "Change",
            "Depth",
            "Normals",
            "Mesh",
            "Rigid",
        ],
    ):
        label(b, (x, 617), name, 17, INK, True)
    y = 652
    for k in shown:
        r, q = group[k]
        weak = r["status"] == "weak"
        b.line([16, y - 3, 1203, y - 3], fill=(51, 65, 73))
        label(b, (19, y + 10), k.replace("_", " ").title(), 19, INK, True)
        label(b, (19, y + 44), f"{r['stations']} / 91 stations", 16, MUTED)
        label(
            b,
            (19, y + 71),
            f"{max(r['source_conflict'],r['shared_conflict']):.0%} conflict",
            16,
            PINK if r["source_conflict"] > 0.28 else MUTED,
        )
        label(
            b,
            (19, y + 101),
            "Review pose" if r["pose"] != "usable" else "Usable pose",
            16,
            GRAD if r["pose"] != "usable" else MINT,
        )
        curves(b, 243, y + 5, q)
        rows = r["rows"]
        for ix, (name, metric) in enumerate(
            [("Width mm", "width"), ("Rise mm", "depth"), ("Form pp", "form")]
        ):
            v = rows[metric]
            t = y + 10 + 32 * ix
            label(b, (644, t), name, 17, MUTED)
            vals = [
                v["observed"],
                rows["slopes"]["observed"] if metric == "depth" else None,
                v["mesh"],
                v["rigid"],
            ]
            for x, c, val in zip([777, 878, 974, 1070], [OBS, GRAD, MESH, RIGID], vals):
                label(b, (x, t), f"{val:+.1f}" if val is not None else " ", 17, c, True)
        reason = r.get("reason") or next(
            (x["reason"] for x in rows.values() if x["reason"]), None
        )
        state_text = (
            "Withhold     " + reason
            if reason
            else "    ·    ".join(
                [
                    v + " " + rows[v]["status"].replace("_", " ")
                    for v in ("width", "form")
                ]
            )
        )
        label(b, (644, y + 110), state_text, 17, PINK if reason else INK)
        y += 149
    absent = [n.replace("_", " ") for n in group if n not in shown]
    label(
        b,
        (18, y + 3),
        "No paired profile     " + (", ".join(absent) or "None"),
        15,
        MUTED,
    )
    label(
        b,
        (18, y + 33),
        "Rise is the depth above both flanks. Form divides tilt-adjusted rise by width. Changes use the median of paired sections.",
        16,
        MUTED,
    )
    label(
        b,
        (18, y + 61),
        f"{master}    ·    The projected chord is rescaled only in these plots. Shape can include clothing, perspective or a different pose.",
        16,
        MUTED,
    )
    return clip


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_name")
    cli.add_argument("--placements", required=True)
    cli.add_argument("--split", choices=("fit", "reserved"), default="fit")
    cli.add_argument("--views", nargs="+")
    cli.add_argument("--states", nargs="+", default=["bend", "reach"])
    cli.add_argument("--level", type=int, default=1)
    run(**vars(cli.parse_args()))
