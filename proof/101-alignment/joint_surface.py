"""Evaluate motion in body charts while keeping disagreements in pose visible.

Under the approved fixed pose trial: Sapiens2 normal and point map pairs,
independent MediaPipe visibility, and evaluated Blender geometry in mm. Never
apply the observed joint offsets to the rig. All views use the same material
assignments from neutral. This adapter does no online inference.
"""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from dataclasses import dataclass
import argparse
from time import monotonic
from cache100 import verify, read, valid, write, digest, folder, ROOT, proof
from target import HOME, SUBJECT
from take100 import observation, arrays
from body_guides import camera, FRAMES, ANGLES, transforms
from history import CACHE
from inspection.records import Record, contract, signature, ALERT
from inspection.body_pose import body_points, Placement
from inspection.kinetics import labels
from inspection.plane import Plane
from inspection import profiles
from inspection.projection import draw
from inspection.measure import Reading, chord
from inspection.charts import strips, grid, sensor, sample, smooth, compare
from harness.stage import Lens
from plates import label, BG, MINT, AMBER, INK, MUTED, clay, color
from audit101 import held
from calipers import measure, person
from pose101 import coordinates, SIZE, PINK, fragments


@dataclass
class PoseData:
    vertices: np.ndarray
    joints: dict
    tri: np.ndarray
    regions: np.ndarray
    names: tuple


def rig_data(master, level, mode):
    from inspect_master import evaluated, open_file
    from ablation import mode as set_mode, MODES

    base = HOME / valid(master)
    body, rig = open_file(base)
    mod = body.modifiers["Sculpt detail"]
    if not 0 <= level <= mod.total_levels:
        raise ValueError("Check evaluated subdivision")
    mod.levels = level
    if mode != "master":
        dual, mute = {key: (a, b) for key, a, b in MODES}[mode]
        set_mode(body, dual, mute)
    v, t, r = evaluated(1)
    t = t[r == 0]
    regions = labels(v[t].mean(axis=1), transforms(rig))
    names, idx = np.unique(regions, return_inverse=True)
    data = {}
    for state, frame in FRAMES.items():
        p = evaluated(frame, False)
        data[state] = PoseData(p, transforms(rig), t, idx.astype("i") + 1, tuple(names))
    return data, digest(base / SUBJECT.blend)


@dataclass
class Plate:
    key: str
    fit: object
    joints: np.ndarray
    links: dict
    other: np.ndarray
    uncertainty: np.ndarray
    obs: tuple
    photo: object
    readings: list
    pose: object
    skin: object
    screen: object
    inputs: dict


def camera_data(item, key, pose):
    uv, confidence, inputs = coordinates(key)
    if inputs != item["reference"]:
        raise ValueError("Changed joint inputs")
    stats = item["statistics"]
    placement = Placement(
        camera(item["bearing"]),
        stats["scale"],
        np.array(stats["center"]),
        confidence,
        np.array(stats["residual_mm"]),
    )
    scale = placement.scale
    rgb, mask, p = measure(key)
    matte = person(key, SIZE)
    p = p[[11, 12, 13, 14, 23, 24, 25, 26, 27, 28, 15, 16]]
    other = p[:, :2] * (np.array(SIZE) / rgb.shape[:2][::-1]) - 0.5
    gap = np.linalg.norm(other - uv, axis=1) / scale
    meta, regions = observation(key, "motion")
    h, w = SIZE[::-1]
    direct = []
    with arrays(key, "motion", "normal") as grad, arrays(
        key, "motion", "pointmap"
    ) as field:
        for tag in ("", "_flip"):
            q = sensor(grad["normal" + tag], field["pointmap" + tag], matte, scale)
            direct.append(smooth(q, scale))
    optics = Lens(
        np.array(SIZE), placement.R, np.zeros(3), scale, placement.center, 0.0
    )
    # The lens already outputs native pixels. Keep the viewport transform at identity.
    plane = Plane((np.array(SIZE) - 1) * 0.5, 1.0, SIZE, 1.0)
    s = draw(optics, plane, pose.vertices, pose.tri, pose.regions)
    ok = (s.hit >= 0) & (s.normal[:, :, 2] > 0.18)
    surface = smooth(
        Reading(s.normal, np.where(ok, s.depth, 0.0), ok, 1.0 / scale), scale
    )
    photo = Image.fromarray(rgb).resize(SIZE, Image.Resampling.LANCZOS)
    idt = dict(
        job=key,
        observation=meta,
        placement=signature(item),
        outline=read(folder(key) / "outline.json"),
    )
    return Plate(
        key,
        placement,
        uv,
        stats["links"],
        p[:, 2],
        gap,
        (matte, other),
        photo,
        direct,
        pose,
        surface,
        s,
        idt,
    )


def inspect_strip(strip, plates, height):
    notes = []
    stress = []
    reason = None
    for p in plates:
        links = [p.links[j] for j in strip.links]
        indices = np.unique([a[k] for a in links for k in ("start", "end")])
        gap = p.uncertainty[indices]
        secondary = p.other[indices]
        states = sorted(set(a["status"] for a in links))
        if any(
            state in ("insufficient", "foreshortened", "rejected") for state in states
        ):
            reason = "pose"
        elif secondary.min() < 0.35 or gap.max() > 0.032 * height:
            reason = "detector"
        stress.append(
            min(
                36.0,
                float(
                    max(
                        4.0,
                        0.45 * np.median(gap),
                        0.18 * max(a["gap_mm"] for a in links),
                    )
                ),
            )
        )
        notes.append(
            dict(
                capture=p.key,
                links=states,
                worst_repeat_mm=round(float(gap.max()), 2),
                min_visibility=round(float(secondary.min()), 3),
            )
        )
    detail = dict(placement=notes, stress_mm=stress)
    if reason:
        return dict(detail, status="rejected", reason=reason, coverage=0.0), None
    photo = [[], []]
    model = []
    visible, other, rendered = [], [], []
    for p in plates:
        g = grid(strip, p.joints, p.fit.scale, height)
        for i, q in enumerate(p.readings):
            photo[i].append(sample(q, g))
        xy = p.fit.pixels(body_points(p.pose.joints))
        target = grid(strip, xy, p.fit.scale, height)
        choice = np.array([False] + [name in strip.patches for name in p.pose.names])
        model.append(sample(p.skin, target, choice[p.screen.part]))
        visible.append(profiles.trace(strip, height, p.joints, p.fit.scale, p.obs[0]))
        try:
            test = profiles.trace(strip, height, p.obs[1], p.fit.scale, p.obs[0])
        except ValueError as exc:
            if str(exc) not in ("Folded segment", "Collapsed segment"):
                raise
            test = np.full_like(visible[-1], np.nan)
        other.append(test)
        rendered.append(
            profiles.trace(
                strip, height, xy, p.fit.scale, p.screen.hit >= 0, choice[p.screen.part]
            )
        )
    result, maps = compare(photo, model, stress)
    return (
        dict(result, **detail, widths=profiles.profiles(visible, other, rendered)),
        maps,
    )


def add(book, case, zone, result):
    gap = result["status"] != "measured"
    common = {
        k: v
        for k, v in result.items()
        if k not in ("turn_deg", "relief_mm", "whole_turn")
    }
    for name, unit, tol in [
        ("turn_deg", "°", 2.0),
        ("relief_mm", "mm", 1.3),
        ("whole_turn", "°", 3.0),
    ]:
        stats = result.get(name, {})
        if gap:
            state = result["status"]
            error = None
        elif name == "whole_turn":
            error = stats["error"]
            state = (
                "weak"
                if stats["repeat"] > 6
                else "failed" if error > 15.0 else "inspect"
            )
        else:
            state = stats["status"]
            error = stats["median_error"]
        book.add(
            case,
            zone,
            name,
            state,
            unit,
            error=error if state != "weak" else None,
            tolerance=tol,
            coverage=result["coverage"],
            details={**common, **stats},
        )


def draw_pair(action, bearing, name, plates, observations):
    from dataclasses import replace

    w, h = 258, 387
    names = [k for k in observations if observations[k][1] is not None]
    count = len(names)
    rows = max(2, count)
    canvas = Image.new("RGB", (4 * w + 50, 568 + rows * 122 + 51), BG)
    b = ImageDraw.Draw(canvas)
    label(
        b,
        (16, 10),
        f"{name}     /     {action.title()}      ·      {bearing.title()}",
        26,
        INK,
        True,
    )
    photos = [p.photo for p in plates]
    mesh = [
        clay(
            replace(p.screen, part=(p.screen.hit >= 0).astype("i")),
            1.0 / p.fit.scale,
            light=-31,
        )
        for p in plates
    ]
    for i, (tag, img) in enumerate(
        zip(
            ("Rest image", "Rest mesh", "Action image", "Action mesh"),
            [photos[0], mesh[0], photos[1], mesh[1]],
        )
    ):
        x = 15 + i * (w + 4)
        label(b, (x, 56), tag, 18, MUTED)
        canvas.paste(img.resize((w, h), Image.Resampling.LANCZOS), (x, 84))
    rejected = sum(r["status"] == "rejected" for r, m in observations.values())
    label(
        b,
        (16, 484),
        f"{count} charts with overlap   ·   {rejected} pose / detector exclusions   ·   {len(observations)-rejected-count} short of common support",
        17,
        MUTED,
    )
    for x, tag in [
        (16, "Body chart"),
        (223, "Turn   ·   image / mesh"),
        (464, "Relief   ·   image / mesh"),
        (732, "Median paired error"),
    ]:
        label(b, (x, 526), tag, 17, INK, True)
    if not count:
        label(
            b,
            (15, 590),
            "No eligible common rays. See the pose audit before drawing a conclusion.",
            20,
            AMBER,
        )
    for i, zone in enumerate(names):
        y = 563 + 122 * i
        row, pub = observations[zone]
        b.line([14, y - 6, 1064, y - 6], fill=(51, 62, 70))
        label(b, (16, y + 11), zone.replace("_", " ").title(), 18, INK, True)
        label(b, (16, y + 40), f"{row['coverage']:.0%} overlap", 16, MUTED)
        label(b, (16, y + 67), f"{row['area']/100:.1f} cm² grid", 16, MUTED)
        for j, key in enumerate(("normal", "depth")):
            for index, tag in enumerate(("observed", "mesh")):
                values = pub[key][tag]
                if key == "normal":
                    img = color(
                        chord(values),
                        pub["ok"],
                        [0.0, 7.0, 16.0, 32.0, 55.0],
                        [
                            (39, 53, 60),
                            (34, 80, 103),
                            (55, 167, 159),
                            (146, 215, 164),
                            (253, 204, 117),
                        ],
                    )
                else:
                    img = color(
                        values,
                        pub["ok"],
                        [-23.0, -10.0, 0.0, 10.0, 23.0],
                        [
                            (94, 164, 241),
                            (64, 100, 152),
                            (48, 55, 67),
                            (193, 120, 85),
                            (254, 190, 103),
                        ],
                    )
                x = (219, 473)[j] + index * 112
                # Both views use identical chart axes, normalised longitudinally.
                canvas.paste(
                    img.resize((105, 106), Image.Resampling.NEAREST), (x, y + 1)
                )
        for j, (key, unit) in enumerate([("turn_deg", "°"), ("relief_mm", " mm")]):
            stats = row[key]
            state = stats["status"]
            text = f"{stats['median_error']:.1f}{unit}   ·   {state.replace('_',' ')}"
            label(
                b,
                (732, y + 13 + 30 * j),
                text,
                17,
                PINK if state in ALERT else MUTED if state == "weak" else INK,
            )
        label(
            b,
            (732, y + 76),
            f"Whole chart tilt error    {row['whole_turn']['error']:.1f}°",
            15,
            MUTED,
        )
    y = canvas.height - 53
    label(
        b,
        (16, y),
        "Turn rises from dark to gold at 55°. Depth is relative to each chart’s tilt. Blue recedes, gold advances at ±23 mm.",
        16,
        MUTED,
    )
    label(
        b,
        (16, y + 23),
        "Weak signals are inconclusive. The pictures include an athletic suit. Shape errors there also include the garment.",
        16,
        MUTED,
    )
    return canvas


def run(
    master,
    label_name,
    placements,
    mode="master",
    level=1,
    views=None,
    states=("reach", "bend"),
    split="fit",
):
    start = monotonic()
    out = CACHE / valid(label_name)
    out.mkdir(exist_ok=False)
    obs = CACHE / valid(placements) / "placements.json"
    frozen = read(obs)
    if frozen["actor"] != SUBJECT.stem or frozen["split"] != split:
        raise ValueError("Check pose set")
    if len(set(states)) != len(states) or set(states) - {"reach", "bend"}:
        raise ValueError("Check performance")
    views = views or (
        ["check"] if split == "reserved" else ["front", "side", "turn", "back"]
    )
    if any((v == "check") != (split == "reserved") or v not in ANGLES for v in views):
        raise ValueError("Check camera partition")
    surface, sha = rig_data(master, level, mode)
    lib = ROOT / "pipeline/inspection"
    rules = contract(
        [
            Path(__file__),
            Path(__file__).with_name("pose101.py"),
            ROOT / "proof/100-cast/calipers.py",
        ]
        + [
            lib / (k + ".py")
            for k in (
                "body_pose",
                "charts",
                "profiles",
                "fragments",
                "projection",
                "score",
                "kinetics",
                "measure",
            )
        ]
    )
    tag = master if mode == "master" else master + "_" + mode
    book = Record(SUBJECT.stem, tag, sha, split, "body", rules)
    for view in views:

        def load(state):
            k = frozen["selected"][state + "/" + view]
            item = frozen["items"][k]
            if (
                item["state"] != state
                or item["bearing"] != view
                or held(k) != (split == "reserved")
            ):
                raise ValueError("Check image split and identity")
            status = fragments(k)
            if status != item["statistics"].get("intake"):
                raise ValueError("Check intake and re-run pose101 with a fresh label")
            if status["state"] != "clear":
                return k
            return camera_data(item, k, surface[state])

        rest = load("stand")
        for state in states:
            posed = load(state)
            rejected = [p for p in (rest, posed) if isinstance(p, str)]
            if rejected:
                case = book.case(
                    state,
                    view,
                    dict(poses=digest(obs), level=level, quarantine=rejected),
                    rejected="Reference held for review. Check disconnected content or background in "
                    + ", ".join(rejected),
                )
                book.add(case, "frame", "fragments", "rejected", "pixels", coverage=0.0)
                continue
            pair = [rest, posed]
            h = frozen["items"][rest.key]["statistics"]["height"]
            path = state + "_" + view + ".jpg"
            case = book.case(
                state,
                view,
                dict(
                    poses=digest(obs),
                    level=level,
                    frames=[FRAMES[s] for s in ("stand", state)],
                    receipts=[p.inputs for p in pair],
                ),
                photo=posed.key,
                plate=path,
            )
            grouped = {}
            for strip in strips():
                row, m = inspect_strip(strip, pair, h)
                profiles.record(
                    book,
                    case,
                    strip.name,
                    row.pop("widths", dict(status="rejected", coverage=0.0)),
                )
                add(book, case, strip.name, row)
                grouped[strip.name] = (row, m)
            book.cases[case]["chart_order"] = [
                name for name, (_, m) in grouped.items() if m is not None
            ]
            draw_pair(state, view, tag, pair, grouped).save(
                out / path, quality=95, subsampling=0
            )
            print(
                case,
                [
                    (k, round(row["coverage"], 2), row["turn_deg"]["status"])
                    for k, (row, m) in grouped.items()
                    if m is not None
                ],
                flush=True,
            )
            del posed, pair
    elapsed = round(monotonic() - start, 2)
    book.save(out, mode=mode, level=level, placements=placements, seconds=elapsed)
    print(tag, label_name, elapsed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_name")
    cli.add_argument("--placements", required=True)
    cli.add_argument("--split", choices=("fit", "reserved"), default="fit")
    cli.add_argument(
        "--mode", choices=("master", "linear", "raw", "dual", "bare"), default="master"
    )
    cli.add_argument("--views", nargs="+")
    cli.add_argument("--states", nargs="+", default=["reach", "bend"])
    cli.add_argument("--level", type=int, default=1)
    run(**vars(cli.parse_args()))
