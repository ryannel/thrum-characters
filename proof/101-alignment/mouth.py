"""Identify the visible teeth, wet border, lining and tongue on the live geometry."""

from pathlib import Path
from time import monotonic
import argparse
import cv2
import numpy as np
from PIL import Image, ImageDraw
from cache100 import valid, read, ROOT, proof
from target import HOME, SUBJECT
from inspection.records import Record, contract, checksum, signature, ALERT
from inspection.visibility import infer, measure, add
from inspection.sam import stamp
from inspection import layers, oral_checks
from inspection.projection import draw
from registered import performance
from cast101 import sources
from plates import clay, label, BG, INK, AMBER, MINT, MUTED
from face_angles import bearings, observed
from rotation_set import name

HERE = Path(__file__).resolve().parent
LIB = ROOT / "pipeline/inspection"
CACHE = ROOT / ".cache/review101"
# Palette agrees with the private prototype labels. Gums and deep oral
# lining are displayed, but only the aggregate opening is scored there.
PALETTE = np.uint8(
    [
        [24, 33, 45],
        [216, 100, 91],
        [146, 67, 86],
        [235, 179, 93],
        [85, 87, 143],
        [166, 107, 149],
        [50, 208, 186],
        [245, 230, 190],
    ]
)
GROUPS = {
    "opening": (3, 4, 5, 6, 7),
    "enamel": (3, 7),
    "upper_teeth": (7,),
    "lower_teeth": (3,),
    "tongue": (6,),
    "lip_band": (1, 2),
}


def material_rows(pose):
    """Propagate signed ring coordinates through the actual modifier stack.

    This attribute lives only on the unsaved inspection copy. Verify that
    positions did not change. The vermilion and lining boundaries are
    approximate annotations on the canonical template.
    """
    from inspect_master import evaluated, bpy
    from lip_rings import BOOTH
    from conform import islands

    body = bpy.data.objects["Master"]
    key = "ReviewWetBorder"
    if key in body.data.attributes:
        raise ValueError("Check existing attribute")
    q, _, island = islands()
    if q.max() + 1 != len(body.data.vertices):
        raise ValueError("Unrecognised skin")
    weights = np.full(len(body.data.vertices), 12.0, dtype="f")
    weights[np.unique(q[island == 1])] = -1.0
    lower = np.zeros_like(weights)
    for patch in BOOTH:
        lower[patch] = np.arange(patch.shape[1]) - 12.0
        weights[patch] = np.arange(len(patch))[:, None]
    before = evaluated(1, False)
    attr = body.data.attributes.new(key, type="FLOAT", domain="POINT")
    attr.data.foreach_set("value", weights)
    crease = body.data.attributes.new(key + "Lower", type="FLOAT", domain="POINT")
    crease.data.foreach_set("value", lower)
    after = evaluated(1, False)
    if not np.allclose(before, after, rtol=0.0, atol=0.0002):
        raise ValueError("Inspection moved the surface")
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = body.evaluated_get(graph).data
    val = np.full(len(after), 12.0, dtype="f")
    mesh.attributes[key].data.foreach_get("value", val[: len(mesh.vertices)])
    row = np.zeros_like(val)
    mesh.attributes[key + "Lower"].data.foreach_get("value", row[: len(mesh.vertices)])
    return np.stack((val, row), 1)[pose.source_indices]


def label_mesh(screen, tri, band):
    part = screen.part
    row, lower = screen.sample(band, tri).transpose(2, 0, 1)
    ids = np.uint8([0, 0, 0, 0, 0, 7, 3, 6, 5])[part]
    ids[(part == 1) & (row < 7.5)] = 1
    ids[(part == 1) & (row < 7.5) & (lower > 0)] = 2
    ids[(part == 1) & (row < 2.0)] = 4
    return ids


def measured(source, entry, shot):
    key = "_".join((SUBJECT.stem.lower(), shot.action, shot.bearing))
    file = source / (valid(key) + ".npz")
    row = entry["results"][key]
    if (
        checksum(file) != row["hash"]
        or row["input"]["rgb"] != stamp(shot.rgb)
        or row["input"]["source"] != shot.source
    ):
        raise ValueError("Check registered mouth source")
    with np.load(file, allow_pickle=False) as f:
        prob = f["prob"]
    # Detached lip-coloured specks near a nostril are not an oral object.
    count, labels, stat, _ = cv2.connectedComponentsWithStats(
        (prob.mean(0).argmax(-1) > 0).astype("B")
    )
    if count < 2:
        raise ValueError("No visible lips in frame")
    select = labels == 1 + np.argmax(stat[1:, 4])
    support = cv2.dilate(select.astype("B"), np.ones((7, 7), "B"))
    support = (
        cv2.resize(support, shot.rgb.shape[:2][::-1], interpolation=cv2.INTER_NEAREST)
        > 0
    )
    return prob, support, row["hash"]


def sheet(shot, pose, screen, ids, prob, support, scores):
    w, h = 560, 373
    canvas = Image.new("RGB", (2 * w + 12, 2 * h + 269), BG)
    brush = ImageDraw.Draw(canvas)
    label(
        brush,
        (15, 13),
        f"{SUBJECT.stem}    /    {shot.action.upper()}     ·     {shot.bearing}",
        26,
        INK,
        True,
    )
    label(brush, (2 * w - 185, 18), pose.tag + "   ·   L" + str(pose.level), 18, MUTED)
    mean = prob.mean(0)
    candidate = cv2.resize(
        mean.argmax(-1).astype("B"), ids.shape[::-1], interpolation=cv2.INTER_NEAREST
    )
    candidate[~support] = 0
    # Dim when direct and mirrored classifications disagree.
    consensus = cv2.resize(
        (prob[0].argmax(-1) == prob[1].argmax(-1)).astype("B"),
        ids.shape[::-1],
        interpolation=cv2.INTER_NEAREST,
    )
    colours = PALETTE[candidate].copy()
    colours[consensus == 0] = np.uint8(colours[consensus == 0] * 0.47)
    painted = PALETTE[ids].copy()
    for i, (tag, cell) in enumerate(
        [
            ("Reference", Image.fromarray(shot.rgb)),
            ("Reopened mesh", clay(screen, shot.plane.step)),
            ("Image estimate    ·    dim where uncertain", Image.fromarray(colours)),
            ("Visible surfaces in the mesh", Image.fromarray(painted)),
        ]
    ):
        x = 4 + (i % 2) * (w + 4)
        y = 54 + (i // 2) * (h + 35)
        label(brush, (x + 9, y), tag, 18, MUTED)
        canvas.paste(cell.resize((w, h), Image.Resampling.LANCZOS), (x, y + 26))
    y = 2 * h + 128
    for i, (name, col) in enumerate(
        [
            ("Upper teeth", 7),
            ("Lower teeth", 3),
            ("Tongue", 6),
            ("Oral lining", 4),
            ("Lip band", 1),
        ]
    ):
        x = 16 + i * 222
        brush.rectangle(
            [x, y + 4, x + 14, y + 18], fill=tuple(int(c) for c in PALETTE[col])
        )
        label(brush, (x + 24, y + 1), name, 17, INK)
    for i, k in enumerate(("opening", "enamel", "tongue")):
        x = 17 + i * 369
        a = scores[k]
        d = a["details"]
        label(
            brush,
            (x, y + 39),
            k.capitalize() + "    /    " + a["status"].replace("_", " "),
            18,
            AMBER if a["status"] in ALERT else MUTED,
            True,
        )
        label(
            brush, (x, y + 67), f"{d['observed']:.0f}  →  {d['mesh']:.0f} mm²", 22, INK
        )
    label(
        brush,
        (16, y + 107),
        f"Projected area, image to mesh. One fixed lens. Registration residual {shot.residual:.2f} mm. No local alignment.",
        17,
        MUTED,
    )
    return canvas


def ray_panel(shot, rays):
    w, h = 560, 373
    canvas = Image.new("RGB", (2 * w + 12, h + 140), BG)
    brush = ImageDraw.Draw(canvas)
    codes = [
        ("visible", "Visible", (89, 210, 177)),
        ("blocked", "Occluded", (245, 163, 86)),
        ("displaced", "No surface on ray", (232, 100, 122)),
        ("ambiguous", "Within margin", (137, 150, 167)),
        ("excess", "Surplus", (95, 164, 241)),
    ]
    for j, key in enumerate(("enamel", "tongue")):
        r = rays[key]
        x = 4 + j * (w + 4)
        label(
            brush,
            (x + 9, 4),
            key.capitalize() + "    /    Strong image evidence",
            18,
            INK,
            True,
        )
        im = (shot.rgb * 0.27).astype("B")
        for field, title, color in codes:
            im[getattr(r, field)] = color
        canvas.paste(
            Image.fromarray(im).resize((w, h), Image.Resampling.LANCZOS), (x, 31)
        )
        s = r.stats
        line = f"{s['visible']:.0f} visible   ·   {s['blocked']:.0f} hidden   ·   {s['displaced']:.0f} absent   ·   {s['excess']:.0f} extra mm²"
        label(brush, (x + 9, h + 43), line, 17, INK)
    for (field, title, color), x in zip(codes, (14, 194, 391, 653, 928)):
        brush.rectangle([x, h + 88, x + 16, h + 104], fill=color)
        label(brush, (x + 24, h + 84), title, 18, INK)
    return canvas


def sensor_panel(shot, enamel, check, neutral, traces):
    w, h = 540, 360
    lower = 424 if neutral is not None else 0
    im = Image.new("RGB", (2 * w + 32, h + 146 + lower), BG)
    brush = ImageDraw.Draw(im)
    label(
        brush,
        (12, 10),
        f"{SUBJECT.stem}    /    {shot.action.upper()}   ·   {shot.bearing}     /     Source check",
        23,
        INK,
        True,
    )

    def cell(col, row, info, pic):
        x = 10 + col * (w + 12)
        y = 53 + row * 427
        label(brush, (x + 4, y), info, 17, INK)
        im.paste(
            Image.fromarray(pic).resize((w, h), Image.Resampling.LANCZOS), (x, y + 27)
        )

    rgb = shot.rgb
    cell(0, 0, "Reference", rgb)
    pic = (rgb * 0.73).astype("B")
    for mask, c in [(enamel, MINT), (check.evidence, (234, 218, 122))]:
        paths, _ = cv2.findContours(
            mask.astype("B"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        cv2.drawContours(pic, paths, -1, c, 2)
    pic[check.missed] = [247, 88, 103]
    cell(
        1, 0, "Green    classifier       Yellow    colour cue       Red    missed", pic
    )
    stats = check.stats
    note = f"Possible enamel outside labels    {stats['missed_mm2']:.1f} mm²      /      {check.status}     ·     The colour cue can flag a miss. It cannot certify absence."
    label(brush, (14, 449), note, 16, AMBER if check.status == "failed" else MUTED)
    if neutral is not None:
        for i, (tag, photo) in enumerate([("Neutral", neutral), ("Action", rgb)]):
            pic = photo.copy()
            for j, c in [(i, MINT), (i + 2, AMBER)]:
                x = traces[j]
                u = np.flatnonzero(np.isfinite(x))
                ix = np.round(x[u]).astype(int)
                if shot.profile < 0:
                    ix = pic.shape[1] - 1 - ix
                for d in (-1, 0, 1):
                    pic[u, (ix + d).clip(0, pic.shape[1] - 1)] = c
            cell(
                i,
                1,
                tag + "      /     Green    image       Orange    reopened mesh",
                pic,
            )
        label(
            brush,
            (14, 877),
            "The outline includes any visible teeth. Compare the change across poses as well as the absolute alignment.",
            17,
            MUTED,
        )
    return im


def append_panel(canvas, panel):
    result = Image.new("RGB", (canvas.width, canvas.height + panel.height), BG)
    result.paste(canvas)
    result.paste(panel, (0, canvas.height))
    return result


def run(
    master,
    label_name,
    source,
    actions,
    views=None,
    split="fit",
    level=1,
    records="angles",
):
    started = monotonic()
    out = CACHE / valid(label_name)
    out.mkdir(exist_ok=False)
    root = CACHE / valid(source)
    entry = read(root / "probes.json")
    if checksum(CACHE / valid(entry["model"]) / "receipt.json") != entry["calibration"]:
        raise ValueError("Unknown observation method")
    if entry["actor"] != SUBJECT.stem.lower():
        raise ValueError("Actor mismatch")
    held = split == "reserved"
    rules = contract(
        [
            Path(__file__),
            HERE / "registered.py",
            HERE / "cast101.py",
            ROOT / "pipeline/harness/silhouette_motion.py",
        ]
        + [
            LIB / (k + ".py")
            for k in ("projection", "plane", "visibility", "layers", "oral_checks")
        ]
    )
    current = None
    for action, pose in performance(master, actions, level):
        if current is None:
            current = Record(SUBJECT.stem, master, pose.sha, split, "mouth", rules)
            band = material_rows(pose)
        remaining = list(bearings(action, views, held))
        if not remaining:
            raise ValueError(f"No {split} bearing for {action}")
        for shot in sources([action], records, reserve=held, angles=views):
            n = shot.bearing
            prob, support, sha = measured(root, entry, shot)
            camera = dict(
                R=shot.camera.R.tolist(),
                pitch=float(shot.plane.pitch),
                step=shot.plane.step,
                center=shot.plane.center.tolist(),
            )
            row = observed(records, action, [n], check=held)[n]
            case = current.case(
                action,
                n,
                dict(
                    image=shot.source,
                    neutral=row["parent"],
                    registration=signature(row["warp"]),
                    evidence=sha,
                    calibration=entry["calibration"],
                    camera=camera,
                    level=level,
                ),
                residual_mm=round(shot.residual, 4),
                recipe=signature(pose.recipe),
                detail=action + "_" + n + "_check.jpg",
                plate=action + "_" + n + ".jpg",
            )
            screen = draw(shot.camera, shot.plane, pose.action, pose.tri, pose.part)
            ids = label_mesh(screen, pose.tri, band)
            scores = {}
            rays = {}
            footprint = layers.footprints(
                shot.camera,
                shot.plane,
                pose.action,
                pose.tri,
                pose.part,
                dict(enamel=(5, 6), tongue=(7,), upper_teeth=(5,), lower_teeth=(6,)),
            )
            targets = {
                k: infer(prob, group, ids.shape, support) for k, group in GROUPS.items()
            }
            enamel = targets["enamel"].likely
            check = oral_checks.challenge(
                shot.rgb, shot.plane.step, targets["opening"].possible, enamel
            )
            oral_checks.log_source(current, case, check)
            neutral = traces = None
            if shot.profile:
                neutral = shot.plane.photo(np.array(proof(row["ref"])), np.eye(2, 3))
                original = draw(
                    shot.camera, shot.plane, pose.neutral, pose.tri, pose.part
                )
                try:
                    traces = oral_checks.profile_traces(
                        neutral,
                        shot.rgb,
                        original.hit >= 0,
                        screen.hit >= 0,
                        shot.profile,
                    )
                except ValueError as exc:
                    traces = np.full((4, ids.shape[0]), np.nan)
                    current.cases[case]["profile_warning"] = str(exc)
                oral_checks.log_profile(
                    current,
                    case,
                    traces,
                    shot.anchor[1],
                    shot.plane.step,
                    shot.residual,
                )
            sensor_panel(shot, enamel, check, neutral, traces).save(
                out / current.cases[case]["detail"], quality=95, subsampling=0
            )
            for zone, group in GROUPS.items():
                target = targets[zone]
                candidate = np.isin(ids, group)
                result = measure(
                    target,
                    candidate,
                    shot.plane.step,
                    uncertainty=max(0.3, shot.residual),
                )
                if check.status == "failed" and zone in (
                    "enamel",
                    "lower_teeth",
                    "upper_teeth",
                ):
                    result.update(status="weak", error=None)
                    result["details"]["source_conflict"] = True
                scores[zone] = result
                add(current, case, zone, result)
                if zone in footprint:
                    rays[zone] = layers.partition(
                        target,
                        candidate,
                        footprint[zone],
                        screen.part,
                        shot.plane.step,
                        max(0.3, shot.residual),
                    )
                    layers.record(
                        current,
                        case,
                        zone,
                        rays[zone],
                        target,
                        veto=result["details"].get("source_conflict", False),
                    )
            append_panel(
                sheet(shot, pose, screen, ids, prob, support, scores),
                ray_panel(shot, rays),
            ).save(out / (action + "_" + n + ".jpg"), quality=94, subsampling=0)
            remaining.remove(n)
            print(
                case,
                [
                    (
                        k,
                        r["status"],
                        round(r["details"]["observed"]),
                        round(r["details"]["mesh"]),
                    )
                    for k, r in scores.items()
                    if k in ("opening", "enamel", "tongue")
                ],
                flush=True,
            )
        for n in remaining:
            row = read(
                HOME
                / records
                / ("reserve" if held else "training")
                / (name(action, n) + ".json")
            )
            case = current.case(
                action,
                n,
                dict(source=row["sha"], rejected=row["rejected"]),
                rejected=row["rejected"],
            )
            current.add(case, "registration", "camera", "rejected", "mm", coverage=0.0)
    elapsed = round(monotonic() - started, 2)
    current.save(out, level=level, seconds=elapsed, source=source)
    print(master, len(current.cases), elapsed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_name")
    cli.add_argument("--source", default="headoral2")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument(
        "--actions", nargs="+", default=["smile", "aa", "ee", "labial", "oo", "bite"]
    )
    cli.add_argument("--views", nargs="+")
    cli.add_argument("--records", default="angles")
    cli.add_argument("--split", choices=("fit", "reserved"), default="fit")
    run(**vars(cli.parse_args()))
