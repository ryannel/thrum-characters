"""Audit an existing crown build in memory, never save a changed master.

Record the exact label assigned to each observed patch when *only* the
camera estimate changes. Trace actual constraints, not just label names,
through a replay and predeclared leave-group-out interventions.
"""

import argparse
from dataclasses import replace
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from archive101 import CACHE
from target import read, write, HOME, SUBJECT
from cache100 import valid
from profile_check import adjusted, lenses
from registered import performance
from crown_sculpt import samples
from tooth_address import readings, fingerprint
from harness.dental_surface import Arch, Target, fit, Protected
from inspection.crown_address import screen, identify, corroborate, name
from inspection.records import checksum
from inspection.tooth_junctions import ordered
from studio import font
from plates import label, INK, MINT, BG, MUTED, AMBER
import cv2


def address(cases, manifest, alternates):
    db = {a: {} for a in alternates}
    actions = sorted(set(t[0].action for t in cases.values()))
    for act, pose in performance(manifest["prior"], actions, 1):
        if pose.sha != manifest["prior_sha"]:
            raise ValueError("Check prior")
        for case, (s, g, m) in cases.items():
            if act != s.action:
                continue
            base = manifest["frames"][case]
            if base["source"] != s.source or base["stamp"] != fingerprint(m):
                raise ValueError("Source changed")
            for tag, cal in alternates.items():
                c = adjusted(s, cal, manifest["records"])
                h = identify(
                    m,
                    screen(c, pose, "crowns"),
                    screen(c, pose),
                    s.plane.step,
                    s.profile,
                )
                if base["chroma"] == "failed":
                    for entry in h:
                        entry["disputed"].append("chroma")
                yaw = float(
                    Rotation.from_matrix(c.camera.R).as_euler("YXZ", degrees=True)[0]
                )
                db[tag][case] = dict(base, assignments=h, yaw=yaw)
    for tag, d in db.items():
        corroborate(d.values())
        if tag == "recorded" and any(
            w["assignments"] != manifest["frames"][case]["assignments"]
            for case, w in d.items()
        ):
            raise ValueError("Did not reproduce archived labels")
    return db


def wanted(s, g, parts, entry, info):
    ids = {
        a["number"]: parts[a["index"]]
        for a in entry["assignments"]
        if not a["disputed"]
    }
    return Target.gather(
        s, g, ids, entry, outline=info["outline"], span=info.get("span", 0.0)
    )


def observe(case, src, db, alternates, info):
    s, g, m = src[case]
    rows = {k: dict(index=k, arch=p.arch) for k, p in enumerate(m)}
    for k, r in rows.items():
        r["overlap"] = {
            a: float((m[k].likely & g[a].likely).sum() / m[k].likely.sum())
            for a in ("upper_teeth", "lower_teeth")
        }
        r["models"] = {}
    t = None
    for tag, cal in alternates.items():
        entry = db[tag][case]
        c = adjusted(s, cal)
        target = wanted(c, g, m, entry, info)
        if tag == "recorded":
            t = target
        keys = [] if target is None else [j for j, _, _ in target.patches]
        for j, r in rows.items():
            z = next((x for x in entry["assignments"] if x["index"] == j), None)
            r["models"][tag] = (
                dict(z, used=z["number"] in keys and not z["disputed"])
                if z
                else dict(used=False, number=None, disputed=["absent"])
            )
    mark = s.marks[13] if s.marks is not None else None
    _, proposed = ordered(m, s.plane.step, s.profile, mark)
    for j, r in rows.items():
        models = list(r["models"].values())
        r["unstable"] = len({a["number"] for a in models}) > 1
        r["used"] = models[0]["used"]
        if j in proposed:
            r["ordinal"] = int(proposed[j])
    return list(rows.values()), t


def picture(out, src, db, entries):
    """Report instability without suggesting an alternative identification."""
    group = [
        case
        for case in entries
        if any(r["unstable"] and r["used"] for r in entries[case])
        and src[case][0].profile
    ]
    if not group:
        return
    tags = list(db)
    canvas = Image.new("RGB", (356 * len(tags) + 14, 75 + len(group) * 221), BG)
    b = ImageDraw.Draw(canvas)
    label(
        b,
        (12, 10),
        "Same image and mesh    /    changes from the camera only",
        22,
        INK,
        True,
    )
    label(
        b,
        (12, 41),
        "Green entered the fit.  Orange indicates a rejected match.",
        17,
        MUTED,
    )
    for i, case in enumerate(group):
        s, g, m = src[case]
        active = [r for r in entries[case] if r["unstable"] and r["used"]]
        y, x = np.where(np.any([m[r["index"]].likely for r in active], axis=0))
        mid = np.clip([np.median(x), np.median(y)], [156, 80], [444, 320])
        x, y = np.rint(mid).astype(int)
        for k, tag in enumerate(tags):
            cell = Image.fromarray(s.rgb).resize((1200, 800), Image.Resampling.LANCZOS)
            d = ImageDraw.Draw(cell)
            for a in active:
                patch = m[a["index"]].likely
                ys, xs = np.where(patch)
                entry = a["models"][tag]
                ident = entry["number"]
                desc = (name(ident) if ident is not None else "") + (
                    "" if entry["used"] else "?"
                )
                col = MINT if entry["used"] else AMBER
                for c in cv2.findContours(
                    patch.astype("B"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                )[0]:
                    d.line((2 * c.reshape(-1, 2)).ravel().tolist(), fill=col, width=3)
                cx, cy = int(np.median(xs) * 2), int(np.median(ys) * 2)
                d.rounded_rectangle(
                    (cx - 29, cy - 16, cx + 29, cy + 16), radius=6, fill=BG
                )
                d.text((cx, cy), desc, fill=col, font=font(20, True), anchor="mm")
            cx, cy = 8 + 356 * k, 75 + i * 221
            yaw = abs(db[tag][case]["yaw"])
            label(b, (cx, cy), case.replace("_", " / ") + f"    {yaw:.1f}°", 16, INK)
            canvas.paste(
                cell.crop((2 * x - 300, 2 * y - 157, 2 * x + 300, 2 * y + 157)).resize(
                    (352, 184), Image.Resampling.LANCZOS
                ),
                (cx, cy + 26),
            )
    canvas.save(out / "identity.jpg", quality=97, subsampling=0)


def trace(targets, entries, poses, arc):
    changed = {}
    base = np.zeros_like(arc.rest)
    for case, t in targets.items():
        if t is None:
            continue
        pos = poses[t.shot.action]
        full = t.rows(arc, pos, base)
        if full is None:
            continue
        A, y = full
        for row in entries[case]:
            if not row["used"]:
                continue
            key = row["models"]["recorded"]["number"]
            ablated = replace(t, patches=[v for v in t.patches if v[0] != key])
            test = ablated.rows(arc, pos, base)
            force = A.T @ y
            n = len(y)
            if test:
                B, v = test
                force -= B.T @ v
                n -= len(v)
            row.update(initial_rows=n, initial_gradient=float(np.linalg.norm(force)))
            if row["unstable"]:
                changed.setdefault(case, []).append(key)
    return changed


def stats(arc, d):
    result = {}
    for i in np.setdiff1d(np.unique(arc.slots), [0]):
        ids = np.unique(arc.tri[arc.slots == i])
        v = d[ids]
        result[name(i)] = dict(
            mean=v.mean(0).tolist(), peak=float(np.linalg.norm(v, axis=1).max())
        )
    return dict(
        teeth=result,
        peak_mm=float(np.linalg.norm(d, axis=1).max()),
        rms_mm=float(np.linalg.norm(d) / len(d) ** 0.5),
    )


def ablation_view(out, src, poses, arc, d, tag):
    """Render the tested open-mouth states, without saving a trial asset."""
    from windows import frame

    groups = [
        (key, t[0])
        for key, t in src.items()
        if t[0].action in ("smile", "bite") and t[0].profile
    ]
    board = Image.new("RGB", (958, 33 + 180 * len(groups)), BG)
    b = ImageDraw.Draw(board)
    label(b, (9, 3), "Photograph", 18, INK, True)
    label(b, (328, 3), "Recorded camera", 18, INK, True)
    label(b, (640, 3), "Reverse light", 18, INK, True)
    for i, (case, s) in enumerate(groups):
        pose = poses[s.action]
        q = arc.deform(pose, d)
        cells = [Image.fromarray(s.rgb)]
        for light in [-50.0, 50.0]:
            cells.append(frame(s.plane, s.camera, q, pose.tri, pose.part, light))
        pos = i * 180 + 32
        label(b, (9, pos), case + "   /   " + tag, 15, MUTED)
        for j, c in enumerate(cells):
            board.paste(
                c.crop((73, 94, 527, 308)).resize((310, 146), Image.Resampling.LANCZOS),
                (9 + j * 316, pos + 24),
            )
    board.save(out / (tag + ".jpg"), quality=97, subsampling=0)


def lower_jaw(out, master, probe, src, seed, variants):
    from pose_seed import Capture, plates
    from harness.tooth_window import estimate

    seed_file = CACHE / valid(seed) / "initial.json"
    provenance = read(seed_file)
    if provenance["master"] != master:
        raise ValueError("Check seed")
    case, i = probe
    s, g, parts = src[case]
    m = parts[i].likely
    cap = Capture(master, incisors=True)
    upper = cap.part[np.isin(cap.part, [5, 6, 8])] == 5
    prior = provenance["actions"][s.action]["cases"]["live"]["controls"].get(
        "jawOpen", 0.0
    )
    imgs = list(plates(s.action))
    data = {}
    for variant, cal in variants.items():
        log = {}
        for tag in ("intact", "ablated"):
            shots = []
            for shot, p, _ in imgs:
                if shot.bearing == s.bearing:
                    a = p["lower_teeth"]
                    if shot.source != s.source or not np.array_equal(
                        a.likely, g["lower_teeth"].likely
                    ):
                        raise ValueError("Different capture")
                    if tag == "ablated":
                        # Freeze the original split-reliability weight.
                        p = dict(
                            p,
                            lower_teeth=replace(
                                a,
                                likely=a.likely & ~m,
                                core=a.core & ~m,
                                possible=a.possible & ~m,
                            ),
                        )
                shots.append((adjusted(shot, cal), p))
            j = cap.jaw.estimate(shots, prior)
            jj = estimate(shots, cap.jaw, upper, j)
            log[tag] = dict(
                prior=prior,
                area=j["jaw"],
                incisor=jj["jaw"],
                view=j["views"][s.bearing],
            )
        data[variant] = log
    write(
        out / "jaw.json",
        dict(seed=seed, stamp=checksum(seed_file), probe=probe, estimates=data),
    )


def audit(out, info, poses, arc, targets, changed, src, master, probe):
    # Fix all other observations including aggregate enamel and the exact
    # state constraints used in the original solve.
    prior = info["parent"]
    recipe = read(HOME / prior / "recipes.json")
    clips = samples(prior, poses["aa"], recipe)
    states = dict(rest=poses["aa"].neutral, **{k: p.action for k, p in poses.items()})
    states.update({k: clips[k] for k in info["contact_frames"] if k not in states})
    if set(states) != set(info["contact_frames"]):
        raise ValueError("Check pose constraints")
    check = dict(performance(master, ["aa"], 0))["aa"]
    q = poses["aa"]
    if not np.array_equal(q.source_indices, check.source_indices) or not np.array_equal(
        q.tri, check.tri
    ):
        raise ValueError("Topology changed")
    real = check.neutral[arc.idx] - arc.rest
    result = {}
    operations = ["replay", "profile_smile", "profile_all"]
    if probe:
        operations.append("suspect_lower")
    for tag in operations:
        cases = []
        for case, t in targets.items():
            if t is None:
                continue
            skip = []
            if tag == "profile_all" or (
                tag == "profile_smile" and t.shot.action == "smile"
            ):
                if t.shot.profile:
                    skip = changed.get(case, [])
            patches = [v for v in t.patches if v[0] not in skip]
            # This is an explicitly localized *diagnostic* counterfactual.
            # Do not feed the edited evidence to production.
            if tag == "suspect_lower" and case == probe[0]:
                marked = src[case][2][probe[1]]
                if marked.arch != 6 or 20 not in [key for key, _, _ in patches]:
                    raise ValueError("Check suspect")
                patches = [
                    (key, m & ~marked.likely if key == 20 else m, w)
                    for key, m, w in patches
                ]
            if patches:
                cases.append(replace(t, patches=patches))
        tick = monotonic()
        d, hist = fit(arc, poses, cases, states, **info["opts"])
        guard = Protected(arc, poses["aa"])
        try:
            cuts, _ = guard.cuts(clips, d)
        finally:
            guard.close()
        if tag == "replay":
            original = d
            if np.max(abs(real - d)) > 0.003:
                raise ValueError("Replay does not match the saved sculpt")
        ablation_view(out, src, poses, arc, d, tag)
        delta = stats(arc, d - original)
        print(
            tag,
            "peak",
            delta["peak_mm"],
            "rms",
            delta["rms_mm"],
            "misses",
            len(cuts),
            flush=True,
        )
        result[tag] = dict(
            change=delta,
            vs_saved=stats(arc, d - real),
            contacts=cuts,
            seconds=round(monotonic() - tick, 2),
            history=hist,
        )
        write(out / (tag + ".json"), result[tag])
    return result


def run(
    master,
    tag,
    alternatives=("precam2", "fixedcam1"),
    refit=False,
    probe=None,
    seed=None,
):
    tick = monotonic()
    out = CACHE / valid(tag)
    out.mkdir()
    manifest = read(HOME / valid(master) / "master.json")
    info = manifest["dental_surface"]
    label_in = info["slots"]
    file = CACHE / valid(label_in) / "slots.json"
    if checksum(file) != info["slot_file"] or manifest["sha256"] != checksum(
        HOME / master / SUBJECT.blend
    ):
        raise ValueError("Stale master")
    book = read(file)
    cfg, _, src = readings(book["capture"])
    if (
        book["split"] != "fit"
        or cfg["split"] != "fit"
        or book["prior"] != info["parent"]
        or book["prior_sha"] != info["prior"]
        or book["source"] != checksum(CACHE / book["capture"] / "capture.json")
    ):
        raise ValueError("Stale inputs")
    previous = {k: src[k] for k in book["frames"]}
    if probe:
        case, i = probe
        i = int(i)
        if (
            not refit
            or case not in previous
            or not 0 <= i < len(previous[case][2])
            or previous[case][2][i].arch != 6
        ):
            raise ValueError("Select an observed lower patch and use --refit")
        probe = case, i
    if seed and not probe:
        raise ValueError("Specify a lower patch for jaw ablation")
    alternates = dict(
        recorded={}, **{k: lenses(k, book["records"]) for k in alternatives}
    )
    db = address(previous, book, alternates)
    entries, targets = {}, {}
    for case in previous:
        entries[case], targets[case] = observe(case, previous, db, alternates, info)
    if probe and (targets[probe[0]] is None or entries[probe[0]][probe[1]]["used"]):
        raise ValueError("Test an unassigned patch in a measured aggregate")
    picture(out, previous, db, entries)
    poses = dict(
        performance(
            book["prior"],
            list(read(HOME / book["prior"] / "recipes.json")["actions"]),
            0,
        )
    )
    arc = Arch.from_open(poses["aa"])
    changed = trace(targets, entries, poses, arc)
    print("changed", changed, "seconds", round(monotonic() - tick, 1), flush=True)
    write(
        out / "labels.json",
        dict(
            version=1,
            master=master,
            master_sha=manifest["sha256"],
            slots=label_in,
            stamp=checksum(file),
            probe=probe,
            alternatives={k: checksum(CACHE / k / "trial.json") for k in alternatives},
            entries=entries,
            changed=changed,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    if refit:
        audit(out, info, poses, arc, targets, changed, previous, master, probe)
        if seed:
            lower_jaw(out, master, probe, previous, seed, alternates)
    print("total", round(monotonic() - tick, 1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("tag")
    cli.add_argument("--alternatives", nargs="+", default=["precam2", "fixedcam1"])
    cli.add_argument("--refit", action="store_true")
    cli.add_argument("--probe", nargs=2, metavar=("CASE", "LOWER_PATCH"))
    cli.add_argument("--seed")
    run(**vars(cli.parse_args()))
