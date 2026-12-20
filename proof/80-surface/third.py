"""Add one observation after a verified pair or longer sequence. Re-open the viewer bytes before scoring."""

from datetime import datetime, timezone
import numpy as np

from checkpoint import contribution, export, first_card
from front import CACHE, read, save
from inspect_pair import review
from locked import unpack
from method import freeze
from publish_review import attach
from publish_step import WEB
from record_pair import HERE, digest
from run_pair import decoded, load, measurement, prepare_cell
from stages import sequence, upsert
from depth.accumulate import extend
from depth.camera import Camera
from depth.occlusion import Shadow
from depth.registration import align
from depth.pose_support import refine
from depth.sensor_fit import calibrate
from depth.section import Portrait, Sensor, raster_camera
from depth.turn import complete
from low_view import eye_guard, calibration_data, check_first_hits

ORDER = ("front", "left45", "above", "right45", "left", "right", "rear", "left135", "right135", "below")
TITLES = {
    "above": "crown", "right45": "right ¾", "left": "left profile", "right": "right profile",
    "rear": "back", "left135": "left rear", "right135": "right rear", "below": "under jaw",
}
PROGRESS = {name: f"{number} of {len(ORDER)} views merged" for number, name in enumerate(ORDER, 1)}


def lens(data):
    if "aspect" in data:
        return Sensor(**data)
    return (Portrait if "center" in data else Camera)(**data)


def first_hits(f, camera, mesh, size, factor):
    q, t, _ = mesh
    coords = q if camera is f else camera.project(f.unproject(q))
    coords = coords * np.float32([factor, factor, 1])
    width, height = (np.array(size) - 1) * factor + 1
    hit, _, depth = raster_camera(camera, coords, t, width, height)
    return hit, depth


def compare(f, before, merged, views, count):
    """Preserve prior vertex bytes, triangles, visible triangle IDs and exact Z.

    A test on ID and Z alone could silently change vertex normal codes. An
    append-only test alone would allow an entire new layer in front.
    """
    for a, b in zip(before, merged, strict=True):
        if not np.array_equal(a, b[: len(a)]):
            raise ValueError("A later input changed earlier geometry or normals")
    q, t, _ = merged
    if np.any(t[len(before[1]):] < len(before[0])):
        raise ValueError("A new face changed the normal neighbourhood of a previous vertex")
    depth = Shadow(f, views[0][2].shape[::-1], q, t[:count])
    collisions = depth.test(q, t[len(before[1]) :])
    if collisions.any():
        raise ValueError("New surface crosses the continuous first observation")
    result = {"continuous": {"addedFaces": len(collisions), "intersections": 0}}
    for name, camera, domain in views:
        rows = {}
        for factor in (1, 2):
            size = domain.shape[::-1]
            a, za = first_hits(f, camera, before, size, factor)
            b, zb = first_hits(f, camera, merged, size, factor)
            c = int(np.sum(a != b))
            d = int(np.sum(za != zb))
            if c or d:
                raise ValueError(
                    f"{name} at {factor}x changed {c} visible faces and {d} depth samples"
                )
            rows["native" if factor == 1 else "includingMidpoints"] = dict(
                total=a.size, hits=int((a >= 0).sum()), differentFaces=c, differentDepth=d
            )
            del a, za, b, zb
        result[name] = rows
    return result


def checked_pair(s, base):
    first = first_card(base)
    pair = read(CACHE / (base + "-card.json"))
    checks = read(CACHE / (base + "-verified.json"))
    if (
        checks["key"] != pair["key"]
        or checks["prior"] != first["key"]
        or checks["lock"]["continuous"]["intersections"]
    ):
        raise ValueError("Unverified two-view input")
    cameras = read(CACHE / (base + "-paired.json"))
    if first["sheet"] != s.raw["inputs"]["sheet"] or first["sheet"] != cameras["sheet"]:
        raise ValueError("Mismatched first or second capture")
    f = lens(cameras["first"])
    c = lens(cameras["second"])
    for key, part, camera in (("front", "-front", f), ("left45", "", c)):
        row = read(CACHE / (base + part + "-report.json"))
        if (
            row["export"] != pair["key"]
            or row["source"] != s.raw["views"][key]["pack"]
            or row["camera"] != camera.record()
            or row["portrait"] != f.record()
        ):
            raise ValueError("Two-view comparison refers to another input or camera")
    return first, pair, f, c


def _verify_locks(check, names):
    """Missing tests, partial records or any changed pixel invalidate the parent."""
    if check["lock"]["continuous"]["intersections"]:
        raise ValueError("Front intersections")
    for name in names:
        for scale in ("native", "includingMidpoints"):
            row = check["lock"][name][scale]
            if row["differentFaces"] or row["differentDepth"] or not row["hits"]:
                raise ValueError("Previous projections changed")


def history(s, base, incoming):
    """Resolve the actual parent chain. Never take a camera from a different run."""
    if incoming == ORDER[2]:
        first, pair, f, c = checked_pair(s, base)
        return [first, pair], [f, c]
    if incoming not in ORDER[3:]:
        raise ValueError("Expected a new sensor in the merge sequence")
    card = read(CACHE / (base + "-card.json"))
    check = read(CACHE / (base + "-verified.json"))
    index = ORDER.index(incoming)
    if (
        card["sheet"] != s.raw["inputs"]["sheet"]
        or card["stage"] != index
        or card["used"] != list(ORDER[:index])
        or check["key"] != card["key"]
    ):
        raise ValueError("Wrong sensor sequence, parent or source")
    cards, cameras = history(s, check["base"], ORDER[index - 1])
    if check["stamp"] != cards[0]["key"] or check["prior"] != cards[-1]["key"]:
        raise ValueError("Broken export chain")
    _verify_locks(check, ORDER[: index - 1])
    for name, camera in zip(ORDER[: index - 1], cameras, strict=True):
        if camera.record() != card["cameras"][name]:
            raise ValueError("Parent optical frame changed")
    cameras.append(lens(card["cameras"][ORDER[index - 1]]))
    for name, camera in zip(ORDER[:index], cameras, strict=True):
        checked_report(s, base, card, camera, name, cameras[0])
    path = HERE / "transfer" / s.name / (s.variant + "-" + base + "-run.json")
    saved = read(path)
    if (
        saved["sequence"] != check
        or saved["source"] != read(CACHE / "source.json")
        or saved["sha256"] != digest(WEB / (card["key"] + ".bin"))
        or saved["method"] != digest(HERE / "transfer" / (base + "-method.json"))
    ):
        raise ValueError("Parent has changed since verification")
    return [*cards, card], cameras


def checked_report(s, tag, card, camera, name, first):
    part = "" if name == card["used"][-1] else "-" + name
    row = read(CACHE / (tag + part + "-report.json"))
    if (
        row["export"] != card["key"]
        or row["view"] != name
        or row["source"] != s.raw["views"][name]["pack"]
        or row["camera"] != camera.record()
        or row["portrait"] != first.record()
    ):
        raise ValueError("Comparison no longer matches the export")
    return row


def run(s, base, tag, incoming_key="above"):
    cards, cameras = history(s, base, incoming_key)
    first, parent, f = cards[0], cards[-1], cameras[0]
    prior_keys = ORDER[: len(cards)]
    if not (CACHE / s.name / (incoming_key + "-decoded.npz")).exists():
        load(s, incoming_key, build=True)
        prepare_cell(s, incoming_key)
    incoming = decoded(s, incoming_key)
    obs = measurement(s.native, incoming_key, s.raw, normals=True)
    mask = s.domain(incoming_key)[0]
    z = complete(incoming["z"], incoming["mask"], mask)
    with np.load(s.native / (incoming_key + ".npz")) as data:
        codes = (data["normal"].astype("f") - 127.5) / np.float32([-127.5, 127.5, 127.5])
    before = unpack(parent)
    world = s.fixture.span
    initial = s.camera(incoming_key)
    fit_z, fit_n = z, obs.normal
    guard = None
    if incoming_key == "below":
        # The low exposure can change expression even on a reviewed sheet.
        # Distinguish the sensor outline from the part allowed to update geometry.
        front_depth = decoded(s,"front")["z"]
        guard = eye_guard(s, f, front_depth)
        shield = guard.protected(initial, mask.shape)
        fit_z, fit_n = calibration_data(mask, z, obs.normal, shield)
    start, fit = align(f, before, initial, mask, fit_n, fit_z, world, debug=True)
    views = [
        (key, projector, s.domain(key)[0])
        for key, projector in zip(prior_keys, cameras, strict=True)
    ]
    if guard:
        shield |= guard.protected(start, mask.shape)
        fit_z, fit_n = calibration_data(mask, z, obs.normal, shield)
    cam, support = refine(f, before, views, start, mask, fit_n, fit_z, world)
    cam, sensor = calibrate(f, before, views, cam, mask, fit_n, fit_z, world)
    support_mask = mask
    if guard:
        import cv2
        shield |= guard.protected(cam, mask.shape)
        # One triangle footprint of clearance around every protected sample.
        support_mask = mask & ~cv2.dilate(shield.astype("uint8"), np.ones((3,3),"uint8")).astype(bool)
        fit_z, codes = calibration_data(mask, z, codes, shield)
    save(
        CACHE / (tag + "-pose.json"),
        dict(
            source=s.raw["views"][incoming_key]["pack"],
            initial=initial.record(),
            calibration=fit,
            support=support,
            sensor=sensor,
            camera=cam.record(),
            view=incoming_key,
            prior=parent["key"],
        ),
    )
    surface = extend(
        f,
        cam,
        before,
        views,
        support_mask,
        fit_z,
        codes,
        world,
        first["triangles"],
        tangents=True,
        reconcile=True,
        blend=0.055 * world,
        damp=0.6,
    )
    card = export(surface)
    del surface
    merged = unpack(card)
    if len(merged[1]) <= len(before[1]):
        raise ValueError("No compatible triangles in incoming observation")
    checks = compare(f, before, merged, views, first["triangles"])
    print("Previously accepted views", checks, flush=True)
    delta = contribution(f, cam, before, merged, mask)
    if guard:
        from depth.rays import digest as array_digest
        safety = check_first_hits(f, cam, before, merged, mask, shield)
        safety.update(eligible=int(support_mask.sum()), eligibilityHash=array_digest(support_mask))
        delta["eyeProtection"] = safety
    print(incoming_key, "coverage", delta, flush=True)
    if delta["lost"] or not delta["newlyCovered"]:
        raise ValueError("No valid coverage gain")
    del before
    # Score the first meshes under the very same incoming camera.
    for i, stage in enumerate(cards, 1):
        review(
            s,
            cam,
            unpack(stage),
            tag + "-step" + str(i),
            key=incoming_key,
            first=f,
            geo=True,
            base_count=stage.get("baseTriangles", first["triangles"]),
        )
    for number, (key, camera, _) in enumerate(views):
        review(
            s,
            camera,
            merged,
            tag + "-" + key,
            key=key,
            first=f,
            geo=True,
            base_count=cards[max(0, number - 1)]["triangles"],
        )
    review(s, cam, merged, tag, key=incoming_key, first=f, geo=True, base_count=parent["triangles"])
    stage = len(cards) + 1
    card.update(
        stage=stage,
        title=f"{stage} images · Add {TITLES[incoming_key]}",
        used=[*prior_keys, incoming_key],
        sheet=first["sheet"],
        description=f"The {TITLES[incoming_key]} view fills newly visible areas. Earlier views keep the same visible surface.",
        baseTriangles=parent["triangles"],
        changes={incoming_key: delta},
        frontFixed=checks["front"]["native"]["hits"],
        cameras={
            k: camera.record() for k, camera in zip(ORDER[:stage], [*cameras, cam], strict=True)
        },
    )
    save(CACHE / (tag + "-card.json"), card)
    save(
        CACHE / (tag + "-verified.json"),
        dict(
            key=card["key"],
            prior=parent["key"],
            stamp=first["key"],
            base=base,
            lock=checks,
            contribution=delta,
        ),
    )
    print("Verified", card["key"], flush=True)


def evidence(s, base, tag):
    """Archive each comparison in the incoming camera and every previous lock."""
    check = read(CACHE / (tag + "-verified.json"))
    card = read(CACHE / (tag + "-card.json"))
    key = card["used"][-1]
    cards, cameras = history(s, base, key)
    first, parent, f = cards[0], cards[-1], cameras[0]
    if (check["key"], check["prior"], check["stamp"], check["base"]) != (
        card["key"],
        parent["key"],
        first["key"],
        base,
    ) or card["used"] != list(ORDER[: len(cards) + 1]):
        raise ValueError("This result belongs to a different merge sequence")
    _verify_locks(check, card["used"][:-1])
    method = digest(HERE / "transfer" / (tag + "-method.json"))
    binary = digest(WEB / (card["key"] + ".bin"))
    if binary[:16] != card["key"]:
        raise ValueError("Surface changed after verification")
    record = dict(
        source=read(CACHE / "source.json"),
        method=method,
        sha256=binary,
        sequence=check,
        pose=read(CACHE / (tag + "-pose.json")),
        review={},
        before=[],
    )
    pose = record["pose"]
    if (
        pose["source"] != s.raw["views"][key]["pack"]
        or pose["view"] != key
        or pose["prior"] != parent["key"]
        or pose["camera"] != card["cameras"][key]
    ):
        raise ValueError("Mismatched calibration")
    for number, stage in enumerate(cards, 1):
        row = read(CACHE / (tag + "-step" + str(number) + "-report.json"))
        if (
            row["export"] != stage["key"]
            or row["view"] != key
            or row["portrait"] != f.record()
            or row["camera"] != pose["camera"]
            or row["source"] != pose["source"]
        ):
            raise ValueError("Previous stage scored in the wrong camera")
        record["before"].append(
            dict(
                step=number,
                export=stage["key"],
                **{k: v for k, v in row["rays"].items() if k not in ("focus", "steps")},
            )
        )
    for name, camera in zip(card["used"], [*cameras, lens(pose["camera"])], strict=True):
        if camera.record() != card["cameras"][name]:
            raise ValueError("Different camera in export")
        row = checked_report(s, tag, card, camera, name, f)
        record["review"][name] = dict(
            camera=row["camera"],
            source=row["source"],
            **{k: v for k, v in row["rays"].items() if k != "focus"},
        )
    folder = HERE / "transfer" / s.name
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / (s.variant + "-" + tag + "-run.json")
    if file.exists() and read(file) != record:
        raise ValueError("Use a new label to preserve a captured result")
    save(file, record)
    return method


def publish(s, base, tag):
    """Append only to the same sequence of verified exports visible in the viewer."""
    freeze(tag)
    method = evidence(s, base, tag)
    doc = read(WEB / "steps.json")
    views = read(WEB / "views.json")
    card = read(CACHE / (tag + "-card.json"))
    check = read(CACHE / (tag + "-verified.json"))
    key = card["used"][-1]
    cards, _ = history(s, base, key)
    if not doc["sheet"] == card["sheet"] == s.raw["inputs"]["sheet"]:
        raise ValueError("Another capture is showing")
    active = sequence(doc["steps"], card["sheet"])
    if [row["key"] for row in active[: len(cards)]] != [row["key"] for row in cards]:
        raise ValueError("Install the verified parent sequence before adding another view")
    for slot in ("center", "inverse_distance", "aspect"):
        views[key].pop(slot, None)
    views[key].update(card["cameras"][key])
    for step, prior in enumerate(active[: len(cards)], 1):
        for name in card["used"][:-1]:
            if prior["cameras"][name] != card["cameras"][name]:
                raise ValueError("Earlier optical frame changed")
        prior["cameras"][key] = card["cameras"][key]
        attach(s, views, prior, read(CACHE / (tag + "-step" + str(step) + "-report.json")))
    for name in card["used"]:
        part = "" if name == key else "-" + name
        attach(s, views, card, read(CACHE / (tag + part + "-report.json")))
        markers = views[name].get("marks", {})
        if check["prior"] in markers:
            markers[card["key"]] = markers[check["prior"]]
    card["solver"] = method
    card["sky"] = (WEB / (card["key"] + ".ao")).is_file()
    steps = upsert(doc["steps"], card)
    doc.update(
        steps=steps,
        current=PROGRESS[key],
        active=False,
        updated=datetime.now(timezone.utc).isoformat(),
    )
    for name, value in (("views", views), ("steps", doc)):
        tmp = WEB / ("next-" + name + ".json")
        save(tmp, value)
        tmp.replace(WEB / (name + ".json"))
    print("Live", card["key"], doc["current"])
