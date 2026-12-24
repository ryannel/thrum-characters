"""Audit an existing solve and localize blockers without changing any input."""

from pathlib import Path
import argparse
import shutil
from time import monotonic
from math import hypot
from archive101 import CACHE
from target import read, HOME, SUBJECT
from cache100 import verify, valid
from face_angles import observed
from tooth_address import readings, fingerprint
from source_geometry import ACTS
from inspection.crown_address import name
from inspection.evidence_gate import identities, decision, rigid_comparison
from inspection.records import Record, checksum, contract
import inspection.evidence_gate
import source_plates
from harness.dental_surface import Target
import harness.dental_surface
from history import register


def check(file, digest):
    if file.is_symlink() or checksum(file) != digest:
        raise ValueError(f"Stale {file.name}")
    return read(file)


def load(network, trace, controls):
    if len(set(controls)) != 2:
        raise ValueError("Compare two independent camera runs")
    p = CACHE / valid(network) / "network.json"
    net = read(p)
    skull = check(CACHE / valid(net["skull"]) / "pairs.json", net["registration"])
    records = valid(net["records"])
    if skull["records"] != records or skull["version"] != 2 or net["version"] != 1:
        raise ValueError("Check calibration records")
    check(HOME / records / "cameras.json", skull["cameras"])
    for row in skull["pairs"].values():
        probes = (
            row["tests"].values()
            if "tests" in row
            else [row["rest_to_action"], row["front_to_action"]]
        )
        for test in probes:
            for field in ("fixed", "live"):
                if verify(test[field])["sha"] != test[field + "_sha"]:
                    raise ValueError("Exposure changed")
    tr = CACHE / valid(trace)
    labels = read(tr / "labels.json")
    book = check(CACHE / valid(labels["slots"]) / "slots.json", labels["stamp"])
    master = HOME / valid(labels["master"])
    origin = read(master / "master.json")
    if (
        origin["sha256"] != labels["master_sha"]
        or checksum(master / SUBJECT.blend) != labels["master_sha"]
        or origin["dental_surface"]["slot_file"] != labels["stamp"]
    ):
        raise ValueError("Different build")
    if (
        book["source"] != net["source"]
        or book["capture"] != net["capture"]
        or book["records"] != records
        or book["split"] != "fit"
    ):
        raise ValueError("Different measurements")
    check(CACHE / valid(net["capture"]) / "capture.json", net["source"])
    cfg, _, src = readings(net["capture"])
    if (
        cfg["split"] != "fit"
        or cfg["records"] != records
        or labels["entries"].keys() != book["frames"].keys()
    ):
        raise ValueError("Different label coverage")
    for case, rows in labels["entries"].items():
        shot, _, masks = src[case]
        frame = book["frames"][case]
        if (
            frame["stamp"] != fingerprint(masks)
            or frame["source"] != shot.source
            or len(rows) != len(masks)
            or [r["index"] for r in rows] != list(range(len(masks)))
        ):
            raise ValueError("Unknown segment")
        for r in frame["assignments"]:
            if any(
                rows[r["index"]]["models"]["recorded"][k] != v for k, v in r.items()
            ):
                raise ValueError("Original assignment changed")
        if case in net["photos"]:
            photo = net["photos"][case]
            if photo["stamp"] != frame["stamp"] or photo["source"] != frame["source"]:
                raise ValueError("Segment changed")
    for key, digest in labels["alternatives"].items():
        check(CACHE / valid(key) / "trial.json", digest)
        if net["outcomes"][key]["camera"] != digest:
            raise ValueError("Trial changed")
    if net["outcomes"]["recorded"]["camera"] != skull["cameras"]:
        raise ValueError("Different original cameras")
    controls_by_lens = {}
    for folder in controls:
        root = CACHE / valid(folder)
        ctrl = read(root / "control.json")
        lens = ctrl["trial"]
        if (
            ctrl["version"] != 2
            or ctrl["network"] != network
            or ctrl["source"] != checksum(p)
            or ctrl["trial_hash"] != net["outcomes"][lens]["camera"]
        ):
            raise ValueError("Mismatched control")
        for model, digest in (
            (labels["master"], labels["master_sha"]),
            (book["prior"], book["prior_sha"]),
        ):
            if checksum(HOME / valid(model) / SUBJECT.blend) != digest or any(
                ctrl["data"][model][a]["master"] != digest for a in ACTS
            ):
                raise ValueError("Control build changed")
        controls_by_lens[lens] = (root, ctrl)
    if (
        "recorded" not in controls_by_lens
        or len(controls_by_lens) != 2
        or (controls_by_lens.keys() - {"recorded"}) - labels["alternatives"].keys()
    ):
        raise ValueError("Missing original or camera probe")
    actors = {cfg["cases"][case]["info"]["actor"] for case in src}
    if len(actors) != 1:
        raise ValueError("Mixed actors")
    return net, skull, labels, book, src, controls_by_lens, actors.pop()


def event(stage, reason, result="checked", active=True):
    return dict(stage=stage, result=result, reason=reason, in_scope=active)


def label_rows(log, key, entries, alternatives, trial, shot, frame):
    for row in entries:
        trace = identities(row, list(alternatives))
        old = trace["numbers"]["recorded"]
        if row["models"]["recorded"]["disputed"]:
            continue
        reason = Target.exclusion(shot, old, frame)
        if bool(reason) == trace["used"]:
            raise ValueError("Contradictory solver admission")
        if reason:
            log.add(
                key,
                name(old),
                "unused_label",
                "skipped",
                "",
                error=None,
                coverage=0,
                attribution=event("selection", reason, "unknown", False),
                details=dict(
                    index=row["index"], reason=reason, material="individual only"
                ),
            )
            continue
        choice = trace["numbers"][trial]
        zone = name(old)
        issue = trace["cause"] != "stable"
        state = "failed" if issue else "check"
        flags = event("association", trace["cause"], "hold" if issue else "checked")
        # These concern dependence across all tested cameras, not just
        # the currently displayed hypothesis.
        notes = dict(
            labels={k: name(v) if v else "absent" for k, v in trace["numbers"].items()},
            rejected=trace["rejected"],
            initial_rows=row["initial_rows"],
            gradient=row["initial_gradient"],
            index=row["index"],
            cause=trace["cause"],
        )
        log.add(
            key,
            zone,
            "unstable_label",
            state,
            "flag",
            error=int(issue),
            attribution=flags,
            details=notes,
        )
        log.add(
            key,
            zone,
            "reassigned",
            "failed" if choice != old else "check",
            "flag",
            error=int(choice != old),
            details=notes,
        )
        log.add(
            key,
            zone,
            "support_lost",
            "failed" if trial in trace["rejected"] else "check",
            "flag",
            error=int(trial in trace["rejected"]),
            details=notes,
        )


def crossview(log, key, reference, view):
    for j, item in reference["points"].items():
        values = item["views"].get(view)
        if values is None:
            continue
        for metric, channel in [
            ("fixed", "projection"),
            ("predicted", "predict_view"),
            ("excluded_point", "remove_common_shift"),
            ("predicted_adjusted", "predict_after_shift"),
        ]:
            delta = values.get(metric)
            log.add(
                key,
                "seam_" + j,
                channel,
                "check" if delta else "insufficient",
                "px",
                error=hypot(*delta) if delta else None,
                coverage=int(bool(delta)),
                tolerance=0.5,
                details=dict(
                    offset_px=delta, views=len(item["views"]), floor=item["floor_px"]
                ),
            )


def add_registration(log, key, test):
    valid = test["reliable"]
    log.add(
        key,
        "upper_head",
        "held_points",
        "check" if valid else "weak",
        "px",
        error=test["held_median_inlier_px"] if valid else None,
        tolerance=0.5,
        coverage=test["held_inliers"] / max(1, test["tested"]) if valid else 0,
        attribution=event(
            "registration", "head_support", "checked" if valid else "unknown"
        ),
        details=dict(
            inliers=test.get("inliers"),
            tested=test.get("tested"),
            reason=test.get("reason"),
        ),
    )


def setup(out, log, skull, frames, identity, shared):
    """These checks have no dependency on the alternative camera."""
    shutil.copyfile(shared / "identity.jpg", out / "identity.jpg")
    for v, row in skull["pairs"].items():
        if "excluded" not in row:
            continue
        title = "excluded_" + v + ".jpg"
        source_plates.capture(out / title, row)
        key = log.case("acquisition", v, row, plate=title)
        for tag in ("rest_to_action", "front_to_action"):
            test = row[tag]
            log.add(
                key,
                tag,
                "excluded_capture",
                "rejected",
                "",
                error=None,
                coverage=0,
                attribution=event("acquisition", "excluded", "unknown", False),
                details=dict(
                    distinct=test["distinct"],
                    reliable=test["reliable"],
                    why=row["excluded"],
                ),
            )
    shutil.copyfile(CACHE / identity["skull"] / "registered.jpg", out / "actions.jpg")
    for view, field in skull["edges"].items():
        pair = skull["pairs"][view]
        for action, obs in field.items():
            if action == "smile":
                continue
            t = obs.get("test", dict(status="weak", reason=obs.get("reason")))
            test = pair["tests"][action]
            title = "edge_" + view + "_" + action + ".jpg"
            source_plates.registration(out / title, view, action, field, pair, frames)
            key = log.case(
                action + "_vs_smile",
                view,
                [test, field["smile"], obs],
                plate=title,
                detail="actions.jpg",
                detail_title="All actions",
            )
            add_registration(log, key, test)
            ok = t["status"] in ("drift", "within")
            status = (
                "weak" if not ok else "failed" if t["status"] == "drift" else "check"
            )
            result = (
                "unknown" if not ok else "hold" if t["status"] == "drift" else "checked"
            )
            log.add(
                key,
                "upper_incisors",
                "edge_motion",
                status,
                "px",
                error=abs(t["delta_px"]) if ok else None,
                tolerance=0.5,
                coverage=int(ok),
                attribution=event("action", t.get("reason", t["status"]), result),
                details=dict(t, signed="negative for upward movement"),
            )
    for name in ("profile_smile", "profile_all", "suspect_lower", "replay"):
        f = shared / (name + ".json")
        if not f.exists():
            continue
        r = read(f)
        title = name + ".jpg"
        shutil.copyfile(shared / title, out / title)
        key = log.case(
            "influence",
            name,
            [checksum(f), identity["source"]],
            plate=title,
            detail="identity.jpg",
            detail_title="Camera test",
        )
        bounds = r["vs_saved"] if name == "replay" else r["change"]
        contacts = r["contacts"]
        log.add(
            key,
            "dental",
            "assembly_peak",
            "check",
            "mm",
            error=bounds["peak_mm"],
            tolerance=0.01,
        )
        log.add(
            key,
            "dental",
            "new_contact_states",
            "failed" if contacts else "check",
            "states",
            error=len(contacts),
            details=contacts,
        )
        for j, q in bounds["teeth"].items():
            log.add(
                key,
                j,
                "crown_peak",
                "check",
                "mm",
                error=q["peak"],
                tolerance=0.01,
                details=dict(mean_shift=q["mean"]),
            )


def run(
    tag,
    network="sourcegeo1",
    trace="trace2",
    controls=("knownrows4", "knownrows5"),
    gate=False,
):
    tick = monotonic()
    net, skull, labels, book, src, ctrls, actor = load(network, trace, controls)
    frames = {a: observed(net["records"], a) for a in skull["edges"]["front"]}
    signature = contract(
        [
            Path(__file__),
            Path(source_plates.__file__),
            Path(inspection.evidence_gate.__file__),
            Path(harness.dental_surface.__file__),
        ]
    )
    runs = {}
    for lens, (root, ctrl) in ctrls.items():
        trial = valid(tag + ("_old" if lens == "recorded" else "_trial"))
        out = CACHE / trial
        out.mkdir()
        log = Record(actor, lens, net["source"], "fit", "source", signature)
        if not runs:
            setup(out, log, skull, frames, net, CACHE / trace)
        else:
            other, initial, _ = next(iter(runs.values()))
            log.cases = initial.cases.copy()
            log.rows = initial.rows.copy()
            for f in {
                row[k]
                for row in initial.cases.values()
                for k in ("plate", "detail")
                if k in row
            }:
                shutil.copyfile(CACHE / other / f, out / f)
        base = Record(actor, lens, net["source"], "fit", "source", signature)
        base.cases, base.rows = log.cases.copy(), log.rows.copy()
        sets = net["outcomes"][lens]["audits"]["old"]
        for case, rows in labels["entries"].items():
            photo = net["photos"].get(case)
            if photo is None and not any(
                not r["models"]["recorded"]["disputed"] for r in rows
            ):
                continue
            shot = src[case][0]
            v, act = shot.bearing, shot.action
            audit = sets.get(act)
            title = case + ".jpg"
            source_plates.mouth(out / title, src[case], rows, lens, photo, audit)
            key = log.case(
                act,
                v,
                [photo, labels["stamp"]],
                plate=title,
                detail="identity.jpg",
                detail_title="Camera test",
            )
            add_registration(
                log,
                key,
                skull["pairs"][v]["tests"]["neutral" if act == "smile" else act],
            )
            label_rows(
                log, key, rows, labels["alternatives"], lens, shot, book["frames"][case]
            )
            if photo is not None:
                crossview(log, key, audit, v)
        solved = sum(k.endswith("/unstable_label") for k in log.rows)
        unused = sum(k.endswith("/unused_label") for k in log.rows)
        if solved + unused != book["used"]:
            raise ValueError("Incomplete constraint coverage")
        for act in ACTS:
            target = labels["master"]
            models = [book["prior"], target]
            for model in models:
                title = model + "_" + act + ".jpg"
                shutil.copyfile(root / title, out / title)
            key = log.case(
                "rigid",
                act,
                [net["source"], models, ctrl["data"][target][act]["level"]],
                plate=target + "_" + act + ".jpg",
                detail=models[0] + "_" + act + ".jpg",
                detail_title="Prior arch",
            )
            controls_for_action = [
                ctrl["data"][k][act]["controls"]["visible1"] for k in models
            ]
            for metric, channel in [
                ("fixed", "projection"),
                ("excluded_point", "remove_common_shift"),
                ("predicted_adjusted", "predict_after_shift"),
            ]:
                r = rigid_comparison(sets[act], controls_for_action, metric)
                valid_pair = "rms" in r
                flag = valid_pair and r["rms"] > 2.0 * r["high"]
                log.add(
                    key,
                    "upper_arch",
                    channel,
                    "weak" if not valid_pair else "failed" if flag else "check",
                    "px",
                    error=r.get("rms"),
                    tolerance=0.5,
                    coverage=int(valid_pair),
                    attribution=event(
                        "multiview",
                        "outside_control" if flag else "control",
                        "unknown" if not valid_pair else "hold" if flag else "checked",
                    ),
                    details=dict(r, screen="2x larger rigid control. Diagnostic only"),
                )
        status = decision(log.result())
        log.save(
            out,
            decision=status,
            network=network,
            trace=trace,
            control=root.name,
            camera=ctrl["trial_hash"],
            labels=checksum(CACHE / trace / "labels.json"),
            control_sha=checksum(root / "control.json"),
            network_sha=checksum(CACHE / network / "network.json"),
            labelled=book["used"],
            solved=solved,
            unused=unused,
            camera_family=labels["alternatives"],
        )
        runs[lens] = trial, base, status
        print(
            lens,
            status["state"],
            len(status["holds"]),
            "holds",
            len(status["unknown"]),
            "weak",
            len(log.cases),
            "views",
            len(log.rows),
            "checks",
        )
    candidate = next(v for k, v in runs.items() if k != "recorded")
    register(tag, candidate[0], runs["recorded"][0])
    print("Elapsed", round(monotonic() - tick, 2), flush=True)
    if gate and candidate[2]["state"] != "review":
        for entry in candidate[2]["holds"] + candidate[2]["unknown"]:
            print(entry["path"], entry["stage"], entry["reason"])
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--network", default="sourcegeo1")
    cli.add_argument("--trace", default="trace2")
    cli.add_argument("--controls", nargs=2, default=("knownrows4", "knownrows5"))
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
