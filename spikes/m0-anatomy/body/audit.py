"""Sample every playback tick on reopened body cages. Keep numerical tests separate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from body.inputs import CANDIDATES, HEIGHT, OUT, load, verify
from body.motion import FRAME, FPS, matrices, position, evaluate
from body.rig import bind, norm
from body.integrity import both_diagonals, check, crossings, separate, tree
from body.render import chair
from body.differential import EdgeResponse, blend_quaternions, transported
from body.replay import Replay, regions
from body.build import compression
from thrum_pipeline.verify import evaluate_deformation_gate, evaluate_reload_gate


def extremes(acc, values, frame):
    for k, x in values.items():
        if k not in acc or (x < acc[k]["value"] if k.startswith("min_") else x > acc[k]["value"]):
            acc[k] = {"value": float(x), "frame": frame}


def gate(rest, v, region, t, q, stage):
    ref = transported(q, t)
    data = evaluate_deformation_gate(rest, v, t, region=region, stage=stage, local_rotations=ref)
    return {k: getattr(data, k) for k in (
        "max_stretch", "min_stretch", "min_area_ratio", "min_normal_dot", "inverted_triangles", "passed"
    )}


def audit(name, interleave=False):
    begin = time.monotonic()
    # Independent authoring replay from pinned inputs, not a reconstruction
    # from the saved coordinates. Blender is loaded *after* registration.
    src = load(*name.split("_"))
    separate(src)
    rig = bind(src)
    solver = None if interleave else EdgeResponse(rig)
    obs = Replay(name)
    rest = obs.rig.source.v
    info = check(obs.rig.source)
    t = both_diagonals(src)
    native = regions(obs.rig, t)
    info["rest_crossings"] = len(crossings(rest, t))
    info["triangles_both_diagonals"] = {k: len(f) for k, f in native.items()}
    skeleton_error = np.max(np.abs(rig.weights - obs.rig.weights))
    if skeleton_error > 2.e-6:
        raise ValueError(f"{name} skin drift {skeleton_error}")
    summary, region_metrics, failures, contacts, raw = {}, {}, [], [], {}
    reload = evaluate_reload_gate(src.v, obs.evaluate(0))
    dense = []
    per_motion = {}
    manifest = obs.meta["response"]
    stool = tree(*chair(obs.seat))
    ticks = [k + .5 for k in range(FPS)] if interleave else range(FPS + 1)
    for clip, start in FRAME.items():
        active = {}
        support = {}
        for k in ticks:
            frame = start + k
            v = obs.evaluate(frame)
            total = sum(key.value for key in obs.body.data.shape_keys.key_blocks[1:])
            if abs(total - 1.) > 2.e-6:
                raise ValueError(f"{name} clipped response at {frame}: {total}")
            m = matrices(rig, clip, k / FPS)
            q = blend_quaternions(rig, m)
            sweep = {}
            for region, tri in native.items():
                result = gate(rest, v, region, tri, q, "reopened-body")
                if not result.pop("passed"):
                    failures.append([frame, region, result])
                extremes(region_metrics.setdefault(region, {}), result, frame)
                extremes(active, result, frame)
                extremes(summary, result, frame)
                sweep[region] = result
            pivots = obs.pivots()
            error = max(norm(pivots[n] - position(rig, m, n)) for n in rig.names) * 1000
            body_tree = tree(v, t)
            pairs = crossings(v, t, body_tree)
            if len(pairs):
                where = rest[t[pairs]].mean(axis=(1, 2)) * 1000
                contacts.append(dict(frame=frame, count=len(pairs), pair=pairs[0].tolist(),
                                     bounds=[where.min(0).tolist(), where.max(0).tolist()]))
            a, b, c = v[obs.tri].transpose(1, 0, 2)
            volume = float((np.cross(a, b) * c).sum() / 6)
            played = dict(frame=frame, clip=clip, regions=sweep, intersections=len(pairs), volume_m3=volume)
            extremes(summary, {"min_volume_m3": volume, "max_volume_m3": volume}, frame)
            for side, sign in (("Left", 1), ("Right", -1)):
                if clip == "walk" and ((side == "Left" and k > 30) or (side == "Right" and k < 30)):
                    continue
                foot = v[(rest[:, 1] < .003) & (rest[:, 0] * sign > 0)]
                if side not in support:
                    support[side] = foot.copy()
                drift = 1000 * norm(foot - support[side]).max()
                played[side + "_planted_mm"] = float(drift)
                extremes(summary, {"plant_peak_mm": drift}, frame)
            if clip in ("rise", "sit"):
                s = obs.seat
                played["chair_intersections"] = len(body_tree.overlap(stool))
                extremes(summary, {"chair_intersections": played["chair_intersections"]}, frame)
                over = (np.abs(v[:, 0]) < s["half_width"]) & (np.abs(v[:, 2] - s["z"]) < s["half_depth"])
                penetration = float(max(0., s["height"] - v[over, 1].min()) * 1000) if over.any() else 0.
                played["seat_penetration_mm"] = penetration
                extremes(summary, {"seat_penetration_mm": penetration}, frame)
            if not interleave and f"{clip}_{k:02d}" in manifest["keys"]:
                authored = solver.deformed(m)
                if clip in ("rise", "sit"):
                    authored[:, 1] += compression(authored, obs.seat)
                reimport = evaluate_reload_gate(authored, v)
                played["blend_reload"] = reimport
                reload["passed"] &= reimport["passed"]
                extremes(summary, {"blend_" + key: reimport[key] for key in ("p99_mm", "peak_mm")}, frame)
            if k in (0, 30, 60):
                linear = evaluate(rig, m)
                row = raw.setdefault(clip, {})
                for region, tri in native.items():
                    result = gate(src.v, linear, region, tri, q, "raw-LBS")
                    result.pop("passed")
                    extremes(row, result, frame)
            dense.append(played)
            # The continuous control curve and linear interpolation of keyed
            # transforms intentionally differ between authored frames.
            field = "bone_curve_delta_mm" if interleave else "bone_peak_mm"
            played[field] = error
            extremes(summary, {field: error}, frame)
        per_motion[clip] = active
        print(name, clip, round(time.monotonic() - begin, 1), "s", len(failures), "failed regions",
              len(contacts), "frames with crossings", flush=True)
    data = dict(name=name, file_sha256=sha256((OUT / (name + ".blend")).read_bytes()).hexdigest(),
                frames=len(dense), geometry=info, summary=summary, per_region=region_metrics,
                per_motion=per_motion, raw_lbs_at_0_half_1=raw, failure_count=len(failures),
                failures=failures, contact_frames=contacts, blend_reload_passed=None if interleave else bool(reload["passed"]),
                passed=(not failures and not contacts and reload["passed"]
                        and (interleave or summary["bone_peak_mm"]["value"] < .01)
                        and summary["min_volume_m3"]["value"] > 0
                        and summary["plant_peak_mm"]["value"] <= .5
                        and summary["seat_penetration_mm"]["value"] == 0
                        and summary["chair_intersections"]["value"] == 0
                        and info["rest_crossings"] == 0))
    tag = "midpoints" if interleave else "audit"
    (OUT / f"{name}_{tag}.json").write_text(json.dumps(data, indent=2) + "\n")
    (OUT / f"{name}_{tag}_frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in dense))
    print(name, data["passed"], {k: round(v["value"], 6) for k, v in summary.items()}, flush=True)
    return data["passed"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidate", choices=CANDIDATES, nargs="+", default=CANDIDATES)
    cli.add_argument("--build", choices=HEIGHT, nargs="+", default=HEIGHT)
    cli.add_argument("--interleave", action="store_true", help="Check all half-ticks within each action")
    args = cli.parse_args()
    verify()
    ok = [audit(c + "_" + b, args.interleave) for c in args.candidate for b in args.build]
    if not all(ok):
        raise SystemExit(2)
