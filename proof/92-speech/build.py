"""Add replaceable dialogue, keeping the complete cage and the control action."""

from scratch import ROOT, CACHE, cues
import bpy, sys, numpy as np, time, json, shutil

sys.path.insert(0, str(ROOT / "pipeline"))
from base import human, config
from take_voice import shape_bank, controls, tongue, events
from take_master import blender
from take_export import publish


def points(obj, key="Basis"):
    verts = np.empty((len(obj.data.vertices), 3), "f")
    obj.data.shape_keys.key_blocks[key].data.foreach_get("co", verts.ravel())
    return verts[:, [0, 2, 1]] * [1000, 1000, -1000]


def layer(ob, key, delta):
    k = ob.shape_key_add(name=key, from_mix=False)
    k.data.foreach_set("co", blender((points(ob) + delta) / 1000).astype("f").ravel())


def set_curve(bag, path, values):
    curve = next((x for x in bag.fcurves if x.data_path == path), None)
    if curve is not None:
        bag.fcurves.remove(curve)
    curve = bag.fcurves.new(data_path=path, index=0)
    curve.keyframe_points.add(len(values))
    curve.keyframe_points.foreach_set(
        "co", np.c_[np.arange(len(values)), values].astype("f").ravel()
    )
    for k in curve.keyframe_points:
        k.interpolation = "LINEAR"
    curve.update()


def animate(action, objects, weights):
    for ob in objects:
        keys = ob.data.shape_keys
        slot = action.slots[keys.animation_data.action_slot.identifier]
        bag = action.layers[0].strips[0].channelbag(slot)
        for k, values in weights.items():
            if k in keys.key_blocks:
                set_curve(bag, keys.key_blocks[k].path_from_id("value"), values)


def build(n, lines=("Approach", "Reply")):
    start = time.monotonic()
    out = CACHE / n
    out.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / ".cache/relief90" / n / "take.blend"))
    body, teeth, blade = [bpy.data.objects[k] for k in ("Body", "Enamel", "TongueBody")]
    data = np.load(ROOT / ".cache/light87" / n / "body.npz")
    scale = np.ptp(points(body)[:, 1]) / np.ptp(human(config(n))[:13380, 1])
    smile = (
        points(body, "mouthSmileLeft")
        + points(body, "mouthSmileRight")
        - 2 * points(body)
    )
    pos = points(body, "Profile")
    deltas = shape_bank(pos, smile, data["f"], scale)
    for k, d in deltas.items():
        layer(body, k, d)
    lower = np.linalg.norm(points(teeth, "jawOpen") - points(teeth), axis=1) > 0.1
    tip = tongue(points(blade), points(teeth), lower)
    layer(blade, "tongueTip", tip)
    base = bpy.data.actions["Approach"]
    times = np.arange(421) / 60
    record = {
        "scale": scale,
        "maxMM": {
            k: float(np.linalg.norm(d, axis=1).max())
            for k, d in {**deltas, "tongueTip": tip}.items()
        },
    }
    for line in lines:
        audio, wav = cues(n, line)
        action = base if line == "Approach" else base.copy()
        if line != "Approach":
            # Blender's ACTIONS export discovers morph slots through animation
            # data. Copying an action alone only exports the skeleton.
            for ob in [
                body.find_armature(),
                *[
                    o.data.shape_keys
                    for o in bpy.context.scene.objects
                    if o.type == "MESH" and o.data.shape_keys
                ],
            ]:
                owner = ob.animation_data
                track = owner.nla_tracks.new()
                track.name = line
                track.mute = True
                strip = track.strips.new(line, 0, action)
                strip.action_slot = action.slots[owner.action_slot.identifier]
        action.name = line
        action.use_fake_user = True
        weights = controls(audio, times)
        animate(action, [body, teeth, blade], weights)
        shutil.copyfile(wav, out / (line + ".wav"))
        meta = {**audio, "events": events(audio)}
        (out / (line + ".json")).write_text(json.dumps(meta, indent=2))
        record[line] = {
            "maxJaw": float(weights["jawOpen"].max()),
            "maxLift": float(weights["tongueTip"].max()),
        }
    bpy.context.scene.frame_set(323)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "take.blend"))
    publish(out, subdivide=True)
    record["seconds"] = round(time.monotonic() - start, 2)
    (out / "publish.json").write_text(json.dumps(record, indent=2))
    print(n, record, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "names", nargs="+", choices="mara ivar orla arun ren sanaa lev".split()
    )
    parser.add_argument("--third", action="store_true")
    args = parser.parse_args()
    for n in args.names:
        build(
            n, ("Approach", "Reply", "Pickup") if args.third else ("Approach", "Reply")
        )
