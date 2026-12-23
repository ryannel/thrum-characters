"""Convert scalp curves into a masked, skinned glTF fallback with signed lag."""

import numpy as np
from types import SimpleNamespace
import json, time, subprocess
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from rig import SPEECH, binding_body
from fit import clear, outward, arguments
from bind import Rig
from base import unit, ramp
from hair_segments import Surface
from hair_cards import frames, narrow, transmittance


def force(n, center):
    paths = json.loads(
        subprocess.check_output(
            [
                "node",
                str(Path(__file__).with_name("inertia.mjs")),
                str(SPEECH / n / "roundtrip.glb"),
                *map(str, center),
            ]
        )
    )
    out = {}
    for key, p in paths.items():
        # Project acceleration of the marker onto two material directions.
        # Damped lateral / longitudinal response in mm. Never feed an
        # unbounded time step to the offline spring.
        v = gaussian_filter1d(p, 2, axis=0, mode="nearest")
        accel = np.gradient(np.gradient(v, axis=0), axis=0) * 60**2
        a = np.array(accel)[:, [0, 2]]
        mass = np.zeros(2)
        speed = np.zeros(2)
        disp = []
        for force in -a:
            for j in range(4):
                speed += (force - 18 * speed - 218 * mass) / 240
                mass += speed / 240
            disp.append(mass.copy())
        value = np.tanh(np.asarray(disp) * 1000 / [11, 10])
        out[key] = value
    return out


def sample_cards(g, rig, data, steps=24):
    center = g["center"]
    q = g["points"]
    count = len(q)
    rng = np.random.default_rng(842)
    # Keep end points and additional stations near the hairline.
    idx = np.linspace(0, q.shape[1] - 1, steps + 1).round().astype(int)
    t = np.linspace(0, 1, len(idx))[None, :]
    surface = Surface(rig.skin(), data["f"])
    p, departures = clear(surface, q[:, idx], center, g["normal"], pad=2.05)
    if (surface.trace(p) >= 0).any():
        raise ValueError("Resampled guide crosses the head")
    spin = rng.uniform(-0.68, 0.68, (count, 2))
    carry = p - center  # frames expects eye-relative y
    frame = SimpleNamespace(
        center=np.zeros(3), normal=lambda xyz: outward(xyz, np.zeros(3))
    )
    tangent, across, radial = frames(
        frame, carry, (spin[:, :1] + spin[:, 1:] * t)[..., None]
    )
    axis = unit(np.cross(across, tangent))
    radial = unit(radial)
    axis *= np.where((axis * radial).sum(2, keepdims=True) < 0, -1.0, 1.0)
    # Smooth the card highlights towards the enclosing volume.
    norm = unit(0.24 * axis + 0.76 * radial)
    # A transported frame can twist the transverse texture direction into
    # the radial normal. Project it out before Blender computes tangents.
    norm = unit(norm - across * (norm * across).sum(2, keepdims=True))
    lane = rng.choice([0, 1, 2, 3, 4, 5], count, p=[0.21, 0.22, 0.19, 0.16, 0.15, 0.07])
    fine = g["fine"].astype(bool)
    lane[fine] = rng.choice([5, 6, 7], fine.sum(), p=[0.15, 0.5, 0.35])
    width = rng.uniform(0.7, 1.24, (count, 1)) * np.where(fine, 0.68, 3.08)[:, None]
    width = width * (0.21 + 0.78 * np.sin(np.pi * t) ** 0.59 - 0.17 * t**5)
    width[:, 0] = 0.009
    arc = np.cumsum(
        np.c_[np.zeros(count), np.linalg.norm(np.diff(p, axis=1), axis=2)], 1
    )
    width *= 0.26 + 0.74 * ramp(0, 10, arc)
    # A thin stand-off protects the cutout from skin z fighting. Record it
    # separately from exact roots in the companion.
    p += g["normal"][:, None] * ramp(12, 0, arc[..., None]) * 0.39
    half = across * width[..., None]
    narrow(p, half, surface)
    # Keep a transverse derivative at a clearance pinch. The pose check
    # below includes this minimum width.
    half = across * np.maximum(np.linalg.norm(half, axis=2, keepdims=True), 0.004)
    pos = np.stack((p - half, p + half), 2)
    uv = np.empty((*pos.shape[:-1], 2))
    lane = 2 * lane + rng.integers(0, 2, size=count)
    uv[..., 0] = (lane[:, None, None] + np.array([0.008, 0.992])) / 16
    uv[..., 1] = 1 - t[..., None]
    # The first, fourth and fifth atlas lanes should survive minification
    # on the depth-tested standard glTF fallback.
    rgb = rng.lognormal(0, 0.27, (count, 1))
    occ = transmittance(None, SimpleNamespace(fine=fine, points=q), p, radial)
    color = np.clip(
        rgb * (0.46 + 0.54 * occ) * (0.74 + 0.26 * ramp(0, 24, arc)), 0.12, 1.0
    )
    i = np.arange(pos.size // 3).reshape(*pos.shape[:3])[:, :-1, 0].ravel()
    f = i[:, None] + [0, 2, 3, 1]
    # Match the winding with the shaded side. A flipped double-sided
    # material otherwise lights some outward locks from below.
    direction = np.cross(
        pos[:, 1:, 0] - pos[:, :-1, 0], pos[:, :-1, 1] - pos[:, :-1, 0]
    )
    invert = (direction * norm[:, :-1]).sum(2).ravel() < 0
    f[invert] = f[invert, ::-1]
    normal = np.repeat(norm[:, :, None, :], 2, axis=2)
    # Derive a two-sided displacement budget from guide length and room.
    release = g["release"][:, None]
    distal = np.clip((t - release) / np.maximum(0.001, 1 - release), 0, 1)
    amp = distal**2.05 * g["soft"][:, None]
    amp *= 0.82 + 0.18 * np.cos(g["phase"][:, None] + 3.14 * t)
    moves = {}
    # A signed pair uses only positive GLB morph weights.
    for j, d in enumerate([[11.0, 0.7, -1.0], [0.35, 0.2, 10.0]]):
        for direction in [-1, 1]:
            delta = amp[..., None] * np.array(d) * direction
            moves[("Sway" if j == 0 else "Lag") + ("A" if direction > 0 else "B")] = (
                np.repeat(delta[:, :, None], 2, 2)
            )
    return dict(
        departures=np.array(departures),
        pos=pos,
        normal=normal,
        uv=uv,
        color=np.repeat(color[..., None], 2, 2),
        faces=f,
        falloff=ramp(38, 0, arc),
        **moves,
    )


def build(name, style, out):
    start = time.monotonic()
    g = dict(np.load(out / "guides.npz"))
    if str(g["style"]) != style:
        raise ValueError("Mismatched style")
    data = binding_body(name)
    rig = Rig(SPEECH / name / "roundtrip.glb")
    from roots import paint

    paint(g, rig, out)
    from fibres import paint as fibres

    fibres(style, out)
    weights = rig.influence(g["faces"], g["bary"])
    a = sample_cards(g, rig, data)
    w = {}
    for bone, values in weights.items():
        target = a["falloff"] * values[:, None]
        if bone == "Head":
            target += 1 - a["falloff"]
        w["skin_" + bone] = np.repeat(target[..., None], 2, axis=2)
    if abs(sum(w.values()) - 1).max() > 0.0001:
        raise ValueError("Unnormalized hair")
    # Animate the same controls on every action at the same tick rate.
    inertia = force(name, g["center"])
    from clearance import relax

    counts = relax(data, a, g, inertia)
    from travel import limit

    budget = limit(name, g["center"], a)
    report = dict(
        travel=budget,
        departures=int(a["departures"]),
        collisions=counts,
        vertices=a["pos"].size // 3,
        quads=len(a["faces"]),
        maxDrive={k: abs(x).max(0).tolist() for k, x in inertia.items()},
    )
    np.savez(
        out / "cards.npz",
        **w,
        **{k: v.astype("f") if k != "faces" else v for k, v in a.items()},
        **{"drive_" + k: x for k, x in inertia.items()},
    )
    report["seconds"] = round(time.monotonic() - start, 2)
    print(name, style, report, flush=True)
    (out / "cards.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    for args in arguments():
        build(*args)
