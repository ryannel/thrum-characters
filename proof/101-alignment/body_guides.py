"""Neutral joint diagrams for a matched reach, bend and weight transfer.

Only geometric primitives and skeletal endpoints. No skin, colour, photographs
or per-vertex anatomy in the diagram. A single scale serves the whole take.
"""

from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from cache100 import exact, write, digest, folder, photo, pin, read, verify, valid, ROOT
from target import HOME

FRAMES = {"stand": 1, "reach": 43, "bend": 100}
ANGLES = {"front": 0, "side": -90, "turn": -42, "back": 180, "check": 47}
ROOTS = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head")
BONES = ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")
SIDES = ("Left", "Right")


def transforms(rig):
    from master import AXES

    return {
        p.name: np.stack([np.asarray(p.head), np.asarray(p.tail)]) @ AXES * 1000.0
        for p in rig.pose.bones
    }


def joint_positions(master):
    from inspect_master import open_file, bpy

    body, rig = open_file(HOME / valid(master))
    body.modifiers["Sculpt detail"].levels = 0
    data = {}
    for frame in FRAMES.values():
        bpy.context.scene.frame_set(frame)
        data[frame] = transforms(rig)
    return data


def camera(key):
    a = np.deg2rad(ANGLES[key])
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def optics(poses, side):
    r = camera(side)
    cloud = np.vstack([np.vstack(list(j.values())) for j in poses.values()]) @ r.T
    xlo, xhi = cloud[:, 0].min(), cloud[:, 0].max()
    ymax = cloud[:, 1].max()
    return np.array([0.5 * (xlo + xhi), 0.5 * ymax, 0.0]), min(
        920 / (xhi - xlo + 70), 1370.0 / (ymax + 44.0)
    )


def render(joints, side, center, focal):
    w, h = 1024, 1536
    r = camera(side)
    z = np.full((h, w), -np.inf)
    image = np.full_like(z, 240.0)

    def ellipsoid(c, dims, axis=(0.0, 1.0, 0.0), gray=146.0):
        v = np.asarray(axis, dtype=float)
        v = v / np.linalg.norm(v)
        x = np.cross(v, [0.0, 0.0, 1.0] if abs(v[2]) < 0.97 else [0.0, 1.0, 0.0])
        x /= np.linalg.norm(x)
        mat = r @ np.stack([x, v, np.cross(x, v)]).T @ np.diag(dims)
        a = np.linalg.inv(mat @ mat.T)
        cx, cy, cz = r @ c - center
        u, v = w * 0.5 + cx * focal, h * 0.5 - cy * focal
        b = max(dims) * focal + 3
        rect = np.s_[
            max(int(v - b), 0) : min(int(v + b + 2), h),
            max(int(u - b), 0) : min(int(u + b + 2), w),
        ]
        yy, xx = np.mgrid[rect]
        x, y = (xx - u) / focal, (v - yy) / focal
        q = a[2, 0] * x + a[2, 1] * y
        d = q * q - a[2, 2] * (
            a[0, 0] * x * x + 2 * a[0, 1] * x * y + a[1, 1] * y * y - 1
        )
        dz = (np.sqrt(np.maximum(0, d)) - q) / a[2, 2]
        keep = (d >= 0) & (cz + dz > z[rect])
        z[rect][keep] = cz + dz[keep]
        n = a @ np.stack([x[keep], y[keep], dz[keep]])
        n /= np.maximum(1.0e-9, np.linalg.norm(n, axis=0))
        image[rect][keep] = gray + 58 * (np.array([-0.45, 0.47, 0.74]) @ n)

    def rod(p, q, rx, rz, extra=16.0, gray=148.0):
        ellipsoid(
            0.5 * (p + q), [rx, 0.5 * np.linalg.norm(q - p) + extra, rz], q - p, gray
        )

    p, q = joints["Head"]
    x = joints["LeftShoulder"][1] - joints["RightShoulder"][1]
    y = q - p
    forward = np.cross(x, y)
    forward /= np.linalg.norm(forward)
    rod(p, q, 80.0, 86.0, 1.0)
    ellipsoid(0.58 * p + 0.42 * q + forward * 87.0, [14.0, 19.0, 18.0])
    rod(*joints["Neck"], 54, 54, 30)
    p, q = joints["Spine2"]
    rod(joints["Spine1"][0], q, 172.0, 111.0, 15.0)
    rod(joints["Hips"][0], p, 133.0, 94.0, 16.0)
    base = joints["Hips"][0]
    ellipsoid(base - [0.0, 22.0, 0.0], [178.0, 144.0, 114.0], gray=120.0)
    for s in SIDES:
        for name, rx, rz, extra in [
            ("Shoulder", 57, 66, 38),
            ("Arm", 56, 54, 32),
            ("ForeArm", 40, 43, 24),
            ("Hand", 34, 19, 12),
            ("UpLeg", 88, 94, 38),
            ("Leg", 57, 61, 24),
            ("Foot", 48, 39, 26),
            ("ToeBase", 41, 23, 27),
        ]:
            p, q = joints[s + name]
            rod(p, q, rx, rz, extra)
            if name in ("Arm", "Leg", "ForeArm"):
                ellipsoid(p, [rx * 0.91] * 3, gray=124.0)
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            a = joints[s + "Hand" + finger + "1"][0]
            b = joints[s + "Hand" + finger + "3"][1]
            rod(a, b, 8.0, 8.0, 7.0)
    if np.isfinite(z[[0, -1]]).any() or np.isfinite(z[:, [0, -1]]).any():
        raise ValueError("Reframe movement")
    return (
        Image.fromarray(image.astype("u1"))
        .filter(ImageFilter.GaussianBlur(1.6))
        .convert("RGB")
    )


def key(state, side):
    return valid("limbs" + state + "_" + side)


def prepare(master="vd8a"):
    data = joint_positions(master)
    images = []
    for side in ANGLES:
        center, focal = optics(data, side)
        for state, i in FRAMES.items():
            img = render(data[i], side, center, focal)
            k = key(state, side)
            buf = BytesIO()
            img.save(buf, "PNG")
            exact(photo(k), buf.getvalue())
            graph = dict(
                method="analytic joint diagram",
                state=state,
                frame=i,
                view=side,
                yaw=ANGLES[side],
                center=center.tolist(),
                focal=focal,
                source=master,
                asset=read(HOME / master / "master.json")["sha256"],
                generator=digest(Path(__file__)),
            )
            write(pin(k), graph)
            props = dict(
                model="guide", size=list(img.size), sha=digest(pin(k)), inputs={}
            )
            write(folder(k) / "plan.json", props)
            history = write(
                folder(k) / "history.json",
                dict(origin="skeletal diagram", prompt=[0, k, graph]),
            )
            write(
                folder(k) / "receipt.json",
                dict(
                    sha=digest(photo(k)),
                    graph=props["sha"],
                    history=digest(history),
                    size=props["size"],
                    seconds=0.0,
                    job=k,
                    lease=None,
                ),
            )
            verify(k)
            images.append(img)
    im = Image.new("RGB", (5 * 213, 3 * 320), (239, 239, 239))
    for j, img in enumerate(images):
        im.paste(img.resize((213, 320)), (j // 3 * 213, j % 3 * 320))
    im.save(ROOT / ".cache/review101/poses.jpg", quality=92)
    print(master, len(images))


if __name__ == "__main__":
    prepare()
