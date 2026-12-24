"""Show what the 1024 prior was actually allowed to change on E."""

import numpy as np
from target import HOME, read, digest
from studio import save, board, buffer, image
from base import triangles, catmull, ramp
from raster import interp


def render(v, q, d, yaw, threshold=2.0):
    op, quads = catmull(len(v), q)
    y = (op @ v) * 1000
    f = triangles(quads)
    buf = buffer(y, f, [0, 858, 40], span=1816, size=(460, 798), yaw=yaw, pitch=-4)
    if d is None:
        return image(buf, 32, 29)
    amount = np.linalg.norm(op @ d, axis=1) * 1.0e3
    field = interp(amount[:, None], f, buf[0], buf[1])
    g = ramp(0.06, threshold, field)
    base = np.array([0.56, 0.63, 0.69]) * (1 - g) + np.array([1.0, 0.34, 0.04]) * g
    return image(buf, 32, 29, base)


def run(sets=("onlyfront", "forward", "lateral", "wrap", "prioronfeet"), tag="guard"):
    changes = []
    labels = []
    for label in sets:
        out = HOME / label
        if (out / "decision.json").exists():
            d = read(out / "decision.json")
            file = out / "suggestion.npz"
            if digest(file) != d["sha256"]:
                raise ValueError("Check prior")
            name = "All six"
            record = d
        else:
            file = out / (tag + "-aligned.npz")
            name = {
                "onlyfront": "Front",
                "forward": "Front + obliques",
                "lateral": "Front + sides",
                "wrap": "Five directions",
            }[label]
            record = read(out / (tag + ".json"))["methods"]["aligned"]
        with np.load(file) as s:
            delta, v, q = s["delta"], s["v"], s["q"]
        labels.append(
            name
            + "   /   %.2f%%"
            % (100 * record.get("affected_fraction", record.get("affected_area")))
        )
        changes.append([render(v, q, delta, a) for a in (150, -98, 8)])
        if label == "forward" or file.name == "suggestion.npz":
            comparison = [
                [
                    render(v - delta, q, None, a),
                    render(v, q, None, a),
                    render(v, q, delta, a),
                ]
                for a in (-146, 110)
            ]
            save(
                board(
                    comparison,
                    ["Maps", "Maps + volume", "Change     /     2 mm in orange"],
                    title="ORLA     /     E           •       " + name,
                ),
                out / (tag + "-compare.jpg"),
            )
    save(
        board(
            [[changes[j][0] for j in (0, 1, 3, 4)]],
            [labels[j] for j in (0, 1, 3, 4)],
            title="ORLA     /     E         •       Estimated area moved over 0.3 mm       /       Orange reaches 2 mm",
        ),
        HOME / "review" / (tag + "-summary.jpg"),
        1220,
    )
    save(
        board(
            list(zip(*changes)),
            labels,
            title="ORLA     /     E             •       Where 3D changes the rig       /       Estimated area over 0.3 mm       /       Orange reaches 2 mm",
        ),
        HOME / "review" / (tag + "-contribution.jpg"),
        2150,
    )


if __name__ == "__main__":
    run()
