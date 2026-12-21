"""Known dressed figures with two unseen cameras. No observations of the seven subjects."""

import json
from pathlib import Path
import numpy as np
from measure import ROOT, CARDINAL, ORBIT, YAW
from base import T, human, obj, attached, triangles
from clay.rig import patches, GARMENTS
from depth.rays import face_geometry, View, coverage, digest
from depth.camera import Camera
from raster import raster
from sculpt.evidence import orbit
from sculpt.job import run

HOME = ROOT / ".cache/sculpt81"
ANGLES = dict(
    [(k, (YAW[k], 0)) for k in ORBIT[:8]]
    + [
        ("High", (0, 35)),
        ("Low", (0, -35)),
        ("Check A", (23, 12)),
        ("Check B", (151, -20)),
    ]
)
FIT = [CARDINAL, CARDINAL + ["L 45", "R 135"], ORBIT[:8], ORBIT]
DESIGNS = {
    "A": dict(frame="female", age=0.2, athletic=0.05),
    "B": dict(frame="male", age=0.87, athletic=0.87),
}


def dressed(label):
    """Reuse study 78's closed clothing and boots around two sets of CC0 macro targets."""
    cfg = json.loads((ROOT / "templates/recipe.json").read_text())
    base = human(dict(cfg, **DESIGNS[label]))
    ids, q, _ = patches(base)
    v, t = base[ids] * 0.1, triangles(q)
    for path in GARMENTS.values():
        u = attached(path, base) * 0.1
        f = triangles(obj(T / path / (Path(path).name + ".obj"))[2])
        t = np.vstack([t, len(v) + f])
        v = np.vstack([v, u])
    return v - 0.5 * (v.max(0) + v.min(0)), t


def observe(recipe):
    v, t = dressed(recipe["inputs"]["label"])
    n, _ = face_geometry(v, t)
    w, h = recipe["pixels"]
    for spec in recipe["cameras"]:
        cam = Camera(orbit(*spec["angle"]), h / 2.1, [(w - 1) / 2, (h - 1) / 2, 0])
        hit, _, z = raster(cam.project(v), t, w, h)
        mask = hit >= 0
        if mask[[0, -1]].any() or mask[:, [0, -1]].any():
            raise ValueError("Clipped control")
        normals = (n[hit] @ cam.R.T).astype("f")
        z[~mask] = 0
        normals[~mask] = 0
        rgb = np.uint8(
            np.clip(
                (0.55 + 0.4 * (normals @ [-0.5, 0.4, 0.7]))[:, :, None]
                * [130, 178, 225],
                0,
                255,
            )
        )
        rgb[~mask] = 255
        yield (
            View(spec["name"], cam, z, mask, normals, foreground=mask),
            rgb,
            dict(angle=spec["angle"]),
        )


def design(label):
    v, t = dressed(label)
    return dict(
        subject="dressed-" + label,
        title="Control " + label,
        task="2.2",
        inputs=dict(label=label, vertices=digest(v), triangles=digest(t)),
        cameras=[dict(name=k, angle=list(a)) for k, a in ANGLES.items()],
        pixels=[470, 600],
        layout=[4, 3],
        range=1.5,
        absolute=True,
        bounds=[0.8, 1.08, 0.51],
        step=0.009,
        tolerance=0.015,
        source="Known dressed geometry",
        scale="Metric control",
        rights="HM08 and garments · CC0",
        decision="Analytic cameras. Check A and B never enter any fit. Compare angle counts using the same two unused cameras.",
        stages=[
            dict(
                id="strict",
                label="Strict outlines",
                settings={},
                note="Intersect masks. No template in the fitter.",
            ),
            dict(
                id="both",
                label="Depth + normals",
                parent="strict",
                settings={},
                note="Four updates using the exact first hits and normals.",
            ),
        ],
    )


def evaluate(label, home=HOME):
    recipe = design(label)
    v, t = dressed(label)
    views = [obs for obs, _, _ in observe(recipe)]
    area, support = coverage(v, t, views)
    # A contribution must actually be sampled and within 70 degrees of frontal.
    n, _ = face_geometry(v, t)
    seen = {
        o.name: (support[o.name] > 0.5) & (n @ o.camera.R[2] > np.cos(np.radians(70)))
        for o in views
    }
    centroid = v[t].mean(1)
    groups = dict(
        all=np.ones(len(area), bool),
        top=centroid[:, 1] > 0.62,
        feet=centroid[:, 1] < -0.69,
        outer=(abs(centroid[:, 0]) > 0.32) & (centroid[:, 1] < 0.2),
    )

    def ratio(use, region):
        valid = np.logical_or.reduce([seen[k] for k in use])
        return round(float(area[region & valid].sum() / area[region].sum()), 5)

    results = []
    for fit in FIT:
        doc = run(dict(recipe, fit=fit), home, adapter=observe)
        rows = {}
        for stage, code in doc["builds"].items():
            data = json.loads((home / "review" / (code + ".json")).read_text())
            rows[stage] = dict(
                key=code,
                checks={k: data["stats"]["views"][k] for k in ["Check A", "Check B"]},
            )
        results.append(
            dict(
                fit=fit,
                usable={k: ratio(fit, g) for k, g in groups.items()},
                stages=rows,
            )
        )
        print(json.dumps(doc), flush=True)
    return dict(inputs=recipe["inputs"], results=results)


if __name__ == "__main__":
    result = {k: evaluate(k) for k in DESIGNS}
    (Path(__file__).parent / "control.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
