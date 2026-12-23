"""Evaluate the two withheld cameras of a four-view sheet without refitting shape."""

import json
import sys
import numpy as np
from outline import CACHE, Fitter, error, fit_data, panel
from harness.fit import Observation
from harness.pose import project


def check(name):
    fit = Fitter(CACHE / name)
    p = fit_data(fit)["fit"]
    front = p[fit.cams["front"]]
    profile = p[fit.cams["profile"]]
    views = {}
    report = {}
    for key in ("angle", "back"):
        obs = Observation(fit.path, fit.spec, key)
        camera = np.mean([front, profile], axis=0)[None, :]
        camera[:, 4] = 0
        # Translate both alternatives by one shared offset from the same
        # bilateral skeletal midpoints. No mask, scale, pose or yaw solve.
        posed = fit.forward(p[None, :])
        points = np.array(
            [
                posed.centres[s + k][0]
                for k in ("Arm", "UpLeg", "Leg", "Foot")
                for s in ("Left", "Right")
            ]
        )
        predicted = project(points[None], camera, obs.angle, obs.height)[0][0]
        observed = obs.pose[[11, 12, 23, 24, 25, 26, 27, 28]]
        camera[0, :2] += np.median(
            (observed - predicted).reshape(4, 2, 2).mean(1), axis=0
        )
        views[key] = []
        report[key] = {}
        for mode in ("harness", "fitted"):
            x = p.copy()
            if mode == "harness":
                x[: fit.space.n] = 0.0
            v = fit.forward(x[None], mode == "fitted").vertices()
            mask = obs.contour(fit.space, v, camera)[3]
            score = error(mask, obs.small, obs)
            report[key][mode] = score
            views[key].append((mask, score))
    print(report)
    (fit.path / "unseen.json").write_text(json.dumps(report, indent=2) + "\n")
    image = panel(fit.path, views)
    image.thumbnail((1390, 780))
    image.save(fit.path / "unseen.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        check(name)
