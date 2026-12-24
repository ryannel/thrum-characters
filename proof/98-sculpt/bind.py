"""Compute and inspect the articulated control fit using six selected views only."""

import time
import numpy as np
from target import SUBJECT, HOME, FIT, read_fields, read, write
from harness.open_pose import OPEN
from harness.orbit import Camera, TurnFit, extended
from studio import save, render, board


def design():
    return dict(
        height=read(HOME / "lock.json")["height_m"],
        years=SUBJECT.years,
        frame=SUBJECT.frame,
    )


def rig():
    return extended(design())


def cameras(names=FIT):
    return [
        Camera(k, read_fields(k, ("mask", "pose", "angle")), design()["height"])
        for k in names
    ]


def load(name="shape"):
    fit = TurnFit(rig(), cameras())
    record = read(HOME / "parametric" / (name + ".json"))
    if record["source"] != read(HOME / "lock.json")["fingerprint"]:
        raise ValueError("Check capture IDs")
    return fit, np.array(record["solution"])


def evaluate(fit, x, v):
    result = {}
    for ob in fit.views:
        c = x[fit.chunk[ob.name]]
        hit, bc, z = ob.raster(v, fit.space.faces, c)
        m = hit >= 0
        both = m & ob.mask
        iou = float(both.sum() / (m | ob.mask).sum())
        _, _, _, res, _ = ob.correspond(v, fit.space.faces, c, 0)
        result[ob.name] = dict(
            iou=round(iou, 5),
            mean_mm=round(float(np.abs(res).mean() * 1000), 2),
            cam=c.round(6).tolist(),
        )
    return result


def run():
    t = time.monotonic()
    out = HOME / "parametric"
    out.mkdir(exist_ok=True, parents=True)
    s = rig()
    fit = TurnFit(s, cameras())
    sections = None
    if profile := read(HOME / "lock.json").get("profile"):
        from harness.sagittal import ProfileFit
        from target import verify

        verify(profile)
        sections = ProfileFit(s, np.asarray(profile["edges"]), profile["strength"])
    prev = None
    for mode in ("pose", "shape"):
        now = time.monotonic()
        x, log = fit.solve(
            mode, initial=prev, steps=16 if mode == "pose" else 26, sections=sections
        )
        print(mode, log, flush=True)
        st = fit.stance(x)
        v, j = st.single()
        result = evaluate(fit, x, v)
        print({k: (r["iou"], r["mean_mm"]) for k, r in result.items()})
        doc = dict(
            mode=mode,
            solution=x.tolist(),
            source=read(HOME / "lock.json")["fingerprint"],
            controls=dict(zip(s.names + list(OPEN), x[: fit.k].round(5).tolist())),
            metrics=result,
            cost=log,
            seconds=round(time.monotonic() - now, 3),
        )
        write(out / (mode + ".json"), doc)
        np.savez(
            out / (mode + ".npz"),
            v=v,
            f=s.faces,
            bones=np.array(s.bones),
            joints=np.stack([j[k] for k in s.bones]),
        )
        save(
            board(
                [
                    [
                        render(
                            v * 1000,
                            s.faces,
                            [0, 855, 30],
                            span=1810,
                            size=(382, 640),
                            yaw=a,
                            pitch=0,
                        )
                        for a in [0, -57, -90, 164]
                    ]
                ]
            ),
            out / (mode + ".jpg"),
        )
        prev = x
    print(round(time.monotonic() - t, 2), "s")


if __name__ == "__main__":
    run()
