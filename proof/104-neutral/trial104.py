"""Paired camera controls. Never optimize on the test anatomy."""

import argparse
from dataclasses import replace, asdict
from time import monotonic
import numpy as np
from neutral104 import load, OUT, compare, write, valid, checksum
from harness.head_frame import fit, Parameters
from harness.side_lens import yaw


def evaluate(session, xyz, cams):
    # Hold the enamel and all of the smile out of fitting. Audit projection
    # at identical 3D stations even when hidden behind a lip in the neutral.
    mesh = session.mesh
    ans = {}
    ids = {int(i): np.unique(mesh.tri[mesh.part == i]) for i in (1, 4, 5)}
    chin = (
        (abs(mesh.neutral[:, 0] - session.anchor[0]) < 20)
        & (mesh.neutral[:, 1] < session.anchor[1] - 19)
        & (mesh.neutral[:, 1] > session.anchor[1] - 53)
        & (mesh.neutral[:, 2] > session.anchor[2] - 27)
    )
    for k, c in cams.items():
        row = dict(yaw=float(yaw(c)))
        if session.meta["mode"] != "photo":
            truth = session.starts["individual"][k]
            d = np.linalg.norm(
                c.project(xyz)[:, :2] - truth.project(mesh.neutral)[:, :2], axis=1
            )
            row.update(
                angle=float(
                    np.degrees(
                        np.arccos(
                            np.clip(((truth.R * c.R).sum() - 1.0) * 0.5, -1.0, 1.0)
                        )
                    )
                )
            )
            for name, ix in (
                ("face", ids[1]),
                ("pupil", ids[4]),
                ("teeth", ids[5]),
                ("chin", np.where(chin)[0]),
            ):
                row[name] = np.percentile(d[ix], [50, 90]).tolist()
        ans[k] = row
    return ans


def compact(s):
    return " ".join(
        f"{k} {v['yaw']:.1f}" + (f"/{v['teeth'][1]:.1f}" if "teeth" in v else "")
        for k, v in s.items()
    )


def cases(v, anchor, index):
    # Controlled distortions from broad to local. Never used by fit().
    if index == 0:
        return v.copy()
    x, y, z = (v - anchor).T

    def focus(Y, Z, U, V):
        return np.exp(-0.5 * ((y - Y) ** 2 / U**2 + (z - Z) ** 2 / V**2))

    if index == 1:
        a = focus(-8.0, -10.0, 46.0, 74.0)
        b = focus(62.0, -15.0, 18.0, 22.0)
        return v + np.c_[0.05 * x * a, -3.0 * a + 1.5 * b, -7.0 * a + 2.0 * b]
    if index == 2:
        a = focus(24.0, 0.0, 48.0, 40.0)
        b = focus(140.0, -57.0, 40.0, 110.0)
        return (
            v
            + np.c_[-0.07 * x * a + 0.04 * x * b, 3.0 * b - 2.0 * a, 6.0 * a + 2.0 * b]
        )
    raise ValueError("Unknown deformation")


def run(
    tag,
    mode,
    initial="recorded",
    width=432,
    distortion=0,
    render=True,
    replay=None,
    centered=False,
    focal=None,
    pupil=0.0,
    omit=(),
    marker_source=None,
    **opts,
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    session = load(mode, width) if replay is None else replay
    if session.meta["mode"] != mode or session.meta["width"] != width:
        raise ValueError("Check replay")
    start = session.starts[initial]
    if centered or focal is not None:
        from harness.pivot_frame import assume

        start = {
            k: assume(c, session.anchor, centered=centered, focal_px=focal)
            for k, c in start.items()
        }
    cfg = Parameters(**opts)
    if mode == "photo" and distortion:
        raise ValueError("No truth in portrait")
    rest = cases(session.mesh.neutral, session.anchor, distortion)
    mesh = replace(session.mesh, neutral=rest)
    record = []
    extra = provenance = None
    if pupil:
        from pupils104 import targets

        provider = marker_source if marker_source is not None else targets
        extra, provenance = provider(session, mesh, pupil, omit)
    elif omit:
        raise ValueError("No eye observations")

    def watch(i, info, cam, v):
        row = evaluate(session, v, cam)
        record.append(row)
        name = "left"
        score = info["views"][name]
        print(
            i,
            round(monotonic() - tick, 2),
            compact(row),
            "L",
            np.round(
                [score[k] for k in ("contour", "normal", "depth")] + [info["gradient"]],
                2,
            ),
            flush=True,
        )

    cams, v, field, coeff, stats = fit(
        mesh, start, session.plates, session.anchor, cfg, watch, markers=extra
    )
    files = {}
    if render:
        compare(
            session, {"Earlier": (rest, start), "Refined": (v, cams)}, out / "fit.jpg"
        )
        files["fit.jpg"] = checksum(out / "fit.jpg")
    with (out / "field.npz").open("xb") as h:
        np.savez(h, centers=field.centers, coeff=coeff)
    files["field.npz"] = checksum(out / "field.npz")

    def item(lens):
        return {k: np.asarray(v).tolist() for k, v in asdict(lens).items()}

    package = dict(
        inputs=session.meta,
        distortion=distortion,
        eyes=provenance,
        start=initial,
        options=asdict(cfg),
        centered=centered,
        focal=focal,
        cameras={k: item(c) for k, c in cams.items()},
        series=record,
        observations=stats,
        files=files,
        seconds=round(monotonic() - tick, 2),
    )
    write(out / "neutral.json", package)
    print(tag, package["seconds"])
    return package


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("mode", choices=("photo", "exact", "instrument"))
    cli.add_argument("--pupil", type=float, default=0.0)
    cli.add_argument("--omit", nargs="+", default=())
    cli.add_argument("--width", type=int, default=432)
    cli.add_argument("--distortion", type=int, default=0)
    cli.add_argument("--focal", type=float)
    cli.add_argument("--centered", action="store_true")
    cli.add_argument("--initial", default="recorded")
    cli.add_argument("--skip-render", dest="render", action="store_false")
    for k, v in asdict(Parameters()).items():
        cli.add_argument("--" + k, type=type(v), default=v)
    run(**vars(cli.parse_args()))
