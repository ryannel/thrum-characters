"""Test optical hypotheses against supported dark cores in unchanged images."""

import argparse
from time import monotonic
from neutral104 import read, write, valid, IMAGES, checksum, load
from predict104 import package, read_eyes
from closure105 import OUT
from inspection.entrance_pupil import compare, measured, seat
from plates import clay
from smile104 import panel


def plot(groups, w=340):
    headers = ["Reference", *groups[0][1].keys()]
    rows = []
    for (name, src), versions in groups:
        cells = [(src[0], name + f"    {src[1]:.2f} mm²")]
        for image, obs in versions.values():
            sub = f"{obs['pupil_mm2']:.2f} mm²"
            sub += (
                f"    miss {obs['error']:.2f} mm"
                if obs["status"] == "visible"
                else "    Hidden"
            )
            cells.append((image, sub))
        rows.append(cells)
    return panel(headers, (w, round(0.565 * w)), rows)


def predict(session, state, samples, book, act, seats, light):
    mesh = session.mesh
    v = state.neutral if act == "neutral" else state.action
    targets = {"Surface": (v, {}), "Dome": (seat(mesh, v, 0.0)[0], {})}
    for d in seats:
        targets["Refracted" if d == 0.0 else f"Back {d:.2f} mm"] = seat(mesh, v, d)
    tiles = []
    results = {}
    for a, k, side, pl, rgb, center in samples:
        if a != act:
            continue
        key = k + "_" + side
        claim = book["observations"][a][key]
        probe = dict(status="supported", xy=pl.uv(center), area=claim["area"])
        variants = {}
        results[key] = {}
        for name, (model, caps) in targets.items():
            f, globe, through, rays = measured(
                state.cameras[k], pl, mesh, model, side, caps.get(side)
            )
            res = compare(probe, f, globe, pl.step)
            if rays is not None:
                res["transmitted"] = int(rays.passed.sum())
            variants[name] = (
                clay(f, pl.step, light=light if k == "left" else -light),
                res,
            )
            results[key][name] = res
        tiles.append(((key, (rgb, claim["area"])), variants))
        print(
            act,
            key,
            round(claim["area"], 2),
            [round(o["pupil_mm2"], 2) for o in results[key].values()],
            flush=True,
        )
    return results, tiles


def run(tag, source="inspect1c7", seats=(0.0, 1.45), light=43.0):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    session = load("photo", 432)
    state = package(source, session)
    skull = read(IMAGES / "skullcheck3/pairs.json")
    path = IMAGES / "eyesfix1/eye.json"
    eyes = read(path)
    samples = list(read_eyes(session, skull))
    rows = {}
    views = []
    files = {}
    for act in ("neutral", "smile"):
        rows[act], tiles = predict(session, state, samples, eyes, act, seats, light)
        plot(tiles).save(out / (act + ".jpg"), quality=96, subsampling=0)
        files[act] = checksum(out / (act + ".jpg"))
        if act == "neutral":
            views.extend(
                [
                    t
                    for t in tiles
                    if t[0][0] in ("left_L", "right_R", "front_L", "right45_R")
                ]
            )
    plot(views).save(out / "control.jpg", quality=97, subsampling=0)
    files["control"] = checksum(out / "control.jpg")
    write(
        out / "result.json",
        dict(
            actor=session.meta,
            placement=state.path,
            source=source,
            results=rows,
            files=files,
            observations=checksum(path),
            seats=seats,
            light=light,
            seconds=round(monotonic() - start, 2),
        ),
    )
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="inspect1c7")
    cli.add_argument("--seats", type=float, nargs="+", default=[0.0, 1.45])
    cli.add_argument("--light", type=float, default=43.0)
    run(**vars(cli.parse_args()))
