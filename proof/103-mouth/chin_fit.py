"""Fit skin motion from the paired profile outline. Do not feed the other view."""

from time import monotonic
import argparse
import numpy as np
from chin_master import rig
from chin_layers import points
from perform import change
from interior import components
from installed import install
from mouth103 import read, valid, OUT, CACHE, checksum, identity
from outline_run import evidence
from inspection.chin_motion import Mandible
from harness.jaw_coupling import correction, estimate


def solve(table, point, cameras, k, pitch):
    side = 1 if k == "right" else -1
    ref = table["photo"]["52/21"]
    if "failed" in ref or ref["peak"] > 1.0:
        raise ValueError("Check reference support")
    group = []
    modes = []
    for name in sorted(cameras):
        row = table["live/" + name]["52/21"]
        if "failed" in row or row["peak"] > 1.5:
            continue
        J = cameras[name][k].differential(point) * np.array([[side], [1.0]]) * pitch
        modes.append(name)
        group.append((J, ref["support"], row["support"]))
    if len(group) < 2:
        raise ValueError("Insufficient independent camera trials")
    return group, modes


def run(
    label,
    witness="witness3",
    master="slip3",
    actions=("aa", "ee", "smile", "labial", "bite"),
    sides=("left",),
    setting="origin2",
    skull_tag="skullcheck3",
    shared="commonfix1",
    amount=1.0,
):
    tick = monotonic()
    path = OUT / valid(witness) / "supports.json"
    rec = read(path)
    if (
        rec["master"] != identity(master)
        or rec["level"] != 2
        or rec["setting"] != checksum(CACHE / setting / "placement.json")
        or rec["skull"] != checksum(CACHE / skull_tag / "pairs.json")
        or len(set(sides)) != len(sides)
        or not 0.25 <= amount <= 1.2
    ):
        raise ValueError("Check source and measurement")
    _, cams, records, skull = evidence(setting, skull_tag, shared)
    f, p, upper, lower, span, mask, skin = rig(master)
    n = len(mask)
    ids = points(p[:n], span, f.seam, mask)
    rows = {}
    for k in actions:
        state = f.rec["actions"][k]["controls"]
        if state.get("Detail " + k.title()) != 1.0:
            raise ValueError("No independent pose")
        pos = change(f.keys, state)
        q = pos + f.origin
        jaw = Mandible.from_rows(p, q, upper, lower)
        site = q[ids].mean(0)
        data = []
        choices = {}
        for view in sides:
            entry = k + "_" + view
            if entry not in rec["reports"]:
                continue
            group, modes = solve(
                rec["reports"][entry]["tests"],
                site,
                cams,
                view,
                float(records[view]["pitch"]),
            )
            data.append(group)
            choices[view] = modes
        shift, details = estimate(data)
        delta, status = correction(
            p[:n],
            q[:n],
            jaw,
            span,
            f.seam,
            mask,
            skin,
            mix=1.0,
            smooth=9.0,
            limit=0.38,
            observation=(ids, shift * amount),
        )
        target = pos.copy()
        target[:n] += delta
        contacts = components(target, f.t, f.r)[0]
        if contacts or not np.array_equal(target[:n][mask], pos[:n][mask]):
            raise ValueError((k, contacts))
        rows[k] = (
            delta,
            target,
            dict(
                measurement=checksum(path),
                cameras=choices,
                estimates=details,
                amount=amount,
                sagittal=shift.tolist(),
                achieved=delta[ids].mean(0).tolist(),
                solver=status,
            ),
        )
        print(k, shift.round(2), delta[ids].mean(0).round(2), status, flush=True)
    if not rows or len(rows) != len(actions):
        raise ValueError("Check action list")
    install(master, label, "chin", tick, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--master", default="slip3")
    cli.add_argument("--witness", default="witness3")
    cli.add_argument(
        "--actions", nargs="+", default=["aa", "ee", "smile", "labial", "bite"]
    )
    cli.add_argument("--sides", nargs="+", default=["left"], choices=["left", "right"])
    cli.add_argument("--amount", type=float, default=1.0)
    run(**vars(cli.parse_args()))
