"""Generate unseen shop houses from fixed seeds, then reload and measure each one."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter
from ....receipts import atomic_write_json, sha256_file
from ..compile import code_digest, compile_row
from ..locks import compare
from ..plan import plans
from ..recipe import recipe

# Vary the fit while keeping the agreed range and a balanced mix of trades.
# No seed, dimension or finish is chosen using a geometry test result.
SAMPLES = [(12807, 7.16), (9081, 8.19)]
TRADES = ["General", "Draper", "Produce", "Bakery", "Books", "Tea", "Barber"]


def draw(seed, width):
    rng = Random(f"open shops {seed}")
    trades = rng.sample(TRADES, len(TRADES))
    layout, art = recipe(seed, len(trades), round(width * len(trades), 3), corner=False)
    for index, (kind, lot, style) in enumerate(
        zip(trades, layout["lots"], art["lots"], strict=True)
    ):
        old = lot["width"]
        lot["width"] = max(6.7, old)
        for floor in lot["floors"]:
            for box in floor:
                box[0] = round(box[0] * lot["width"] / old, 3)
        style.update(
            shop="General" if kind == "Barber" else kind, label=kind.upper() + "  &  CO"
        )
        if kind == "Barber":
            style["extras"] = ["barber", "board"]
        elif kind == "Books":
            style["extras"] = ["sign"]
        else:
            style["extras"] = rng.choice([["board"], ["awning"], ["sign"], []])
    layout["length"] = round(sum(lot["width"] for lot in layout["lots"]), 3)
    plans(layout, art, [lot["id"] for lot in layout["lots"]])
    return layout, art


def method():
    base = Path(__file__).resolve().parents[1]
    files = [
        "research/retail.py",
        "recipe.py",
        "audit.py",
        "traverse.py",
        "export-route.mjs",
        "route.mjs",
        "locks.py",
    ]
    return dict(
        shell=code_digest("shell"),
        full=code_digest("full"),
        tests={name: sha256_file(base / name) for name in files},
        samples=[list(x) for x in SAMPLES],
    )


def prepare(out):
    out.mkdir(exist_ok=True, parents=True)
    inputs = {}
    for seed, width in SAMPLES:
        layout, style = draw(seed, width)
        for file, value in (("layout.json", layout), ("style.json", style)):
            name = f"{seed}/{file}"
            path = out / name
            atomic_write_json(path, value)
            inputs[name] = sha256_file(path)
    atomic_write_json(out / "freeze.json", dict(method=method(), inputs=inputs))


def test(out):
    from ..audit import audit

    start = perf_counter()
    freeze = json.loads((out / "freeze.json").read_text())

    def check():
        if method() != freeze["method"] or any(
            sha256_file(out / f) != v for f, v in freeze["inputs"].items()
        ):
            raise ValueError(
                "Method or inputs changed since preparation. Start a new series."
            )

    check()
    results = []
    for seed, _ in SAMPLES:
        base = out / str(seed)
        spec, style = base / "layout.json", base / "style.json"
        ids = [q["id"] for q in json.loads(spec.read_text())["lots"]]
        shell = compile_row(spec, style, base / "shell", [], out / "lots", road=False)
        full = compile_row(spec, style, base / "inside", ids, out / "lots", road=False)
        for a, b in zip(shell["lots"], full["lots"], strict=True):
            where = base / "checks" / a["id"]
            src = base / "shell" / a["path"]
            home = base / "inside" / b["path"]
            via = json.loads((home / "building.json").read_text())
            report = audit(home, where)
            fixed = compare(
                src / "building.glb", home / "building.glb", where / "locks"
            )
            check()
            record = dict(
                seed=seed,
                id=b["id"],
                label=via["rooms"][0]["name"],
                glb_sha256=b["glb_sha256"],
                width=via["design"]["width"],
                floors=len(via["levels"]),
                doors=len(via["doors"]),
                rooms=len(via["rooms"]),
                headroom=report["stair"]["headroom_m"],
                locked=fixed["bit_exact"],
                poses=report["walkthrough"]["positions"],
                passed=report["passed"] and fixed["bit_exact"],
                reused=b["cache_hit"],
                seconds=b["seconds"],
            )
            print("RETAIL", record, flush=True)
            results.append(record)
            atomic_write_json(
                out / "results.json",
                dict(
                    freeze=sha256_file(out / "freeze.json"),
                    results=results,
                    wall=perf_counter() - start,
                ),
            )
    return all(r["passed"] for r in results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    if args.prepare:
        prepare(args.out)
    else:
        raise SystemExit(0 if test(args.out) else 1)
