"""Public double-resolution test. Score unseen rays against both possible interiors."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from sculpt.job import run  # noqa: E402
from sculpt.checks import measure  # noqa: E402
from sculpt.surface import Surface  # noqa: E402
import reel  # noqa: E402
from measure import compare  # noqa: E402


def evaluate(home):
    recipe = json.loads((HERE / "reel.json").read_text())
    bank = home / "review"
    blocked = [
        o for o, _, _ in reel.observe(recipe, True) if o.name not in recipe["fit"]
    ]
    axial = blocked[-1]
    open_axial = list(reel.observe(recipe))[-1][0]
    bore = axial.valid & ~open_axial.valid
    results = {}
    for step, extra in ((0.017, False), (0.0085, False), (0.017, True)):
        if extra:
            recipe["fit"].append("Axial")
            recipe["decision"] = (
                "The axial mask now enters the fit. New angle stays withheld. No explicit bore constraint."
            )
            recipe["stages"][0]["note"] = (
                "Intersection with one extra axial observation, no bore prior."
            )
            recipe["stages"][3]["note"] = (
                "Known target mesh for comparison. The solver receives rendered fields only."
            )
            recipe["stages"][4]["note"] = (
                "The internal stop conflicts with the extra axial view. Compare the ten-view run."
            )
        recipe["step"] = step
        r = run(
            recipe,
            home,
            adapter=reel.observe,
            witnesses={"open": reel.open_reel, "stop": reel.stopped_reel},
        )
        results["axialFit" if extra else str(step)] = data = compare(bank, r)
        for label, info in data["stages"].items():
            mesh, _ = Surface.reload(bank / info["glb"])
            check = measure(mesh, blocked, 0.03)["Axial"]
            hit, _, depth = axial.render(mesh.xyz, mesh.faces)
            ok = (hit >= 0) & bore
            info["axialBore"] = dict(
                rays=int(bore.sum()),
                agreesWithThrough=int((bore & ~ok).sum()),
                agreesWithStopAt30mm=int((ok & (abs(depth - axial.z) <= 0.03)).sum()),
                blockedTargetIoU=check["iou"],
                blockedTargetRangeAgreement=check["depth"]["within"],
                medianObservedHeightM=float(np.median(depth[ok])) if ok.any() else None,
            )
            if label in ("depth", "both"):
                assert info["views"]["New angle"][0] > 0.90
        assert data["stages"]["stop"]["axialBore"]["agreesWithStopAt30mm"] == int(
            bore.sum()
        )
        assert data["stages"]["open"]["axialBore"]["agreesWithThrough"] == int(
            bore.sum()
        )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path, default=ROOT / ".cache/sculpt81")
    args = cli.parse_args()
    print(json.dumps(evaluate(args.home), indent=2, allow_nan=False))
