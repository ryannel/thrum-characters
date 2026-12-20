"""Offline Phase 1 runner. Inputs are never requested by this command."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from sculpt.job import run  # noqa: E402
import reel  # noqa: E402
from priors import HOOKS  # noqa: E402


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recipes", nargs="+")
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--home", type=Path, default=ROOT / ".cache/sculpt81")
    cli.add_argument("--inputs", type=Path)
    args = cli.parse_args()
    failed = False
    for name in args.recipes:
        path = Path(name) if name.endswith(".json") else HERE / (name + ".json")
        recipe = json.loads(path.read_text())
        adapter = (
            reel.observe if recipe["inputs"].get("generator") == "reel.py" else None
        )
        result = run(
            recipe,
            args.home,
            plan=args.plan,
            source=args.inputs,
            adapter=adapter,
            constraints=HOOKS,
            witnesses={"open": reel.open_reel, "stop": reel.stopped_reel},
        )
        print(json.dumps(result), flush=True)
        failed |= bool(result["issues"])
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
