"""Reapply the frozen evaluation to the separate men's swimwear archive."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys

import bank
import recipe

HERE = bank.HERE
PRIMARY = bank.ROOT / ".cache/references82"
STORE = PRIMARY / "swimmer-v2"
REVIEW = STORE / "review"
VERSION = "swimmer-v2"
MEN = ("arun", "ivar", "lev")


def configure():
    # An entry point, always in its own process. Put every mutable study index
    # in a different namespace before the frozen modules bind bank.* at import.
    if "sets" in sys.modules and sys.modules["sets"].VERSION != VERSION:
        raise RuntimeError("Run swimmer_review.py in a separate process")
    recipe.VERSION = VERSION
    bank.BANK, bank.REVIEW = STORE, REVIEW
    bank.LOCK = HERE / "swimmer-sources.json"
    bank.TITLES.update(
        {
            recipe.BODY: "Men’s swim briefs · 8K",
            recipe.MAPS: "Swim briefs · fields · 4K",
            recipe.PLANE: "Swim briefs · filtered depth slopes",
        }
    )
    import sets

    sets.APPROVALS = HERE / "swimmer-approvals.json"
    sets.CAPTURES = HERE / "swimmer-captures.json"
    return sets


@contextmanager
def shared_index():
    # Use the shared publisher's lock, not the revision's lock.
    previous = bank.BANK
    bank.BANK = PRIMARY
    try:
        with bank.updating(PRIMARY / "review/catalog.json") as index:
            yield index
    finally:
        bank.BANK = previous


def publish(names):
    """Expose immutable review objects on loopback. Keep every v1 pointer intact."""
    index = bank.read(REVIEW / "catalog.json")
    target = PRIMARY / "review"
    target.mkdir(exist_ok=True, parents=True)
    for path in REVIEW.iterdir():
        if not re.fullmatch(r"[a-f0-9]{64}\.(json|png|jpg)", path.name):
            continue
        dest = target / path.name
        if dest.exists() and not dest.is_symlink() and dest.samefile(path):
            continue
        if path.is_symlink() or bank.filehash(path) != path.stem:
            raise ValueError(f"Bad private blob {path.name}")
        if not dest.exists() and not dest.is_symlink():
            os.link(path, dest)
        elif dest.is_symlink() or bank.filehash(dest) != path.stem:
            bank.atomic(dest, path.read_bytes())
    with shared_index() as catalog:
        for name in names:
            row = catalog.setdefault(name, {})
            for role, value in index[name].items():
                row["v2-" + role] = value


def run(name, action, pin=None, decision=None):
    if name not in MEN:
        raise ValueError("Unexpected revision")
    sets = configure()
    if action == "preview":
        bank.register(name, recipe.BODY)
        bank.publish([name], only=[recipe.BODY])
        result = bank.read(REVIEW / "catalog.json")[name][recipe.BODY]
    elif action == "intake":
        import swimmer

        swimmer.configure(name)
        import intake

        intake.RECEIPTS = sets.CAPTURES
        cap = intake.retain(name)
        result = dict(roles=cap["roles"], reason=cap["reason"])
    else:
        result = sets.run(name, action, pin, decision)
        if result["issues"] or action == "plan":
            return result
    publish([name])
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action",
        choices=["preview", "intake", "evaluate", "accept", "plan", "replay", "export"],
    )
    cli.add_argument("name", choices=MEN)
    cli.add_argument("--pin")
    cli.add_argument("--decision")
    cli.add_argument("--group", choices=["body", "head", "detail"])
    cli.add_argument("--view")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.action == "export":
        if not (args.view and args.output and args.group):
            cli.error("Supply --group, --view and --output")
        configure().export(args.name, args.group, args.view, args.output)
    else:
        result = run(args.name, args.action, args.pin, args.decision)
        print(json.dumps(result, indent=2))
        if result.get("issues"):
            sys.exit(1)
