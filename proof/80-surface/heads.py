"""Run one offline recipe on reviewed hairless turnarounds, with independent native checks.

Publication remains separate. Pass --show to use the private viewer. The default
takes the shortest route to a ten-camera sculpt. --history also builds all nine
earlier prefixes with the same registration.
"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys
from assessment import read
from finish import recipe_and_key
from make_heads import CACHE_ROOT, HERE, ROOT, name, signature


def plan(args):
    build = read(HERE / "recipe.json")
    recipe_path = getattr(args, "recipe", None) or HERE / "current.json"
    finish = read(recipe_path)
    code = signature()
    recipe, revision, solver = recipe_and_key(
        dict(recipe=build, recipeSource=code), finish
    )
    parent = args.parent or "raw-" + code[:10] + "-" + solver_id(build)
    target = args.tag or "head-" + solver
    if parent == target:
        raise ValueError("The initial and refined outputs need separate names")

    def task(tool, *argv):
        return [sys.executable, "-u", str(HERE / (tool + ".py")), *map(str, argv)]

    people = args.people
    show = ["--show"] if args.show else []
    stages = "all" if args.history else "10"
    shared = ["--seed", str(args.seed)]
    approval = ["--review", args.review] if args.review else []
    out = args.out or CACHE_ROOT / "reports" / target / str(args.seed) / (
        "-".join(people)
    )
    commands = [
        task(
            "checked_build",
            *people,
            *shared,
            "--tag",
            parent,
            "--stages",
            stages,
            "--export-all",
            "--resume",
            *show,
            *approval,
        ),
        task(
            "assessment",
            *people,
            *shared,
            "--tag",
            parent,
            "--stages",
            stages,
            "--out",
            out / "parent",
            *(["--live"] if args.show else []),
        ),
        task(
            "finish",
            *people,
            "--recipe",
            recipe_path,
            *shared,
            "--parent",
            parent,
            "--tag",
            target,
            "--resume",
            *show,
        ),
        task(
            "assessment",
            *people,
            *shared,
            "--tag",
            target,
            "--out",
            out / "refined",
            *(["--live"] if args.show else []),
        ),
        *(
            task(
                "local_review",
                *people,
                *shared,
                "--tag",
                parent,
                "--stage",
                stage,
                "--out",
                out / "parent-turns",
                *show,
            )
            for stage in (
                range(1, len(build["ordering"]) + 1)
                if args.history
                else (len(build["ordering"]),)
            )
        ),
        *(
            [
                task(
                    "contributions",
                    *people,
                    "--manifest",
                    out / "parent" / "exports.json",
                    "--reviews",
                    out / "parent-turns",
                    "--out",
                    out / "contributions.csv",
                )
            ]
            if args.history
            else []
        ),
        task(
            "local_review",
            *people,
            *shared,
            "--tag",
            target,
            "--out",
            out / "turns",
            *show,
        ),
        task(
            "turn_compare",
            *people,
            "--before",
            out / "parent-turns",
            "--after",
            out / "turns",
            "--out",
            out / "changes.csv",
        ),
        task(
            "cast_review",
            *people,
            "--before",
            out / "parent",
            "--after",
            out / "refined",
            "--before-turns",
            out / "parent-turns",
            "--after-turns",
            out / "turns",
            "--output",
            out / "comparison.md",
        ),
        task(
            "feature_checks",
            *people,
            *shared,
            "--tag",
            target,
            "--out",
            out / "sections",
        ),
        task(
            "surface_support", *people, *shared, "--tag", target, "--out", out / "area"
        ),
    ]
    outputs = {
        p: CACHE_ROOT
        / "sheets"
        / p
        / f"{args.seed}-clean"
        / (target + "-10")
        / "sculpt"
        / "head.glb"
        for p in people
    }
    return commands, outputs, out


def solver_id(data):
    from hashlib import sha256

    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:10]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("people", nargs="+", type=name)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument(
        "--recipe", type=Path, help="frozen finishing recipe for the entire batch"
    )
    parser.add_argument(
        "--review", help="hash of an approved review when preparing a new input"
    )
    parser.add_argument(
        "--parent", type=name, help="reuse this name for the initial fit"
    )
    parser.add_argument("--tag", type=name, help="reuse this name for the refinement")
    parser.add_argument(
        "--out", type=Path, help="directory for fixed-camera measurements"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="advance private viewer after checking the GLB",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="also export and measure intermediate fits",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="print commands without changing the viewer or any files",
    )
    args = parser.parse_args()
    if args.recipe:
        args.recipe = args.recipe.resolve()
    if args.review and len(args.people) != 1:
        parser.error("An approval belongs to one sheet")
    if len(set(args.people)) != len(args.people):
        parser.error("Duplicate character")
    if args.out:
        args.out = args.out.resolve()
    commands, outputs, out = plan(args)
    if args.plan:
        import shlex

        for command in commands:
            print(shlex.join(command))
        return
    for cmd in commands:
        subprocess.run(
            cmd, cwd=ROOT, env=dict(os.environ, THRUM_OFFLINE="1"), check=True
        )
    for person, file in outputs.items():
        key = read(file.with_name("card.json"))["key"]
        print(person, key, file)
        if args.show:
            print(f"http://127.0.0.1:5204/work/{person}~clean/?view=front")
    print("Inspection required. Reports in", out)


if __name__ == "__main__":
    main()
