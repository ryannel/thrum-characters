"""Light a saved master under a measured recipe using the same clay setup."""

import argparse
from cache100 import valid
from target import HOME, read, write, digest
from response100 import load_recipe, POSES
import atelier
import perform


def run(
    label,
    state,
    tag,
    master=None,
    part="head",
    size=685,
    level=4,
    samples=20,
    light=43,
    yaw=0.0,
    pitch=0.0,
    camera_key="",
):
    recipes, args, raw, cam = load_recipe(label)
    src = valid(master or recipes["master"])
    recipe = recipes["actions"][state]["controls"]
    saved = perform.actions
    try:
        perform.actions = lambda: {state: recipe}
        atelier.run(
            src,
            tag=valid(tag),
            yaw=yaw,
            pitch=pitch,
            light=light,
            size=size,
            level=level,
            samples=samples,
            part=part,
            state=state,
            camera_key=camera_key,
            source=args["src"],
        )
    finally:
        perform.actions = saved
    path = HOME / src / (tag + ".json")
    report = read(path)
    report.update(recipe=digest(HOME / label / "recipes.json"), controls=recipe)
    write(path, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--state", required=True, choices=POSES)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--master")
    cli.add_argument("--part", default="head")
    cli.add_argument("--size", type=int, default=685)
    cli.add_argument("--level", type=int, default=4)
    cli.add_argument("--samples", type=int, default=20)
    cli.add_argument("--light", type=float, default=43.0)
    cli.add_argument("--yaw", type=float, default=0.0)
    cli.add_argument("--pitch", type=float, default=0.0)
    cli.add_argument("--camera-key", default="")
    run(**vars(cli.parse_args()))
