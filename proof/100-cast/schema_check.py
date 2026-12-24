"""Run Comfy's validator on the exact current graphs, without inference or a server.

Only the inventories of model filenames and input filenames are fixtures.
No weights or subject images are opened, staged or requested by this check.
"""

import argparse
import asyncio
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import tempfile
import sys
import json
from unittest.mock import patch
from cache100 import STORE, HERE, read, models
from fields100 import VIEWS
from wire import package, compile_flow

EXTRAS = (
    "minimax_h3",
    "advanced_samplers",
    "custom_sampler",
    "model_advanced",
    "bg_removal",
    "images",
    "trellis2",
    "save_3d",
)


def inputs():
    from character100 import CHOICE

    return [
        *[k + ".png" for k in CHOICE],
        "body.png",
        "portrait.png",
        "profile.png",
        *["saved_" + x + ".png" for x in VIEWS],
    ]


def inventory():
    names = defaultdict(list)
    for n in list(models()) + list(read(HERE / "geometry-pins.json")):
        folder, name = n.split("/")
        names[folder].append(name)
    return dict(names)


def cases():
    for source in ("references", "prompts", "replay"):
        for profile in [False] if source == "replay" else [True, False]:
            for turn in (False, True):
                label = (
                    source + ("_profile" if profile else "") + ("_turn" if turn else "")
                )
                yield label, compile_flow(source, profile=profile, turn=turn)


def boot(base, root, *, cpu=True):
    sys.path.insert(0, str(base.resolve()))
    import comfy.options

    sys.argv = [
        "thrum",
        *(["--cpu"] if cpu else []),
        "--offline",
        "--disable-metadata",
        "--base-directory",
        str(root),
        "--disable-all-custom-nodes",
    ]
    comfy.options.enable_args_parsing()
    import nodes
    import execution
    import folder_paths

    return nodes, execution, folder_paths


async def load(base, root, nodes):
    package(root)
    for name in EXTRAS:
        p = base / "comfy_extras" / ("nodes_" + name + ".py")
        if not await nodes.load_custom_node(
            str(p.resolve()), module_parent="comfy_extras"
        ):
            raise ImportError(p)
    if not await nodes.load_custom_node(str(root / "custom_nodes/thrum_capture")):
        raise ImportError("Thrum adapter")


def registry(nodes):
    # Old-style Python nodes and the newer schema API coexist on this build.
    used = {n["class_type"] for _, graph in cases() for n in graph.values()}
    result = {}
    for name in sorted(used):
        cls = nodes.NODE_CLASS_MAPPINGS[name]
        if hasattr(cls, "GET_NODE_INFO_V1"):
            info = cls.GET_NODE_INFO_V1()
        else:
            args = cls.INPUT_TYPES()
            info = dict(
                name=name,
                display_name=nodes.NODE_DISPLAY_NAME_MAPPINGS.get(name, name),
                input=args,
                input_order={k: list(v) for k, v in args.items()},
                output=cls.RETURN_TYPES,
                output_name=getattr(cls, "RETURN_NAMES", cls.RETURN_TYPES),
                output_node=getattr(cls, "OUTPUT_NODE", False),
                output_is_list=[False] * len(cls.RETURN_TYPES),
                is_input_list=False,
                description="",
                python_module=getattr(cls, "RELATIVE_PYTHON_MODULE", "nodes"),
                category=cls.CATEGORY,
            )
        if name == "LoadImage":
            slot = info["input"]["required"]["image"]
            info["input"]["required"]["image"] = (inputs(), *slot[1:])
        result[name] = info
    return result


async def check(base, root, graphs, api, dump):
    nodes, execution, paths = api
    original = paths.get_filename_list
    known = inventory()

    def filenames(category, *a, **kw):
        if category in known:
            return known[category]
        return original(category, *a, **kw)

    (root / "input").mkdir(exist_ok=True, parents=True)
    with (
        patch.object(paths, "get_filename_list", side_effect=filenames),
        patch.object(
            paths, "exists_annotated_filepath", side_effect=inputs().__contains__
        ),
    ):
        await load(base, root, nodes)
        if dump:
            dump.parent.mkdir(exist_ok=True, parents=True)
            dump.write_text(json.dumps(registry(nodes), indent=2, allow_nan=False))
        for label, g in graphs:
            if "output" in g and "workflow" in g:
                g = g["output"]
            valid, error, output, issues = await execution.validate_prompt(
                "offline", deepcopy(g), None
            )
            if not valid or issues:
                raise ValueError((label, error, issues))
            required = {
                k
                for k, n in g.items()
                if n["class_type"] in ("SaveGLB", "ThrumFields", "ThrumPlate")
            }
            if set(output) != required:
                raise ValueError("Partial validation")
            print(label, len(g), len(required), "checked", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dump", type=Path)
    cli.add_argument("--comfy", type=Path, default=STORE / "interfaces/comfy")
    cli.add_argument("graphs", type=Path, nargs="*")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        api = boot(args.comfy, root)
        jobs = [(f.stem, read(f)) for f in args.graphs] if args.graphs else cases()
        asyncio.run(check(args.comfy, root, jobs, api, args.dump))
