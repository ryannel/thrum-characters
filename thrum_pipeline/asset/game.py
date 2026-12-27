"""Generate a small, independent first-person SDK example. No changes to an existing game."""

from pathlib import Path
import shutil
import subprocess
from ..receipts import atomic_write_json, atomic_write_bytes
from .capture import read


def scripts(scene, game):
    root = Path(__file__).parent / "sample"
    code = (root / "rules.rs.in").read_text()
    asset = scene["level"].split(".")[0].replace("-", "_")
    leaves = []
    for d in scene["doors"]:
        name = Path(d["model"]).stem.upper()
        w, h, depth = d["size_m"]
        leaves.append(
            f"        (art::r#{asset}::{d['mark'].upper()}, art::r#{asset}_parts::{name}, {w:.5f}, {h:.5f}, {min(depth, 0.09):.5f}),"
        )
    code = (
        code.replace("@ASSET@", asset.upper())
        .replace("@N@", str(len(leaves)))
        .replace("@LEAVES@", "\n".join(leaves))
        .replace("@MODULE@", asset)
    )
    atomic_write_bytes(game / "src/rules.rs", code.encode())
    atomic_write_bytes(game / "src/lib.rs", (root / "lib.rs").read_bytes())
    # The control and experimental plans differ only by a real E press.
    for name, key in [("closed", False), ("enter", True)]:
        script = [
            dict(at=0.1, key="W", **{"for": 1.09}),
            dict(at=2.1, key="W", **{"for": 1.42}),
        ]
        if key:
            script.append(dict(at=1.30, key="E"))
        atomic_write_json(
            game / (name + ".json"),
            dict(rate=15, seconds=3.72, script=sorted(script, key=lambda x: x["at"])),
        )


def make(executable, source, out):
    if out.exists():
        raise FileExistsError("Use a new game directory to protect edits")
    subprocess.run(
        [
            str(executable.resolve()),
            "new",
            str(out.resolve()),
            "--template",
            "3d-empty",
        ],
        check=True,
    )
    shutil.copytree(source / "assets", out / "assets", dirs_exist_ok=True)
    scripts(read(source / "scene.json"), out)
    r = subprocess.run(
        [str(executable.resolve()), "check", "--cook", "--message-format", "json"],
        cwd=out,
        capture_output=True,
        text=True,
    )
    atomic_write_bytes(out / "check.json", r.stdout.encode())
    if r.returncode or not read(out / "check.json").get("success"):
        raise ValueError(
            f"Thrum game check failed. See {out / 'check.json'}\n" + r.stderr[-520:]
        )
