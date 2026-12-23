"""Run a clean, engine-only import, then compare with a separate decoder outside it."""

from pathlib import Path
import argparse, os, json, time, subprocess, hashlib
from sheet import ROOT, CACHE, sheet

HERE = Path(__file__).parent.resolve()
GODOT = Path(os.environ.get("GODOT", CACHE / "Godot.app/Contents/MacOS/Godot"))


def digest(src):
    with src.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(n, tag, source, mode):
    start = time.monotonic()
    out = CACHE / n / tag
    out.mkdir(exist_ok=True, parents=True)
    file = ROOT / ".cache" / source / n / "roundtrip.glb"
    identity = digest(file)
    args = {
        "full": ["120", "keep"],
        "keep": ["30", "keep"],
        "source": ["60", "strip"],
        "selected": ["60", "strip"],
        "bounded": ["60", "strip"],
    }.get(mode, ["30", "strip"])
    render = mode in ("render", "pilot", "selected", "bounded")
    opts = (
        ["--rendering-driver", "metal", "--single-window"] if render else ["--headless"]
    )
    if render:
        args.append(str(ROOT / ".cache/take84" / n / "take.json"))
    if mode == "pilot":
        args.append("pilot")
    if mode == "bounded":
        args.append("bounded")
        subprocess.run(
            ["node", ROOT / "pipeline/take_bounds.mjs", file, out / "bounds.json"],
            check=True,
        )
    cmd = [
        str(GODOT),
        "--path",
        str(HERE / "project"),
        "--log-file",
        str(out / "engine.log"),
        "--audio-driver",
        "Dummy",
        "--disable-vsync",
        *opts,
        "--script",
        "res://review.gd",
        "--",
        str(file),
        str(out),
        *args,
    ]
    print(n, mode, flush=True)
    with (out / "terminal.log").open("w") as log:
        proc = subprocess.run(
            cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=150
        )
    text = (out / "terminal.log").read_text()
    if proc.returncode or "ERROR:" in text:
        raise ValueError(text[-1600:])
    if digest(file) != identity:
        raise ValueError("File changed during import")
    if render:
        sheet(n, tag)
    subprocess.run(["node", HERE / "compare.mjs", file, out], check=True)
    record = dict(
        seconds=round(time.monotonic() - start, 2),
        glb=identity,
        engine=text.splitlines()[0],
        source=source,
        mode=mode,
    )
    (out / "record.json").write_text(json.dumps(record, indent=2))
    print(n, record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--source", default="diff94")
    p.add_argument("--tag", default="clean")
    p.add_argument(
        "--mode",
        choices=["full", "render", "pilot", "keep", "source", "selected", "bounded"],
        default="render",
    )
    a = p.parse_args()
    for n in a.names:
        run(n, a.tag, a.source, a.mode)
