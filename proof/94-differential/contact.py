"""Cross-check lips, lids, planted feet and card motion after layering the sculpt."""

from pathlib import Path
import numpy as np
import sys, os, time, json, importlib.util, subprocess

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/diff94"


def external(study, name):
    folder = ROOT / "proof" / study
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location(
        study + "_" + name, folder / (name + ".py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eyes = external("88-eyes", "playback")
voice = external("92-speech", "audit")
hair = external("93-groom", "audit")
from rig import digest


def run(n, root=CACHE, study="94"):
    start = time.monotonic()
    out = root / n
    third = (ROOT / ".cache/speech92" / n / "Pickup.json").exists()
    clips = ["Approach", "Reply"] + (["Pickup"] if third else [])
    file = out / "roundtrip.glb"
    identity = digest(file)
    if json.loads((out / "publish.json").read_text())["sha256"] != identity:
        raise ValueError("Wrong published GLB")
    subprocess.run(
        ["node", "proof/84-take/check.mjs", n],
        check=True,
        cwd=ROOT,
        env={**os.environ, "STUDY": study, "THIRD": str(int(third)), "VARIANT": ""},
    )
    blink = eyes.replay(file)
    report = dict(glb=identity, blink=blink, clips={}, hair={})
    if np.max(blink[:4]) > 0 or np.min(blink[4][0]) < 15:
        raise ValueError(f"{n} blink failed")
    for line in clips:
        result = voice.audit(n, line, root=root)
        report["clips"][line] = result
        print(n, line, result["stats"], flush=True)
        if result["stats"]["maxGap"] > 0.08:
            raise ValueError("Lip margin slip")
    for line, wind in [(clip, 0) for clip in clips] + [
        ("Approach", s) for s in (-1, 1)
    ]:
        os.environ["GROOM_WIND"] = str(wind)
        hair.test(n, "groom", out, clip=line)
        key = line + (f"-wind{wind:+d}" if wind else "")
        result = json.loads((out / ("motion-" + key + ".json")).read_text())["summary"]
        report["hair"][key] = result
        if result["head"] or result["coat"] or result["maxRootMm"] > 0.3:
            raise ValueError(f"Hair transfer failed {n} {key}")
    os.environ["GROOM_WIND"] = "0"
    if digest(file) != identity:
        raise ValueError("File changed during readback")
    report["seconds"] = round(time.monotonic() - start, 2)
    (out / "contact.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
