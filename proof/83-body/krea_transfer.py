"""Transfer the recorded Krea camera selection on an existing validation worker."""

import os
import sys
import subprocess as sp
import tempfile
from pathlib import Path
import krea_pod as k


def main(action):
    if os.environ.get("THRUM_OFFLINE") == "1":
        raise RuntimeError("Only plan and check run offline")
    if action not in ("stage", "observe", "fetch"):
        raise ValueError(action)
    # The local reference bank puts its process into replay mode on import.
    # Load it only after the explicit online command and its environment check.
    from krea_multi import OBS, HERE, HOME, CAMERAS, digest, validate, plan, bank

    spec = bank.read(OBS / "cameras.json")
    if spec != plan():
        raise ValueError("Selection changed")
    k.validation()
    session = k.session
    ssh, scp, host = session.transport(
        session.verify(active=action != "fetch"), k.LEASE
    )
    if action == "stage":
        if (OBS / "sent").exists():
            raise FileExistsError("Already staged")
        sp.run(
            ssh + ["mkdir -p observations && test ! -f observations/timing.json"],
            check=True,
        )
        sp.run(scp + [HERE / "krea_observe.py", host + ":./"], check=True)
        with tempfile.TemporaryDirectory(dir=OBS) as tmp:
            items = []
            for v, entry in spec["images"].items():
                link = Path(tmp) / (v + ".png")
                link.symlink_to(HOME / (entry["name"] + ".png"))
                items.append(link)
            sp.run(
                scp + items + [OBS / "cameras.json", host + ":observations/"],
                check=True,
            )
        (OBS / "sent").write_text(digest(OBS / "cameras.json"))
    elif action == "observe":
        if (OBS / "sent").read_text() != digest(OBS / "cameras.json"):
            raise ValueError("Different staged files")
        with (OBS / "requested").open("x") as f:
            f.write(session.now().isoformat())
        sp.run(
            ssh
            + [
                "test ! -f observations/run.log && nohup env/bin/python -u krea_observe.py observations >observations/run.log 2>&1 </dev/null &"
            ],
            check=True,
        )
    elif action == "fetch":
        for v in CAMERAS:
            if (OBS / (v + ".json")).exists():
                validate(v, spec, OBS)
                continue
            sp.run(
                ssh
                + [
                    f"for i in $(seq 1 200); do test -f observations/{v}.json && exit 0; sleep 2; done; tail -10 observations/run.log; exit 1"
                ],
                check=True,
            )
            with tempfile.TemporaryDirectory(dir=OBS) as tmp:
                args = [
                    host + f":observations/{v}." + suffix for suffix in ("json", "npz")
                ]
                sp.run(scp + args + [tmp], check=True)
                item = validate(v, spec, Path(tmp))
                for suffix in ("npz", "json"):
                    src = Path(tmp) / (v + "." + suffix)
                    src.replace(OBS / src.name)
                print(v, item["seconds"], flush=True)
        sp.run(
            scp + [host + ":observations/timing.json", OBS / "timing.json"], check=True
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
