"""One fixed Canadian lease per study. No auto-renewal or automatic paid replay."""

import subprocess as sp
import os
import sys
import tarfile
import re
import h3_session as session
from h3 import digest, HERE

HOME = HERE.parents[1] / ".cache/krea83"
LEASE = HOME / "lease"
DETAIL = False
CAMERA = False
VALIDATION = False


def camera():
    """A distinct hard-stop lease, only after both earlier receipts reconcile."""
    global LEASE, CAMERA
    for folder in ("lease", "portrait-lease"):
        previous = HOME / folder
        if (
            session.read(previous / "deleted.json")["id"]
            != session.read(previous / "pod.json")["id"]
        ):
            raise ValueError("Check prior deletion")
    LEASE = HOME / "camera-lease"
    CAMERA = True
    session.GPU, session.DC, session.LIMIT = "NVIDIA A40", "CA-MTL-1", 0.59
    session.MAX_MINUTES = 120 if (LEASE / "finish-only.json").is_file() else 108
    session.ROOT = LEASE


def validation():
    """A fresh process for sequential runs. Never replace another rental."""
    global LEASE, VALIDATION
    camera()
    if (
        session.read(LEASE / "deleted.json")["id"]
        != session.read(LEASE / "pod.json")["id"]
    ):
        raise ValueError("Check prior camera rental")
    LEASE = HOME / "validation-lease"
    VALIDATION = True
    session.MAX_MINUTES = 120
    session.ROOT = LEASE


def validation_budget():
    from krea_spend import ledger, BUDGET, DISK

    records = ledger(HOME, require_closed=True)
    if (
        len(records["leases"]) != 3
        or records["estimatedUSD"] + (0.59 + DISK) * 2 > BUDGET
    ):
        raise ValueError("Check the validation budget and prior closures")
    pending = {
        p.stem for p in HOME.glob("*.sent") if not p.with_suffix(".sha").exists()
    }
    if pending != {"orbit90", "orbit180"}:
        raise ValueError("Verify the completed camera queue first")


def finish_camera():
    """One explicit allowance to finish the 310 queued images and collect them."""
    from krea_spend import ledger, BUDGET, DISK

    if (
        not CAMERA
        or LEASE != HOME / "camera-lease"
        or (LEASE / "deleted.json").exists()
    ):
        raise ValueError("No outstanding camera rental")
    session.verify()
    receipt = ledger(HOME)
    if (
        len(receipt["leases"]) != 3
        or receipt["leases"][-1]["state"] != "RUNNING"
        or receipt["throughCurrentStopsUSD"] + (0.59 + DISK) * 12 / 60 > BUDGET
        or len(list(HOME.glob("*.sent"))) != 471
    ):
        raise ValueError("Verify the outstanding queue and available budget")
    marker = LEASE / "finish-only.json"
    if not marker.exists():
        session.write(
            marker,
            dict(
                previous=session.read(LEASE / "billing.json")["stopAt"],
                maxMinutes=120,
                marked=session.now().isoformat(),
            ),
        )
    session.MAX_MINUTES = 120
    session.verify(active=True, renew=True)


def detail():
    global LEASE, DETAIL
    old = HOME / "lease"
    if session.read(old / "deleted.json")["id"] != session.read(old / "pod.json")["id"]:
        raise ValueError("Check prior deletion")
    LEASE = HOME / "portrait-lease"
    DETAIL = True
    session.GPU, session.DC, session.LIMIT = "NVIDIA A40", "CA-MTL-1", 0.59
    session.MAX_MINUTES = 62
    session.ROOT = LEASE


def check_batch(root, names, limit, *, low_tests=False):
    """Keep the original job limit and separate the requested small cast tests."""
    old = {f.stem for f in root.glob("*.sent")}
    if len(set(names)) != len(names) or old.intersection(names):
        raise ValueError("Check batch count")
    all_names = old.union(names)
    if low_tests:
        cast = {
            n for n in all_names if re.fullmatch(r"(?:cast|barecue)[a-z]+[0-9]+", n)
        }
        if len(cast) > 78:
            raise ValueError("Check casting count")
        for n in cast:
            graph = session.read(root / (n + ".json"))
            if (
                graph["latent"]["class_type"] != "EmptyLatentImage"
                or graph["latent"]["inputs"]
                != dict(width=768, height=960, batch_size=1)
                or graph["sampler"]["inputs"]["steps"] != 8
                or graph["sampler"]["inputs"]["model"] != ["base", 0]
                or len(graph) != 9
                or any(
                    k["class_type"].startswith(("LoadImage", "Lora"))
                    for k in graph.values()
                )
            ):
                raise ValueError("Check small text-only portrait " + n)
        all_names -= cast
    if len(all_names) > limit:
        raise ValueError("Check batch count")


def main(action, *names, text_only=False, fitting=False):
    if fitting and (text_only or not CAMERA or VALIDATION):
        raise ValueError("Check the full-length study")
    if os.environ.get("THRUM_OFFLINE") == "1":
        raise RuntimeError("Run krea_review.py for offline replay")
    session.ROOT = LEASE
    if not (DETAIL or CAMERA):
        session.MAX_MINUTES = 90
    if action == "create":
        if VALIDATION:
            validation_budget()
        return session.create(max_rate=session.LIMIT)
    if action == "recover":
        return session.recover()
    if action == "terminate":
        return session.terminate(LEASE)
    if action == "finish":
        return finish_camera()
    if action in ("setup", "submit") and (LEASE / "finish-only.json").exists():
        raise ValueError("This worker is finishing its existing queue")
    direct = session.verify(active=action in ("setup", "submit"))
    if action == "setup":
        for _ in range(18):
            if direct:
                break
            session.time.sleep(10)
            direct = session.verify(active=True)
    if action == "status":
        return
    ssh, scp, host = session.transport(direct, LEASE)

    def remote(cmd):
        sp.run(ssh + [cmd], check=True)

    def put(paths, folder="."):
        sp.run(scp + list(paths) + [host + ":" + folder + "/"], check=True)

    if not all(re.fullmatch("[a-z][a-z0-9_]*", n) for n in names):
        raise ValueError(names)
    if action == "setup":
        if text_only or fitting:
            import json

            keys = (
                "diffusion_models/krea2_turbo_fp8_scaled.safetensors",
                "text_encoders/qwen3vl_4b_bf16.safetensors",
                "vae/wan_2.1_vae.safetensors",
            )
            stock = session.read(HERE / "krea.json")
            if fitting:
                keys += (
                    "loras/krea2_turbo_openpose_controlnet.safetensors",
                    "custom_nodes/ostris/nodes.py",
                    "custom_nodes/ostris/__init__.py",
                )
            cfg = LEASE / "krea.json"
            cfg.write_text(json.dumps({k: stock[k] for k in keys}, indent=2))
        elif CAMERA:
            from krea_camera import lock
            import json

            cfg = LEASE / "krea.json"
            cfg.write_text(json.dumps(lock(with_depth=VALIDATION), indent=2))
        else:
            cfg = HERE / "krea.json"
        put([HERE / "krea_worker.py", cfg])
        if VALIDATION:
            put(
                [
                    HERE / name
                    for name in (
                        "h3.py",
                        "h3-models.json",
                        "h3-turn-models.json",
                        "h3_fields.py",
                        "h3_colour.py",
                        "h3_setup.py",
                    )
                ]
            )
        remote("python -m venv --system-site-packages --without-pip env")
        remote(
            "nohup env/bin/python -u krea_worker.py setup >setup.log 2>&1 </dev/null &"
        )
        if VALIDATION:
            remote(
                'nohup env/bin/python -u -c \'from h3_setup import extension; extension("normal"); extension("pointmap")\' >observations.log 2>&1 </dev/null &'
            )
    elif action == "logs":
        if text_only or fitting:
            remote(
                "find ComfyUI/models -maxdepth 2 -type f -name '*.part' "
                "-printf '%s bytes downloaded in %f\\n'"
            )
        remote(
            "tail -c 500 setup.log | strings; for f in *.run; do test -f $f && tail -5 $f; done; true"
        )
    elif action == "submit" and names:
        check_batch(
            HOME,
            names,
            629 if VALIDATION else 480 if CAMERA else 215 if DETAIL else 112,
            low_tests=VALIDATION,
        )
        inputs = {
            node["inputs"]["image"]
            for n in names
            for node in session.read(HOME / (n + ".json")).values()
            if node["class_type"] in ("LoadImage", "LoadImageMask")
        }
        if not all(
            re.fullmatch(
                r"(target|barehead|scalp[a-z]+|orla[a-z]+|depth[a-z0-9]+|study[a-z0-9_]+)\.png",
                f,
            )
            for f in inputs
        ):
            raise ValueError(inputs)
        if inputs and text_only:
            raise ValueError("Unexpected image in a text-only request")
        depth_batch = fitting and all(n.startswith("dt") for n in names)
        if fitting:
            pattern = (
                "studyfitdepth[a-z]+768[.]png"
                if depth_batch
                else "studyfitopen[a-z]+[0-9]+[.]png"
            )
            if any(not re.fullmatch(pattern, f) for f in inputs) or (
                depth_batch and not inputs
            ):
                raise ValueError(
                    "Only computed pose or depth guides may leave the fit study"
                )
        if depth_batch:
            remote("env/bin/python -u krea_fit_worker.py check")
        if inputs and VALIDATION:
            # A second sweep uses the exact same named guides. Bind them to
            # the uploaded bytes instead of replacing them on a live worker.
            inventory = sp.check_output(
                ssh
                + [
                    "cd ComfyUI/input && for f in "
                    + " ".join(sorted(inputs))
                    + '; do if test -f "$f"; then sha256sum "$f"; fi; done'
                ],
                text=True,
            )
            for entry in inventory.splitlines():
                checksum, f = entry.split()
                if f not in inputs or checksum != digest(HOME / "inputs" / f):
                    raise ValueError("Check existing validation input " + f)
                inputs.remove(f)
        if inputs:
            put([HOME / "inputs" / f for f in sorted(inputs)], "ComfyUI/input")
        put([HOME / (n + ".json") for n in names])
        for n in names:
            with (HOME / (n + ".sent")).open("x") as out:
                out.write(digest(HOME / (n + ".json")))
        remote(
            (
                "nohup env/bin/python -u krea_fit_worker.py "
                if depth_batch
                else "nohup env/bin/python -u krea_worker.py "
            )
            + " ".join(names)
            + " >"
            + names[0]
            + ".run 2>&1 </dev/null &"
        )
    elif action == "fetch":
        if names:
            remote(
                "for i in $(seq 1 230); do test -f "
                + names[-1]
                + ".sha && exit 0; sleep 2; done; exit 1"
            )
        files = [n + "." + ext for n in names for ext in ("png", "sha", "history")] + [
            "versions.txt"
        ]
        with sp.Popen(ssh + ["tar cf - " + " ".join(files)], stdout=sp.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
                for member in archive:
                    if not member.isfile() or member.name not in files:
                        raise ValueError(member.name)
                    files.remove(member.name)
                    dest = member.name
                    if dest == "versions.txt":
                        dest = (
                            "validation-"
                            if VALIDATION
                            else "camera-"
                            if CAMERA
                            else "portrait-"
                            if DETAIL
                            else ""
                        ) + dest
                    (HOME / dest).write_bytes(archive.extractfile(member).read())
            proc.stdout.read()
            if proc.wait() or files:
                raise RuntimeError(files)
        for n in names:
            if digest(HOME / (n + ".png")) != (HOME / (n + ".sha")).read_text():
                raise ValueError(n)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--validation"]:
        sys.argv.pop(1)
        validation()
    elif sys.argv[1:2] == ["--camera"]:
        sys.argv.pop(1)
        camera()
    elif sys.argv[1:2] == ["--detail"]:
        sys.argv.pop(1)
        detail()
    main(*sys.argv[1:])
