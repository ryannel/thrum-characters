"""Transfer one verified, clothed front for the bounded Krea portrait pod."""

import os
import sys
import krea_pod as k


def main(action):
    if os.environ.get("THRUM_OFFLINE") == "1":
        raise RuntimeError("Run krea_deliver.py for offline work")
    k.detail()
    session = k.session
    front = k.HOME / "front"
    row = session.read(k.HOME / "shapeview.review")
    if (
        not (
            row["photo"]
            == k.digest(front / "image.png")
            == (front / "image.sha").read_text()
        )
        or (front / "fields.json").exists()
    ):
        raise ValueError("Check local registered front and existing observations")
    ssh, scp, host = session.transport(
        session.verify(active=action == "observe"), k.LEASE
    )
    if action == "observe":
        x, y, d = map(round, [*row["face"]["eyes"], row["face"]["pupil"]])
        if abs(x - 2822) > 24 or abs(y - 874) > 24 or abs(d - 305) > 20:
            raise ValueError("Check head centre and ruler")
        # Completion of the last window precedes the request to offload ComfyUI.
        k.sp.run(
            ssh
            + ["test -f window63.sha && test ! -f front/fields.npz && mkdir -p front"],
            check=True,
        )
        k.sp.run(scp + [k.HERE / "krea_normals.py", host + ":./"], check=True)
        k.sp.run(
            scp + [front / "image.png", front / "image.sha", host + ":front/"],
            check=True,
        )
        k.sp.run(
            ssh
            + [
                f"nohup env/bin/python -u krea_normals.py front {x} {y} {d} >front/run.log 2>&1 </dev/null &"
            ],
            check=True,
        )
    elif action == "fetch":
        k.sp.run(
            ssh
            + [
                "for i in $(seq 1 50); do test -f front/fields.json && exit 0; sleep 2; done; tail -c600 front/run.log; exit 1"
            ],
            check=True,
        )
        for name in ("fields.npz", "fields.json"):
            k.sp.run(scp + [host + ":front/" + name, front / name], check=True)
        fields = session.read(front / "fields.json")
        if (
            fields["image"] != row["photo"]
            or fields["sha256"] != k.digest(front / "fields.npz")
            or fields["models"] != k.digest(k.HERE / "h3-turn-models.json")
        ):
            raise ValueError("Check model, exposure and measurement hashes")
        print("Verified", list(fields["regions"]), fields["seconds"])
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main(*sys.argv[1:])
