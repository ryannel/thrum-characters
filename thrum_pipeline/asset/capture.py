"""An explicit, bounded reference stage. Subsequent stages can only read the cache."""

from dataclasses import asdict
import json
from time import perf_counter
from PIL import Image, ImageOps
from io import BytesIO
from ..receipts import (
    atomic_write_json,
    atomic_write_bytes,
    sha256_file,
    sha256_bytes,
    require_online,
)
from ..capture.nano_banana import NANO_BANANA_MODEL
from .brief import schedule


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return sha256_bytes(
        json.dumps(data, sort_keys=True, allow_nan=False).encode("utf-8")
    )


def frame(directory, name):
    return directory / "refs" / (name + ".png")


def request(b, view, parents):
    return json.loads(
        json.dumps(
            dict(
                asset=b["id"],
                model=NANO_BANANA_MODEL,
                view=asdict(view),
                sources=parents,
            )
        )
    )


def check(directory, b, view, parents):
    dst = frame(directory, view.name)
    rec = dst.with_suffix(".json")
    cfg = dst.with_suffix(".request.json")
    if not any(f.exists() for f in (dst, rec, cfg)):
        return None
    if not dst.is_file() or not rec.is_file():
        raise ValueError(
            f"Incomplete capture {dst}. Preserve the files and repair the cache before retrying."
        )
    data = read(rec)
    sha = sha256_file(dst)
    if data["sha256"] != sha:
        raise ValueError(f"Image changed since capture: {dst}")
    expected = request(b, view, parents)
    if data.get("source") == "local":
        if (
            data.get("view") != view.name
            or data.get("subject_id") != b["id"]
            or data.get("inputs") != parents
        ):
            raise ValueError(f"Stale local reference {dst}")
    elif (
        data.get("prompt") != view.prompt
        or data.get("subject_id") != b["id"]
        or data.get("inputs") != parents
        or data.get("config", {}).get("imageConfig")
        != {"aspectRatio": view.aspect, "imageSize": view.resolution}
    ):
        raise ValueError(
            f"Stale capture {view.name}. Use a fresh job for a changed design."
        )
    if cfg.exists() and read(cfg)["request"] != expected:
        raise ValueError(
            f"Capture specification changed: {view.name}. Use a fresh directory."
        )
    return sha


def inventory(b, directory, only=None):
    views = list(schedule(b))
    wanted = set(only or [v.name for v in views])
    if extra := wanted - {v.name for v in views}:
        raise ValueError("No views named " + str(sorted(extra)))
    for v in reversed(views):
        if v.name in wanted:
            wanted.update(v.inputs)
    result = []
    found = {}
    for v in views:
        if v.name not in wanted:
            continue
        parents = {k + ".png": found.get(k) for k in v.inputs}
        h = check(directory, b, v, parents)
        found[v.name] = h
        result.append(
            dict(
                name=v.name,
                role=v.role,
                sha256=h,
                inputs=parents,
                aspect=v.aspect,
                size=v.resolution,
                prompt=v.prompt,
            )
        )
    return dict(
        asset=b["id"],
        model=NANO_BANANA_MODEL,
        missing=sum(not x["sha256"] for x in result),
        frames=result,
    )


def attach(src, dst, b, view, parents):
    with Image.open(src) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    if min(rgb.size) < 64:
        raise ValueError("Reference too small")
    raw = BytesIO()
    rgb.save(raw, "PNG")
    sha = atomic_write_bytes(dst, raw.getvalue())
    atomic_write_json(
        dst.with_suffix(".json"),
        dict(
            subject_id=b["id"],
            source="local",
            input_sha256=sha256_file(src),
            sha256=sha,
            view=view.name,
            inputs=parents,
            size=list(rgb.size),
        ),
    )


def collect(b, directory, *, only=None, local=None, online=False, limit=0):
    plan = inventory(b, directory, only)
    todo = {v["name"] for v in plan["frames"]}
    views = [v for v in schedule(b) if v.name in todo]
    paths = {}
    if local:
        for v in views:
            src = [
                p
                for p in local.iterdir()
                if p.stem == v.name
                and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
            ]
            if len(src) > 1:
                raise ValueError("Only one input per view")
            if src:
                paths[v.name] = src[0]
                dst = frame(directory, v.name)
                if dst.exists() and read(dst.with_suffix(".json")).get(
                    "input_sha256"
                ) != sha256_file(src[0]):
                    raise ValueError("Local input changed. Start a new job.")
    missing = [
        v["name"]
        for v in plan["frames"]
        if v["sha256"] is None and v["name"] not in paths
    ]
    if missing and not online:
        raise FileNotFoundError(
            f"Need local frames {missing}. Only capture --online can contact a provider."
        )
    if len(missing) > limit:
        raise ValueError(
            f"Capture needs {len(missing)} new images. Limit is {limit}. Use --only for a smaller stage."
        )
    if missing:
        require_online("asset capture")
    # Serialize writers for the same job. A stopped provider call must be investigated, never rebilled automatically.
    directory.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (directory / ".capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for v in views:
            dst = frame(directory, v.name)
            sources = [frame(directory, k) for k in v.inputs]
            parents = {f.name: sha256_file(f) for f in sources}
            if check(directory, b, v, parents):
                continue
            t = perf_counter()
            if v.name in paths:
                attach(paths[v.name], dst, b, v, parents)
            elif v.name in missing and online:
                from ..capture.nano_banana import generate_nano_banana_image

                generate_nano_banana_image(
                    dst,
                    v.prompt,
                    subject_id=b["id"],
                    ref_images=sources,
                    aspect_ratio=v.aspect,
                    image_size=v.resolution,
                )
            else:
                raise RuntimeError("The reference set changed. Inspect the cache.")
            check(directory, b, v, parents)
            atomic_write_json(
                dst.with_suffix(".request.json"),
                dict(
                    request=request(b, v, parents), seconds=round(perf_counter() - t, 4)
                ),
            )
    return inventory(b, directory, only)
