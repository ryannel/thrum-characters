"""Build and register one surface history. No network, provider module or model."""

from pathlib import Path
import platform
import resource
import sys
import time
from dataclasses import replace
import cv2
import numpy as np
import scipy
import skimage
from . import evidence, hull, fit, checks, calibrate
from .store import Cache, atomic, digest, encode
from .surface import Surface

PIPE = Path(__file__).resolve().parents[1]


def code(*files):
    return {f: digest((PIPE / f).read_bytes()) for f in files}


def load_mesh(folder):
    with np.load(folder / "surface.npz") as data:
        return Surface(data["xyz"], data["faces"], data["prior"])


def save_mesh(folder, mesh):
    np.savez(folder / "surface.npz", xyz=mesh.xyz, faces=mesh.faces, prior=mesh.prior)


def frame_images(cache, o, rgb, span):
    def save(a):
        if a.ndim == 3:
            a = a[:, :, ::-1]
        ok, b = cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise ValueError("PNG encoding failed")
        return cache.blob(b.tobytes(), "png")

    gray = np.uint8(np.clip(128 + o.z * (224 / span), 1, 255))
    normal = np.uint8(np.clip(127.5 + o.normal * [-127.5, 127.5, 127.5], 0, 255))
    gray[~o.valid] = 0
    normal[~o.valid] = 0
    return dict(
        source=save(rgb),
        mask=save(o.foreground.astype("uint8") * 255),
        depth=save(gray),
        normal=save(normal),
    )


def provider_code(fn):
    return dict(
        name=fn.__qualname__,
        digest=digest(Path(sys.modules[fn.__module__].__file__).read_bytes()),
    )


def run(
    recipe,
    home,
    *,
    plan=False,
    source=None,
    adapter=None,
    constraints=None,
    witnesses=None,
    exclusions=None,
    field_filters=None,
):
    start = time.perf_counter()
    cache = Cache(home, plan)
    cv2.setNumThreads(1)
    subject = recipe["subject"]
    files = []
    issues = []
    for field in ("sheet", "depth", "normal") if adapter is None else ():
        path = (source or home / "inputs" / subject) / (field + ".png")
        files.append(path)
        if not path.is_file():
            issues.append("Missing " + str(path))
        elif digest(cache.read(path)) != recipe["inputs"][field]:
            issues.append("Changed " + str(path))
    report = dict(
        subject=subject,
        providerRequests=0,
        reviewCalls=0,
        retries=0,
        issues=issues,
        stages=cache.trace,
        builds={},
    )
    if issues:
        return report
    env = dict(
        python=platform.python_version(),
        machine=platform.machine(),
        system=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        skimage=skimage.__version__,
        cv=cv2.__version__,
    )
    common = dict(
        env=env,
        source=code(
            "sculpt/job.py",
            "sculpt/store.py",
            "sculpt/surface.py",
            "depth/rays.py",
            "depth/camera.py",
            "raster.py",
            "raster.cpp",
            "base.py",
            "native_build.py",
        ),
    )
    report["environment"] = env
    names = [c["name"] for c in recipe["cameras"]]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate camera")
    used = recipe.get("fit", names)
    if not set(used) <= set(names) or len(set(used)) != len(used):
        raise ValueError("Invalid fit selection")

    def prepare(out):
        rows = []
        observations = adapter(recipe) if adapter else evidence.decode(files, recipe)
        for i, (o, rgb, meta) in enumerate(observations):
            evidence.save_view(out / f"{i}.npz", o, rgb)
            rows.append(dict(name=o.name, **meta))
        if [row["name"] for row in rows] != names:
            raise ValueError("Camera mismatch")
        return rows

    reg, rows = cache.stage(
        "register",
        dict(
            **common,
            adapter=code("sculpt/evidence.py"),
            generator=provider_code(adapter) if adapter else None,
            recipe={
                k: recipe[k] for k in ("inputs", "layout", "pixels", "range", "cameras")
            },
        ),
        prepare,
    )
    if not plan:
        pairs = [evidence.load_view(reg / f"{i}.npz") for i in range(len(names))]
        original = [o for o, _ in pairs if o.name in used]
    alignment = recipe.get("alignment")
    if alignment:

        def align(out):
            revised = calibrate.align(
                pairs, rows, used=used, bounds=recipe["bounds"], **alignment
            )
            return [
                dict(row=row, camera=o.camera.record())
                for row, (o, _) in zip(rows, revised, strict=True)
            ]

        reg, positions = cache.stage(
            "align",
            dict(
                **common,
                sourceKey=reg.name,
                settings=alignment,
                fit=used,
                bounds=recipe["bounds"],
                solver=code("sculpt/calibrate.py", "sculpt/hull.py"),
            ),
            align,
        )
        if not plan:
            rows = [p["row"] for p in positions]
            pairs = [
                (replace(o, camera=evidence.Camera(**p["camera"])), rgb)
                for p, (o, rgb) in zip(positions, pairs, strict=True)
            ]
    if not plan:
        obs = [o for o, _ in pairs if o.name in used]
    step = recipe["step"]
    span = recipe["range"]
    stages = {}
    base = None
    catalog = []
    for item in recipe["stages"]:
        label = item["id"]
        options = item["settings"]
        parent = item.get("parent")
        if label in stages:
            raise ValueError("Duplicate stage")
        plugin = item.get("constraint")
        witness = item.get("witness")
        # A fit-only exclusion may suppress suspect fields. It may never change
        # the registration, the silhouette, a withheld camera or the score domain.
        exclude = item.get("exclude")
        filtering = item.get("fieldFilter")
        if filtering and (not parent or not field_filters or filtering not in field_filters):
            raise ValueError("Missing fit-only field filter")
        if exclude and (not parent or not exclusions or exclude not in exclusions):
            raise ValueError("Field exclusions require a named refinement filter")
        if parent and not plan:
            fit_views = calibrated
            if exclude:
                rgb_by_name = {o.name: rgb for o, rgb in pairs if o.name in used}
                fit_views = []
                for o in calibrated:
                    drop = exclusions[exclude](rgb_by_name[o.name].copy(), o.name)
                    if drop.dtype != bool or drop.shape != o.valid.shape:
                        raise ValueError("Expected a boolean field exclusion per pixel")
                    fit_views.append(replace(o, valid=o.valid & ~drop))
            support_views = fit_views
            if filtering:
                # Filtered estimates can move the mesh. Only unmodified, trusted
                # measurements are allowed to contribute to the support count.
                rgb_by_name = {o.name: rgb for o, rgb in pairs if o.name in used}
                fit_views = []
                for o in calibrated:
                    z, normal = field_filters[filtering](rgb_by_name[o.name].copy(), o)
                    fit_views.append(replace(o, z=z, normal=normal))
        if witness and (parent or not stages):
            raise ValueError("Witnesses cannot seed a solve")
        if parent and any(
            st["id"] == parent and st.get("witness") for st in recipe["stages"]
        ):
            raise ValueError("Witness cannot be used for fitting")

        def build(out):
            if witness:
                v, t = witnesses[witness]()
                mesh = Surface(v, t, np.ones(len(v), "f"))
                info = dict(witness=witness)
            elif parent:
                mesh, info = fit.refine(
                    load_mesh(stages[parent]), fit_views, step, **options
                )
            else:
                axes, field = hull.sample_grid(
                    original if item.get("nominal") else obs,
                    recipe["bounds"],
                    step,
                    **options,
                )
                hook = constraints[plugin](obs, recipe) if plugin else None
                mesh, info = hull.extract(axes, field, step, constraint=hook)
            mesh.xyz = mesh.xyz.astype("f").astype(float)
            save_mesh(out, mesh)
            return info

        deps = dict(**common, views=reg.name, fit=used, step=step, options=options)
        if witness:
            deps.update(witness=witness, generator=provider_code(witnesses[witness]))
        elif parent:
            if filtering:
                deps.update(fieldFilter=filtering, algorithm=provider_code(field_filters[filtering]))
            if exclude:
                deps.update(exclude=exclude, filter=provider_code(exclusions[exclude]))
            deps.update(
                parent=stages[parent].name,
                ranges=base.name,
                solver=code("sculpt/fit.py", "depth/fusion.py"),
            )
        else:
            deps.update(
                bounds=recipe["bounds"],
                nominal=item.get("nominal", False),
                solver=code("sculpt/hull.py"),
            )
            if plugin:
                deps.update(
                    constraint=plugin,
                    prior=recipe["priors"][plugin],
                    adapter=provider_code(constraints[plugin]),
                )
        deps["absolute"] = recipe.get("absolute", False)
        folder, info = cache.stage(label, deps, build)
        stages[label] = folder
        if base is None:
            base = folder
            if not plan:
                calibrated, bias = (
                    (obs, {})
                    if recipe.get("absolute")
                    else fit.register_ranges(load_mesh(base), obs)
                )
                all_views = [
                    replace(o, z=o.z + np.float32(bias.get(o.name, 0)))
                    for o, _ in pairs
                ]
                frames = [
                    dict(
                        **row,
                        **o.record(),
                        used=o.name in used,
                        bias=bias.get(o.name, 0),
                        images=frame_images(cache, o, rgb, span),
                    )
                    for row, o, (_, rgb) in zip(rows, all_views, pairs, strict=True)
                ]
        limit = recipe.get("tolerance", 0.03 * span)

        def verify(out):
            mesh = load_mesh(folder)
            support = fit.support(mesh, support_views if parent else calibrated, limit)
            path = out / "surface.glb"
            mesh.export(path, support)
            reloaded, counts = Surface.reload(path)
            if any(
                not np.array_equal(a, b)
                for a, b in (
                    (mesh.xyz, reloaded.xyz),
                    (mesh.faces, reloaded.faces),
                    (mesh.prior, reloaded.prior),
                    (support, counts),
                )
            ):
                raise ValueError("GLB readback differs")
            return dict(
                topology=reloaded.topology(),
                unsupported=int((counts == 0).sum()),
                supplied=int((reloaded.prior > 0).sum()),
                views=checks.measure(reloaded, all_views, limit),
            )

        checked, stats = cache.stage(
            label + " · export and check",
            dict(
                **common,
                mesh=folder.name,
                rangeSeed=base.name,
                limit=limit,
                verify=code("sculpt/checks.py", "sculpt/fit.py", "depth/evaluate.py"),
            ),
            verify,
        )
        if plan:
            continue
        glb = cache.blob(cache.read(checked / "surface.glb"), "glb")
        record = dict(
            schema=1,
            subject=subject,
            title=recipe["title"],
            task=recipe["task"],
            stage=label,
            label=item["label"],
            note=item["note"],
            settings=options,
            parent=report["builds"].get(parent),
            inputs=recipe["inputs"],
            rights=recipe["rights"],
            decision=recipe["decision"],
            scale=recipe["scale"],
            absolute=recipe.get("absolute", False),
            span=span,
            step=step,
            units="m",
            calibration=base.name,
            registration=reg.name,
            solver=folder.name,
            check=checked.name,
            glb=glb,
            frames=frames,
            stats=stats,
            diagnostic=info,
            prior=recipe.get("priors", {}).get(plugin),
            source=recipe.get("source", "AI prediction"),
        )
        if filtering:
            record.update(fieldFilter=filtering)
        if exclude:
            record.update(exclude=exclude, excludedPixels={
                o.name:int(o.valid.sum()-v.valid.sum())
                for o,v in zip(calibrated,support_views,strict=True)
            })
        build_id = cache.blob(encode(record), "json").split(".")[0]
        report["builds"][label] = build_id
        catalog.append(
            {
                k: record[k]
                for k in (
                    "subject",
                    "title",
                    "task",
                    "stage",
                    "label",
                    "registration",
                    "calibration",
                )
            }
            | dict(key=build_id)
        )
    for entry in catalog:
        path = home / "review/catalog" / (entry["key"] + ".json")
        if not path.is_file() or cache.read(path) != encode(entry):
            atomic(path, encode(entry))
    report["estimatedStageSeconds"] = (
        round(
            sum(s["previousSeconds"] for s in cache.trace if s["state"] != "reuse"), 3
        )
        if all(s["previousSeconds"] is not None for s in cache.trace)
        else None
    )
    report.update(
        seconds=round(time.perf_counter() - start, 5),
        verifiedBytes=cache.bytes,
        processPeakBytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    )
    return report
