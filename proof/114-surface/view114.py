"""Show both imported meshes at their native density with corresponding measurements."""

from http.server import ThreadingHTTPServer
import argparse
import json
from view106 import Handler, public
from compare114 import load, align, values, provenance


def prepare(before, after):
    for name in (before, after):
        for reader in ("blender", "three"):
            provenance(name, reader)
    bundle = public((before,))
    other = public((after,))
    a = load(before, "three")
    b = load(after, "three")
    lookup, rules, info = align(a, b)
    fields, _ = values(a, b, lookup, rules)
    meta = json.loads(bundle["/review.json"][0])
    right = json.loads(other["/review.json"][0])
    meta["versions"][0].update(count=meta["count"], remap="/control.bin")
    meta["count"] = right["count"]
    bundle["/control.bin"] = (
        lookup.astype("<u4").tobytes(),
        "application/octet-stream",
    )
    meta["versions"] += right["versions"]
    for ext in ["glb", "bin"]:
        bundle["/1." + ext] = other["/0." + ext]
    meta["compare"] = dict(
        labels=[info["master"], info["revision"]],
        fields={},
        note=" Tongue measurements follow the same material points. The denser grid samples the original triangles.",
    )
    for name, (data, desc) in fields.items():
        meta["compare"]["fields"][name] = desc
        bundle["/" + name + ".bin"] = (data.tobytes(), "application/octet-stream")
    bundle["/review.json"] = (
        json.dumps(meta, allow_nan=False).encode(),
        "application/json",
    )
    return bundle


def run(before, after, port=5308):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.bundle = prepare(before, after)
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("before")
    cli.add_argument("after")
    cli.add_argument("--port", default=5308, type=int)
    run(**vars(cli.parse_args()))
