"""Compare measured shape and motion changes between two independently reloaded portraits."""

from http.server import ThreadingHTTPServer
import argparse
import json
from view106 import Handler, public
from check106 import load
from inspection.take_difference import matching, difference


def prepare(before, after):
    a = load(before, "three")
    b = load(after, "three")
    matching(a[1:3], b[1:3])
    bundle = public((before,))
    other = public((after,))
    meta = json.loads(bundle["/review.json"][0])
    right = json.loads(other["/review.json"][0])
    meta["versions"] += right["versions"]
    for ext in ["glb", "bin"]:
        bundle["/1." + ext] = other["/0." + ext]
    meta["compare"] = dict(labels=[a[1]["master"], b[1]["master"]], fields={})
    for k, z, limit in [("form", False, 8.0), ("motion", True, 3.0)]:
        data, desc = difference(a[-1], b[-1], relative=z, limit=limit)
        meta["compare"]["fields"][k] = desc
        bundle["/" + k + ".bin"] = (data.tobytes(), "application/octet-stream")
    bundle["/review.json"] = (
        json.dumps(meta, allow_nan=False).encode(),
        "application/json",
    )
    return bundle


def run(before, after, port=5303):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.bundle = prepare(before, after)
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("before")
    cli.add_argument("after")
    cli.add_argument("--port", default=5303, type=int)
    run(**vars(cli.parse_args()))
