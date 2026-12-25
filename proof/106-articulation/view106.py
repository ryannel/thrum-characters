"""Private, read-only motion comparison at decoded sample times."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
from check106 import load, OUT, valid, read, digest
from cache100 import ROOT

HERE = Path(__file__).resolve().parent
THREE = ROOT / "node_modules/three"


def public(labels):
    bundle = {}
    versions = []
    reference = None
    for i, tag in enumerate(labels):
        path = OUT / valid(tag)
        doc, recipe, m, x, y = load(tag, "three")
        if reference is not None and doc["take"] != reference:
            raise ValueError("Check shared master")
        reference = doc["take"]
        scores = {}
        for reader in ("three", "blender"):
            data = read(path / (reader + "_check.json"))
            if data["decoded"] != digest(path / (reader + ".json")):
                raise ValueError("Wrong decode")
            scores[reader] = dict(
                peak=data["errors"]["peak"],
                passed=data["passed"],
                contacts=len(data["failed"]),
            )
        # Capture Euclidean vertex errors in mm. One byte per site for display,
        # zero at rest and one step per 0.00125 mm. All scores retain precision.
        error = np.linalg.norm(y - x, axis=-1)
        if abs(float(error.max()) - scores["three"]["peak"]) > 1.0e-7:
            raise ValueError("Wrong measurement")
        bundle[f"/{i}.glb"] = (
            (path / "portrait.glb").read_bytes(),
            "model/gltf-binary",
        )
        bundle[f"/{i}.bin"] = (
            np.minimum(np.rint(error * 800.0), 255).astype("B").tobytes(),
            "application/octet-stream",
        )
        versions.append(
            dict(
                scores=scores,
                sampled=error.max(1).tolist(),
                keys=len(doc["keys"]),
                mode=doc["mode"],
                MB=doc["bytes"] / 1e6,
            )
        )
    summary = dict(
        versions=versions,
        count=doc["count"],
        steps=doc["steps"],
        fps=doc["fps"],
        actions=[z["action"] for z in recipe["frames"]],
        ends=[j for j, z in enumerate(recipe["frames"]) if z["endpoint"]],
    )
    bundle["/review.json"] = (
        json.dumps(summary, allow_nan=False).encode(),
        "application/json",
    )
    for route, path in [
        ("three.module.js", "build/three.module.js"),
        ("three.core.js", "build/three.core.js"),
        ("loaders/GLTFLoader.js", "examples/jsm/loaders/GLTFLoader.js"),
        ("utils/BufferGeometryUtils.js", "examples/jsm/utils/BufferGeometryUtils.js"),
        ("utils/SkeletonUtils.js", "examples/jsm/utils/SkeletonUtils.js"),
    ]:
        raw = (
            (THREE / path)
            .read_bytes()
            .replace(b"from 'three'", b"from '/three.module.js'")
        )
        bundle["/" + route] = (raw, "text/javascript")
    return bundle


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }:
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        files = {
            "/": ("portrait.html", "text/html"),
            "/portrait.mjs": ("portrait.mjs", "text/javascript"),
            "/portrait.css": ("portrait.css", "text/css"),
        }
        if path in files:
            name, mime = files[path]
            body = (HERE / name).read_bytes()
        elif path in self.server.bundle:
            body, mime = self.server.bundle[path]
        else:
            self.send_error(404)
            return
        self.send_response(200)
        for k, v in [
            ("Content-Type", mime),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            ("Cross-Origin-Resource-Policy", "same-origin"),
            ("Referrer-Policy", "no-referrer"),
            (
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            ),
        ]:
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def run(before="straight1", after="adapt2", port=5302):
    bundle = public((before, after))
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.bundle = bundle
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--before", default="straight1")
    cli.add_argument("--after", default="adapt2")
    cli.add_argument("--port", type=int, default=5302)
    run(**vars(cli.parse_args()))
