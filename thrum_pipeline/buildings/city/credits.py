"""Keep source notices attached to derived assets, including standalone binary exports."""

from ...receipts import atomic_write_bytes
from ...verify.glb_audit import parse_glb_chunks
from .package import encode


def fields(manifest):
    if not manifest.get("credit"):
        return {}
    return {
        k: manifest[k] for k in ("credit", "link", "license_url") if manifest.get(k)
    }


def attribution(manifest):
    return " ".join(fields(manifest).values())


def attach(path, credit):
    doc, data = parse_glb_chunks(path)
    doc["asset"]["copyright"] = credit
    atomic_write_bytes(path, encode(doc, data))
