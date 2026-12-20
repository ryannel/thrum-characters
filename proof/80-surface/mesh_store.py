"""Private viewer payloads. Storage compression never changes the hashed bytes."""

from contextlib import contextmanager
import hashlib
import io
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

from zstandard import ZstdCompressor, ZstdDecompressor, frame_content_size


def actual(path):
    if path.suffix == ".bin" and not path.is_file():
        legacy = path.with_suffix(".bin.zst")
        packed = path.with_suffix(".bin.delta")
        return packed if not legacy.exists() and packed.exists() else legacy
    return path


@contextmanager
def reader(path):
    filename = actual(path)
    if filename.suffix == ".delta" and path.suffix == ".bin":
        with io.BytesIO(payload(path)) as data:
            yield data
        return
    with filename.open("rb") as stream:
        if filename.suffix == ".zst" and path.suffix == ".bin":
            with ZstdDecompressor().stream_reader(stream) as data:
                yield data
        else:
            yield stream


def payload(path):
    filename = actual(path)
    if filename.suffix == ".delta" and path.suffix == ".bin":
        return decode(filename, path.stem)
    data = filename.read_bytes()
    if filename.suffix == ".zst" and path.suffix == ".bin":
        size = frame_content_size(data)
        if not 0 < size <= 2**31:
            raise ValueError("Invalid snapshot size")
        return ZstdDecompressor().decompress(
            data, max_output_size=size, allow_extra_data=False
        )
    return data


def write_payload(path, data):
    """Re-open, decompress and compare before an atomic, content-addressed commit."""
    path = Path(path)
    if path.suffix != ".bin" or hashlib.sha256(data).hexdigest()[:16] != path.stem:
        raise ValueError("Surface key must identify the supplied bytes")
    dest = actual(path)
    if dest.exists():
        if payload(path) != data:
            raise ValueError("The stored surface has changed")
        return dest
    compressor = ZstdCompressor(level=2, write_content_size=True, write_checksum=True)
    with NamedTemporaryFile(dir=dest.parent, suffix=".zst", delete=False) as t:
        temp = Path(t.name)
        t.write(compressor.compress(data))
    original = hashlib.sha256(data).digest()
    with temp.open("rb") as src:
        with ZstdDecompressor().stream_reader(src) as stream:
            check = hashlib.file_digest(stream, "sha256").digest()
    if original != check:
        raise ValueError("Round trip changed a surface")
    temp.replace(dest)
    return dest


# Archival format for existing immutable viewer snapshots. The GLB and
# original measurement files are separate and never converted. Difference
# the *bits*, including sign bits, not floating-point values.
HEADER = struct.Struct("<8sII32s")
MAGIC = b"THRDM01\0"


def layout(filename, key):
    with filename.open("rb") as stream:
        raw = stream.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError("Missing surface header")
        marker, n, m, sha = HEADER.unpack(raw)
        size = 15 * n + 12 * m
        if (
            marker != MAGIC
            or not sha.hex().startswith(key)
            or not 0 < size <= 2**31
            or n == 0
        ):
            raise ValueError("Invalid archive header")
        if frame_content_size(stream.read(18)) != size:
            raise ValueError("Mismatched surface length")
    return n, m, sha


def stored_size(path):
    filename = actual(path)
    if filename == path:
        return path.stat().st_size
    if filename.suffix == ".delta":
        n, m, _ = layout(filename, path.stem)
        return 15 * n + 12 * m
    with filename.open("rb") as stream:
        size = frame_content_size(stream.read(18))
    if not 0 < size <= 2**31:
        raise ValueError("Invalid snapshot size")
    return size


def decode(filename, key):
    import numpy as np

    n, m, sha = layout(filename, key)
    with filename.open("rb") as stream:
        stream.seek(HEADER.size)
        planes = ZstdDecompressor().decompress(
            stream.read(), max_output_size=15 * n + 12 * m, allow_extra_data=False
        )
    buf = bytearray(planes)
    for count, offset in ((n, 0), (m, 12 * n)):
        words = np.frombuffer(planes, np.uint8, 12 * count, offset).reshape(12, count)
        out = np.frombuffer(buf, "<u4", 3 * count, offset).reshape(count, 3)
        out.view(np.uint8)[:] = words.T
        np.add.accumulate(out, axis=0, dtype="<u4", out=out)
    if hashlib.sha256(buf).digest() != sha:
        raise ValueError("Corrupt archive")
    return bytes(buf)


def archive(path, n, m):
    """Write an independent verified compressed copy. Keep the original."""
    import numpy as np

    if path.suffix != ".bin" or n <= 0 or m < 0:
        raise ValueError("Invalid surface layout")
    dest = path.with_suffix(".bin.delta")
    if dest.exists():
        raise FileExistsError(dest)
    original = payload(path)
    sha = hashlib.sha256(original).digest()
    if sha.hex()[:16] != path.stem or 15 * n + 12 * m != len(original):
        raise ValueError("Snapshot and layout differ")
    buf = bytearray(original)
    for count, offset in ((n, 0), (m, 12 * n)):
        words = np.frombuffer(original, "<u4", 3 * count, offset).reshape(count, 3)
        delta = np.diff(words, axis=0, prepend=np.zeros((1, 3), "<u4")).astype(
            "<u4", copy=False
        )
        out = np.frombuffer(buf, np.uint8, 12 * count, offset).reshape(12, count)
        out[:] = delta.view(np.uint8).T
    del delta, words, out
    with NamedTemporaryFile(dir=dest.parent, suffix=".delta", delete=False) as t:
        temp = Path(t.name)
        t.write(HEADER.pack(MAGIC, n, m, sha))
        t.write(ZstdCompressor(level=3, write_checksum=True).compress(buf))
    del buf
    try:
        if decode(temp, path.stem) != original:
            raise ValueError("Archive changed a surface")
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest
