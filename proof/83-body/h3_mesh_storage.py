"""Share disk blocks between identical, private Orla work and review meshes.

Dry by default. On APFS, clone only a verified review blob to a new file.
Restore the work file's mode and times. Check all three digests and the
original inode before atomic replacement. A changed or missing file is
never repaired. Editing either path later still leaves the other intact.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]/".cache"/"sculpt81"


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def pairs(here=HERE,root=ROOT):
    review = root/"review"
    seen = set()
    for file in sorted(here.glob("*-fit.json")):
        methods = json.loads(file.read_bytes()).get("methods")
        if not isinstance(methods,dict):
            continue
        for item in methods.values():
            if not isinstance(item,dict):
                continue
            key,mesh = item.get("build"),item.get("mesh")
            if (not re.fullmatch("[a-f0-9]{64}",str(key)) or
                    not re.fullmatch(r"[a-f0-9]{64}\.glb",str(mesh))):
                continue
            record = review/(key+".json")
            if not record.is_file() or record.is_symlink() or fingerprint(record)!=key:
                continue
            row = json.loads(record.read_bytes())
            code = row.get("solver")
            if (row.get("subject")!="orla-front" or row.get("task")!="3.1" or
                    row.get("glb")!=mesh or not re.fullmatch("[a-f0-9]{64}",str(code)) or code in seen):
                continue
            folder = root/"work"/code
            receipt = folder/"result.json"
            parent = (review,folder,folder.parent,root)
            if any(d.is_symlink() for d in parent) or not receipt.is_file() or receipt.is_symlink():
                continue
            meta = json.loads(receipt.read_bytes())
            if meta.get("key")==code and meta.get("files",{}).get("surface.glb")==mesh[:-4]:
                seen.add(code)
                yield review/mesh,folder/"surface.glb"


def clone(source,path):
    if sys.platform!="darwin":
        raise RuntimeError("Copy-on-write storage here requires macOS and a clone-capable volume")
    call = ctypes.CDLL(None,use_errno=True).clonefile
    call.argtypes = [ctypes.c_char_p,ctypes.c_char_p,ctypes.c_uint32]
    call.restype = ctypes.c_int
    if call(os.fsencode(source),os.fsencode(path),0):
        error = ctypes.get_errno()
        raise OSError(error,os.strerror(error))


def verified(source,work,copy=None):
    if not source.is_file() or not work.is_file():
        return 0
    a,b = source.lstat(),work.lstat()
    if (not all(stat.S_ISREG(s.st_mode) for s in (a,b)) or a.st_dev!=b.st_dev or
            b.st_nlink!=1 or a.st_ino==b.st_ino or a.st_size!=b.st_size or
            a.st_uid!=b.st_uid or a.st_gid!=b.st_gid):
        return 0
    if fingerprint(source)!=source.stem or fingerprint(work)!=source.stem:
        raise ValueError("Cache contents changed before storage check")
    if copy is not None:
        with tempfile.TemporaryDirectory(dir=work.parent) as temp:
            path = Path(temp)/"surface.glb"
            copy(source,path)
            if (not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_nlink!=1 or
                    fingerprint(path)!=source.stem):
                raise ValueError("Could not verify the independent clone")
            path.chmod(stat.S_IMODE(b.st_mode))
            os.utime(path,ns=(b.st_atime_ns,b.st_mtime_ns))
            current = work.lstat()
            if (current.st_ino!=b.st_ino or current.st_ctime_ns!=b.st_ctime_ns or
                    current.st_mtime_ns!=b.st_mtime_ns or current.st_size!=b.st_size):
                raise ValueError("Work file changed during storage check")
            os.replace(path,work)
    return b.st_size


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--clone",action="store_true",help="Replace byte-identical work files with independent APFS clones.")
    args = cli.parse_args()
    sizes = [verified(source,path,clone if args.clone else None) for source,path in pairs()]
    print("Cloned" if args.clone else "Verified",sum(v>0 for v in sizes),"work files,",
          round(sum(sizes)/2**30,3),"GiB logical. Physical savings depend on existing shared blocks.")
