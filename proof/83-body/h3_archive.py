"""Move only pinned rough-sculpt review artifacts. No extraction to arbitrary paths."""
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile


def blob(name):
    if not re.fullmatch(r"[a-f0-9]{64}\.(?:json|png|glb)",name):
        raise ValueError("Invalid content address")
    return name


def required(report,get):
    if report["issues"] or not report["builds"] or report["providerRequests"]:
        raise ValueError("Incomplete or unexpected build")
    names=set()
    for stage,ident in report["builds"].items():
        name=blob(ident+".json")
        row=json.loads(get(name))
        if row["stage"]!=stage or row["subject"]!=report["subject"]:
            raise ValueError("Unexpected stage")
        names.update([name,blob(row["glb"])])
        for frame in row["frames"]:
            names.update(map(blob,frame["images"].values()))
    return names


def pack(study):
    home=Path(".cache/sculpt81")
    report=(home/(study+".jsonl")).read_bytes()
    folder=home/"review"
    needed=required(json.loads(report),lambda name:(folder/name).read_bytes())
    with zipfile.ZipFile(study+".zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as out:
        out.writestr("run.json",report)
        for name in sorted(needed):
            out.write(folder/name,name)
    print("Bundled",len(needed),"review blobs")


def restore(study,archive,book,home):
    from tempfile import NamedTemporaryFile
    def atomic(path,data):
        path.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=path.parent,delete=False) as out:
            out.write(data)
        Path(out.name).replace(path)
    folder=home/"review"
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(set(names))!=len(names) or sum(i.file_size for i in z.infolist())>750*1024**2:
            raise ValueError("Unexpected archive size or duplicates")
        raw=z.read("run.json")
        report=json.loads(raw)
        if report["subject"]!="orla-h3-"+study:
            raise ValueError("Wrong sculpt")
        wanted=required(report,z.read)
        if set(names)!=wanted|{"run.json"}:
            raise ValueError("Unexpected artifacts")
        jobs=book["groups"][book["fits"][study]["group"]]["jobs"]
        for ident in report["builds"].values():
            row=json.loads(z.read(ident+".json"))
            if jobs!=[f["job"] for f in row["frames"]]:
                raise ValueError("Wrong source selection")
            for job in jobs:
                for k in ("receipt.json","fields.json","image.png","fields.npz"):
                    if row["inputs"][job][k]!=book["files"][job][k]:
                        raise ValueError("Unexpected source")
        for name in sorted(wanted):
            data=z.read(name)
            if hashlib.sha256(data).hexdigest()!=Path(name).stem:
                raise ValueError("Different review blob")
            dest=folder/name
            if dest.is_symlink() or dest.exists() and dest.read_bytes()!=data:
                raise ValueError("Conflicting local artifact")
            if not dest.exists():
                atomic(dest,data)
        for ident in report["builds"].values():
            dest=folder/"catalog"/(ident+".json")
            if not dest.exists():
                atomic(dest,json.dumps({"key":ident}).encode())
        atomic(home/(study+".jsonl"),raw)
        return report["builds"]


if __name__=="__main__":
    pack(sys.argv[1])
