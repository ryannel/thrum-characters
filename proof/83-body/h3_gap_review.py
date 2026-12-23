"""Publish the two finger checks as separate immutable comparisons on the same front."""
import argparse

import numpy as np
from PIL import Image

import h3_gap_audit as audit
from h3_front_sections import read, read_build, BANK, HOME, HERE, Cache, sealed, atomic, encode
from h3 import digest,SIZE

PINS={"keep":audit.PIN,"colour":"gap-colour.json"}


def publish(summary,choice):
    base=read(HERE/audit.prior.PIN)
    if base["report"]!=summary["parent"]:
        raise ValueError("Restore the photo contour study")
    book=read_build(BANK,base["report"])
    study=book["front"]
    m=study["nativeMaps"]
    check=m["inspection"]
    trial=check["trial"]
    if (study["choice"]!="hinges" or summary["mesh"]!=check["mesh"] or
            summary["start"]!=trial["mesh"] or summary["samples"]!=m["samples"] or
            trial["alpha"]!=m["outline"] or summary["photo"]!=m["photo"]):
        raise ValueError("Wrong sculpt or source")
    row=summary["methods"][choice]
    path=audit.ROOT/row["mesh"]
    if not path.is_file():
        fresh=audit.audit()
        if summary!=fresh:
            raise ValueError("Different rebuilt opening study")
    if digest(path)+".glb"!=row["mesh"]:
        raise ValueError("Different trial geometry")
    st=audit.a.current(study["choice"])
    mesh,flags=audit.a.Surface.reload(path)
    if (not np.array_equal(flags,np.pad(st.support,(0,row["added"]))) or
            not np.array_equal(mesh.prior,np.pad(st.mesh.prior,(0,row["added"]))) or
            mesh.topology()!=row["topology"] or row["locked"]!=trial["locked"]):
        raise ValueError("Different chart, support or topology")
    old=audit.a.silhouette(st,st.mesh)
    new=audit.a.silhouette(st,mesh)
    silhouette=HOME/"review"/m["outline"]
    if digest(silhouette)+".png"!=m["outline"]:
        raise ValueError("Wrong photo mask")
    with Image.open(silhouette) as f:
        inside=np.asarray(f)>=128
    if np.flatnonzero(old&~new&inside).tolist()!=row["reopened"] or (new&~old&~inside).any():
        raise ValueError("Unexplained reversal relative to the original photo")
    paths=read_build(HOME,check["paths"])
    if audit.a.original.contour(old)!=paths["sculpt"]:
        raise ValueError("Different original outline")
    changes=dict(removed=np.flatnonzero(old&~new).tolist(),added=np.flatnonzero(new&~old).tolist(),
                 reopened=row["reopened"])
    frame=row["outline"]["frame"]
    if len(changes["removed"])!=frame["inward"] or len(changes["added"])!=frame["outward"]:
        raise ValueError("Different number of changed pixels")
    regions=check["regions"]
    cells=[]
    for gap in summary["cells"]:
        cut=gap["choices"][gap["selected"][choice]]
        photo=cut["grids"]["photo"]
        cx,cy=gap["centre"]
        name,= [key for key,reg in regions.items() if key.startswith("hand")
            and reg["box"][0]<=cx<reg["box"][2] and reg["box"][1]<=cy<reg["box"][3]]
        flagged=[x+y*SIZE[0] for (x,y),flag in zip(photo["xy"],photo["inside"],strict=True) if flag]
        cells.append(dict(region=name,xy=[round(cx),round(cy)],inside=flagged,pixels=len(photo["xy"]),
                          scored=cut["measured"]))
    if sorted(x for cell in cells for x in cell["inside"])!=row["reopened"]:
        raise ValueError("Only confirmed contacts may go inside the original photo mask")
    coverage=row["coverage"].values()
    contact=dict(choice=choice,cells=cells,total=sum(r["covered"] for r in coverage),
                 lost=sum(r["lostScored"] for r in coverage),holes=row["mask"]["background"]["count"]-1)
    if choice=="keep" and contact["lost"]:
        raise ValueError("Protected comparison lost scored samples")
    cache=Cache(HOME,False)
    trial.update(mesh=cache.blob(path.read_bytes(),"glb"),topology=row["topology"],
        paths=sealed(cache,dict(paths,contour=audit.a.original.contour(new),**changes)),
        regions=row["outline"],moved=summary["counted"]["info"]["moved"],contact=contact)
    return dict(base,report=sealed(Cache(BANK,False),book),trial=choice)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    state=read((HERE if args.check else audit.a.front.DEST)/audit.FILE)
    for choice,filename in PINS.items():
        pin=publish(state,choice)
        if args.check:
            if read(HERE/filename)!=pin:
                raise ValueError("Changed contact comparison")
        else:
            atomic(audit.a.front.DEST/filename,encode(pin))
        print(choice,pin["report"],flush=True)
