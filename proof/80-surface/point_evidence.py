"""Identify the measurements for one point of an exported surface.

The default location is selected by the native smooth-region comparison.
A different native pixel can be passed explicitly. Neither enters the fit.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from assessment import CACHE_ROOT, read, require, name, sha, verify_mesh
from surface_support import sensor
from depth.section import raster_camera
from depth.shell.surface import normals
from base import unit
from raster import interp
from clay.neutral_export import read as read_glb


def locate(x, t, camera, pixel, *, exterior):
    x0, y0 = np.rint(pixel).astype(int)
    c = camera.resample(1., origin=np.array([x0, y0]))
    p = c.project(x)
    h, bc, z = raster_camera(c, np.float32(p), t, 1, 1, exterior_only=exterior)
    if h[0,0] < 0:
        return None
    return dict(pixel=[int(x0),int(y0)], point=c.unproject(np.array([0.,0.,z[0,0]])),
                face=int(h[0,0]), depth=float(z[0,0]), weights=bc[0,0].copy())


def measure(case, seed, tag, view, pixel=None):
    root = CACHE_ROOT / "sheets" / case / f"{seed}-clean"
    folder = root / (tag+"-10") / "sculpt"
    stamp, card = verify_mesh(root, folder, case, seed, 10)
    v,t,_ = read_glb(folder / "head.glb")
    n = normals(v,t)
    span = stamp["recipe"].get("span", read(root / "registered/cameras.json")["span"])
    c, *_, report = sensor(root, case, card, view, folder)
    if pixel is None:
        quiet = report["rays"]["quiet"]
        require("at" in quiet and "size" in quiet, "No supported smooth patch")
        with np.load(root/"native"/(view+".npz")) as f:
            shape = f["domain"].shape[::-1]
        pixel = (np.array(quiet["at"])+.5)*shape/np.array(quiet["size"])-.5
    exterior = card.get("exteriorOnly", False)
    first = locate(v,t,c,pixel,exterior=exterior)
    require(first is not None, "No visible surface on the requested ray")
    p = first["point"]
    normal = unit(interp(n,t,np.array([first["face"]]),first["weights"][None]))[0]
    rows = {}
    print(case,card["key"],view,first["pixel"],np.round(p,2),np.round(normal,2),flush=True)
    for k in card["used"]:
        camera,domain,vd,vn,z,rgb,r = sensor(root, case, card, k, folder)
        q = camera.project(p)
        approach = unit((camera.unproject(q+[0.,0.,1.])-p)[None])[0]
        x,y = np.rint(q[:2]).astype(int)
        row = dict(pixel=[int(x),int(y)], facing=float(normal@approach), sensor=r["source"])
        rows[k] = row
        if not (0 <= x < domain.shape[1] and 0 <= y < domain.shape[0]):
            row["outside"] = True
            continue
        shot = locate(v,t,camera,[x,y],exterior=exterior)
        if shot:
            row["occlusionMm"] = float(shot["depth"]-q[2])
        row["observed"] = bool(domain[y,x])
        if vd[y,x]:
            row["signedMm"] = float(q[2]-z[y,x])
        if vn[y,x]:
            target = unit(((rgb[y,x].astype(float)-127.5)/[-127.5,127.5,127.5])[None])[0]@camera.R
            row["target"] = target.tolist()
            row["angle"] = float(np.degrees(np.arccos(np.clip(normal@target,-1.,1.))))
        # Local orientation variation in a physical neighbourhood on the original sensor.
        radius = max(1, round(.065*span*camera.scale))
        ys,xs = np.mgrid[max(0,y-radius):y+radius+1, max(0,x-radius):x+radius+1]
        ok = ((ys-y)**2+(xs-x)**2 <= radius**2) & (ys<domain.shape[0]) & (xs<domain.shape[1])
        iy,ix = ys[ok],xs[ok]
        keep = vn[iy,ix]
        row["neighbourValid"] = float(keep.mean())
        if keep.any():
            field=unit((rgb[iy[keep],ix[keep]].astype(float)-127.5)/[-127.5,127.5,127.5])
            avg=unit(field.mean(0)[None])[0]
            row["spread90"] = float(np.percentile(np.degrees(np.arccos(np.clip(field@avg,-1,1))),90))
        print(k, row["observed"], *[round(row.get(k,float('nan')),2)
              for k in ("facing","occlusionMm","signedMm","angle","spread90")],flush=True)
    return dict(case=case, view=view, export=card["key"], file=sha(folder/"head.glb"),
                calibration=stamp["calibrationHash"], pixel=first["pixel"], point=p.tolist(),
                normal=normal.tolist(), rows=rows)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("person",type=name)
    cli.add_argument("--seed",type=int,default=137)
    cli.add_argument("--tag",type=name,required=True)
    cli.add_argument("--view",type=name,required=True)
    cli.add_argument("--pixel",type=int,nargs=2)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    data=measure(args.person,args.seed,args.tag,args.view,args.pixel)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

