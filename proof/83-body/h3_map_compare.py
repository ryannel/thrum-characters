"""Show the original body estimate on the exact grey scale used by the fitter."""
import argparse
import base64

import numpy as np
from h3_front_sections import read, read_build, BANK, HOME, HERE, Cache, sealed, atomic, encode
from h3_map_inputs import bank,byte,checksum,front,preview

PIN="map-review.json"


def depth_image(item,block,get,trace,curve):
    """Use the unfiltered model tiles. Neither the mask nor the fit can replace a pixel."""
    w,h=item["size"]
    z=np.empty((h,w),float)
    active=np.empty((h,w),bool)
    for y in range(0,h,block):
        for x in range(0,w,block):
            tile=get(item["tiles"][f"{x//block}-{y//block}"])
            rows,cols=min(block,h-y),min(block,w-x)
            data=base64.b64decode(tile["values"],validate=True)
            n=rows*cols
            if len(data)!=17*n or (x,y,cols,rows)!=(tile["x"],tile["y"],tile["w"],tile["h"]):
                raise ValueError("Wrong raw tile")
            samples=np.frombuffer(data,"<f4",count=4*n).reshape(rows,cols,4)
            z[y:y+rows,x:x+cols]=samples[:,:,3]
            active[y:y+rows,x:x+cols]=np.frombuffer(data,"u1",offset=16*n).reshape(rows,cols)==0
    if not np.isfinite(z).all() or int(active.sum())!=item["counts"]["Included"]:
        raise ValueError("Different model samples")
    lo,hi=np.percentile(z[active],[1,99])
    prior=byte(.5+np.arctan((.5*(lo+hi)-z)/max((hi-lo)*.16,1.e-6))/np.pi)
    height=(trace["zero"]-z)*trace["scale"]
    new=preview(height,np.ones_like(active),curve)
    diff=abs(new.astype(int)-prior)
    return prior,new,dict(data=checksum(z),curve=curve,changed=int((diff>0).sum()),maximum=int(diff.max()))


def publish():
    parent=read(HERE/"gap-study.json")
    book=read_build(BANK,parent["report"])
    study=book["front"]
    m=study["nativeMaps"]
    inputs=m["inputs"]
    item=m["items"]["frame"]
    if (study["choice"]!=parent["choice"] or inputs["photo"]!=m["photo"] or
            inputs["mesh"]!=m["inspection"]["mesh"] or inputs["samples"]!=m["samples"]):
        raise ValueError("Wrong source or mesh")
    cache=Cache(BANK,False)
    old,new,notes=depth_image(item,m["block"],lambda k:read_build(HOME,k),inputs["trace"],inputs["curve"])
    if bank.image(cache,old)!=item["depth"]:
        raise ValueError("Unrecognised depth display")
    notes["previous"]=item["depth"]
    item["depth"]=notes["image"]=bank.image(cache,new)
    inputs["comparison"]=notes
    return dict(parent,report=sealed(cache,book),display=notes)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=publish()
    if args.check:
        if result!=read(HERE/PIN):
            raise ValueError("Changed depth comparison")
    else:
        atomic(front.DEST/PIN,encode(result))
    print(result["report"],result["display"])
