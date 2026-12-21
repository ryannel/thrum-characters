"""Shared patch sampling for pinned surfaces. Always use the actual image cameras."""
import cv2
import numpy as np
from body_samples import differences, store, witness, match, face_geometry, sample, SIDE, PAD


def round_trip(a,b,normals,grid):
    """Send the first frame through the target camera and back with perfect pose."""
    origin=np.floor(grid.min(axis=(0,1))).astype(int)-3
    hi=np.ceil(grid.max(axis=(0,1))).astype(int)+4
    if np.any(origin<0) or np.any(hi>b["use"].shape[::-1]):
        return None
    y,x=np.mgrid[origin[1]:hi[1],origin[0]:hi[0]]
    uv,valid=match(b,a,normals,x,y)
    inverse=sample(a["rgb"],uv,cv2.INTER_CUBIC)
    # A cubic sample must be completely surrounded by eligible target rays.
    safe=cv2.erode(valid.astype("uint8"),np.ones((5,5),"uint8"))
    if not sample(safe,grid-origin,cv2.INTER_NEAREST)[PAD-9:9-PAD,PAD-9:9-PAD].all():
        return None
    return sample(inverse,grid-origin,cv2.INTER_CUBIC).astype("f")


def patches(a,b,m,sites,cache,*,note):
    normals,_=face_geometry(m.xyz,m.faces)
    half=cv2.resize(a["rgb"],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    for site,position in sites.items():
        w,largest=witness(a,b,normals,position,1.71)
        if w is None:
            yield site,None,largest
            continue
        x,y=w["xy"]
        r=SIDE//2
        chip=a["rgb"][y-r:y+r,x-r:x+r].astype("f")
        projected=sample(b["rgb"],w["grid"],cv2.INTER_CUBIC).astype("f")
        gy,gx=np.mgrid[y-r:y+r,x-r:x+r]
        reduced=sample(half,(np.stack([gx,gy],-1)+.5)*.5-.5,cv2.INTER_CUBIC).astype("f")
        offset=sample(a["rgb"],np.stack([gx+1,gy],-1),cv2.INTER_CUBIC).astype("f")
        # No search on fine frequencies. Show the aligned score as a sensitivity check only.
        info=dict(views=[a["angle"],b["angle"]],jobs=[a["job"],b["job"]],
                  files=[a["sha"],b["sha"]],pixels=[[x,y],np.rint(w["grid"][r,r]).astype(int).tolist()],
                  projected=differences(chip,projected), reduced=differences(chip,reduced),
                  shifted=differences(chip,offset), distance=round(float(np.sqrt(w["squaredDistance"])),1))
        control=round_trip(a,b,normals,w["grid"])
        variants=[("",chip),("oblique",projected),("half",reduced),("offset",offset)]
        if control is not None:
            info["returned"]=differences(chip,control)
            variants.append(("return",control))
        images={}
        for prefix,item in variants:
            for k,blob in store(cache,item).items():
                name=prefix+k.capitalize() if prefix else k
                images[name]=blob
        yield site,dict(size=[64,64],crop=[0,0,64,64],box=[0,0,64,64],
                        thumb=images["colour"],images=images,sample=info,
                        note=note),largest
