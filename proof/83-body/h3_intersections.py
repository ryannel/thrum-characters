"""Audit transverse triangle crossings and exposed reverse faces on reload."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from h3_closure import (ROOT, HOME, HERE, key, digest, on_grid, read_mesh, read_build, Camera)
from native_build import shared_object
from depth.rays import face_geometry


def sources():
    files=(HERE/'h3_intersections.cpp',ROOT/'pipeline/hair_segments.cpp',ROOT/'pipeline/projector.cpp')
    return {f.name:digest(f) for f in files}


@lru_cache(maxsize=1)
def load():
    src=Path(__file__).with_suffix('.cpp')
    output=ROOT/'.cache'/('libcross-'+key(sources())[:14]+'.so')
    flags=['-std=c++17','-O3','-shared','-pthread','-fPIC']
    lib=ct.CDLL(str(shared_object(src,output,flags,stdlib=True)))
    lib.crossings.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    lib.crossings.restype=ct.c_int
    return lib


def detect(vertices,triangles):
    if (vertices.ndim!=2 or vertices.shape[1]!=3 or triangles.ndim!=2 or triangles.shape[1]!=3
            or triangles.dtype.kind not in 'ui' or not len(triangles) or triangles.min()<0
            or triangles.max()>=len(vertices) or not np.isfinite(vertices).all()):
        raise ValueError("Invalid surface")
    v=np.ascontiguousarray(vertices*1000.,'f')
    t=np.ascontiguousarray(triangles,'i')
    marked=np.zeros(len(t),np.uint8)
    pairs=load().crossings(len(t),v.ctypes.data,t.ctypes.data,marked.ctypes.data)
    return pairs,marked.astype(bool)


def inspect(token,home=HOME):
    row=read_build(home,token)
    model=read_mesh(home,row)
    n,_=face_geometry(model.xyz,model.faces)
    count,collide=detect(model.xyz,model.faces)
    reversed_hits={}
    for f in row['frames']:
        c=Camera(**f['camera'])
        h,_=on_grid(c,model,f['shape'])
        reversed_hits[f['name']]=int((n[h[h>=0]]@c.R[2]<0).sum())
    return dict(pairs=count,faces=int(collide.sum()),reverse=reversed_hits)


if __name__=='__main__':
    import sys
    for token in sys.argv[1:]:
        data=inspect(token)
        print(token[:10],data['pairs'],data['faces'],sum(data['reverse'].values()),flush=True)
