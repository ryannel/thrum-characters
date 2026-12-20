"""Viewer-only ambient visibility, identical sampling for both versions.

The fitted geometry, GLBs, albedo and numerical comparisons are untouched.
"""
import json
from hashlib import sha256
import numpy as np
from plates import HERE,geometry,raster
from base import unit,ramp
from raster import sample
from serve import BASE,FILES


def access(path,samples=64):
    parts=[p for p in geometry(path) if p[0] in ('Skin','Eyes','Face','Features')]
    offsets=np.cumsum([0]+[len(p[1]) for p in parts])
    v,n=[np.vstack([p[i] for p in parts]).astype(float) for i in [1,3]]
    t=np.vstack([p[2].astype(int)+start for p,start in zip(parts,offsets)])
    t=t[v[t,1].min(1)>-163]
    ids=np.unique(t)
    v=v-[0,0,-80]
    vis=total=np.zeros(len(ids))
    for k in range(samples):
        angle=k*np.pi*(3-np.sqrt(5))
        y=(k+.5)*2/samples-1.
        radius=np.sqrt(1-y*y)
        forward=np.array([radius*np.cos(angle),y,radius*np.sin(angle)])
        across=unit(np.cross([0,1,0],forward))
        R=np.stack([across,np.cross(forward,across),forward])
        xy=(v@R.T)*[2.5,-2.5,1.]+[512,512,0]
        _,_,depth=raster(xy,t,1024)
        weight=np.maximum(0,n[ids]@forward)
        # Displace the test point just above the emitting surface.
        p=xy[ids]+(n[ids]@R.T)*[.95,-.95,.38]
        diff=sample(depth,p[:,:2])-p[:,2]
        blocked=ramp(.1,1.1,diff)
        vis=vis+weight*(1.-blocked)
        total=total+weight
    a=np.ones(len(v))
    a[ids]=np.clip(vis/np.maximum(total,1.e-6),0,1)
    a=1-(1-a)*ramp(-152,-103,v[:,1])
    return {p[0]:a[l:r] for p,l,r in zip(parts,offsets,offsets[1:])}


def build(name):
    target=HERE/name
    manifest={}
    for version in ('previous','clay'):
        path=FILES[f'/{name}/{version}.glb']
        data=access(path)
        # Store a single dimensionless scalar per vertex.
        arrays={name:len(arr) for name,arr in data.items()}
        buf=np.rint(np.hstack(list(data.values()))*255).astype('uint8').tobytes()
        dest=target/(version+'.bin')
        dest.write_bytes(buf)
        manifest[version]=dict(source=sha256(path.read_bytes()).hexdigest(),parts=arrays,
                               digest=sha256(buf).hexdigest())
    (target/'light.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(name,manifest,flush=True)


if __name__=='__main__':
    for name in BASE:
        if (HERE/name/'live.json').exists():
            build(name)
